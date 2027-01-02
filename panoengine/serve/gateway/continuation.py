# Copyright (c) Panocular AI.
#
# Cut answers (PANOFABRIC_GATEWAY_CONTINUE_ANSWERS=on; off by default). A streamed chat
# completion whose replica fails after the answer began (its connection drops, it sends
# nothing for the read timeout, or the fleet ends it: a replica gone silent, dropped, or
# held or draining past its time) is continued once on another healthy replica, in the
# same stream. That replica gets the request with the text the client already has as a
# final assistant message to go on from (vLLM's `continue_final_message`), and the token
# limits less the tokens already sent. Its events carry the first answer's id, `created`
# and `model`, and its usage counts the prompt once and every token the client got: the
# client sees, and the key is metered for, one answer. The second replica reads the
# prompt and the text so far again, a prefill it would not otherwise do: so it is opt-in.
# That message leaves out the text's trailing whitespace (chat templates that trim it
# would lose it anyway), and the same whitespace is dropped from the start of what the
# second replica writes, as the client has it already.
#
# The answer goes on from the text already sent, but even at temperature 0 it is often
# not word for word what the first replica would have written: the text so far must read
# back as the same tokens, and the second replica reads it in one pass, which rounds
# differently from writing it a token at a time (replicas differ that way even before a
# cut), so a later token nearly tied with another can come out the other way. The stream
# is only ever passed on in whole events, so the client never holds half of one when the
# rest comes from elsewhere. Not continued (the stream is cut, as without this):
#   - an answer that had reasoning or a tool call (its text so far is not all of it:
#     once either came, the rest is not continued), one whose text opened a `<think>`
#     it did not close (thinking sent as text, with no reasoning parser), or one that
#     already said how it finished;
#   - a request for more than one choice (`n`), log probabilities, `echo`, structured
#     output (`response_format` other than text, `structured_outputs`, `guided_*`), or
#     that continues a final message itself;
#   - anything but a chat completion stream, one prefilled elsewhere (disagg.py), or one
#     sent to a small model or a companion (the gateway only wraps the others);
#   - a request whose body was dropped to make room (bodies.py), or with no other healthy
#     replica to go to.
# Once only: a continuation that fails too is cut.

from __future__ import annotations

import json
import os
import re

from panoengine.serve.metering import compact_json, event_end, parse_json

CONTINUE_ENV = "PANOFABRIC_GATEWAY_CONTINUE_ANSWERS"

# A delta's text, as the JSON string it is sent as. A quote inside a JSON string is
# escaped, so no text in the answer can pass for this member, nor for the markers below.
_CONTENT = re.compile(rb'"content":("(?:[^"\\]|\\.)*")')
# What makes the text so far less than the whole answer so far (a tool call, reasoning:
# vLLM 0.34 names it `reasoning`, older ones `reasoning_content`), or the answer over.
_PAST = re.compile(rb'"tool_calls":\[\{|"reasoning(?:_content)?":"|"finish_reason":"')
# The token limits a continuation has less of by the tokens already sent.
_LIMITS = ("max_tokens", "max_completion_tokens", "min_tokens")
_HEAD = ("id", "created", "model")


def continuable(req: object) -> bool:
    """Whether a chat request (its body parsed) may be continued (see the module
    comment)."""
    if not isinstance(req, dict) or not isinstance(req.get("messages"), list):
        return False
    fmt = req.get("response_format")
    return (req.get("n") in (None, 1)
            and not any(req.get(k) for k in ("logprobs", "top_logprobs", "prompt_logprobs",
                                             "echo", "continue_final_message",
                                             "structured_outputs"))
            and (fmt is None or isinstance(fmt, dict) and fmt.get("type") == "text")
            and not any(k.startswith("guided_") and v is not None for k, v in req.items()))


def _data(event: bytes) -> dict | None:
    """An event's `data:` JSON object, None when it has none."""
    for line in event.splitlines():
        if line.startswith(b"data:"):
            try:
                obj = parse_json(line[5:].strip())
            except ValueError:
                return None
            return obj if isinstance(obj, dict) else None
    return None


class Events:
    """A byte stream's whole server-sent events; a partial one is held back."""

    def __init__(self) -> None:
        self._buf = b""

    def feed(self, chunk: bytes) -> list[bytes]:
        self._buf += chunk
        events = []
        while (end := event_end(self._buf)) > 0:
            events.append(self._buf[:end])
            self._buf = self._buf[end:]
        return events

    def rest(self) -> bytes:
        """What came after the last whole event (a stream that ended on its own)."""
        rest, self._buf = self._buf, b""
        return rest


class Sent:
    """What a chat stream sent the client (`see` each event as it goes out), and then
    the continuation that goes on from there: its request (`request`) and its events as
    the client gets them (`resumed`). Each event is scanned, not parsed: only the first
    and the last are, once the stream broke."""

    def __init__(self) -> None:
        self._first: bytes | None = None
        self._last = b""
        self._texts = bytearray()   # the deltas' text, as JSON strings each ending in ","
        self._past = False
        self._head: dict = {}
        self._prompt = self._completion = 0
        self._pending = ""   # the whitespace the continuation may write again (_trim)

    def see(self, event: bytes) -> None:
        if self._past:
            return
        if _PAST.search(event):
            self._past = True
            return
        if self._first is None:
            self._first = event
        self._last = event
        if found := _CONTENT.search(event):
            self._texts += found[1] + b","

    def request(self, body: bytes) -> bytes | None:
        """The continuation of the answer, from `body`, the request its first replica
        got: that request as it was while no text went out, None when it can't be
        continued (see the module comment)."""
        try:
            req = parse_json(body)
        except ValueError:
            return None
        if self._past or not continuable(req):
            return None
        first = _data(self._first) if self._first is not None else None
        self._head = {k: first[k] for k in _HEAD if k in first} if first else {}
        text = "".join(json.loads(b"[" + self._texts[:-1] + b"]"))
        if text.rfind("<think>") > text.rfind("</think>"):   # cut mid-thinking
            return None
        if not text:
            return body
        usage = (_data(self._last) or {}).get("usage")
        if not isinstance(usage, dict):   # tokens sent unknown: the limits can't be kept
            return None
        self._prompt = _tokens(usage, "prompt_tokens")
        self._completion = _tokens(usage, "completion_tokens")
        left = {k: req[k] - self._completion for k in _LIMITS
                if isinstance(req.get(k), int) and not isinstance(req[k], bool)}
        if left.get("max_tokens", 1) < 1 or left.get("max_completion_tokens", 1) < 1:
            return None
        if "min_tokens" in left:
            left["min_tokens"] = max(0, left["min_tokens"])
        kept = text.rstrip()
        self._pending = text[len(kept):]
        return compact_json({
            **req, **left,
            "messages": [*req["messages"], {"role": "assistant", "content": kept}],
            "continue_final_message": True, "add_generation_prompt": False})

    def resumed(self, event: bytes) -> bytes:
        """A continuation's event as the client gets it: the first answer's id, `created`
        and `model`, no role, and usage that counts the prompt once and every token sent."""
        obj = _data(event)
        if obj is None or not self._head:
            return event
        obj.update(self._head)
        # The client had the role at the start: the OpenAI SDK's stream helper joins every
        # delta's role, and would read "assistantassistant".
        for choice in obj["choices"] if isinstance(obj.get("choices"), list) else ():
            if isinstance(choice, dict) and isinstance(choice.get("delta"), dict):
                choice["delta"].pop("role", None)
        if self._pending:
            self._trim(obj)
        # Over by the one to three tokens the client never got: held back by the first
        # replica (half a character, a stop string's start) or whitespace written again.
        if isinstance(usage := obj.get("usage"), dict) and self._completion:
            completion = self._completion + _tokens(usage, "completion_tokens")
            obj["usage"] = {**usage, "prompt_tokens": self._prompt,
                            "completion_tokens": completion,
                            "total_tokens": self._prompt + completion}
        return b"data: " + compact_json(obj) + b"\n\n"

    def _trim(self, obj: dict) -> None:
        """Drop from the start of a continuation event's text (`obj`) the whitespace the
        client already has (see request), as far as it matches."""
        choices = obj.get("choices")
        choice = choices[0] if isinstance(choices, list) and choices else None
        delta = choice.get("delta") if isinstance(choice, dict) else None
        text = delta.get("content") if isinstance(delta, dict) else None
        if not isinstance(text, str):
            return
        same = len(os.path.commonprefix([text, self._pending]))
        self._pending = self._pending[same:] if same == len(text) else ""
        delta["content"] = text[same:]


def _tokens(usage: dict, name: str) -> int:
    value = usage.get(name)
    return value if isinstance(value, int) and value >= 0 else 0
