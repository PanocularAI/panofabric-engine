# Copyright (c) Panocular AI.
#
# Answer checks: what each finished generation answer looked like, counted per
# (key, model) next to its usage (metering.py), so the control plane can compare a
# served model's answers with its own first day. A sudden change there (a new
# template, a parser that stopped matching, other weights) shows before users say so.
#
# An answer is counted once it reached the client whole with its usage record and
# said how it finished: a 2xx answer on a generation route (routes.py). Of those:
#   cut_off      stopped at the token limit (finish_reason "length", the Messages
#                API's stop_reason "max_tokens", the Responses API's
#                incomplete_details "max_output_tokens")
#   empty        neither text nor a tool call
#   tool_offers  the request offered tools (and did not say tool_choice none)
#   tool_misses  of those, no tool call names an offered tool with arguments that
#                are a JSON object. A model may rightly answer such a request in
#                words, so a miss is a signal against the model's own baseline.
# plus `answer_tokens`, the completion tokens of the counted answers (their mean
# length).
#
# Streams are read event by event from their bytes: their finish reason and
# whether any text came. Only the events that carry a tool call are parsed; its
# argument fragments are joined and parsed once the answer is done. A Responses
# stream's terminal event holds the whole response, which is read like a whole
# answer. Nothing here raises on what a backend sends: an answer that cannot be
# read is not counted.

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from panoengine.serve.metering import Counts, parse_json, usage_tokens

CHAT = "/v1/chat/completions"
COMPLETIONS = "/v1/completions"
MESSAGES = "/v1/messages"
RESPONSES = "/v1/responses"

_CUT_OFF = frozenset({"length", "max_tokens", "max_output_tokens"})
# A text member with a non-empty string value: chat's `content`, a completion's and
# an Anthropic text delta's `text`. A quote inside a JSON string is escaped, so the
# model's own text cannot pass for one.
_TEXT = re.compile(rb'"(?:content|text)":"[^"]')
# Where each route's stream says how it finished. Chat's `stop_reason` is the stop
# string a client asked for, so it is never read.
_FINISH = {CHAT: re.compile(rb'"finish_reason":"(\w+)"'),
           COMPLETIONS: re.compile(rb'"finish_reason":"(\w+)"'),
           MESSAGES: re.compile(rb'"stop_reason":"(\w+)"')}
# The events of a stream that carry a tool call (or part of its arguments).
_TOOL_EVENT = {CHAT: (b'"tool_calls":[{',),
               MESSAGES: (b'"type":"tool_use"', b'"input_json_delta"')}
_RESPONSE_END = (b'"response.completed"', b'"response.incomplete"')


def offered_tools(path: str, req: object) -> frozenset[str]:
    """The names of the tools a generation request to `path` (its body parsed) offers
    the model: none when it offers none or says tool_choice none. Chat and the
    Responses API name a function tool in `function.name` or `name`, the Messages API
    in `name`; a text completion takes no tools."""
    tools = req.get("tools") if isinstance(req, dict) and path != COMPLETIONS else None
    if not isinstance(tools, list):
        return frozenset()
    choice = req.get("tool_choice")
    if choice == "none" or (isinstance(choice, dict) and choice.get("type") == "none"):
        return frozenset()
    names = set()
    for tool in tools:
        if isinstance(tool, dict):
            fn = tool.get("function")
            name = fn.get("name") if isinstance(fn, dict) else tool.get("name")
            if isinstance(name, str):
                names.add(name)
    return frozenset(names)


@dataclass
class AnswerCheck:
    """One answer to a request for `path` that offered `tools`, as it is relayed:
    feed it a stream's events (`event`) or the whole body (`body`)."""

    path: str
    tools: frozenset[str]
    finish: set[str] = field(default_factory=set)
    text: bool = False
    # (choice index, call index) -> [name, arguments so far]; Anthropic's input arrives
    # as JSON fragments too, so a call's arguments are a string until the end
    calls: dict[tuple[int, int], list] = field(default_factory=dict)

    def event(self, event: bytes) -> None:
        """One server-sent event of the answer, as the backend sent it."""
        if self.path == RESPONSES:
            if any(end in event for end in _RESPONSE_END):
                obj = _data(event)
                if isinstance(obj, dict) and isinstance(obj.get("response"), dict):
                    self._whole(obj["response"])
            return
        if (finish := _FINISH.get(self.path)) is None:
            return
        if not self.text and _TEXT.search(event):
            self.text = True
        self.finish.update(m.decode() for m in finish.findall(event))
        if any(marker in event for marker in _TOOL_EVENT.get(self.path, ())):
            if isinstance(obj := _data(event), dict):
                self._tool_event(obj)

    def body(self, body: bytes) -> object:
        """The whole answer (a JSON body): returned parsed, None if it is not JSON."""
        try:
            obj = parse_json(body)
        except ValueError:
            return None
        if isinstance(obj, dict):
            self._whole(obj)
        return obj

    @property
    def done(self) -> bool:
        """Whether the answer said how it finished (only such an answer is counted)."""
        return bool(self.finish)

    @property
    def cut_off(self) -> bool:
        return not self.finish.isdisjoint(_CUT_OFF)

    @property
    def empty(self) -> bool:
        return not self.text and not self.calls

    @property
    def tool_miss(self) -> bool:
        """Whether a request that offered tools got no valid call (see the module
        comment)."""
        return not any(name in self.tools and _an_object(args)
                       for name, args in self.calls.values())

    def _tool_event(self, obj: dict) -> None:
        if self.path == CHAT:
            for choice in _dicts(obj.get("choices")):
                delta = choice.get("delta")
                calls = delta.get("tool_calls") if isinstance(delta, dict) else None
                for call in _dicts(calls):
                    fn = call.get("function") if isinstance(call.get("function"), dict) else {}
                    key = (_int(choice.get("index")), _int(call.get("index")))
                    got = self.calls.setdefault(key, ["", ""])
                    got[0] = _str(fn.get("name")) or got[0]   # sent once, whole
                    got[1] += _str(fn.get("arguments"))
            return
        index = _int(obj.get("index"))
        block, delta = obj.get("content_block"), obj.get("delta")
        if isinstance(block, dict) and block.get("type") == "tool_use":
            given = block.get("input")
            # vLLM starts the input empty and streams it as fragments
            self.calls[(0, index)] = [_str(block.get("name")),
                                      json.dumps(given) if given else ""]
        elif isinstance(delta, dict) and delta.get("type") == "input_json_delta":
            self.calls.setdefault((0, index), ["", ""])[1] += _str(delta.get("partial_json"))

    def _whole(self, obj: dict) -> None:
        """A whole answer of this route (a Responses stream's terminal response too)."""
        if self.path == RESPONSES:
            status = obj.get("status")
            if status not in ("completed", "incomplete"):
                return
            details = obj.get("incomplete_details")
            reason = details.get("reason") if isinstance(details, dict) else None
            self.finish.add(_str(reason) or _str(status))
            for i, item in enumerate(_dicts(obj.get("output"))):
                if item.get("type") == "function_call":
                    self.calls[(0, i)] = [_str(item.get("name")), item.get("arguments")]
                elif item.get("type") == "message":
                    self.text |= any(_str(part.get("text"))
                                     for part in _dicts(item.get("content")))
            return
        if self.path == MESSAGES:
            if isinstance(stop := obj.get("stop_reason"), str):
                self.finish.add(stop)
            for i, block in enumerate(_dicts(obj.get("content"))):
                if block.get("type") == "tool_use":
                    self.calls[(0, i)] = [_str(block.get("name")), block.get("input")]
                elif block.get("type") == "text":
                    self.text |= bool(_str(block.get("text")))
            return
        for i, choice in enumerate(_dicts(obj.get("choices"))):
            if isinstance(reason := choice.get("finish_reason"), str):
                self.finish.add(reason)
            if self.path == COMPLETIONS:
                self.text |= bool(_str(choice.get("text")))
                continue
            message = choice.get("message")
            if not isinstance(message, dict):
                continue
            self.text |= bool(_str(message.get("content")))
            for j, call in enumerate(_dicts(message.get("tool_calls"))):
                fn = call.get("function") if isinstance(call.get("function"), dict) else {}
                self.calls[(i, j)] = [_str(fn.get("name")), fn.get("arguments")]


def tally(counts: Counts, check: AnswerCheck, usage: dict) -> None:
    """Count a relayed answer (with its usage record) in `counts`, if it is done."""
    if not check.done:
        return
    counts.answers += 1
    counts.answer_tokens += usage_tokens(usage)[1]
    counts.cut_off += check.cut_off
    counts.empty += check.empty
    if check.tools:
        counts.tool_offers += 1
        counts.tool_misses += check.tool_miss


def _an_object(args: object) -> bool:
    """Whether a tool call's arguments are a JSON object: parsed already (the
    Messages API's input) or as a string. A call without arguments says `{}`; none
    at all is a call cut off before its arguments."""
    if isinstance(args, dict):
        return True
    if not isinstance(args, str):
        return False
    try:
        return isinstance(parse_json(args.encode()), dict)
    except ValueError:
        return False


def _data(event: bytes) -> object:
    """The JSON of an event's `data:` line, or None."""
    for line in event.splitlines():
        if line.startswith(b"data:"):
            try:
                return parse_json(line[5:].strip())
            except ValueError:
                return None
    return None


def _dicts(value: object) -> list[dict]:
    return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []


def _str(value: object) -> str:
    return value if isinstance(value, str) else ""


def _int(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0
