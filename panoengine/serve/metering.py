# Copyright (c) Panocular AI.
#
# Usage metering for the inference gateway.
#
# The gateway counts every request it forwards per (inference key, served model):
# requests, errors, prompt / completion / cached tokens, and what its finished
# answers looked like (gateway/answers.py). A small model in front of the endpoint's
# own has rows of its own (gateway/model_routing.py), but its sessions are counted under
# the endpoint's own row. The counters are CUMULATIVE since the gateway booted and carry a per-boot `instance` id, so the
# control plane can pull them as often as it likes. It stores the last snapshot and
# adds `now - last`, which makes a repeated or retried pull add zero, and a new
# `instance` tells it the counters restarted from zero.
#
# Token counts come from the response's `usage` record, in either naming: OpenAI
# chat/completions (`prompt_tokens`, `completion_tokens`) or the Responses and
# Anthropic Messages APIs (`input_tokens`, `output_tokens`). The Messages API counts
# cached prompt tokens apart (`cache_read_input_tokens`, `cache_creation_input_tokens`,
# not in `input_tokens`), so its prompt is the sum of the three. A non-streaming
# response carries it in its JSON body. A chat/completions stream carries it only
# when the client asked (`stream_options.include_usage`), so the gateway asks on
# the client's behalf and drops that extra final event before the client sees it.
# It also asks for each chunk's running usage (`continuous_usage_stats`, vLLM's:
# per choice, the prompt and the completion tokens so far), and takes it out of the
# chunks again unless the client asked for it itself.
# Other streams carry it on their own, nested in `response.usage` (Responses'
# `response.completed`) or `message.usage` (Anthropic's `message_start`), and an
# Anthropic stream repeats it CUMULATIVELY in `message_delta`: so one stream's
# usage events are merged, never summed, and the stream is counted once at its
# end. A stream that ends without its final usage record (client disconnect,
# backend crash) is counted as `incomplete`, with the tokens its chunks' running
# usage counted until then (none from a backend that sends no running usage).
#
# Sessions: each counter row also counts the distinct sessions first seen for its key
# and model since boot (`sessions`), a session being what gateway/sessions.py's
# session_of reads from a request's headers: its X-Session-ID, else a coding agent's
# session header (a Claude Code subagent apart from its parent), counted whether or not
# agent sessions route requests. A request that names none counts none. Session ids
# are the client's to choose, so the meter remembers only the MAX_SESSIONS (key, model,
# session) it saw last, each as a fixed-size digest: one forgotten and seen again counts
# again. The count only grows, as every counter here does.
#
# A generation request's body must be JSON the gateway can parse (parse_json): it
# answers 400 otherwise, as no backend could do useful work with it and its usage
# could not be asked for. Nothing here raises on what a BACKEND sends: a response
# or event nested past the parser's depth has no usage, and a usage field that is
# not a non-negative integer is skipped.

from __future__ import annotations

import enum
import hashlib
import json
import re
import secrets
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import asdict, dataclass


def parse_json(body: bytes, *,
               object_pairs_hook: Callable[[list[tuple[str, object]]], object] | None = None,
               ) -> object:
    """`body` parsed, each object built by `object_pairs_hook` when given (json.loads).
    Raises ValueError for anything that is not JSON, nested past the parser's depth
    included (json.loads raises RecursionError for that)."""
    try:
        return json.loads(body, object_pairs_hook=object_pairs_hook)
    except RecursionError as err:
        raise ValueError("JSON nested too deep") from err


def _tokens(value: object) -> int:
    """A usage field's token count: a non-negative integer, else 0 (skipped)."""
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return 0


def usage_tokens(usage: dict) -> tuple[int, int, int]:
    """(prompt, completion, cached prompt) tokens of one response's usage record, in
    either API's field names (see the module comment). It comes from a backend
    mid-relay, so an odd field counts 0, never raises."""
    cache_read = _tokens(usage.get("cache_read_input_tokens"))
    prompt = _tokens(usage.get("prompt_tokens")) or (
        _tokens(usage.get("input_tokens")) + cache_read
        + _tokens(usage.get("cache_creation_input_tokens")))
    completion = _tokens(usage.get("completion_tokens")) or _tokens(usage.get("output_tokens"))
    details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details")
    cached = _tokens(details.get("cached_tokens")) if isinstance(details, dict) else cache_read
    return prompt, completion, cached


def compact_json(obj: object) -> bytes:
    """`obj` as the compact JSON a rewritten answer or event carries: ASCII, with
    anything else escaped, so it is valid UTF-8 even when the backend escaped a lone
    surrogate in its own JSON."""
    return json.dumps(obj, separators=(",", ":")).encode("ascii")


@dataclass
class Counts:
    """One (key, model) row of cumulative counters."""

    requests: int = 0
    errors: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    incomplete: int = 0
    # answer checks (gateway/answers.py)
    answers: int = 0
    answer_tokens: int = 0
    cut_off: int = 0
    empty: int = 0
    tool_offers: int = 0
    tool_misses: int = 0
    sessions: int = 0   # distinct sessions first seen (see the module comment)

    def add_usage(self, usage: dict) -> None:
        """Add one response's usage record (see usage_tokens)."""
        prompt, completion, cached = usage_tokens(usage)
        self.input_tokens += prompt
        self.output_tokens += completion
        self.cached_tokens += cached


# The (key, model, session) the meter remembers, the last seen kept: some 15 MB.
MAX_SESSIONS = 100_000


class UsageMeter:
    """Cumulative counters since this gateway booted (see the module comment)."""

    def __init__(self, max_sessions: int = MAX_SESSIONS) -> None:
        self.instance = secrets.token_hex(8)
        self._counts: dict[tuple[str, str], Counts] = {}
        self._by_key: dict[str, list[Counts]] = {}   # the same rows
        self._sessions: OrderedDict[bytes, None] = OrderedDict()   # digests, oldest first
        self._max_sessions = max_sessions

    def counts(self, key_id: str, model: str) -> Counts:
        if (row := self._counts.get((key_id, model))) is None:
            row = self._counts[key_id, model] = Counts()
            self._by_key.setdefault(key_id, []).append(row)
        return row

    def tokens(self, key_id: str) -> int:
        """The tokens `key_id` used, prompt and completion, over every model."""
        return sum(c.input_tokens + c.output_tokens for c in self._by_key.get(key_id, ()))

    def saw_session(self, key_id: str, model: str, session: str) -> None:
        """Count `session` for (key_id, model) unless it is remembered there (see the
        module comment)."""
        seen = hashlib.blake2b(json.dumps([key_id, model, session]).encode(),
                               digest_size=16).digest()
        if seen in self._sessions:
            self._sessions.move_to_end(seen)
            return
        self._sessions[seen] = None
        self.counts(key_id, model).sessions += 1
        if len(self._sessions) > self._max_sessions:
            self._sessions.popitem(last=False)

    def snapshot(self) -> dict:
        return {
            "instance": self.instance,
            "counters": [
                {"key_id": key_id, "model": model, **asdict(c)}
                for (key_id, model), c in sorted(self._counts.items())
            ],
        }


# The OpenAI routes whose streams report usage only when asked to.
_STREAM_USAGE_PATHS = frozenset({"/v1/chat/completions", "/v1/completions"})
# The `object` of those routes' stream chunks: only such a chunk is ever dropped.
_CHUNK_OBJECTS = frozenset({"chat.completion.chunk", "text_completion"})
# The same chunks as vLLM writes them (compact JSON, `usage` the last member it sets),
# for the bytes-only read of their running usage (_cut_running_usage).
_CHUNK_OBJECT_BYTES = tuple(f'"object":"{o}"'.encode() for o in sorted(_CHUNK_OBJECTS))
_USAGE_MEMBER = b',"usage":{'
# The usage member, then the chunk's closing brace: an object whose values are numbers,
# nulls or objects of those (its token details), so no brace inside it but theirs.
_USAGE_TAIL = re.compile(rb',"usage":\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}\}')
_FIRST_CHOICE = re.compile(rb'"choices":\[\{"index":(\d+)')
_PROMPT_TOKENS = re.compile(rb'"prompt_tokens":(\d+)')
_COMPLETION_TOKENS = re.compile(rb'"completion_tokens":(\d+)')


class Strip(enum.Flag):
    """The usage the gateway asked a stream for on the client's behalf, to take out
    before the client sees it."""

    NONE = 0
    FINAL = enum.auto()     # the usage-only final event (include_usage)
    RUNNING = enum.auto()   # each chunk's running usage (continuous_usage_stats)


def ask_for_stream_usage(path: str, req: object, body: bytes) -> tuple[bytes, Strip]:
    """For a streaming chat/completions request (`req`, its `body` parsed), make the
    backend send its final usage event and each chunk's running usage.

    Returns the body to forward and what to strip: what the client would not have
    got on its own, since a client that never asked may not expect an event with an
    empty `choices` list or a `usage` in every chunk. (vLLM sends running usage only
    together with the final usage.) Only an exact `true` counts as the client
    asking: vLLM reads strings such as "false" as false, so anything else is
    rewritten to true and stripped again. Any other route, and anything that isn't
    a streaming JSON object, passes through untouched."""
    if path not in _STREAM_USAGE_PATHS or not isinstance(req, dict) or not req.get("stream"):
        return body, Strip.NONE
    opts = req.get("stream_options")
    if not isinstance(opts, dict):
        opts = {}
    final = opts.get("include_usage") is True
    if final and opts.get("continuous_usage_stats") is True:
        return body, Strip.NONE
    strip = Strip.RUNNING | (Strip.NONE if final else Strip.FINAL)
    asked = {**opts, "include_usage": True, "continuous_usage_stats": True}
    return json.dumps({**req, "stream_options": asked}).encode(), strip


# vLLM's per-request metrics, beside the usage record. A quote inside a JSON string is
# escaped, so no text in the answer can pass for this member.
_QUEUE_TIME = re.compile(rb'"queue_time_ms"\s*:\s*(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)')


def queue_time(answer: bytes) -> float | None:
    """How long the request waited in the replica's queue, in ms, when `answer` (a JSON
    body, or a stream's last event) says (vLLM's --enable-per-request-metrics)."""
    found = _QUEUE_TIME.search(answer)
    return float(found[1]) if found else None


def usage_from_json(body: bytes) -> dict | None:
    """The `usage` record of a non-streaming JSON response, if it has one."""
    try:
        obj = parse_json(body)
    except ValueError:
        return None
    usage = obj.get("usage") if isinstance(obj, dict) else None
    return usage if isinstance(usage, dict) else None


# How much of each end of a JSON answer too big to keep whole is kept for its usage.
ENDS = 4096
# A usage record: an object of numbers and nulls, and objects of those.
_RECORD = rb'(\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\})'
# `usage` as the top-level member that ends the answer (vLLM's embeddings, score and
# classify answers), or one that only members with string, number or literal values
# come before (its rerank answer: id, model, usage, results).
_ENDING_USAGE = re.compile(rb'"usage"\s*:\s*' + _RECORD + rb'\s*\}\s*\Z')
_STRING = rb'"(?:[^"\\]|\\.)*"'
_LEADING_USAGE = re.compile(rb'\A\s*\{\s*(?:' + _STRING + rb'\s*:\s*(?:' + _STRING
                            + rb'|[\w.+-]+)\s*,\s*)*"usage"\s*:\s*' + _RECORD)


def usage_from_ends(head: bytes, tail: bytes) -> dict | None:
    """The `usage` record of a JSON answer too big to keep whole, read from its first
    and last ENDS bytes (`head`, `tail`) when it is a top-level member there (see
    _ENDING_USAGE): a quote inside a JSON string is escaped, so no text in the answer
    can pass for it."""
    found = _ENDING_USAGE.search(tail) or _LEADING_USAGE.match(head)
    if found is None:
        return None
    try:
        usage = parse_json(found[1])
    except ValueError:
        return None
    return usage if isinstance(usage, dict) else None


def _cut_running_usage(line: bytes) -> tuple[bytes, int, tuple[int, int]] | None:
    """A chunk's `data:` line with running usage, read from its bytes without parsing
    the chunk: (the line without its usage, its first choice's index, its prompt and
    completion tokens so far). None when the line is not laid out the way vLLM writes
    such a chunk (the caller then parses it whole). A member followed by nothing but the
    line's last `}` is a member of the top-level object, and a quote inside a JSON
    string is escaped, so no text in the content can pass for the usage member."""
    at = line.rfind(_USAGE_MEMBER)
    if at < 0 or not _USAGE_TAIL.fullmatch(line, at):
        return None
    head = line[:at]
    choice = _FIRST_CHOICE.search(head)
    if choice is None or not (_CHUNK_OBJECT_BYTES[0] in head or _CHUNK_OBJECT_BYTES[1] in head):
        return None
    prompt = _PROMPT_TOKENS.search(line, at)
    completion = _COMPLETION_TOKENS.search(line, at)
    tokens = (int(prompt[1]) if prompt else 0, int(completion[1]) if completion else 0)
    return head + b"}", int(choice[1]), tokens


def _ends_usage(event: dict) -> bool:
    """Whether `event` holds its stream's final usage on the Responses API (the
    `response` of `response.completed` and the other terminal events: earlier ones
    have none) or the Anthropic Messages API (`message_delta`)."""
    inner = event.get("response")
    if isinstance(inner, dict) and isinstance(inner.get("usage"), dict):
        return True
    return event.get("type") == "message_delta" and isinstance(event.get("usage"), dict)


def _with_cost(event: dict, cost: float) -> dict:
    """`event` with `cost` in its usage record (_ends_usage says where that is)."""
    inner = event.get("response")
    if isinstance(inner, dict) and isinstance(inner.get("usage"), dict):
        return {**event, "response": {**inner, "usage": {**inner["usage"], "cost": cost}}}
    return {**event, "usage": {**event["usage"], "cost": cost}}


# An SSE event ends at a blank line, in any of the spec's line endings.
_EVENT_END = re.compile(rb"\r\n\r\n|\n\n|\r\r")


def _event_end(buf: bytes) -> int:
    """Where the first event in `buf` ends (past its blank line), or -1: found with a
    plain search when `buf` has no carriage return, as vLLM's streams have none."""
    if b"\r" not in buf:
        at = buf.find(b"\n\n")
        return at + 2 if at >= 0 else -1
    end = _EVENT_END.search(buf)
    return end.end() if end else -1
# Buffered bytes with no event end in sight before the filter gives up on a stream.
_MAX_EVENT = 1024 * 1024


class SseUsageFilter:
    """Passes a server-sent-events stream through event by event, keeping its final
    usage record (`usage`) and its chunks' running usage (`running`), and taking out
    what `strip` names: the usage-only final event, and the `usage` of each chunk
    (that chunk is re-emitted as compact JSON without it). With `price`, the event
    that ends the stream's usage is re-emitted with `cost` = price(the stream's usage)
    in that usage record: a chat/completions stream's usage-only final event, when it
    reaches the client; a Responses stream's event whose `response` has its usage
    (`response.completed`); an Anthropic stream's `message_delta`. Every other event
    is re-emitted byte for byte. `watch`, when given, sees each event as the backend
    sent it."""

    # ponytail: a stream that buffers _MAX_EVENT bytes without an event end is
    # passed through unparsed from then on and counted incomplete; token deltas
    # are tiny, so raise the cap only if a backend streams bigger events.

    def __init__(self, *, strip: Strip, price: Callable[[dict], float] | None = None,
                 watch: Callable[[bytes], None] | None = None) -> None:
        self._strip = strip
        self._price = price
        self._watch = watch
        self._buf = b""
        self._gave_up = False
        self.usage: dict | None = None  # merged across the stream's final usage events
        self.queue_ms: float | None = None   # from the event with the usage (queue_time)
        # choice index -> (prompt, completion) tokens so far, from running usage
        self._running: dict[int, tuple[int, int]] = {}

    @property
    def running(self) -> dict | None:
        """What the chunks' running usage counted so far, or None without any: the
        completion tokens summed over the choices, the prompt tokens once."""
        if not self._running:
            return None
        return {"prompt_tokens": max(p for p, _ in self._running.values()),
                "completion_tokens": sum(c for _, c in self._running.values())}

    def feed(self, chunk: bytes) -> bytes:
        if self._gave_up:
            return chunk
        self._buf += chunk
        out: list[bytes] = []
        while (end := _event_end(self._buf)) > 0:
            event, self._buf = self._buf[:end], self._buf[end:]
            if self._watch is not None:
                self._watch(event)
            if (kept := self._scan(event)) is not None:
                out.append(kept)
        if len(self._buf) > _MAX_EVENT:
            self._gave_up, self.usage = True, None
            out.append(self.flush())
        return b"".join(out)

    def flush(self) -> bytes:
        rest, self._buf = self._buf, b""
        return rest

    def _scan(self, event: bytes) -> bytes | None:
        """Pick up the event's usage, if it has any, and return the event as the
        client gets it (see the class docstring); None drops it."""
        if b'"usage"' not in event:
            return event
        for line in event.splitlines():
            if not line.startswith(b"data:"):
                continue
            if (cut := _cut_running_usage(line)) is not None:
                stripped, index, self._running[index] = cut
                return event.replace(line, stripped, 1) if Strip.RUNNING in self._strip else event
            try:
                obj = parse_json(line[5:].strip())
            except ValueError:
                return event
            if not isinstance(obj, dict):
                return event
            chunk = obj.get("object") in _CHUNK_OBJECTS
            usage, choices = obj.get("usage"), obj.get("choices")
            if chunk and isinstance(choices, list) and choices and isinstance(usage, dict):
                return self._running_usage(event, line, obj, usage)
            if not isinstance(usage, dict):
                inner = obj.get("response") or obj.get("message")
                usage = inner.get("usage") if isinstance(inner, dict) else None
            if not isinstance(usage, dict):
                return event
            # latest non-null value per field: Anthropic repeats cumulative counts
            merged = {**(self.usage or {}), **{k: v for k, v in usage.items() if v is not None}}
            self.usage = merged
            self.queue_ms = queue_time(line) if self.queue_ms is None else self.queue_ms
            final = chunk and not obj.get("choices")
            if final and Strip.FINAL in self._strip:
                return None
            if self._price is None or not (final or _ends_usage(obj)):
                return event
            # The merged record: an Anthropic delta may carry only part of the usage.
            priced = _with_cost(obj, self._price(merged))
            return event.replace(line, b"data: " + compact_json(priced), 1)
        return event

    def _running_usage(self, event: bytes, line: bytes, chunk: dict, usage: dict) -> bytes:
        """Keep a parsed chunk's running usage (per choice: it counts that choice's
        completion so far) and return the chunk as the client gets it (re-serialised
        without its usage, when that is stripped)."""
        first = chunk["choices"][0]
        index = first.get("index") if isinstance(first, dict) else None
        self._running[index if isinstance(index, int) else 0] = (
            _tokens(usage.get("prompt_tokens")), _tokens(usage.get("completion_tokens")))
        if Strip.RUNNING not in self._strip:
            return event
        rest = {k: v for k, v in chunk.items() if k != "usage"}
        return event.replace(line, b"data: " + compact_json(rest), 1)
