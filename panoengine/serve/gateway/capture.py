# Copyright (c) Panocular AI.
#
# Trace capture: an endpoint's chat requests and their answers saved as fine-tuning
# data, one JSON line per answer, in the endpoint's own storage. Off unless the control
# plane turns it on (PUT /gateway/capture, app.py): a gateway always boots with it off.
#
# Where: <PANOFABRIC_GATEWAY_CAPTURE_DIR>/traces.jsonl, one file appended to across
# restarts (the variable unset: capture is unavailable). The directory (0700) and the
# file (0600) are created when capture is first turned on, and a half-written last line
# (a crash mid-write) is cut off whenever the file is opened. Nothing is written while
# capture is off.
#
# What: a 2xx answer on the chat completions or Messages API that reached the client
# whole and finished on its own (the meter's answer check: one finish reason, `stop` or
# `tool_calls`, the Messages API's end_turn, stop_sequence or tool_use), streamed or
# not, to a request for one answer (`n` absent or 1). The rest of the generation
# requests are skipped, and counted while capture is on:
#   skipped_opt_out  the request sent `X-PanoFabric-Capture: off`
#   skipped_route    a generation route not covered: /v1/completions, /v1/responses
#   skipped_failed   not a 2xx, cut off on the way, finished otherwise (the token limit,
#                    a reason such as `repetition`), or a request or answer that does
#                    not convert
#   skipped_multi    `n` above 1
#   dropped          the request was over twice MAX_LINE, the answer grew past it, the
#                    writer's queue was full, the line was over MAX_LINE, or the disk
#                    refused it
# Pooling, batch and scoring routes are not counted, and the control plane's own probes
# (POST /gateway/probe) never pass through here. Requests that arrive once the file is
# at its cap are not counted either: the state says cap_reached. The playground (the
# control plane's own chats, metered apart) is captured under the key id `_playground`.
#
# A line, one JSON object (the OpenAI fine-tuning shape, then `meta`):
#   {"messages": [<the request's messages>, {"role": "assistant", "content": str|null,
#                 "reasoning_content"?: str, "tool_calls"?: [<OpenAI tool calls>]}],
#    "tools"?: [<the request's tools>],
#    "meta": {"id": <the backend's request id>, "ts", "route", "model", "key_id",
#             "stream", "usage", "finish_reason", "latency_ms",
#             "request": {<the request's other members>},
#             "model_route"?: "small"|"large"|"escalated" (model routing answered)}}
# The request is the client's own, before the gateway's rewrites (the stream usage it
# asks for). A Messages API request is converted to the chat shape the way vLLM serves
# it (chat_messages), inline system messages in place; its finish_reason is the
# Messages API's stop_reason. A streamed answer is rebuilt from the events the meter
# reads: text, reasoning (vLLM's `reasoning` delta) and tool calls merged by index.
# Every assistant tool call's `arguments`, the request's and the answer's, is a JSON
# object: a chat template writes it out again with tojson, so a JSON string as sent
# would not give the prompt the model saw. The request's are what vLLM rendered
# (_arguments, `{}` for what is not an object); an answer whose call does not parse to
# an object is the model's malformed call, never a training target: skipped_failed.
#
# It never slows serving: lines go through a bounded queue to a writer that works off the
# event loop (a thread). A full queue drops the line, and a disk error becomes the
# status's reason, never a failed request. At the size cap writing stops (cap_reached)
# until the cap is raised or the file is deleted; after a restart the cap counts what is
# on disk already.
#
# Handing the lines over: the control plane keeps them itself, so the file need not
# outlive the machine. POST /gateway/capture/take renames the file to
# batch-<id>.jsonl and sends it; the next line starts a new traces.jsonl. One batch at a
# time: a take before it is dropped sends the same batch again, so a reply lost on the
# way loses nothing. DELETE /gateway/capture/take/<id> deletes the batch once the control
# plane has kept it. A batch counts toward the cap until then, and a delete removes it
# too.

from __future__ import annotations

import asyncio
import contextlib
import datetime
import json
import logging
import os
import re
import secrets
import time
from dataclasses import dataclass, field

from multidict import MultiMapping

from panoengine.serve.gateway.answers import AnswerCheck, _data
from panoengine.serve.gateway.routes import GENERATION_ROUTES

logger = logging.getLogger(__name__)

CAPTURE_DIR_ENV = "PANOFABRIC_GATEWAY_CAPTURE_DIR"
OPT_OUT_HEADER = "X-PanoFabric-Capture"
TRACE_FILE = "traces.jsonl"
# A batch handed to the control plane and not yet dropped: batch-<id>.jsonl.
_BATCH = re.compile(r"batch-([0-9a-f]{16})\.jsonl")
CHAT = "/v1/chat/completions"
MESSAGES = "/v1/messages"
# The longest line written; a longer one is dropped, never cut.
MAX_LINE = 8 * 1024 * 1024
# Lines waiting for the writer before the next one is dropped.
# ponytail: bounded in lines, not bytes; bound by bytes if large requests pile up.
QUEUE_LINES = 1024
# How long shutting down waits for the queued lines.
_DRAIN_S = 5.0
# Line breaks that json.dumps(ensure_ascii=False) leaves raw and str.splitlines splits
# on (the fine-tuning example reads a .jsonl that way): escaped.
_BREAKS = {0x85: "\\u0085", 0x2028: "\\u2028", 0x2029: "\\u2029"}
# The finish reasons of an answer that finished on its own: chat's (vLLM passes others
# through, such as `repetition`) and the Messages API's stop_reason.
_FINISHED = frozenset({"stop", "tool_calls", "end_turn", "stop_sequence", "tool_use"})
# What reading a request or answer that is not the expected shape raises.
_SHAPE_ERRORS = (
    AttributeError,
    KeyError,
    IndexError,
    TypeError,
    ValueError,
    RecursionError,
)


def capture_push(body: object) -> tuple[bool, int, str]:
    """A PUT /gateway/capture body read at the trust boundary: (enabled, cap_bytes,
    set_hash). Raises TypeError or ValueError naming what is wrong."""
    if not isinstance(body, dict):
        raise TypeError("the body must be a JSON object")
    enabled, cap, set_hash = (
        body.get("enabled"),
        body.get("cap_bytes"),
        body.get("set_hash"),
    )
    if type(enabled) is not bool:
        raise ValueError("enabled must be true or false")
    if type(cap) is not int or cap <= 0:
        raise ValueError("cap_bytes must be a positive integer")
    if not isinstance(set_hash, str):
        raise TypeError("set_hash must be a string")
    return enabled, cap, set_hash


def _now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="milliseconds")


def _assistant(content: str | None, reasoning: str | None, calls: list[dict]) -> dict:
    """The answer as the conversation's last turn."""
    turn: dict = {"role": "assistant", "content": content or None}
    if reasoning:
        turn["reasoning_content"] = reasoning
    if calls:
        turn["tool_calls"] = calls
    return turn


def _call(call_id: object, name: object, arguments: object) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def _arguments(given: object) -> dict:
    """A tool call's arguments as vLLM 0.34.0 renders them (vllm/renderers/chat_utils/
    chat_message.py, _postprocess_messages): a JSON string parsed; empty, not JSON or
    not an object: {}."""
    if given and isinstance(given, str):
        try:
            given = json.loads(given)
        except json.JSONDecodeError:
            return {}
    return given if isinstance(given, dict) else {}


def _answered(given: object) -> dict:
    """An answer's tool call arguments: the object they parse to. ValueError or
    TypeError when they do not (a malformed call)."""
    parsed = json.loads(given) if isinstance(given, str) else given
    if not isinstance(parsed, dict):
        raise TypeError("a tool call's arguments are not a JSON object")
    return parsed


def _rendered(messages: list, arguments=_arguments) -> list:
    """`messages` with each assistant tool call's `arguments(<its arguments>)`."""
    out = []
    for m in messages:
        if m.get("role") == "assistant" and isinstance(m.get("tool_calls"), list):
            calls = [
                {
                    **c,
                    "function": {
                        **c["function"],
                        "arguments": arguments(c["function"].get("arguments")),
                    },
                }
                for c in m["tool_calls"]
            ]
            m = {**m, "tool_calls": calls}
        out.append(m)
    return out


def _messages_answer(blocks: list[dict]) -> dict:
    """A Messages API answer's content blocks as the assistant turn: its text joined,
    its thinking as reasoning, its tool calls with their input as given."""
    text = "".join(b["text"] for b in blocks if b.get("type") == "text")
    thinking = "".join(b["thinking"] for b in blocks if b.get("type") == "thinking")
    calls = [
        _call(b["id"], b["name"], b.get("input"))
        for b in blocks
        if b.get("type") == "tool_use"
    ]
    return _assistant(text, thinking, calls)


@dataclass
class Record:
    """One request on its way to a line: the client's request (`req`, held as parsed:
    the gateway's rewrites build new objects), and its answer as it is relayed (`event`
    for a stream's events, `whole` for a whole body). `line` is set once the answer is
    one to keep; `too_big` when its answer was too big to keep."""

    route: str
    req: object
    request_id: str
    key_id: str | None
    model: str
    started: float = field(default_factory=time.monotonic)
    ts: str = field(default_factory=_now)
    line: dict | None = None
    too_big: bool = False
    _broken: bool = False
    # the characters of the streamed parts held: past MAX_LINE the line is dropped
    _held: int = 0
    # chat: the text and reasoning deltas, and call index -> [id, name, argument parts]
    _content: list[str] = field(default_factory=list)
    _reasoning: list[str] = field(default_factory=list)
    _calls: dict[int, list] = field(default_factory=dict)
    # Messages: block index -> [the block it started as, its delta parts]
    _blocks: dict[int, list] = field(default_factory=dict)

    def event(self, event: bytes) -> None:
        """One server-sent event of the answer, as the backend sent it. Never raises:
        it runs inside the relay, so an event that does not read spoils only the
        record."""
        if self._broken:
            return
        try:
            if isinstance(obj := _data(event), dict):
                (self._chat_event if self.route == CHAT else self._messages_event)(obj)
        except _SHAPE_ERRORS:
            self._broken = True
        if self._held > MAX_LINE:  # its line would be dropped: hold no more of it
            self.too_big = self._broken = True

    def _add(self, parts: list[str], part: str) -> None:
        self._held += len(part)
        parts.append(part)

    def _chat_event(self, obj: dict) -> None:
        for choice in obj.get("choices") or ():
            if choice.get("index", 0) != 0:
                continue
            delta = choice.get("delta") or {}
            if text := delta.get("content"):
                self._add(self._content, text)
            if text := delta.get("reasoning") or delta.get("reasoning_content"):
                self._add(self._reasoning, text)
            for call in delta.get("tool_calls") or ():
                got = self._calls.setdefault(call.get("index", 0), [None, None, []])
                fn = call.get("function") or {}
                got[0] = call.get("id") or got[0]
                got[1] = fn.get("name") or got[1]
                if part := fn.get("arguments"):
                    self._add(got[2], part)

    def _messages_event(self, obj: dict) -> None:
        kind = obj.get("type")
        if kind == "content_block_start":
            self._blocks[obj["index"]] = [obj["content_block"], []]
        elif kind == "content_block_delta":
            delta = obj["delta"]
            part = {
                "text_delta": "text",
                "thinking_delta": "thinking",
                "input_json_delta": "partial_json",
            }.get(delta.get("type"))
            if part is not None:
                self._add(self._blocks[obj["index"]][1], delta[part])

    def streamed(self, check: AnswerCheck, usage: dict) -> None:
        """The stream ended with its usage record (`usage`): keep its line if the
        answer is one to keep."""
        if self._broken:
            return
        try:
            if self.route == CHAT:
                calls = [
                    _call(c[0], c[1], "".join(c[2]))
                    for _, c in sorted(self._calls.items())
                ]
                answer = _assistant(
                    "".join(self._content), "".join(self._reasoning), calls
                )
            else:
                blocks = []
                for _, (block, parts) in sorted(self._blocks.items()):
                    kind, joined = block["type"], "".join(parts)
                    if kind == "tool_use":  # its input streamed as JSON fragments
                        block = {**block, "input": joined or block.get("input")}
                    elif kind in ("text", "thinking"):
                        block = {**block, kind: block.get(kind, "") + joined}
                    blocks.append(block)
                answer = _messages_answer(blocks)
            self._keep(check, answer, usage, stream=True)
        except _SHAPE_ERRORS:
            self.line = None

    def whole(self, check: AnswerCheck, obj: object, usage: dict) -> None:
        """The whole answer (`obj`, its body as the check parsed it) with its usage
        record: keep its line if the answer is one to keep."""
        try:
            if self.route == CHAT:
                message = obj["choices"][0]["message"]
                calls = [
                    _call(
                        c.get("id"), c["function"]["name"], c["function"]["arguments"]
                    )
                    for c in message.get("tool_calls") or ()
                ]
                answer = _assistant(
                    message.get("content"),
                    message.get("reasoning") or message.get("reasoning_content"),
                    calls,
                )
            else:
                answer = _messages_answer(obj["content"])
            self._keep(check, answer, usage, stream=False)
        except _SHAPE_ERRORS:
            self.line = None

    def _keep(
        self, check: AnswerCheck, answer: dict, usage: dict, *, stream: bool
    ) -> None:
        """Set `line` when the answer finished on its own (the meter's check)."""
        if len(check.finish) != 1 or not check.finish <= _FINISHED:
            return
        (finish,) = check.finish
        req = self.req
        if self.route == MESSAGES:
            messages, tools = chat_messages(req), chat_tools(req.get("tools"))
            other = ("messages", "tools", "system")
        else:
            messages, tools = req["messages"], req.get("tools")
            other = ("messages", "tools")
        if not isinstance(messages, list):
            raise TypeError("messages is not a list")
        line: dict = {
            "messages": [*_rendered(messages), *_rendered([answer], _answered)]
        }
        if tools:
            line["tools"] = tools
        line["meta"] = {
            "id": self.request_id,
            "ts": self.ts,
            "route": self.route,
            "model": self.model,
            "key_id": self.key_id,
            "stream": stream,
            # the backend's record: a cost in it is the gateway's own (cost.py)
            "usage": {k: v for k, v in usage.items() if k != "cost"},
            "finish_reason": finish,
            "latency_ms": round((time.monotonic() - self.started) * 1000),
            "request": {k: v for k, v in req.items() if k not in other},
        }
        self.line = line


@dataclass
class _Wrote:
    """What one batch of lines did to the file (see Capture._append)."""

    size: int
    lines: int = 0
    dropped: int = 0
    full: bool = False
    error: OSError | None = None


def _encode(line: dict) -> bytes:
    """One line as written: compact UTF-8 JSON, no raw line break inside."""
    text = json.dumps(line, ensure_ascii=False, separators=(",", ":"))
    for raw, escaped in _BREAKS.items():  # str.translate is slow on non-ASCII text
        text = text.replace(chr(raw), escaped)
    try:
        return (text + "\n").encode()
    except UnicodeEncodeError:  # a lone surrogate: the escaped form is valid UTF-8
        return (json.dumps(line, separators=(",", ":")) + "\n").encode()


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view) :]


def _whole_lines(fd: int) -> int:
    """The size of the open file `fd` once a half-written last line is cut off."""
    size = os.fstat(fd).st_size
    if size == 0 or os.pread(fd, 1, size - 1) == b"\n":
        return size
    # no line is longer than MAX_LINE: the last whole one ends in the bytes read
    start = max(0, size - MAX_LINE - 1)
    keep = start + os.pread(fd, size - start, start).rfind(b"\n") + 1
    os.ftruncate(fd, keep)
    logger.warning(
        "trace capture: cut a half-written last line (%d bytes)", size - keep
    )
    return keep


class Capture:
    """One gateway's trace capture (see the module comment). Its state and counters
    change only on the event loop; the file is touched only in a worker thread, holding
    the lock (the writer, turning capture on or off, a delete)."""

    def __init__(
        self, directory: str | None = None, *, queue_lines: int = QUEUE_LINES
    ) -> None:
        self.dir = os.path.abspath(directory) if directory else None
        self.path = os.path.join(self.dir, TRACE_FILE) if self.dir else None
        self.enabled = False
        self.cap_bytes = 0
        self.set_hash: str | None = None
        self.bytes = 0  # what is on disk already counts toward the cap
        # The batch taken and not yet dropped, (id, bytes): one left by a restart too.
        self.batch: tuple[str, int] | None = None
        if self.path:
            with contextlib.suppress(OSError):
                self.bytes = os.stat(self.path).st_size
            with contextlib.suppress(OSError):
                for entry in os.scandir(self.dir):
                    if found := _BATCH.fullmatch(entry.name):
                        self.batch = (found[1], entry.stat().st_size)
                        break
        self.error: str | None = None
        self.captured = 0
        self.skipped_opt_out = 0
        self.skipped_route = 0
        self.skipped_failed = 0
        self.skipped_multi = 0
        self.dropped = 0
        self._full = False  # a line did not fit under the cap
        self._queue: asyncio.Queue[tuple[int, dict]] = asyncio.Queue(queue_lines)
        self._lock = asyncio.Lock()
        self._writer: asyncio.Task | None = None
        self._fd: int | None = None
        # Lines queued before capture went off or the file was deleted are not written.
        self._generation = 0

    @property
    def available(self) -> bool:
        return self.dir is not None

    @property
    def held(self) -> int:
        """The bytes on disk: the file and the batch taken from it."""
        return self.bytes + (self.batch[1] if self.batch else 0)

    @property
    def cap_reached(self) -> bool:
        return self._full or self.held >= self.cap_bytes

    def status(self) -> dict:
        """What /gateway/usage reports as `capture`."""
        reason = None
        if not self.available:
            state = "unavailable"
        elif not self.enabled:
            state = "off"
        elif self.error:
            state, reason = "error", self.error
        elif self.cap_reached:
            state = "cap_reached"
            reason = f"the trace file reached its cap of {self.cap_bytes} bytes"
        else:
            state = "capturing"
        return {
            "available": self.available,
            "enabled": self.enabled,
            "state": state,
            "reason": reason,
            "path": self.path,
            "bytes": self.held,
            "cap_bytes": self.cap_bytes,
            "captured": self.captured,
            "skipped_opt_out": self.skipped_opt_out,
            "skipped_route": self.skipped_route,
            "skipped_failed": self.skipped_failed,
            "skipped_multi": self.skipped_multi,
            "dropped": self.dropped,
            "set_hash": self.set_hash,
        }

    # ------------------------------ requests ------------------------------ #

    def record(
        self,
        path: str,
        req: object,
        headers: MultiMapping[str],
        *,
        size: int,
        request_id: str,
        key_id: str,
        model: str,
    ) -> Record | None:
        """The record of a request to `path` (its body parsed: `req`, `size` bytes), or
        None when it is not captured (counted, see the module comment, if it is a
        generation request). `key_id` is the key it is metered under ("" for an open
        endpoint)."""
        if not self.enabled or self.cap_reached or path not in GENERATION_ROUTES:
            return None
        # any value `off`, a proxy's joined `off, off` too
        if any(
            v.strip().lower() == "off"
            for header in headers.getall(OPT_OUT_HEADER, ())
            for v in header.split(",")
        ):
            self.skipped_opt_out += 1
            return None
        if path not in (CHAT, MESSAGES):
            self.skipped_route += 1
            return None
        n = req.get("n") if isinstance(req, dict) else None
        if n not in (None, 1):
            self.skipped_multi += 1
            return None
        if size > 2 * MAX_LINE:  # its line would almost surely top MAX_LINE
            self.dropped += 1
            return None
        return Record(path, req, request_id, key_id or None, model)

    def settle(self, record: Record, model_route: str | None = None) -> None:
        """A request's answer is over (`model_route`: which model answered, when model
        routing routed it): queue its line, or count why there is none."""
        if not self.enabled:
            return
        if record.line is None:
            if record.too_big:
                self.dropped += 1
            else:
                self.skipped_failed += 1
        elif not self.cap_reached:
            if model_route:
                record.line["meta"]["model_route"] = model_route
            try:
                self._queue.put_nowait((self._generation, record.line))
            except asyncio.QueueFull:
                self.dropped += 1

    # ------------------------------- control ------------------------------ #

    async def push(self, enabled: bool, cap_bytes: int, set_hash: str) -> None:
        """The control plane's setting (PUT /gateway/capture), pushed again unchanged
        every few seconds: only a change does anything. Turning capture on opens the
        file (a failure is the status's error, tried again on each push until it
        opens); after a delete the writer opens a new one with its next line."""
        if cap_bytes != self.cap_bytes:
            self._full = False
        self.cap_bytes, self.set_hash = cap_bytes, set_hash
        if not enabled:
            if self.enabled:
                self.enabled = False
                self._generation += 1
                async with self._lock:
                    self._close()
            return
        if self._writer is None:
            self._writer = asyncio.create_task(self._write_queued())
        was, self.enabled = self.enabled, True
        async with self._lock:
            # not if turned off meanwhile, nor for a file a delete closed
            if self.enabled and self._fd is None and (not was or self.error):
                try:
                    self.bytes = await asyncio.to_thread(self._open)
                    self.error = None
                except OSError as err:
                    self._failed(err)

    async def delete(self) -> None:
        """Delete the trace file and its batch (only those), queued lines included;
        capture stays on or off. Raises OSError when one is there and cannot be
        deleted."""
        self._generation += 1
        async with self._lock:
            await asyncio.to_thread(self._remove)
            self.bytes, self._full = 0, False
            if self.batch:
                await asyncio.to_thread(self._unlink, self._batch_path(self.batch[0]))
                self.batch = None

    async def take(self) -> tuple[str, str] | None:
        """The batch for the control plane, (id, path): the one taken before while it
        is not dropped, else the file renamed to a new one. None when there is nothing
        to take (no file, an empty one, or no directory)."""
        async with self._lock:
            if self.batch is None and self.path and self.bytes > 0:
                batch_id = secrets.token_hex(8)
                await asyncio.to_thread(self._rename, self._batch_path(batch_id))
                self.batch, self.bytes = (batch_id, self.bytes), 0
            return (
                (self.batch[0], self._batch_path(self.batch[0])) if self.batch else None
            )

    async def drop(self, batch_id: str) -> None:
        """Delete batch `batch_id`, which the control plane has kept; another id (one
        dropped already) changes nothing. Raises OSError when it cannot be deleted."""
        async with self._lock:
            if self.batch and self.batch[0] == batch_id:
                await asyncio.to_thread(self._unlink, self._batch_path(batch_id))
                self.batch, self._full = None, False

    async def close(self) -> None:
        """On shutdown: write what is queued (for a few seconds at most), then stop."""
        if self._writer is None:
            return
        try:
            await asyncio.wait_for(self._queue.join(), _DRAIN_S)
            drained = True
        except TimeoutError:
            logger.warning(
                "trace capture: %d lines not written at shutdown", self._queue.qsize()
            )
            drained = False
        self._writer.cancel()
        self._writer = None
        if drained:  # else the writer's thread may still hold the file
            self._close()

    # ------------------------------- writing ------------------------------ #

    async def _write_queued(self) -> None:
        """The writer: each batch of queued lines appended in a worker thread."""
        while True:
            batch = [await self._queue.get()]
            while not self._queue.empty():
                batch.append(self._queue.get_nowait())
            try:
                async with self._lock:
                    lines = [
                        line
                        for gen, line in batch
                        if gen == self._generation and self.enabled
                    ]
                    if lines:
                        cap = self.cap_bytes
                        room = cap - (self.held - self.bytes)  # the batch counts
                        wrote = await asyncio.to_thread(
                            self._append, lines, self.bytes, room
                        )
                        self.bytes = wrote.size
                        self.captured += wrote.lines
                        self.dropped += wrote.dropped
                        # a cap raised meanwhile has room
                        self._full |= wrote.full and cap == self.cap_bytes
                        if wrote.error:
                            self._failed(wrote.error)
                        elif wrote.lines:
                            self.error = None
            except Exception:  # the writer outlives any one batch
                logger.exception("trace capture: writing a batch failed")
                self.dropped += len(batch)
            finally:
                for _ in batch:
                    self._queue.task_done()

    def _failed(self, err: OSError) -> None:
        reason = f"cannot write {self.path}: {err.strerror or err}"
        if reason != self.error:
            logger.warning("trace capture: %s", reason)
        self.error = reason

    def _open(self) -> int:
        """(Thread.) Open the file for appending, creating it and its directory: its
        size, a half-written last line cut off."""
        os.makedirs(self.dir, mode=0o700, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            size = _whole_lines(fd)
        except OSError:
            os.close(fd)
            raise
        self._fd = fd
        return size

    def _close(self) -> None:
        """(Holding the lock, or with the writer stopped.)"""
        if self._fd is not None:
            with contextlib.suppress(OSError):
                os.close(self._fd)
            self._fd = None

    def _remove(self) -> None:
        """(Thread.)"""
        self._close()
        if self.path:
            self._unlink(self.path)

    @staticmethod
    def _unlink(path: str) -> None:
        """(Thread.)"""
        with contextlib.suppress(FileNotFoundError):
            os.unlink(path)

    def _batch_path(self, batch_id: str) -> str:
        return os.path.join(self.dir, f"batch-{batch_id}.jsonl")

    def _rename(self, to: str) -> None:
        """(Thread.) The file becomes `to`; the writer's next line opens a new one."""
        self._close()
        os.rename(self.path, to)

    def _append(self, lines: list[dict], size: int, cap: int) -> _Wrote:
        """(Thread.) Append `lines` to the file, `size` bytes long, up to `cap` bytes. A
        line that fails to write is taken back out, and it and the rest are dropped."""
        wrote = _Wrote(size)
        for i, line in enumerate(lines):
            try:
                data = _encode(line)
            except (ValueError, RecursionError):  # nested too deep to write back out
                wrote.dropped += 1
                continue
            if len(data) > MAX_LINE:
                wrote.dropped += 1
                continue
            if wrote.size + len(data) > cap:
                wrote.full = True
                break
            try:
                if self._fd is None:
                    wrote.size = self._open()
                    if wrote.size + len(data) > cap:
                        wrote.full = True
                        break
                _write_all(self._fd, data)
            except OSError as err:
                if self._fd is not None:
                    with contextlib.suppress(OSError):
                        os.ftruncate(self._fd, wrote.size)
                self._close()
                wrote.dropped += len(lines) - i
                wrote.error = err
                break
            wrote.size += len(data)
            wrote.lines += 1
        return wrote


# ------------------------- the Messages API as chat ------------------------- #
# Ported from vLLM v0.34.0 (Apache-2.0): vllm/entrypoints/anthropic/serving.py,
# AnthropicServingMessages.to_chat_completion_request (line 431) and the helpers it
# calls for messages, system and tools, on the request as parsed JSON. Inline system
# messages stay in place, as vLLM keeps them for a chat template that takes them (for
# one that does not, it merges them into the first: training on such a template needs
# the same merge). A conversation that edits its tool list is not captured (ValueError)
# rather than written other than as the model saw it. A tool call's input is kept as
# the object it is (vLLM sends json.dumps(input), which it parses back to render). A
# thinking block is written as `reasoning_content` (vLLM: `reasoning`, which it also
# hands chat templates as `reasoning_content`).

_BILLING = "x-anthropic-billing-header"


def chat_messages(req: dict) -> list[dict]:
    """A Messages API request's system and messages in the OpenAI chat shape."""
    out: list[dict] = []
    for msg in req["messages"]:
        if not isinstance(msg["content"], str) and any(
            b.get("type") in ("tool_addition", "tool_removal") for b in msg["content"]
        ):
            raise ValueError("the conversation edits its tool list")
    system = req.get("system")
    if text := system if isinstance(system, str) else _system_text(system or []):
        out.append({"role": "system", "content": text})
    for msg in req["messages"]:
        if msg["role"] == "system":
            if text := _system_text(msg["content"]):
                out.append({"role": "system", "content": text})
            continue
        turn: dict = {"role": msg["role"]}
        if isinstance(msg["content"], str):
            turn["content"] = msg["content"]
        else:
            _convert_content(msg["content"], msg["role"], turn, out)
        if not (msg["role"] == "user" and "content" not in turn):
            out.append(turn)
    return out


def _system_text(content: str | list) -> str | None:
    """A system message's text, without the billing header (the top-level system
    string keeps it)."""
    if isinstance(content, str):
        return None if content.startswith(_BILLING) else content
    parts = [
        b["text"]
        for b in content
        if b.get("type") == "text"
        and b.get("text")
        and not b["text"].startswith(_BILLING)
    ]
    return "".join(parts) or None


def chat_tools(tools: list | None) -> list | None:
    """A Messages API request's tools as OpenAI function tools."""
    if tools is None:
        return None
    return [
        {
            "type": "function",
            "function": {
                k: v
                for k, v in (
                    ("name", t["name"]),
                    ("description", t.get("description")),
                    ("parameters", t.get("input_schema")),
                    ("strict", t.get("strict")),
                    ("defer_loading", t.get("defer_loading")),
                )
                if v is not None
            },
        }
        for t in tools
    ]


def _image_url(source: dict) -> str:
    if source.get("type") == "url":
        return source.get("url", "")
    return (
        f"data:{source.get('media_type', 'image/jpeg')};base64,{source.get('data', '')}"
    )


def _convert_content(blocks: list, role: str, turn: dict, out: list[dict]) -> None:
    """A message's content blocks into `turn`; a user's tool results go to `out` as
    `tool` messages, ahead of the turn."""
    parts: list[dict] = []
    calls: list[dict] = []
    reasoning: list[str] = []
    for block in blocks:
        kind = block.get("type")
        if kind == "text" and block.get("text"):
            parts.append({"type": "text", "text": block["text"]})
        elif kind == "image" and block.get("source"):
            parts.append(
                {"type": "image_url", "image_url": {"url": _image_url(block["source"])}}
            )
        elif kind == "thinking" and block.get("thinking") is not None:
            reasoning.append(block["thinking"])
        elif kind == "tool_use":
            calls.append(
                _call(
                    block.get("id") or f"call_{int(time.time())}",
                    block.get("name") or "",
                    block.get("input") or {},  # vLLM: json.dumps, parsed back
                )
            )
        elif kind == "tool_result":
            if role == "user":
                _tool_result(block, out)
            else:
                text = str(block["content"]) if block.get("content") else ""
                parts.append({"type": "text", "text": f"Tool result: {text}"})
    if reasoning:
        turn["reasoning_content"] = "".join(reasoning)
    if calls:
        turn["tool_calls"] = calls
    if parts:
        turn["content"] = (
            parts[0]["text"]
            if len(parts) == 1 and parts[0]["type"] == "text"
            else parts
        )


def _tool_result(block: dict, out: list[dict]) -> None:
    """A user's tool result as a `tool` message (and its images as a user message)."""
    content = block.get("content")
    text, images, refs = "", [], []
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        texts = []
        for item in content:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "text":
                texts.append(item.get("text", ""))
            elif item.get("type") == "image":
                if url := _image_url(item.get("source", {})):
                    images.append(url)
            elif item.get("type") == "tool_reference" and (
                name := item.get("tool_name") or item.get("name")
            ):
                refs.append({"type": "tool_reference", "name": name})
        text = "\n".join(texts)
    message: str | list = text or ""
    if refs:
        message = [*refs, *([{"type": "text", "text": text}] if text else [])]
    out.append(
        {
            "role": "tool",
            "tool_call_id": block.get("tool_use_id") or "",
            "content": message,
        }
    )
    if images:
        out.append(
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": url}} for url in images
                ],
            }
        )
