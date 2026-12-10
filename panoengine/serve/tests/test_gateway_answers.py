# Copyright (c) Panocular AI.
#
# Answer checks (gateway/answers.py): what each finished answer looked like. The
# answers in answers/ are vLLM 0.34.0's own, serving Qwen/Qwen3-0.6B, asked through
# each API for a plain reply, a tool call, and both cut at a small token limit
# (streams with the usage the gateway asks for). Fake backends over real sockets
# replay them through the gateway (the harness of test_gateway_routing.py).

from __future__ import annotations

import asyncio
import json
import pathlib
import time

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from panoengine.serve.gateway.answers import (
    CHAT,
    COMPLETIONS,
    MESSAGES,
    RESPONSES,
    AnswerCheck,
    offered_tools,
)
from panoengine.serve.gateway.cost import Prices
from panoengine.serve.metering import SseUsageFilter, Strip
from panoengine.serve.tests.test_gateway_routing import KEY, _serve

ANSWERS = pathlib.Path(__file__).parent / "answers"
WEATHER = frozenset({"get_weather"})
NONE = frozenset()


def _checked(name: str, path: str, tools: frozenset[str]) -> AnswerCheck:
    """The check of a saved answer, a stream split into events by the gateway's own
    filter."""
    check = AnswerCheck(path, tools)
    raw = (ANSWERS / name).read_bytes()
    if name.endswith(".sse"):
        sse = SseUsageFilter(strip=Strip.FINAL | Strip.RUNNING, watch=check.event)
        for at in range(0, len(raw), 97):   # chunked mid-event, as a socket would
            sse.feed(raw[at:at + 97])
    else:
        check.body(raw)
    return check


@pytest.mark.parametrize(("name", "path", "tools", "cut_off", "empty", "miss"), [
    ("chat_stream_text.sse", CHAT, NONE, False, False, None),
    ("chat_stream_tool.sse", CHAT, WEATHER, False, False, False),
    ("chat_stream_cut.sse", CHAT, NONE, True, False, None),
    # the call is named, then the limit cuts it before any arguments
    ("chat_stream_tool_cut.sse", CHAT, WEATHER, True, False, True),
    ("chat_whole_text.json", CHAT, NONE, False, False, None),
    ("chat_whole_tool.json", CHAT, WEATHER, False, False, False),
    ("chat_whole_cut.json", CHAT, NONE, True, False, None),
    ("completions_stream_cut.sse", COMPLETIONS, NONE, True, False, None),
    ("messages_stream_tool.sse", MESSAGES, WEATHER, False, False, False),
    ("messages_stream_cut.sse", MESSAGES, NONE, True, False, None),
    ("messages_whole_tool.json", MESSAGES, WEATHER, False, False, False),
    ("responses_stream_tool.sse", RESPONSES, WEATHER, False, False, False),
    ("responses_whole_cut.json", RESPONSES, NONE, True, False, None),
    # offered tools, answered in words: a miss, not an empty answer
    ("chat_stream_text.sse", CHAT, WEATHER, False, False, True),
    # a call of a tool that was not offered
    ("chat_stream_tool.sse", CHAT, frozenset({"get_time"}), False, False, True),
    ("messages_whole_tool.json", MESSAGES, frozenset({"get_time"}), False, False, True),
])
def test_each_apis_real_answers_are_read(name, path, tools, cut_off, empty, miss):
    check = _checked(name, path, tools)
    assert check.done
    assert (check.cut_off, check.empty) == (cut_off, empty)
    if miss is not None:
        assert check.tool_miss is miss


def _chunk(delta: dict, finish: str | None = None) -> bytes:
    obj = {"object": "chat.completion.chunk",
           "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    return b"data: " + json.dumps(obj, separators=(",", ":")).encode() + b"\n\n"


def _call(name: str, args: str) -> dict:
    return {"tool_calls": [{"index": 0, "function": {"name": name, "arguments": args}}]}


def test_an_answer_with_nothing_in_it_is_empty():
    check = AnswerCheck(CHAT, NONE)
    for event in (_chunk({"role": "assistant", "content": ""}), _chunk({}, "stop")):
        check.event(event)
    assert (check.done, check.empty, check.cut_off) == (True, True, False)


def test_reasoning_alone_is_an_empty_answer():
    check = AnswerCheck(CHAT, NONE)
    for event in (_chunk({"reasoning_content": "hm"}), _chunk({}, "length")):
        check.event(event)
    assert (check.empty, check.cut_off) == (True, True)


@pytest.mark.parametrize(("args", "miss"), [
    ('{"city": "Paris"}', False),
    ("{}", False),
    ('{"city": "Par', True),         # not JSON
    ('["Paris"]', True),             # JSON, not an object
    ("", True),                      # cut before its arguments
])
def test_a_call_is_valid_only_with_object_arguments(args, miss):
    check = AnswerCheck(CHAT, WEATHER)
    check.event(_chunk(_call("get_weather", args), "tool_calls"))
    assert check.tool_miss is miss


def test_text_inside_tool_arguments_is_not_an_answer_text():
    check = AnswerCheck(CHAT, WEATHER)
    check.event(_chunk(_call("get_weather", '{"content":"x","text":"y"}'), "tool_calls"))
    assert (check.text, check.tool_miss) == (False, False)


def test_a_stop_string_named_length_is_not_a_cut():
    """Chat's stop_reason is the client's own stop string: only finish_reason counts."""
    check = AnswerCheck(CHAT, NONE)
    raw = (b'data: {"object":"chat.completion.chunk","choices":[{"index":0,"delta":'
           b'{"content":"hi"},"finish_reason":"stop","stop_reason":"length"}]}\n\n')
    check.event(raw)
    assert (check.done, check.cut_off) == (True, False)


def test_a_stream_that_never_finished_is_not_done():
    check = AnswerCheck(CHAT, NONE)
    check.event(_chunk({"content": "half an ans"}))
    assert not check.done


@pytest.mark.parametrize(("path", "req", "offered"), [
    (CHAT, {"tools": [{"type": "function", "function": {"name": "f"}}]}, {"f"}),
    (CHAT, {"tools": [{"type": "function", "function": {"name": "f"}}],
            "tool_choice": "none"}, set()),
    (CHAT, {"tools": []}, set()),
    (MESSAGES, {"tools": [{"name": "f", "input_schema": {}}]}, {"f"}),
    (MESSAGES, {"tools": [{"name": "f"}], "tool_choice": {"type": "none"}}, set()),
    (RESPONSES, {"tools": [{"type": "function", "name": "f"}]}, {"f"}),
    (COMPLETIONS, {"tools": [{"name": "f"}]}, set()),   # takes no tools
    (CHAT, ["not", "an", "object"], set()),
])
def test_the_tools_a_request_offers(path, req, offered):
    assert offered_tools(path, req) == offered


# ------------------------------------------------------------ through the gateway -- #


class Replay:
    """A backend that answers every request with a saved answer, or `status`."""

    def __init__(self, name: str, status: int = 200) -> None:
        self.raw = (ANSWERS / name).read_bytes()
        self.stream = name.endswith(".sse")
        self.status = status

    async def answer(self, request: web.Request) -> web.StreamResponse:
        await request.read()
        if self.status != 200:
            return web.json_response({"error": "no"}, status=self.status)
        if not self.stream:
            return web.Response(body=self.raw, content_type="application/json")
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        await resp.write(self.raw)
        await resp.write_eof()
        return resp


def _through(replay: Replay, path: str, body: dict, **gateway_kw) -> tuple[bytes, dict]:
    """What the client got, and the key's counters."""
    got: dict = {}

    async def scenario(s, base, gw, fleet):
        async with s.post(f"{base}{path}", json=body, headers=KEY) as r:
            got["body"] = await r.read()
        got["counts"] = gw.meter.snapshot()["counters"][0]

    async def main() -> None:
        app = web.Application()
        app.add_routes([web.post(path, replay.answer)])
        server = TestServer(app)
        await server.start_server()
        try:
            await _serve(scenario, [], extra=[f"http://127.0.0.1:{server.port}"],
                         **gateway_kw)
        finally:
            await server.close()

    asyncio.run(main())
    return got["body"], got["counts"]


TOOL_REQ = {"stream": True, "messages": [{"role": "user", "content": "Weather in Paris?"}],
            "tools": [{"type": "function", "function": {"name": "get_weather"}}]}


def test_a_streamed_tool_call_is_counted_with_its_length():
    _, counts = _through(Replay("chat_stream_tool.sse"), CHAT, TOOL_REQ)
    assert {k: counts[k] for k in ("answers", "answer_tokens", "cut_off", "empty",
                                   "tool_offers", "tool_misses")} == {
        "answers": 1, "answer_tokens": 20, "cut_off": 0, "empty": 0,
        "tool_offers": 1, "tool_misses": 0}


def test_a_cut_tool_call_is_a_cut_and_a_miss():
    _, counts = _through(Replay("chat_stream_tool_cut.sse"), CHAT, TOOL_REQ)
    assert (counts["answers"], counts["cut_off"], counts["tool_misses"]) == (1, 1, 1)


def test_a_whole_answer_is_counted_priced_or_not():
    req = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 3}
    for kw in ({}, {"prices": Prices(input=1.0, output=2.0, cached_input=0.5)}):
        _, counts = _through(Replay("chat_whole_cut.json"), CHAT, req, **kw)
        assert (counts["answers"], counts["cut_off"], counts["answer_tokens"]) == (1, 1, 3)


def test_a_failed_answer_is_not_an_answer():
    _, counts = _through(Replay("chat_whole_text.json", status=400), CHAT, TOOL_REQ)
    assert (counts["errors"], counts["answers"], counts["tool_offers"]) == (1, 0, 0)


def test_the_check_leaves_the_stream_byte_for_byte():
    raw = (ANSWERS / "messages_stream_tool.sse").read_bytes()
    plain = SseUsageFilter(strip=Strip.NONE)
    watched = SseUsageFilter(strip=Strip.NONE, watch=AnswerCheck(MESSAGES, WEATHER).event)
    assert plain.feed(raw) + plain.flush() == watched.feed(raw) + watched.flush() == raw


def test_the_check_costs_little_per_event():
    """A long text stream: the check reads each event's bytes, and parses none."""
    events = [_chunk({"content": f" w{i}"}) for i in range(5000)] + [_chunk({}, "stop")]
    raw = b"".join(events)

    def relay(watch) -> float:
        sse = SseUsageFilter(strip=Strip.NONE, watch=watch)
        start = time.perf_counter()
        sse.feed(raw)
        return time.perf_counter() - start

    base = min(relay(None) for _ in range(3))
    checked = min(relay(AnswerCheck(CHAT, NONE).event) for _ in range(3))
    assert (checked - base) / len(events) < 20e-6   # well under a token's time
