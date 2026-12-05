# Copyright (c) Panocular AI.
#
# Metering a stream that is cut off before its final usage event. The gateway asks
# a chat/completions backend for each chunk's running usage too (vLLM's
# `stream_options.continuous_usage_stats`), so a stream whose client hangs up, or
# whose relay is cut, still counts the tokens it carried; the client sees the
# stream it asked for, as before. A backend that sends no running usage is metered
# as before. Fake backends over real sockets (the harness of
# test_gateway_routing.py).

from __future__ import annotations

import asyncio
import contextlib
import json

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from panoengine.serve.metering import SseUsageFilter, Strip, ask_for_stream_usage
from panoengine.serve.tests.test_gateway_routing import KEY, _serve, _until

CHAT = "/v1/chat/completions"
PROMPT = 11


def _event(obj: dict) -> bytes:
    """One SSE event as vLLM writes it: compact JSON."""
    return b"data: " + json.dumps(obj, separators=(",", ":")).encode() + b"\n\n"


def _chunk(i: int, *, running: bool, index: int = 0) -> dict:
    chunk = {"id": "c1", "object": "chat.completion.chunk",
             "choices": [{"index": index, "delta": {"content": f"t{i}"}}]}
    if running:
        chunk["usage"] = {"prompt_tokens": PROMPT, "total_tokens": PROMPT + i,
                          "completion_tokens": i}
    return chunk


def _final(n: int) -> dict:
    return {"id": "c1", "object": "chat.completion.chunk", "choices": [],
            "usage": {"prompt_tokens": PROMPT, "total_tokens": PROMPT + n,
                      "completion_tokens": n}}


class Stub:
    """A vLLM-like chat backend: streams `tokens` chunks, with each chunk's running
    usage when asked for it (unless `running_usage` is off: a backend that does not
    know the option) and the final usage event when asked. After `cut_after` chunks
    it holds until `go` is set, then drops the connection, or with `then_slowly`
    sends the rest a chunk every 20 ms (a client that left meanwhile)."""

    def __init__(self, *, tokens: int = 5, running_usage: bool = True,
                 cut_after: int | None = None, then_slowly: bool = False) -> None:
        self.tokens, self.running_usage, self.cut_after = tokens, running_usage, cut_after
        self.then_slowly = then_slowly
        self.go = asyncio.Event()
        self.asked: dict = {}

    async def chat(self, request: web.Request) -> web.StreamResponse:
        opts = (await request.json()).get("stream_options") or {}
        self.asked = opts
        final = bool(opts.get("include_usage"))
        running = final and bool(opts.get("continuous_usage_stats")) and self.running_usage
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        with contextlib.suppress(ConnectionError):   # the gateway may have hung up
            for i in range(1, self.tokens + 1):
                await resp.write(_event(_chunk(i, running=running)))
                if i == self.cut_after:
                    await self.go.wait()
                    if not self.then_slowly:
                        request.transport.abort()
                        return resp
                if self.then_slowly and i >= (self.cut_after or 0):
                    await asyncio.sleep(0.02)
            if final:
                await resp.write(_event(_final(self.tokens)))
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
        return resp


def _with(stub: Stub, scenario) -> None:
    async def main() -> None:
        app = web.Application()
        app.add_routes([web.post(CHAT, stub.chat)])
        server = TestServer(app)
        await server.start_server()
        try:
            await _serve(scenario, [], extra=[f"http://127.0.0.1:{server.port}"])
        finally:
            stub.go.set()
            await server.close()

    asyncio.run(main())


def _counts(gw) -> dict:
    return gw.meter.snapshot()["counters"][0]


def _today(n: int) -> bytes:
    """The stream a client that asked for no usage got before this change."""
    return b"".join(_event(_chunk(i, running=False)) for i in range(1, n + 1)) \
        + b"data: [DONE]\n\n"


# -------------------------------------------------------------- what is asked -- #


@pytest.mark.parametrize(("opts", "strip"), [
    (None, Strip.FINAL | Strip.RUNNING),
    ({"include_usage": True}, Strip.RUNNING),
    # vLLM sends running usage only with include_usage: this client got none
    ({"continuous_usage_stats": True}, Strip.FINAL | Strip.RUNNING),
])
def test_a_stream_is_asked_for_its_final_and_running_usage(opts, strip):
    req = {"stream": True, **({"stream_options": opts} if opts else {})}
    body, got = ask_for_stream_usage(CHAT, req, json.dumps(req).encode())
    assert got == strip
    assert json.loads(body)["stream_options"] == {
        **(opts or {}), "include_usage": True, "continuous_usage_stats": True}


@pytest.mark.parametrize(("opts", "strip"), [
    # vLLM reads these strings and numbers as false: the client asked for nothing
    ({"include_usage": "false", "continuous_usage_stats": "false"},
     Strip.FINAL | Strip.RUNNING),
    ({"include_usage": 0, "continuous_usage_stats": 0}, Strip.FINAL | Strip.RUNNING),
    ({"include_usage": None, "continuous_usage_stats": None}, Strip.FINAL | Strip.RUNNING),
    # only an exact true counts as asked
    ({"include_usage": 1, "continuous_usage_stats": 1}, Strip.FINAL | Strip.RUNNING),
    ({"include_usage": "true", "continuous_usage_stats": "true"},
     Strip.FINAL | Strip.RUNNING),
    ({"include_usage": True, "continuous_usage_stats": "true"}, Strip.RUNNING),
])
def test_only_an_exact_true_counts_as_the_client_asking(opts, strip):
    """Anything else is rewritten to true, so the backend always sends the usage
    the gateway meters by, and taken out again for the client."""
    req = {"stream": True, "stream_options": opts}
    body, got = ask_for_stream_usage(CHAT, req, json.dumps(req).encode())
    assert got == strip
    assert json.loads(body)["stream_options"] == {"include_usage": True,
                                                  "continuous_usage_stats": True}


def test_a_client_that_says_no_in_words_is_still_metered():
    stub = Stub(tokens=5)
    opts = {"include_usage": "false", "continuous_usage_stats": "false"}

    async def scenario(s, base, gw, fleet):
        async with s.post(f"{base}{CHAT}", json={"stream": True, "stream_options": opts},
                          headers=KEY) as r:
            assert await r.read() == _today(5)
        counts = _counts(gw)
        assert (counts["input_tokens"], counts["output_tokens"], counts["incomplete"]) == (
            PROMPT, 5, 0)

    _with(stub, scenario)


def test_a_client_that_asked_for_both_itself_is_left_alone():
    req = {"stream": True,
           "stream_options": {"include_usage": True, "continuous_usage_stats": True}}
    raw = json.dumps(req).encode()
    assert ask_for_stream_usage(CHAT, req, raw) == (raw, Strip.NONE)


# ----------------------------------------------------------- the filter alone -- #


def test_running_usage_is_stripped_and_kept_and_the_final_event_wins():
    sse = SseUsageFilter(strip=Strip.FINAL | Strip.RUNNING)
    out = b"".join(sse.feed(_event(_chunk(i, running=True))) for i in (1, 2, 3))
    assert out == b"".join(_event(_chunk(i, running=False)) for i in (1, 2, 3))
    assert sse.running == {"prompt_tokens": PROMPT, "completion_tokens": 3}
    assert sse.usage is None   # no final usage yet
    assert sse.feed(_event(_final(3))) == b""
    assert sse.usage == _final(3)["usage"]


def test_running_usage_is_summed_over_choices_and_counts_the_prompt_once():
    sse = SseUsageFilter(strip=Strip.NONE)
    for i, index in [(1, 0), (1, 1), (2, 0), (2, 1), (3, 0)]:
        sse.feed(_event(_chunk(i, running=True, index=index)))
    assert sse.running == {"prompt_tokens": PROMPT, "completion_tokens": 3 + 2}


_HEAD = b'data: {"id":"c","object":"chat.completion.chunk","choices":[{"index":1,'


@pytest.mark.parametrize("line", [
    # as vLLM writes it (read from its bytes), with and without nested details
    _HEAD + b'"delta":{"content":"x"}}],"usage":{"prompt_tokens":11,"total_tokens":13,'
    b'"completion_tokens":2,"completion_tokens_details":null}}',
    _HEAD + b'"delta":{"content":"x"}}],"usage":{"prompt_tokens":11,'
    b'"completion_tokens":2,"completion_tokens_details":{"reasoning_tokens":1}}}',
    # content that spells the usage member (escaped, as JSON must)
    _HEAD + b'"delta":{"content":"a\\",\\"usage\\":{\\"x\\":1}}"}}],'
    b'"usage":{"prompt_tokens":11,"completion_tokens":2}}',
    # laid out another way: parsed whole
    b'data: {"usage": {"prompt_tokens": 11, "completion_tokens": 2}, "object": '
    b'"chat.completion.chunk", "choices": [{"index": 1, "delta": {"content": "x"}}]}',
], ids=["vllm", "vllm-nested", "content-spells-usage", "other-layout"])
def test_running_usage_is_read_and_stripped_whatever_the_chunks_layout(line):
    sse = SseUsageFilter(strip=Strip.FINAL | Strip.RUNNING)
    out = sse.feed(line + b"\n\n")
    assert out.startswith(b"data: ") and out.endswith(b"}\n\n")
    assert json.loads(out[6:]) == {k: v for k, v in json.loads(line[6:]).items() if k != "usage"}
    assert sse.running == {"prompt_tokens": 11, "completion_tokens": 2}


def test_a_usage_inside_a_choice_is_not_the_chunks_running_usage():
    line = _HEAD + b'"delta":{},"usage":{"prompt_tokens":11,"completion_tokens":2}}]}'
    sse = SseUsageFilter(strip=Strip.FINAL | Strip.RUNNING)
    assert sse.feed(line + b"\n\n") == line + b"\n\n"
    assert sse.running is None


def test_a_chunk_is_passed_byte_for_byte_when_its_running_usage_is_not_stripped():
    sse = SseUsageFilter(strip=Strip.FINAL)
    event = _event(_chunk(1, running=True))
    assert sse.feed(event) == event


# ----------------------------------------------------------- through the gateway -- #


def test_a_stream_cut_after_some_chunks_counts_the_tokens_they_carried():
    stub = Stub(tokens=10, cut_after=4)

    async def scenario(s, base, gw, fleet):
        async with s.post(f"{base}{CHAT}", json={"stream": True}, headers=KEY) as r:
            for _ in range(4):
                await r.content.readline()
                await r.content.readline()
            stub.go.set()
            with contextlib.suppress(aiohttp.ClientError):
                await r.read()
        await _until(lambda: _counts(gw)["incomplete"] == 1)
        counts = _counts(gw)
        assert (counts["input_tokens"], counts["output_tokens"]) == (PROMPT, 4)

    _with(stub, scenario)


def test_a_client_that_hangs_up_mid_stream_has_the_tokens_it_streamed_counted():
    """The gateway notices on its next write: what it read until then counts."""
    stub = Stub(tokens=10, cut_after=4, then_slowly=True)

    async def scenario(s, base, gw, fleet):
        async with s.post(f"{base}{CHAT}", json={"stream": True}, headers=KEY) as r:
            for _ in range(4):
                await r.content.readline()
                await r.content.readline()
            r.close()   # the client hangs up
        stub.go.set()
        await _until(lambda: _counts(gw)["incomplete"] == 1)
        counts = _counts(gw)
        assert counts["input_tokens"] == PROMPT
        assert 4 <= counts["output_tokens"] < 10

    _with(stub, scenario)


def test_a_clean_stream_is_counted_once_and_looks_as_it_did():
    stub = Stub(tokens=5)

    async def scenario(s, base, gw, fleet):
        async with s.post(f"{base}{CHAT}", json={"stream": True}, headers=KEY) as r:
            assert await r.read() == _today(5)
        assert stub.asked == {"include_usage": True, "continuous_usage_stats": True}
        counts = _counts(gw)
        assert (counts["input_tokens"], counts["output_tokens"], counts["incomplete"]) == (
            PROMPT, 5, 0)

    _with(stub, scenario)


def test_a_client_that_asked_for_running_usage_still_gets_it():
    stub = Stub(tokens=3)
    opts = {"include_usage": True, "continuous_usage_stats": True}

    async def scenario(s, base, gw, fleet):
        async with s.post(f"{base}{CHAT}", json={"stream": True, "stream_options": opts},
                          headers=KEY) as r:
            got = await r.read()
        assert got == (b"".join(_event(_chunk(i, running=True)) for i in (1, 2, 3))
                       + _event(_final(3)) + b"data: [DONE]\n\n")
        assert (_counts(gw)["output_tokens"], _counts(gw)["incomplete"]) == (3, 0)

    _with(stub, scenario)


@pytest.mark.parametrize("cut_after", [None, 4])
def test_a_backend_without_running_usage_is_metered_as_before(cut_after):
    stub = Stub(tokens=10, running_usage=False, cut_after=cut_after)

    async def scenario(s, base, gw, fleet):
        async with s.post(f"{base}{CHAT}", json={"stream": True}, headers=KEY) as r:
            if cut_after:
                stub.go.set()
            with contextlib.suppress(aiohttp.ClientError):
                body = await r.read()
        await _until(lambda: _counts(gw)["requests"] == 1 and (
            _counts(gw)["incomplete"] == 1 or _counts(gw)["output_tokens"] == 10))
        counts = _counts(gw)
        if cut_after:
            assert (counts["incomplete"], counts["output_tokens"]) == (1, 0)
        else:
            assert body == _today(10)
            assert (counts["incomplete"], counts["output_tokens"]) == (0, 10)

    _with(stub, scenario)
