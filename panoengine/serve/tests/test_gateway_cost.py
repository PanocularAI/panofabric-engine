# Copyright (c) Panocular AI.
#
# Per-token prices and the cost each answer reports (gateway/cost.py): the formula,
# reading PANOFABRIC_GATEWAY_PRICES, and the cost on a non-streaming answer (header
# and `usage.cost`) and on a stream's final usage event. A fake vLLM over real
# sockets (the harness of test_gateway_routing.py).

from __future__ import annotations

import asyncio
import json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from panoengine.serve.gateway import GATEWAY_VERSION
from panoengine.serve.gateway.cli import launch_from
from panoengine.serve.gateway.cost import (
    COST_HEADER,
    PRICES_ENV,
    Prices,
    cost_text,
    parse_prices,
    priced_body,
)
from panoengine.serve.metering import SseUsageFilter, Strip
from panoengine.serve.tests.test_gateway_routing import ADMIN, KEY, _serve

CHAT = "/v1/chat/completions"
# 1000 prompt tokens, 400 of them from the prefix cache, 500 completion tokens, at
# 0.2 / 0.05 (cached) / 0.6 USD per million: (600*0.2 + 400*0.05 + 500*0.6) / 1e6.
USAGE = {"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500,
         "prompt_tokens_details": {"cached_tokens": 400}}
PRICES = Prices(input=0.2, output=0.6, cached_input=0.05)
COST = 0.00044
# Past the gateway's tee limit (8 MiB): relayed as it came, without a cost.
BIG = 9 * 1024 * 1024


# ----------------------------------------------------------- the formula alone -- #


def test_cost_prices_cached_prompt_tokens_at_the_cached_price():
    assert PRICES.cost(USAGE) == COST
    assert cost_text(COST) == "0.00044"


def test_cost_reads_the_responses_api_names_too():
    usage = {"input_tokens": 1000, "output_tokens": 500,
             "input_tokens_details": {"cached_tokens": 400}}
    assert PRICES.cost(usage) == COST


def test_cost_never_counts_more_cached_tokens_than_prompt_tokens():
    usage = {"prompt_tokens": 10, "completion_tokens": 0,
             "prompt_tokens_details": {"cached_tokens": 50}}
    assert PRICES.cost(usage) == pytest.approx(10 * 0.05 / 1e6)


@pytest.mark.parametrize(("usd", "text"), [(0.0, "0.0"), (2.5, "2.5"), (1e-10, "0.0000000001"),
                                           (12345.0, "12345.0")])
def test_cost_text_is_a_decimal_never_an_exponent(usd, text):
    assert cost_text(usd) == text


def test_a_body_without_usage_is_left_as_it_came():
    body = b'{"object": "list", "data": []}'
    assert priced_body(body, PRICES) == (body, None)


# ------------------------------------------------------------ reading prices -- #


def test_cached_input_defaults_to_the_input_price():
    assert parse_prices('{"input": 1, "output": 2}') == Prices(1.0, 2.0, 1.0)


@pytest.mark.parametrize("raw", [
    "cheap",
    "[0.2, 0.6]",
    '{"input": 0.2}',
    '{"input": -1, "output": 0.6}',
    '{"input": NaN, "output": 0.6}',
    '{"input": 0.2, "output": Infinity}',
    '{"input": true, "output": 0.6}',
    '{"input": "0.2", "output": 0.6}',
    '{"input": 0.2, "output": 0.6, "cached_input": null}',
    '{"input": 0.2, "output": 0.6, "cached": 0.1}',
])
def test_a_malformed_price_is_refused(raw):
    with pytest.raises(ValueError):
        parse_prices(raw)


TARGETS = ["--targets", "http://127.0.0.1:1"]


def test_the_command_line_reads_prices_from_the_environment():
    env = {PRICES_ENV: '{"input": 0.2, "output": 0.6, "cached_input": 0.05}'}
    assert launch_from(TARGETS, env).gateway.prices == PRICES
    assert launch_from(TARGETS, {}).gateway.prices is None


def test_a_malformed_price_exits_2_naming_the_setting(capsys):
    with pytest.raises(SystemExit) as exit_:
        launch_from(TARGETS, {PRICES_ENV: '{"input": -1, "output": 1}'})
    assert exit_.value.code == 2
    assert PRICES_ENV in capsys.readouterr().err


# ----------------------------------------------------------- through the gateway -- #


async def _vllm(request: web.Request) -> web.StreamResponse:
    """A fake vLLM chat route: a JSON answer with USAGE (padded past the tee limit
    with `big`), or a stream with the final usage event when asked for it."""
    body = await request.json()
    if not body.get("stream"):
        answer = {"choices": [{"message": {"content": "hi"}}], "usage": USAGE}
        if body.get("big"):
            answer["pad"] = "x" * BIG
        return web.json_response(answer)
    resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
    await resp.prepare(request)
    chunk = {"object": "chat.completion.chunk", "choices": [{"delta": {"content": "hi"}}]}
    await resp.write(f"data: {json.dumps(chunk)}\n\n".encode())
    if (body.get("stream_options") or {}).get("include_usage"):
        final = {"object": "chat.completion.chunk", "choices": [], "usage": USAGE}
        await resp.write(f"data: {json.dumps(final)}\n\n".encode())
    await resp.write(b"data: [DONE]\n\n")
    await resp.write_eof()
    return resp


def _with(scenario, *, route=_vllm, **gateway_kw) -> None:
    async def main() -> None:
        app = web.Application()
        app.add_routes([web.post(CHAT, route)])
        server = TestServer(app)
        await server.start_server()
        try:
            await _serve(scenario, [], extra=[f"http://127.0.0.1:{server.port}"],
                         **gateway_kw)
        finally:
            await server.close()

    asyncio.run(main())


def _events(text: str) -> list[dict]:
    return [json.loads(line[6:]) for line in text.splitlines()
            if line.startswith("data: {")]


def test_a_priced_answer_carries_its_cost_in_the_header_and_its_usage():
    async def scenario(s, base, gw, fleet):
        async with s.post(f"{base}{CHAT}", json={}, headers=KEY) as r:
            assert r.status == 200
            header, body = r.headers[COST_HEADER], await r.json()
        assert header == "0.00044"
        assert body["usage"] == {**USAGE, "cost": COST}
        assert gw.meter.snapshot()["counters"][0]["cached_tokens"] == 400

    _with(scenario, prices=PRICES)


def test_an_unpriced_answer_carries_no_cost():
    async def scenario(s, base, gw, fleet):
        async with s.post(f"{base}{CHAT}", json={}, headers=KEY) as r:
            assert COST_HEADER not in r.headers
            assert (await r.json())["usage"] == USAGE

    _with(scenario)


def test_a_priced_stream_gives_the_cost_in_the_usage_event_the_client_asked_for():
    async def scenario(s, base, gw, fleet):
        body = {"stream": True, "stream_options": {"include_usage": True}}
        async with s.post(f"{base}{CHAT}", json=body, headers=KEY) as r:
            events = _events(await r.text())
        assert events[-1]["usage"] == {**USAGE, "cost": COST}

    _with(scenario, prices=PRICES)


def test_a_priced_stream_that_asked_for_no_usage_gets_none():
    async def scenario(s, base, gw, fleet):
        async with s.post(f"{base}{CHAT}", json={"stream": True}, headers=KEY) as r:
            text = await r.text()
        assert "usage" not in text and "cost" not in text
        assert gw.meter.snapshot()["counters"][0]["output_tokens"] == 500

    _with(scenario, prices=PRICES)


def test_an_answer_past_the_tee_limit_passes_without_a_cost():
    async def scenario(s, base, gw, fleet):
        async with s.post(f"{base}{CHAT}", json={"big": True}, headers=KEY) as r:
            assert COST_HEADER not in r.headers
            assert (await r.json())["usage"] == USAGE

    _with(scenario, prices=PRICES)


def test_admin_health_reports_the_cost_capability():
    async def scenario(s, base, gw, fleet):
        async with s.get(f"{base}/gateway/health", headers=ADMIN) as r:
            body = await r.json()
        assert body["version"] == GATEWAY_VERSION == 6
        assert "cost" in body["capabilities"]

    _with(scenario)


@pytest.mark.parametrize("end", [b"\n\n", b"\r\n\r\n"])
def test_a_usage_event_split_across_reads_is_priced_whole(end):
    """The usage filter reassembles an event before it is rewritten, whatever the
    framing: half an event is never priced, nor passed on."""
    sse = SseUsageFilter(strip=Strip.RUNNING, price=PRICES.cost)
    final = {"object": "chat.completion.chunk", "choices": [], "usage": USAGE}
    event = b"data: " + json.dumps(final).encode() + end
    half = len(event) // 2
    assert sse.feed(event[:half]) == b""
    out = sse.feed(event[half:])
    assert out.endswith(end)
    assert json.loads(out[6:])["usage"] == {**USAGE, "cost": COST}


async def _dies_mid_body(request: web.Request) -> web.StreamResponse:
    """A backend that sends half a JSON answer, then drops the connection."""
    resp = web.StreamResponse(headers={"Content-Type": "application/json"})
    await resp.prepare(request)
    await resp.write(b'{"choices": [], "usage": {"prompt_')
    request.transport.abort()
    return resp


def test_a_priced_answer_whose_backend_dies_mid_body_is_a_502():
    """Nothing reached the client while the answer was being read whole, so the client
    gets an error answer, not a truncated 200."""
    async def scenario(s, base, gw, fleet):
        async with s.post(f"{base}{CHAT}", json={}, headers=KEY) as r:
            assert r.status == 502
        assert gw.meter.snapshot()["counters"][0]["errors"] == 1

    _with(scenario, route=_dies_mid_body, prices=PRICES)


# ------------------------------------------------------- other APIs' usage events -- #


def _sse(obj: dict, event: str | None = None) -> bytes:
    head = f"event: {event}\n".encode() if event else b""
    return head + b"data: " + json.dumps(obj).encode() + b"\n\n"


def _data(out: bytes) -> dict:
    return json.loads(next(line for line in out.splitlines() if line.startswith(b"data:"))[5:])


def test_a_responses_stream_gives_the_cost_in_its_completed_event():
    sse = SseUsageFilter(strip=Strip.NONE, price=PRICES.cost)
    usage = {"input_tokens": 1000, "output_tokens": 500,
             "input_tokens_details": {"cached_tokens": 400}}
    done = {"type": "response.completed", "response": {"id": "r1", "usage": usage}}
    out = sse.feed(_sse(done, "response.completed"))
    assert out.startswith(b"event: response.completed\n")
    assert _data(out)["response"]["usage"] == {**usage, "cost": COST}


def test_an_anthropic_stream_gives_the_cost_of_the_whole_message_in_its_delta():
    """vLLM's message_start says the whole prompt; its message_delta the uncached part
    and the cache read. The delta carries the cost of the merged usage."""
    sse = SseUsageFilter(strip=Strip.NONE, price=PRICES.cost)
    start = {"type": "message_start",
             "message": {"id": "m1", "usage": {"input_tokens": 1000, "output_tokens": 0}}}
    assert sse.feed(_sse(start, "message_start")) == _sse(start, "message_start")
    usage = {"input_tokens": 600, "output_tokens": 500, "cache_read_input_tokens": 400}
    delta = {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": usage}
    assert _data(sse.feed(_sse(delta, "message_delta")))["usage"] == {**usage, "cost": COST}


def test_an_anthropic_answer_is_priced_on_its_whole_prompt():
    body = json.dumps({"type": "message", "usage": {
        "input_tokens": 600, "output_tokens": 500, "cache_read_input_tokens": 400}}).encode()
    priced, usage = priced_body(body, PRICES)
    assert usage is not None
    assert json.loads(priced)["usage"]["cost"] == usage["cost"] == COST


# ------------------------------------------------------------- what is relayed -- #


LONE = b'{"choices": [{"message": {"content": "caf\\u00e9 \\ud800"}}], "usage": %s}'


def test_a_rewritten_answer_stays_valid_utf8_with_a_lone_surrogate():
    body = LONE % json.dumps(USAGE).encode()
    priced, _ = priced_body(body, PRICES)
    assert json.loads(priced.decode("utf-8"))["choices"] == json.loads(body)["choices"]


def test_a_stripped_running_usage_chunk_stays_valid_utf8_with_a_lone_surrogate():
    sse = SseUsageFilter(strip=Strip.RUNNING)
    chunk = (b'data: {"object": "chat.completion.chunk", "choices": [{"index": 0, '
             b'"delta": {"content": "\\ud800"}}], "usage": {"prompt_tokens": 1, '
             b'"completion_tokens": 1}}\n\n')
    out = sse.feed(chunk)
    assert json.loads(out.decode("utf-8")[6:])["choices"][0]["delta"]["content"] == "\ud800"


@pytest.mark.parametrize("raw", ['{"input": 1000001, "output": 1}',
                                 '{"input": 1, "output": 1e300}',
                                 '{"input": 1, "output": 1, "cached_input": 2e6}'])
def test_a_price_over_a_million_dollars_per_million_tokens_is_refused(raw):
    with pytest.raises(ValueError, match="1000000"):
        parse_prices(raw)


def test_a_price_of_a_million_dollars_per_million_tokens_is_taken():
    assert parse_prices('{"input": 1000000, "output": 0}').input == 1e6


def _answer(status: int, content_type: str, body: bytes, headers: dict | None = None):
    async def route(request: web.Request) -> web.Response:
        return web.Response(status=status, body=body, content_type=content_type,
                            headers=headers or {})
    return route


@pytest.mark.parametrize(("status", "content_type"), [(400, "application/json"),
                                                      (200, "text/plain")])
def test_a_priced_error_or_non_json_answer_is_relayed_as_it_came(status, content_type):
    body = json.dumps({"error": "x", "usage": USAGE}).encode()

    async def scenario(s, base, gw, fleet):
        async with s.post(f"{base}{CHAT}", json={}, headers=KEY) as r:
            assert (r.status, await r.read()) == (status, body)
            assert COST_HEADER not in r.headers

    _with(scenario, route=_answer(status, content_type, body), prices=PRICES)


@pytest.mark.parametrize("prices", [None, PRICES])
def test_a_backends_own_cost_header_never_reaches_the_client(prices):
    route = _answer(200, "application/json", json.dumps({"usage": USAGE}).encode(),
                    {"x-panofabric-COST": "999"})

    async def scenario(s, base, gw, fleet):
        async with s.post(f"{base}{CHAT}", json={}, headers=KEY) as r:
            assert r.headers.getall(COST_HEADER, []) == ([] if prices is None else ["0.00044"])

    _with(scenario, route=route, prices=prices)
