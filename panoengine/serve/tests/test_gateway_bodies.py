# Copyright (c) Panocular AI.
#
# Bodies the gateway cannot read the way it hopes to: a request nested past the
# JSON parser's depth or not JSON at all, a backend's odd usage record, admin
# pushes that are not JSON. None of them may end in a 500 from the gateway itself.
# A request whose body the gateway cannot parse gets a 400, on every route it
# forwards a body on (its inline images could not be checked: images.py), counted as
# a request and an error of its key. An admin push it cannot
# parse gets a 400. So does a Responses request naming `previous_response_id`: the
# replicas keep no responses for it to name.

from __future__ import annotations

import asyncio
import json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from panoengine.serve.gateway import REQUEST_ID_HEADER
from panoengine.serve.gateway.routes import GENERATION_ROUTES
from panoengine.serve.metering import (
    Counts,
    SseUsageFilter,
    Strip,
    parse_json,
    usage_from_json,
    usage_tokens,
)
from panoengine.serve.tests.test_gateway_routing import (
    ADMIN,
    KEY,
    Backend,
    _run,
    _serve,
)

# Deeper than the JSON parser's recursion limit: json.loads raises RecursionError.
DEEP = b"[" * 100_000 + b"]" * 100_000


# --------------------------------------------------------- the helpers alone -- #


@pytest.mark.parametrize("body", [DEEP, b"not json", b"\xff"])
def test_a_body_too_deep_or_not_json_does_not_parse(body):
    with pytest.raises(ValueError):
        parse_json(body)


def test_a_response_too_deep_to_parse_has_no_usage():
    assert usage_from_json(DEEP) is None


def test_a_stream_event_too_deep_to_parse_passes_through_without_usage():
    sse = SseUsageFilter(strip=Strip.FINAL)
    event = b'data: {"usage": ' + DEEP + b"}\n\n"
    assert sse.feed(event) == event
    assert sse.usage is None


@pytest.mark.parametrize("usage", [
    {"prompt_tokens": "many", "completion_tokens": 3},
    {"prompt_tokens": [1], "completion_tokens": 3, "prompt_tokens_details": "x"},
    {"prompt_tokens": float("nan"), "completion_tokens": 3},
    {"prompt_tokens": -5, "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": {}}},
    {"prompt_tokens": True, "completion_tokens": 3},
])
def test_odd_usage_fields_are_skipped_not_raised(usage):
    counts = Counts()
    counts.add_usage(usage)
    assert (counts.input_tokens, counts.output_tokens, counts.cached_tokens) == (0, 3, 0)


# vLLM's Anthropic /v1/messages usage once it reports cached tokens: Anthropic's own
# meaning, where input_tokens counts only the prompt tokens that were neither read from
# nor written to the cache.
@pytest.mark.parametrize(("usage", "tokens"), [
    ({"input_tokens": 1000, "output_tokens": 50, "cache_read_input_tokens": 0},
     (1000, 50, 0)),   # a fresh prompt
    ({"input_tokens": 200, "output_tokens": 50, "cache_read_input_tokens": 800},
     (1000, 50, 800)),   # the same prompt again: most of it from the cache
    ({"input_tokens": 100, "output_tokens": 50, "cache_read_input_tokens": 800,
      "cache_creation_input_tokens": 100}, (1000, 50, 800)),
    ({"input_tokens": 1000, "output_tokens": 0}, (1000, 0, 0)),   # message_start
])
def test_an_anthropic_usage_record_counts_its_cached_prompt_tokens(usage, tokens):
    assert usage_tokens(usage) == tokens


def test_a_well_formed_usage_record_still_counts_in_either_naming():
    counts = Counts()
    counts.add_usage({"prompt_tokens": 7, "completion_tokens": 3,
                      "prompt_tokens_details": {"cached_tokens": 4}})
    counts.add_usage({"input_tokens": 2, "output_tokens": 1,
                      "input_tokens_details": {"cached_tokens": 1}})
    assert (counts.input_tokens, counts.output_tokens, counts.cached_tokens) == (9, 4, 5)


# ------------------------------------------------------------ through the gateway -- #


@pytest.mark.parametrize("route", sorted(GENERATION_ROUTES))
@pytest.mark.parametrize("body", [DEEP, b"not json"])
def test_a_generation_request_the_gateway_cannot_parse_gets_400(route, body):
    """No backend could do useful work with it, and metering could not read it."""
    async def scenario(s, base, gw, fleet):
        (b,) = fleet
        async with s.post(f"{base}{route}", data=body, headers=KEY) as r:
            assert r.status == 400
            assert (await r.json())["error"]["type"] == "invalid_request_error"
            assert r.headers[REQUEST_ID_HEADER]
        assert b.seen == 0
        snap = gw.meter.snapshot()["counters"][0]
        assert (snap["requests"], snap["errors"]) == (1, 1)
        async with s.get(f"{base}/metrics", headers=ADMIN) as r:
            text = await r.text()
        assert 'panofabric_gateway_rejected_total{reason="bad_request"} 1' in text
        assert "panofabric_gateway_requests_total 1" in text

    _run(scenario, lambda: [Backend("b")])


def test_a_responses_request_naming_an_earlier_response_gets_400_from_the_gateway():
    async def scenario(s, base, gw, fleet):
        (b,) = fleet
        body = {"model": "m", "input": "And then?", "previous_response_id": "resp_1"}
        async with s.post(f"{base}/v1/responses", json=body, headers=KEY) as r:
            assert r.status == 400
            error = (await r.json())["error"]
        assert error["param"] == "previous_response_id"
        assert "send the whole conversation in input" in error["message"]
        assert b.seen == 0
        snap = gw.meter.snapshot()["counters"][0]
        assert (snap["requests"], snap["errors"]) == (1, 1)

    _run(scenario, lambda: [Backend("b")])


@pytest.mark.parametrize("body", [{"input": "Hi"}, {"input": "Hi", "previous_response_id": None}])
def test_a_responses_request_naming_no_earlier_response_is_forwarded(body):
    async def scenario(s, base, gw, fleet):
        (b,) = fleet
        async with s.post(f"{base}/v1/responses", json=body, headers=KEY) as r:
            assert r.status == 200
        assert b.seen == 1

    _run(scenario, lambda: [Backend("b")])


@pytest.mark.parametrize("route", ["/tokenize", "/detokenize", "/v1/messages/count_tokens"])
@pytest.mark.parametrize("body", [DEEP, b"not json"])
def test_a_body_the_gateway_cannot_parse_gets_400_on_another_route_too(route, body):
    """Its inline images could not be checked (images.py)."""
    got: list[bytes] = []

    async def take(request):
        got.append(await request.read())
        return web.json_response({"ok": True})

    app = web.Application()
    app.add_routes([web.post("/{path:.*}", take)])

    async def scenario(s, base, gw, fleet):
        async with s.post(f"{base}{route}", data=body, headers=KEY) as r:
            assert r.status == 400
            assert (await r.json())["error"]["type"] == "invalid_request_error"
        assert got == []

    async def main():
        server = TestServer(app)
        await server.start_server()
        try:
            await _serve(scenario, [], extra=[f"http://127.0.0.1:{server.port}"])
        finally:
            await server.close()

    asyncio.run(main())


def _odd_usage_backend() -> web.Application:
    odd = {"prompt_tokens": "many", "completion_tokens": 3, "prompt_tokens_details": "x"}

    async def chat(request):
        if not (await request.json()).get("stream"):
            return web.json_response({"choices": [], "usage": odd})
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        await resp.write(b'data: {"choices": [{"delta": {"content": "hi"}}]}\n\n')
        chunk = {"object": "chat.completion.chunk", "choices": [], "usage": odd}
        await resp.write(f"data: {json.dumps(chunk)}\n\n".encode())
        await resp.write(b"data: [DONE]\n\n")
        return resp

    app = web.Application()
    app.add_routes([web.post("/v1/chat/completions", chat)])
    return app


@pytest.mark.parametrize("stream", [False, True])
def test_a_backends_odd_usage_record_is_relayed_and_counted_as_far_as_it_goes(stream):
    async def scenario(s, base, gw, fleet):
        async with s.post(f"{base}/v1/chat/completions", json={"stream": stream},
                          headers=KEY) as r:
            assert r.status == 200
            body = await r.read()
        assert (b"[DONE]" in body) == stream
        snap = gw.meter.snapshot()["counters"][0]
        assert (snap["requests"], snap["errors"], snap["incomplete"]) == (1, 0, 0)
        assert (snap["input_tokens"], snap["output_tokens"]) == (0, 3)

    async def main():
        server = TestServer(_odd_usage_backend())
        await server.start_server()
        try:
            await _serve(scenario, [], extra=[f"http://127.0.0.1:{server.port}"])
        finally:
            await server.close()

    asyncio.run(main())


@pytest.mark.parametrize(("route", "method"), [("/gateway/targets", "POST"),
                                               ("/gateway/keys", "PUT")])
@pytest.mark.parametrize("body", [b"not json", DEEP])
def test_an_admin_push_that_is_not_usable_json_gets_400(route, method, body):
    async def scenario(s, base, gw, fleet):
        targets = list(gw.targets)
        async with s.request(method, f"{base}{route}", data=body, headers=ADMIN) as r:
            assert r.status == 400
            assert "error" in await r.json()
        assert gw.targets == targets

    _run(scenario, lambda: [Backend("b")])
