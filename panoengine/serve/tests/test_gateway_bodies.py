# Copyright (c) Panocular AI.
#
# Bodies the gateway cannot read the way it hopes to: a request nested past the
# JSON parser's depth, a backend's odd usage record, admin pushes that are not
# JSON. None of them may end in a 500 from the gateway itself. A request body the
# gateway cannot parse is forwarded untouched (the backend answers it) and metered
# like any other request; an admin push it cannot parse gets a 400.

from __future__ import annotations

import asyncio
import json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from panoengine.serve.metering import (
    Counts,
    SseUsageFilter,
    ask_for_stream_usage,
    usage_from_json,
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


def test_a_body_too_deep_to_parse_is_forwarded_untouched():
    assert ask_for_stream_usage("/v1/chat/completions", DEEP) == (DEEP, False)


def test_a_response_too_deep_to_parse_has_no_usage():
    assert usage_from_json(DEEP) is None


def test_a_stream_event_too_deep_to_parse_passes_through_without_usage():
    sse = SseUsageFilter(strip=True)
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


def test_a_well_formed_usage_record_still_counts_in_either_naming():
    counts = Counts()
    counts.add_usage({"prompt_tokens": 7, "completion_tokens": 3,
                      "prompt_tokens_details": {"cached_tokens": 4}})
    counts.add_usage({"input_tokens": 2, "output_tokens": 1,
                      "input_tokens_details": {"cached_tokens": 1}})
    assert (counts.input_tokens, counts.output_tokens, counts.cached_tokens) == (9, 4, 5)


# ------------------------------------------------------------ through the gateway -- #


def test_a_request_too_deep_to_parse_reaches_the_backend_and_is_metered():
    async def scenario(s, base, gw, fleet):
        (b,) = fleet
        async with s.post(f"{base}/v1/chat/completions", data=DEEP, headers=KEY) as r:
            assert r.status == 200
        assert b.seen == 1
        snap = gw.meter.snapshot()["counters"][0]
        assert (snap["requests"], snap["errors"]) == (1, 0)

    _run(scenario, lambda: [Backend("b")])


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
