# Copyright (c) Panocular AI.
#
# vLLM's structured-decisions route (gateway/routes.py DECISION_ROUTES): forwarded with a
# key, metered and priced from the usage record it answers with, its priority set in the
# body, refused when the body names media, holds what vLLM would echo longer than it came
# or is too large, and kept out of what only generation takes. The pooling tests' gateway
# (test_gateway_pooling.py) over a fake vLLM that answers with what the engine image's
# vLLM (0.34.0) answered.

from __future__ import annotations

import json

import pytest
from aiohttp import web

from panoengine.serve.gateway.app import _DECISION_BODY_LIMIT, _TEE_LIMIT
from panoengine.serve.gateway.cost import COST_HEADER
from panoengine.serve.gateway.rewrite import Rewrites
from panoengine.serve.tests.test_gateway_pooling import ADMIN, KEY, PRICES, _row, _run

PATH = "/v1/systemone"
ANSWER = (b'{"id":"decision-a102413b5f1a7f41","object":"structured_decision",'
          b'"created":1797059918,"model":"Qwen/Qwen3-0.6B","answers":{"ok":{"type":"noul",'
          b'"noul":0.995390427976598,"probabilities":{"yes":0.995390427976598,'
          b'"no":0.004609572023402056},"confidence":0.9934185462908737}},"usage":{'
          b'"input_tokens":44,"output_tokens":1},"diagnostics":{"ok":{'
          b'"label_mass":0.9980189866907473,"argmax_is_label":true}},"joint":null}')
REQUEST = {"model": "m", "state": {"question": "What is 2+3?", "answer": "5"},
           "questions": {"ok": {"type": "noul", "instructions": "Is the answer right?"}}}


def _app(seen: list[tuple[str, bytes]]) -> web.Application:
    """A fake vLLM: every route answers with ANSWER, and records what it got. Like
    vLLM, it takes bodies past aiohttp's default 1 MiB cap."""

    async def health(request):
        return web.Response()

    async def decide(request):
        seen.append((request.path, await request.read()))
        return web.Response(body=ANSWER, content_type="application/json")

    app = web.Application(client_max_size=_TEE_LIMIT)
    app.add_routes([web.get("/health", health), web.post("/{path:.*}", decide)])
    return app


def test_a_decision_is_forwarded_as_sent_and_metered():
    sent = json.dumps(REQUEST).encode()

    async def scenario(s, base, gw, large, other):
        async with s.post(f"{base}{PATH}", data=sent, headers=KEY) as r:
            assert r.status == 200
            assert await r.read() == ANSWER
        assert large == [(PATH, sent)]
        assert other == []   # neither the small model nor the prefill server
        row = _row(gw)
        assert (row["requests"], row["errors"], row["incomplete"]) == (1, 0, 0)
        assert (row["input_tokens"], row["output_tokens"]) == (44, 1)
        assert (row["answers"], row["tool_offers"]) == (0, 0)   # not checked
        assert (gw.fleet.prefix_hits, gw.fleet.prefix_misses) == (0, 0)
        assert (gw.routes.small, gw.routes.large, gw.routes.escalated) == (0, 0, 0)
        assert (gw.prefill.handed_off, gw.prefill.whole) == (0, 0)
        assert all(kind["samples"] == 0 for t in gw.targets
                   for kind in gw.fleet.latency.report(t).values())   # not timed

    _run(scenario, _app)


def test_a_decision_is_priced_from_its_usage():
    async def scenario(s, base, gw, large, other):
        async with s.post(f"{base}{PATH}", json=REQUEST, headers=KEY) as r:
            assert r.status == 200
            answer = await r.json()
            cost = r.headers[COST_HEADER]
        assert answer["usage"]["input_tokens"] == 44
        assert answer["answers"] == json.loads(ANSWER)["answers"]
        assert float(cost) == answer["usage"]["cost"] == pytest.approx(
            (44 * 0.2 + 1 * 0.6) / 1e6)

    _run(scenario, _app, prices=PRICES)


def test_a_clients_own_priority_never_reaches_the_backend():
    """vLLM reads this route's priority from the body only: the key's tier sets it there
    (standard: 0)."""
    async def scenario(s, base, gw, large, other):
        async with s.post(f"{base}{PATH}", json={**REQUEST, "priority": -100},
                          headers=KEY) as r:
            assert r.status == 200
        assert json.loads(large[0][1]) == {**REQUEST, "priority": 0}

    _run(scenario, _app, rewrites=Rewrites(priority=True))


@pytest.mark.parametrize(("media", "param"), [
    ({"images": ["https://example.com/a.png"]}, "images"),
    ({"images": ["data:image/png;base64,iVBORw0KGgo="]}, "images"),
    ({"audio": ["https://example.com/a.wav"]}, "audio"),
    ({"videos": ["https://example.com/a.mp4"]}, "videos"),
    ({"images": [], "audio": None, "videos": ["https://example.com/a.mp4"]}, "videos"),
])
def test_a_body_naming_media_is_refused_unforwarded(media, param):
    """vLLM fetches the URLs a body's media name, so none ever reaches it."""
    async def scenario(s, base, gw, large, other):
        async with s.post(f"{base}{PATH}", json={**REQUEST, **media}, headers=KEY) as r:
            assert r.status == 400
            assert (await r.json())["error"]["param"] == param
        assert large == []
        row = _row(gw)
        assert (row["requests"], row["errors"], row["input_tokens"]) == (1, 1, 0)
        assert gw.num_bad_request == 1

    _run(scenario, _app)


@pytest.mark.parametrize("none", [None, []])
def test_media_null_or_empty_is_forwarded(none):
    sent = {**REQUEST, "images": none, "audio": none, "videos": none}

    async def scenario(s, base, gw, large, other):
        async with s.post(f"{base}{PATH}", json=sent, headers=KEY) as r:
            assert r.status == 200
        assert json.loads(large[0][1]) == sent

    _run(scenario, _app)


def _sized(size: int) -> bytes:
    """A decisions body of exactly `size` bytes, its state padded."""
    pad = size - len(json.dumps({**REQUEST, "state": ""}))
    body = json.dumps({**REQUEST, "state": "x" * pad}).encode()
    assert len(body) == size
    return body


@pytest.mark.parametrize(("size", "status"), [(_DECISION_BODY_LIMIT, 200),
                                              (_DECISION_BODY_LIMIT + 1, 413)])
def test_a_body_past_the_limit_is_refused_unforwarded(size, status):
    sent = _sized(size)

    async def scenario(s, base, gw, large, other):
        async with s.post(f"{base}{PATH}", data=sent, headers=KEY) as r:
            assert r.status == status
        if status == 200:
            assert large == [(PATH, sent)]
            return
        assert large == []
        row = _row(gw)
        assert (row["requests"], row["errors"], row["input_tokens"]) == (1, 1, 0)
        assert gw.num_bad_request == 1

    _run(scenario, _app)


def test_any_decisions_answer_is_read_whole_for_its_usage():
    """vLLM takes at most 64 questions. An answer echoes the body's strings at most
    about three times, as they came, since only string criteria and UTF-8 bodies are
    forwarded (the tests below), plus each question's own numbers (the probabilities of
    at most 26 options: far under 16 KiB). So it stays inside the window the gateway
    reads whole, where it finds the answer's usage (mid-answer, before `diagnostics`)."""
    assert _DECISION_BODY_LIMIT * 3 + 64 * 16 * 1024 < _TEE_LIMIT


@pytest.mark.parametrize("questions", [
    {"q": {"type": "score", "criteria": [["\x7f" * 100], "b"]}},   # str() of a list
    {"q": {"type": "score", "criteria": [1e15, "b"]}},   # str() of a float
    {"q": {"type": "choice", "criteria": {"a": 1, "b": None}}},
    {"q": {"type": "choice", "criteria": "a"}},
    {"q": "noul"},
    ["q"],
], ids=["list-level", "number-level", "number-description", "criteria-a-string",
        "question-not-object", "questions-not-object"])
def test_criteria_vllm_would_echo_longer_are_refused_unforwarded(questions):
    """vLLM writes a criterion that is not a string through Python's str() (a list of
    "\\x7f" comes back five times longer, 1e15 four times): its answer could then outgrow
    the window the gateway reads whole and go unmetered."""
    async def scenario(s, base, gw, large, other):
        async with s.post(f"{base}{PATH}", json={**REQUEST, "questions": questions},
                          headers=KEY) as r:
            assert r.status == 400
            assert (await r.json())["error"]["param"] == "questions"
        assert large == []
        assert (_row(gw)["errors"], gw.num_bad_request) == (1, 1)

    _run(scenario, _app)


def test_string_criteria_are_forwarded():
    sent = {**REQUEST, "questions": {
        "ok": {"type": "noul", "criteria": {"true": "right", "false": None}},
        "pick": {"type": "choice", "criteria": {"a": "the first", "b": None}},
        "rate": {"type": "score", "criteria": ["bad", "fine", "good"]},
        "plain": {"type": "noul"}}}

    async def scenario(s, base, gw, large, other):
        async with s.post(f"{base}{PATH}", json=sent, headers=KEY) as r:
            assert r.status == 200
        assert json.loads(large[0][1]) == sent

    _run(scenario, _app)


@pytest.mark.parametrize("sent", [
    # an unpaired surrogate as a question id: vLLM would run every read, then fail to
    # write its answer, which would carry no usage
    b'{"model":"m","state":"x","questions":{"\\ud800":{"type":"noul"}}}',
    # JSON sent as UTF-16 (both parsers take it): its text is up to 1.5 times longer in
    # vLLM's UTF-8 answer
    json.dumps(REQUEST).encode("utf-16-le"),
], ids=["unpaired-surrogate", "utf-16"])
def test_a_body_that_is_not_utf8_is_refused_unforwarded(sent):
    async def scenario(s, base, gw, large, other):
        async with s.post(f"{base}{PATH}", data=sent, headers=KEY) as r:
            assert r.status == 400
            error = (await r.json())["error"]
            assert (error["type"], error["param"]) == ("invalid_request_error", None)
        assert large == []
        assert (_row(gw)["errors"], gw.num_bad_request) == (1, 1)

    _run(scenario, _app)


def test_the_other_decisions_route_gets_404():
    async def scenario(s, base, gw, large, other):
        async with s.post(f"{base}/v1/decisions", json=REQUEST, headers=KEY) as r:
            assert r.status == 404
        assert large == []

    _run(scenario, _app)


def test_admin_health_reports_the_decisions_capability():
    async def scenario(s, base, gw, large, other):
        async with s.get(f"{base}/gateway/health", headers=ADMIN) as r:
            assert "decisions" in (await r.json())["capabilities"]

    _run(scenario, _app)
