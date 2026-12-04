# Copyright (c) Panocular AI.
#
# What the gateway changes in a request (gateway/rewrite.py): the priority a key's
# tier sets, and the adapter a request is metered under; and the prices a key's tier
# pays (cost.py).
# A fake backend over real sockets records the bodies it gets.

from __future__ import annotations

import asyncio
import json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from panoengine.serve.gateway import key_digest, parse_key_set
from panoengine.serve.gateway.cli import launch_from
from panoengine.serve.gateway.cost import COST_HEADER, MAX_PRICE, Prices, parse_prices
from panoengine.serve.gateway.rewrite import (
    ADAPTERS_ENV,
    PRIORITY_ENV,
    PRIORITY_ROUTES,
    Rewrites,
    rewrites_from,
)
from panoengine.serve.tests.test_gateway_routing import ADMIN, KEY, _serve

CHAT = "/v1/chat/completions"
MESSAGES = "/v1/messages"
FAST = {"Authorization": "Bearer kf"}
FLEX = {"Authorization": "Bearer kx"}
STANDARD = {"Authorization": "Bearer ks"}
KEY_SET = {"set_hash": "h", "keys": [
    {"key_id": "fast", "sha256": key_digest("kf"), "tier": "fast"},
    {"key_id": "flex", "sha256": key_digest("kx"), "tier": "flex"},
    {"key_id": "standard", "sha256": key_digest("ks")},
]}
USAGE = {"prompt_tokens": 1000, "completion_tokens": 500}
# 1000 * 0.2 + 500 * 0.6 = 500 USD per million: 0.0005 at the standard prices.
PRICES = Prices(input=0.2, output=0.6, cached_input=0.2, fast=2.0, flex=0.5)
TARGETS = ["--targets", "http://127.0.0.1:1"]


def _with(scenario, **gateway_kw) -> None:
    """Run `scenario(s, base, gw, seen)` against a gateway (keys KEY_SET plus the
    legacy KEY) over a fake backend that records each body it gets in `seen` and
    answers with USAGE, as a stream when asked to."""
    seen: list[tuple[str, dict]] = []

    async def backend(request: web.Request) -> web.StreamResponse:
        body = await request.json()
        seen.append((request.path, body))
        if not body.get("stream"):
            return web.json_response({"choices": [], "usage": USAGE})
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        final = {"object": "chat.completion.chunk", "choices": [], "usage": USAGE}
        await resp.write(f"data: {json.dumps(final)}\n\ndata: [DONE]\n\n".encode())
        await resp.write_eof()
        return resp

    async def main() -> None:
        app = web.Application()
        app.add_routes([web.post("/{path:.*}", backend)])
        server = TestServer(app)
        await server.start_server()
        try:
            await _serve(lambda s, base, gw, fleet: scenario(s, base, gw, seen), [],
                         extra=[f"http://127.0.0.1:{server.port}"], key_set=KEY_SET,
                         **gateway_kw)
        finally:
            await server.close()

    asyncio.run(main())


async def _post(s, base: str, path: str, body: dict, headers: dict) -> int:
    async with s.post(f"{base}{path}", json=body, headers=headers) as r:
        await r.read()
        return r.status


def _counters(gw) -> dict[tuple[str, str], dict]:
    return {(c["key_id"], c["model"]): c for c in gw.meter.snapshot()["counters"]}


PRIORITY = Rewrites(priority=True)


# ---------------------------------------------------------------- priority -- #


@pytest.mark.parametrize("path", sorted(PRIORITY_ROUTES))
@pytest.mark.parametrize(("headers", "priority"), [(FAST, -1), (STANDARD, 0), (FLEX, 1)])
def test_a_keys_tier_sets_the_priority_on_every_route_that_takes_one(path, headers, priority):
    async def scenario(s, base, gw, seen):
        assert await _post(s, base, path, {"priority": -100}, headers) == 200
        assert seen == [(path, {"priority": priority})]

    _with(scenario, rewrites=PRIORITY)


@pytest.mark.parametrize("body", [
    {"priority": -100},
    {"priority": -100, "stream": True},
    {"priority": -100, "stream": True,
     "stream_options": {"include_usage": True, "continuous_usage_stats": True}},
], ids=["whole", "stream", "stream-asking-for-usage"])
def test_a_clients_own_priority_never_reaches_the_backend(body):
    async def scenario(s, base, gw, seen):
        await _post(s, base, CHAT, body, FLEX)
        ((_, got),) = seen
        assert got["priority"] == 1
        assert got["stream_options"] if body.get("stream") else "stream_options" not in got

    _with(scenario, rewrites=PRIORITY)


def test_the_playground_and_legacy_keys_run_at_the_standard_priority():
    async def scenario(s, base, gw, seen):
        await _post(s, base, CHAT, {"priority": -5}, ADMIN)
        await _post(s, base, CHAT, {"priority": -5}, KEY)
        assert [b["priority"] for _, b in seen] == [0, 0]

    _with(scenario, rewrites=PRIORITY)


def test_without_priority_on_a_body_is_forwarded_byte_for_byte():
    raw = b'{"priority":  -100, "x": 1}'
    got: list[bytes] = []

    async def take(request: web.Request) -> web.Response:
        got.append(await request.read())
        return web.json_response({})

    async def main() -> None:
        app = web.Application()
        app.add_routes([web.post("/{path:.*}", take)])
        server = TestServer(app)
        await server.start_server()

        async def scenario(s, base, gw, fleet):
            async with s.post(f"{base}{CHAT}", data=raw, headers=FLEX) as r:
                assert r.status == 200

        try:
            await _serve(scenario, [], extra=[f"http://127.0.0.1:{server.port}"],
                         key_set=KEY_SET)
        finally:
            await server.close()

    asyncio.run(main())
    assert got == [raw]


def test_the_messages_api_takes_no_priority_so_none_is_added():
    async def scenario(s, base, gw, seen):
        await _post(s, base, MESSAGES, {"model": "m"}, FAST)
        assert seen == [(MESSAGES, {"model": "m"})]

    _with(scenario, rewrites=PRIORITY)


def test_an_unreadable_body_on_a_priority_route_is_refused_with_400():
    """Its priority could not be set, so it never reaches a backend."""
    async def scenario(s, base, gw, seen):
        async with s.post(f"{base}/invocations", data=b"not json", headers=FLEX) as r:
            assert r.status == 400
        assert seen == []

    _with(scenario, rewrites=PRIORITY)


# -------------------------------------------------------- adapter metering -- #


ADAPTERS = Rewrites(adapters=frozenset({"support-bot"}))


@pytest.mark.parametrize(("model", "metered"), [
    ("support-bot", "support-bot"), ("m", "m"), ("made-up", "m"), (["support-bot"], "m"),
    (None, "m"),
])
def test_a_request_is_metered_under_its_adapter_else_the_base(model, metered):
    async def scenario(s, base, gw, seen):
        assert await _post(s, base, CHAT, {"model": model}, FLEX) == 200
        assert list(_counters(gw)) == [("flex", metered)]
        assert _counters(gw)[("flex", metered)]["input_tokens"] == 1000

    _with(scenario, rewrites=ADAPTERS)


def test_a_request_refused_before_its_body_is_read_counts_under_the_base():
    blocked = {"set_hash": "b", "keys": [
        {"key_id": "flex", "sha256": key_digest("kx"), "blocked": "budget"}]}

    async def scenario(s, base, gw, seen):
        gw.auth.replace(blocked)
        assert await _post(s, base, CHAT, {"model": "support-bot"}, FLEX) == 402
        assert _counters(gw)[("flex", "m")]["errors"] == 1

    _with(scenario, rewrites=ADAPTERS)


# ------------------------------------------------------------ tier prices -- #


@pytest.mark.parametrize(("headers", "cost"), [
    (FAST, "0.001"), (STANDARD, "0.0005"), (FLEX, "0.00025")])
def test_an_answer_costs_its_keys_tier_multiple_of_the_prices(headers, cost):
    async def scenario(s, base, gw, seen):
        async with s.post(f"{base}{CHAT}", json={}, headers=headers) as r:
            assert r.headers[COST_HEADER] == cost
            assert (await r.json())["usage"]["cost"] == float(cost)

    _with(scenario, prices=PRICES)


def test_a_flex_stream_reports_the_flex_cost():
    async def scenario(s, base, gw, seen):
        body = {"stream": True, "stream_options": {"include_usage": True}}
        async with s.post(f"{base}{CHAT}", json=body, headers=FLEX) as r:
            text = await r.text()
        usage = json.loads(text.split("data: ")[1])["usage"]
        assert usage["cost"] == 0.00025

    _with(scenario, prices=PRICES)


def test_tier_multipliers_default_to_one():
    prices = parse_prices('{"input": 1, "output": 2, "tiers": {"flex": 0.5}}')
    assert (prices.fast, prices.flex) == (1.0, 0.5)
    assert prices.for_tier("fast") == prices.for_tier(None) == Prices(1.0, 2.0, 1.0)


@pytest.mark.parametrize("tiers", [
    "[2]", '{"fast": -1}', f'{{"flex": {MAX_PRICE + 1}}}', '{"fast": "2"}',
    '{"fast": true}', '{"fast": NaN}', '{"premium": 2}', "null",
])
def test_a_malformed_tier_multiplier_is_refused(tiers):
    with pytest.raises(ValueError, match="tiers"):
        parse_prices(f'{{"input": 1, "output": 1, "tiers": {tiers}}}')


# ------------------------------------------------------------ the key set -- #


@pytest.mark.parametrize("tier", ["premium", "", 1, ["fast"]])
def test_a_key_set_with_an_unknown_tier_is_refused(tier):
    with pytest.raises(ValueError, match="tier"):
        parse_key_set({"keys": [{"key_id": "a", "sha256": "0" * 64, "tier": tier}]})


def test_a_keys_tier_is_read_from_the_key_set():
    _, keys = parse_key_set(KEY_SET)
    assert {e.key_id: e.tier for e in keys.values()} == {
        "fast": "fast", "flex": "flex", "standard": None}


# ---------------------------------------------------------- the settings -- #


def test_the_command_line_reads_the_rewrites_from_the_environment():
    env = {PRIORITY_ENV: "on", ADAPTERS_ENV: '["support-bot", "legal-bot"]'}
    assert launch_from(TARGETS, env).gateway.rewrites == Rewrites(
        priority=True, adapters=frozenset({"support-bot", "legal-bot"}))
    assert launch_from(TARGETS, {}).gateway.rewrites == Rewrites()


@pytest.mark.parametrize(("name", "value"), [
    (PRIORITY_ENV, "yes"),
    (ADAPTERS_ENV, "support-bot"),
    (ADAPTERS_ENV, '{"support-bot": 1}'),
    (ADAPTERS_ENV, '["support-bot", ""]'),
    (ADAPTERS_ENV, '["support-bot", 2]'),
])
def test_a_setting_that_does_not_read_exits_2_naming_it(name, value, capsys):
    with pytest.raises(SystemExit) as exit_:
        launch_from(TARGETS, {name: value})
    assert exit_.value.code == 2
    assert name in capsys.readouterr().err


def test_an_empty_setting_means_off():
    assert rewrites_from({PRIORITY_ENV: "", ADAPTERS_ENV: ""}) == Rewrites()
