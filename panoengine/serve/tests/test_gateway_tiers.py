# Copyright (c) Panocular AI.
#
# What the gateway changes in a request (gateway/rewrite.py): the priority a key's
# tier sets, the effort levels a model lacks, the sampling settings a request leaves out,
# and the adapter a request is metered under; and the prices a key's tier
# pays (cost.py).
# A fake backend over real sockets records the bodies it gets.

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from dataclasses import dataclass

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from multidict import CIMultiDictProxy
from yarl import URL

from panoengine.serve.gateway import key_digest, parse_key_set
from panoengine.serve.gateway.cli import launch_from
from panoengine.serve.gateway.cost import COST_HEADER, MAX_PRICE, Prices, parse_prices
from panoengine.serve.gateway.rewrite import (
    ADAPTERS_ENV,
    EFFORTS_ENV,
    MODEL_ENV,
    PRIORITY_ENV,
    REVISION_ENV,
    VLLM_SAMPLING,
    Rewrites,
    read_sampling,
    rewrites_from,
    sampling_from,
)
from panoengine.serve.gateway.routes import BODY_PRIORITY_ROUTES, SCHEDULED_ROUTES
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


@dataclass(frozen=True)
class Got:
    """One request as the backend received it."""

    path: str
    body: dict
    headers: CIMultiDictProxy[str]
    raw: bytes

    @property
    def priority(self) -> int:
        """The priority vLLM runs it at: its X-Vllm-Priority header when that reads as
        an integer, else its body's (vLLM's own rule)."""
        with contextlib.suppress(TypeError, ValueError):
            return int(self.headers.get("X-Vllm-Priority"))  # type: ignore[arg-type]
        return self.body.get("priority", 0)


def _with(scenario, **gateway_kw) -> None:
    """Run `scenario(s, base, gw, seen)` against a gateway (keys KEY_SET plus the
    legacy KEY) over a fake backend that records each request it gets in `seen` (a
    Got) and answers with USAGE, as a stream when asked to."""
    seen: list[Got] = []

    async def backend(request: web.Request) -> web.StreamResponse:
        raw = await request.read()
        body = json.loads(raw)
        seen.append(Got(request.path, body, request.headers, raw))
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
    async with s.post(f"{base}{path}", data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json", **headers}) as r:
        await r.read()
        return r.status


def _counters(gw) -> dict[tuple[str, str], dict]:
    return {(c["key_id"], c["model"]): c for c in gw.meter.snapshot()["counters"]}


PRIORITY = Rewrites(priority=True)


# ---------------------------------------------------------------- priority -- #


CASINGS = ["X-Vllm-Priority", "x-vllm-priority", "X-VLLM-PRIORITY"]


@pytest.mark.parametrize("path", sorted(SCHEDULED_ROUTES))
@pytest.mark.parametrize(("headers", "priority"), [(FAST, -1), (STANDARD, 0), (FLEX, 1)])
def test_a_keys_tier_decides_the_priority_on_every_route_that_takes_one(path, headers, priority):
    """Whatever the client sent, in its body or its priority header."""
    async def scenario(s, base, gw, seen):
        sent = {**headers, "X-Vllm-Priority": "-100"}
        assert await _post(s, base, path, {"priority": -100}, sent) == 200
        assert [(g.path, g.priority) for g in seen] == [(path, priority)]

    _with(scenario, rewrites=PRIORITY)


@pytest.mark.parametrize("casing", CASINGS)
def test_a_clients_priority_header_never_reaches_the_backend(casing):
    async def scenario(s, base, gw, seen):
        await _post(s, base, CHAT, {}, {**FLEX, casing: "-100"})
        assert seen[0].headers.getall("X-Vllm-Priority", []) == []

    _with(scenario)


@pytest.mark.parametrize("casing", CASINGS)
def test_with_priority_on_the_backend_gets_the_tiers_header_alone(casing):
    async def scenario(s, base, gw, seen):
        await _post(s, base, CHAT, {}, {**FLEX, casing: "-100"})
        assert seen[0].headers.getall("X-Vllm-Priority") == ["1"]

    _with(scenario, rewrites=PRIORITY)


@pytest.mark.parametrize("body", [
    {"priority": -100},
    {"priority": -100, "stream": True},
    {"priority": -100, "stream": True,
     "stream_options": {"include_usage": True, "continuous_usage_stats": True}},
], ids=["whole", "stream", "stream-asking-for-usage"])
def test_a_clients_own_priority_never_decides(body):
    async def scenario(s, base, gw, seen):
        await _post(s, base, CHAT, body, FLEX)
        (got,) = seen
        assert got.priority == 1
        assert got.body["stream_options"] if body.get("stream") else "stream_options" not in got.body

    _with(scenario, rewrites=PRIORITY)


def test_the_playground_and_legacy_keys_run_at_the_standard_priority():
    async def scenario(s, base, gw, seen):
        await _post(s, base, CHAT, {"priority": -5}, {**ADMIN, "X-Vllm-Priority": "-5"})
        await _post(s, base, CHAT, {"priority": -5}, {**KEY, "X-Vllm-Priority": "-5"})
        assert [g.priority for g in seen] == [0, 0]

    _with(scenario, rewrites=PRIORITY)


@pytest.mark.parametrize("path", [CHAT, MESSAGES])
def test_a_route_that_reads_the_priority_header_gets_its_body_as_sent(path):
    raw = b'{"priority":  -100, "x": 1}'

    async def scenario(s, base, gw, seen):
        async with s.post(f"{base}{path}", data=raw, headers=FLEX) as r:
            assert r.status == 200
        assert (seen[0].raw, seen[0].priority) == (raw, 1)

    _with(scenario, rewrites=PRIORITY)


@pytest.mark.parametrize("path", sorted(BODY_PRIORITY_ROUTES))
def test_a_body_already_at_its_tiers_priority_is_forwarded_as_sent(path):
    raw = b'{"priority":  1, "x": 1}'

    async def scenario(s, base, gw, seen):
        async with s.post(f"{base}{path}", data=raw, headers=FLEX) as r:
            assert r.status == 200
        assert seen[0].raw == raw

    _with(scenario, rewrites=PRIORITY)


@pytest.mark.parametrize("path", sorted(BODY_PRIORITY_ROUTES))
@pytest.mark.parametrize("sent", [True, 1.0, "1"])
def test_a_body_priority_of_another_type_is_rewritten(path, sent):
    async def scenario(s, base, gw, seen):
        await _post(s, base, path, {"priority": sent}, FLEX)
        assert type(seen[0].body["priority"]) is int

    _with(scenario, rewrites=PRIORITY)


def test_without_priority_on_a_body_is_forwarded_byte_for_byte():
    raw = b'{"priority":  -100, "x": 1}'

    async def scenario(s, base, gw, seen):
        async with s.post(f"{base}{CHAT}", data=raw, headers=FLEX) as r:
            assert r.status == 200
        assert seen[0].raw == raw

    _with(scenario)


# Headers the image's vLLM reads that only the gateway may decide: which replica rank
# serves, the session its cache events carry, the load report its answer carries, a
# trace to join, and the SageMaker adapter and session headers.
UNLISTED = ["X-data-parallel-rank", "X-Session-ID", "endpoint-load-metrics-format",
            "traceparent", "X-Amzn-SageMaker-Adapter-Identifier",
            "x-amzn-sagemaker-session-id", "X-Custom"]


@pytest.mark.parametrize("header", UNLISTED)
def test_a_client_header_off_the_list_never_reaches_the_backend(header):
    async def scenario(s, base, gw, seen):
        await _post(s, base, CHAT, {"model": "m"}, {**FLEX, header: "1"})
        assert header.lower() not in {k.lower() for k in seen[0].headers}

    _with(scenario)


def test_the_listed_client_headers_reach_the_backend_as_sent():
    listed = {"Content-Type": "application/json", "Accept": "text/event-stream",
              "anthropic-version": "2023-06-01"}

    async def scenario(s, base, gw, seen):
        async with s.post(f"{base}{MESSAGES}", data=b"{}", headers={**FLEX, **listed}) as r:
            assert r.status == 200
        assert {k: seen[0].headers.get(k) for k in listed} == listed

    _with(scenario)


@pytest.mark.parametrize(("method", "path"), [
    ("POST", "/invocations"), ("POST", "/cohere/v2/chat"), ("POST", "/pooling"),
    ("POST", "/inference/v1/generate"), ("POST", "/scale_elastic_ep"),
    ("POST", "/reset_prefix_cache"), ("GET", "/v1/responses/resp_1"),
    ("GET", "/v1/chat/completions"), ("PUT", "/v1/chat/completions"),
])
def test_a_route_off_the_list_gets_404_and_reaches_no_backend(method, path):
    async def scenario(s, base, gw, seen):
        async with s.request(method, f"{base}{path}", data=b"{}", headers=FLEX) as r:
            assert r.status == 404
            assert "/v1/chat/completions" in (await r.json())["error"]["message"]
        assert seen == []
        assert _counters(gw) == {}   # nothing to meter

    _with(scenario)


def test_an_unreadable_body_on_a_body_priority_route_is_refused_with_400():
    """Its priority could not be set, so it never reaches a backend."""
    async def scenario(s, base, gw, seen):
        async with s.post(f"{base}/generative_scoring", data=b"not json",
                          headers=FLEX) as r:
            assert r.status == 400
        assert seen == []

    _with(scenario, rewrites=PRIORITY)


# ------------------------------------------------------------ path spellings -- #


@pytest.mark.parametrize("path", [
    "/v1/chat/completions/", "/v1/./chat/completions", "/v1/x/../chat/completions",
    "//v1/chat/completions", "/v1//chat/completions", "/v1/%2e/chat/completions",
    "/v1/chat%2F%2Fcompletions", "/v1/chat/completions%2F", "/v1/chat/%2525",
])
def test_another_spelling_of_a_route_gets_404_and_reaches_no_backend(path):
    """The gateway decides on the path it forwards, and forwards only a path no backend
    would normalise into another one."""
    async def scenario(s, base, gw, seen):
        body = json.dumps({"stream": True, "priority": -100}).encode()
        async with s.post(URL(f"{base}{path}", encoded=True), data=body, headers=FLEX) as r:
            assert r.status == 404
        assert seen == []

    _with(scenario, rewrites=PRIORITY)


def test_a_percent_encoded_route_is_forwarded_as_the_route_it_decodes_to():
    """Decoded, it is the canonical path: that is what the backend gets, rewritten and
    asked for its stream usage like any other request to it."""
    async def scenario(s, base, gw, seen):
        body = json.dumps({"stream": True}).encode()
        url = URL(f"{base}/v1/chat/%63ompletions?trace=a%20b", encoded=True)
        async with s.post(url, data=body, headers=FLEX) as r:
            assert r.status == 200
        (got,) = seen
        assert (got.path, got.priority) == (CHAT, 1)
        assert got.body["stream_options"]["include_usage"] is True

    _with(scenario, rewrites=PRIORITY)


def test_a_query_string_reaches_the_backend_as_sent():
    got: list[str] = []

    async def take(request: web.Request) -> web.Response:
        got.append(request.raw_path)
        return web.json_response({})

    async def main() -> None:
        app = web.Application()
        app.add_routes([web.post(CHAT, take)])
        server = TestServer(app)
        await server.start_server()

        async def scenario(s, base, gw, fleet):
            url = URL(f"{base}{CHAT}?a=%20b&c=d%2Fe", encoded=True)
            async with s.post(url, json={}, headers=FLEX) as r:
                assert r.status == 200

        try:
            await _serve(scenario, [], extra=[f"http://127.0.0.1:{server.port}"],
                         key_set=KEY_SET)
        finally:
            await server.close()

    asyncio.run(main())
    assert got == [f"{CHAT}?a=%20b&c=d%2Fe"]


def test_a_backends_redirect_is_relayed_never_followed():
    hits: list[str] = []

    async def redirect(request: web.Request) -> web.Response:
        hits.append(request.path)
        raise web.HTTPTemporaryRedirect("/elsewhere")

    async def elsewhere(request: web.Request) -> web.Response:
        hits.append(request.path)
        return web.json_response({})

    async def main() -> None:
        app = web.Application()
        app.add_routes([web.post(CHAT, redirect), web.post("/elsewhere", elsewhere)])
        server = TestServer(app)
        await server.start_server()

        async def scenario(s, base, gw, fleet):
            async with s.post(f"{base}{CHAT}", json={}, headers=FLEX,
                              allow_redirects=False) as r:
                assert r.status == 307

        try:
            await _serve(scenario, [], extra=[f"http://127.0.0.1:{server.port}"],
                         key_set=KEY_SET)
        finally:
            await server.close()

    asyncio.run(main())
    assert hits == [CHAT]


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


# ------------------------------------------------------------ effort levels -- #

EFFORTS = Rewrites(efforts=("low", "medium", "xhigh"))


@pytest.mark.parametrize(("sent", "forwarded"), [
    ("high", "xhigh"),       # as near to medium: the higher one
    ("max", "xhigh"),
    ("minimal", "low"),
    ("medium", "medium"),    # the model has it
    ("none", "none"),        # no reasoning: never turned into some
    ("extreme", "extreme"),  # no level: the model says so
    (7, 7),
])
@pytest.mark.parametrize(("path", "body"), [
    (CHAT, lambda e: {"reasoning_effort": e}),
    ("/v1/responses", lambda e: {"reasoning": {"effort": e, "summary": "auto"}}),
    (MESSAGES, lambda e: {"output_config": {"effort": e, "format": None}}),
])
def test_an_effort_the_model_lacks_becomes_the_nearest_it_has(path, body, sent, forwarded):
    async def scenario(s, base, gw, seen):
        assert await _post(s, base, path, {"model": "m", **body(sent)}, STANDARD) == 200
        assert seen[0].body == {"model": "m", **body(forwarded)}

    _with(scenario, rewrites=EFFORTS)


@pytest.mark.parametrize(("path", "body", "rewrites"), [
    (CHAT, {"reasoning_effort": "high"}, Rewrites()),            # levels not known
    (CHAT, {"messages": []}, EFFORTS),                           # none asked for
    (MESSAGES, {"output_config": "high"}, EFFORTS),              # not an object
    ("/v1/completions", {"reasoning_effort": "high"}, EFFORTS),  # takes no effort
])
def test_a_request_with_no_effort_to_change_goes_as_it_came(path, body, rewrites):
    async def scenario(s, base, gw, seen):
        assert await _post(s, base, path, body, STANDARD) == 200
        assert seen[0].raw == json.dumps(body).encode()

    _with(scenario, rewrites=rewrites)


# ------------------------------------------------------- sampling settings -- #

# A maker's values: every setting a request may leave out.
MAKER = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "max_tokens": 1024}
SAMPLING = Rewrites(sampling=MAKER)


@pytest.mark.parametrize(("sent", "forwarded"), [
    ({}, MAKER),
    ({"temperature": 0, "top_k": 5}, {**MAKER, "temperature": 0, "top_k": 5}),
    ({"temperature": None}, MAKER),   # null is left out, as vLLM reads it
    ({"max_completion_tokens": 9}, {**MAKER, "max_tokens": None, "max_completion_tokens": 9}),
])
def test_a_chat_request_gets_the_settings_it_leaves_out(sent, forwarded):
    async def scenario(s, base, gw, seen):
        assert await _post(s, base, CHAT, {"model": "m", **sent}, STANDARD) == 200
        assert seen[0].body == {"model": "m", **{k: v for k, v in forwarded.items()
                                                  if v is not None}}

    _with(scenario, rewrites=SAMPLING)


@pytest.mark.parametrize(("sent", "max_tokens"), [
    ({}, 16),                      # vLLM's own for this route
    ({"max_tokens": None}, 1024),  # unset: the maker's, as vLLM reads it
    ({"max_tokens": 3}, 3),
])
def test_a_text_completion_gets_vllms_max_tokens_for_its_route(sent, max_tokens):
    async def scenario(s, base, gw, seen):
        assert await _post(s, base, "/v1/completions", {"prompt": "a", **sent}, STANDARD) == 200
        assert seen[0].body == {"prompt": "a", **MAKER, "max_tokens": max_tokens}

    _with(scenario, rewrites=SAMPLING)


@pytest.mark.parametrize(("path", "rewrites"), [
    (MESSAGES, SAMPLING),   # names its settings apart
    ("/v1/responses", SAMPLING),
    (CHAT, Rewrites()),     # no settings read
])
def test_a_request_with_no_settings_to_fill_goes_as_it_came(path, rewrites):
    async def scenario(s, base, gw, seen):
        assert await _post(s, base, path, {"model": "m"}, STANDARD) == 200
        assert seen[0].raw == b'{"model": "m"}'

    _with(scenario, rewrites=rewrites)


@pytest.mark.parametrize(("config", "values"), [
    ({}, VLLM_SAMPLING),
    ({"temperature": 0.7, "top_p": 0.8, "top_k": 20, "max_new_tokens": 2048,
      "repetition_penalty": 1.05, "do_sample": True, "eos_token_id": [1, 2]},
     {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "max_tokens": 2048,
      "repetition_penalty": 1.05}),
    ({"temperature": "hot", "top_k": True, "top_p": None, "min_p": float("nan")},
     VLLM_SAMPLING),   # not a number: vLLM's own stands
])
def test_the_settings_are_vllms_with_the_makers_over_them(config, values):
    assert sampling_from(config) == values


def test_a_generation_config_that_is_no_object_is_refused():
    with pytest.raises(ValueError, match="not a JSON object"):
        sampling_from([1])


def test_the_settings_are_read_from_the_models_directory(tmp_path):
    (tmp_path / "generation_config.json").write_text('{"temperature": 0.6}')
    assert read_sampling({MODEL_ENV: str(tmp_path)}) == {**VLLM_SAMPLING, "temperature": 0.6}
    assert launch_from(TARGETS, {MODEL_ENV: str(tmp_path)}).gateway.rewrites.sampling == {
        **VLLM_SAMPLING, "temperature": 0.6}


def test_a_model_without_a_generation_config_gets_vllms_settings(tmp_path):
    assert read_sampling({MODEL_ENV: str(tmp_path)}) == VLLM_SAMPLING


@pytest.fixture
def hub():
    """The Hub client the engine image has; these tests replace its download."""
    return pytest.importorskip("huggingface_hub")


def test_a_hub_model_is_read_at_its_revision(hub, tmp_path, monkeypatch):
    asked: list[tuple] = []

    def download(repo, filename, *, revision):
        asked.append((repo, filename, revision))
        (tmp_path / filename).write_text('{"top_k": 20}')
        return str(tmp_path / filename)

    monkeypatch.setattr(hub, "hf_hub_download", download)
    env = {MODEL_ENV: "org/model", REVISION_ENV: "abc123"}
    assert read_sampling(env) == {**VLLM_SAMPLING, "top_k": 20}
    assert asked == [("org/model", "generation_config.json", "abc123")]


def test_a_hub_model_without_a_generation_config_gets_vllms_settings(hub, monkeypatch):
    def download(repo, filename, *, revision):
        raise missing.__new__(missing)   # the Hub's 404, without the response it reads

    missing = pytest.importorskip("huggingface_hub.errors").RemoteEntryNotFoundError

    monkeypatch.setattr(hub, "hf_hub_download", download)
    assert read_sampling({MODEL_ENV: "org/model"}) == VLLM_SAMPLING


@pytest.mark.parametrize("fault", [OSError("the Hub is unreachable"), None])
def test_a_generation_config_that_cannot_be_read_fills_nothing(fault, hub, tmp_path,
                                                               monkeypatch, caplog):
    """Unreachable, or not JSON: no settings, rather than ones the replicas do not use."""
    (tmp_path / "generation_config.json").write_text("{not json")

    def download(repo, filename, *, revision):
        if fault is not None:
            raise fault
        return str(tmp_path / filename)

    monkeypatch.setattr(hub, "hf_hub_download", download)
    with caplog.at_level(logging.WARNING):
        assert read_sampling({MODEL_ENV: "org/model"}) == {}
    assert "org/model" in caplog.text


def test_without_a_model_no_settings_are_read():
    assert read_sampling({}) == {}


# --------------------------------------------------------- the key's header -- #


@pytest.mark.parametrize(("headers", "tier"), [
    ({"x-api-key": "kf"}, -1),
    ({"X-Api-Key": "kx", "Authorization": "Bearer kf"}, -1),   # the bearer counts
    ({"X-Api-Key": "kf", "Authorization": "Basic a2Y6"}, -1),  # no bearer in there
])
def test_a_key_may_come_in_the_x_api_key_header(headers, tier):
    async def scenario(s, base, gw, seen):
        assert await _post(s, base, MESSAGES, {}, headers) == 200
        assert seen[0].priority == tier
        assert "X-Api-Key" not in seen[0].headers

    _with(scenario, rewrites=PRIORITY)


@pytest.mark.parametrize("headers", [
    {"X-Api-Key": "nope"},
    {"X-Api-Key": ""},
    {"X-Api-Key": "kf", "Authorization": "Bearer nope"},
    {"X-Api-Key": ADMIN["Authorization"].removeprefix("Bearer ")},   # a bearer only
])
def test_a_wrong_key_in_either_header_is_refused(headers):
    async def scenario(s, base, gw, seen):
        assert await _post(s, base, MESSAGES, {}, headers) == 401
        assert not seen

    _with(scenario)


# ---------------------------------------------------------- the settings -- #


def test_the_command_line_reads_the_rewrites_from_the_environment():
    env = {PRIORITY_ENV: "on", ADAPTERS_ENV: '["support-bot", "legal-bot"]',
           EFFORTS_ENV: '["low", "high"]'}
    assert launch_from(TARGETS, env).gateway.rewrites == Rewrites(
        priority=True, adapters=frozenset({"support-bot", "legal-bot"}),
        efforts=("low", "high"))
    assert launch_from(TARGETS, {}).gateway.rewrites == Rewrites()


@pytest.mark.parametrize(("name", "value"), [
    (PRIORITY_ENV, "yes"),
    (ADAPTERS_ENV, "support-bot"),
    (ADAPTERS_ENV, '{"support-bot": 1}'),
    (ADAPTERS_ENV, '["support-bot", ""]'),
    (ADAPTERS_ENV, '["support-bot", 2]'),
    (EFFORTS_ENV, "high"),
    (EFFORTS_ENV, '["low", "extreme"]'),
])
def test_a_setting_that_does_not_read_exits_2_naming_it(name, value, capsys):
    with pytest.raises(SystemExit) as exit_:
        launch_from(TARGETS, {name: value})
    assert exit_.value.code == 2
    assert name in capsys.readouterr().err


def test_an_empty_setting_means_off():
    assert rewrites_from({PRIORITY_ENV: "", ADAPTERS_ENV: "", EFFORTS_ENV: ""}) == Rewrites()
