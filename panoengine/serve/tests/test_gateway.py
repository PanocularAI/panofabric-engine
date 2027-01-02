# Copyright (c) Panocular AI.
#
# Gateway auth by key digest, the admin routes, and usage metering — against a fake
# OpenAI backend over real sockets. Needs only aiohttp (no torch), unlike
# test_serve.py.

from __future__ import annotations

import asyncio
import json
import resource
import time
from collections.abc import Awaitable, Callable

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from panoengine.serve.gateway import (
    ADMIN_KEY_ID,
    GATEWAY_VERSION,
    Gateway,
    key_digest,
    upstream_key_middleware,
)
from panoengine.serve.gateway.app import app_runner
from panoengine.serve.gateway.cli import raise_open_files_limit
from panoengine.serve.metering import (
    Counts,
    SseUsageFilter,
    Strip,
    UsageMeter,
    ask_for_stream_usage,
)

ADMIN = {"Authorization": "Bearer adm"}
USAGE = {"prompt_tokens": 7, "completion_tokens": 3,
         "prompt_tokens_details": {"cached_tokens": 4}}
CHUNK = "chat.completion.chunk"


def _usage_chunk() -> dict:
    return {"object": CHUNK, "choices": [], "usage": USAGE}


def _key_set(*keys: tuple[str, str], expires_at: float | None = None,
             set_hash: str = "h1") -> dict:
    return {"set_hash": set_hash,
            "keys": [{"key_id": kid, "sha256": key_digest(raw), "expires_at": expires_at}
                     for kid, raw in keys]}


def _openai_backend(seen: list[dict]) -> web.Application:
    """A fake vLLM: JSON completions with usage; SSE when `stream`, with the usage
    event only when the request asked for it. `die` drops the connection after the
    first event; `slow` streams many events, slowly."""

    async def health(request):
        return web.Response(status=200)

    async def models(request):
        return web.json_response({"object": "list", "data": [{"id": "served"}]})

    async def chat(request):
        body = await request.json()
        seen.append(body)
        if not body.get("stream"):
            return web.json_response({"choices": [{"message": {"content": "hi"}}],
                                      "usage": USAGE})
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        for tok in ("h", "i") * (50 if body.get("slow") else 1):
            event = {"object": CHUNK, "choices": [{"delta": {"content": tok}}],
                     "usage": None}
            await resp.write(f"data: {json.dumps(event)}\n\n".encode())
            if body.get("die"):
                request.transport.abort()
                return resp
            if body.get("slow"):
                await asyncio.sleep(0.02)
        if (body.get("stream_options") or {}).get("include_usage"):
            await resp.write(f"data: {json.dumps(_usage_chunk())}\n\n".encode())
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp

    async def messages(request):
        """An Anthropic-style stream that dies right after message_start."""
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        start = {"type": "message_start",
                 "message": {"usage": {"input_tokens": 25, "output_tokens": 1}}}
        await resp.write(f"event: message_start\ndata: {json.dumps(start)}\n\n".encode())
        request.transport.abort()
        return resp

    async def plain(request):
        return web.Response(text=json.dumps({"usage": USAGE}), content_type="text/plain")

    app = web.Application()
    app.add_routes([web.get("/health", health), web.get("/v1/models", models),
                    web.post("/v1/chat/completions", chat), web.post("/tokenize", plain),
                    web.post("/v1/messages", messages)])
    return app


Scenario = Callable[[aiohttp.ClientSession, str, Gateway, list[dict]], Awaitable[None]]


def _run(scenario: Scenario, **gateway_kw) -> None:
    async def main() -> None:
        seen: list[dict] = []
        backend = TestServer(_openai_backend(seen))
        await backend.start_server()
        target = f"http://127.0.0.1:{backend.port}"
        gw = Gateway([target], admin_token="adm", served_name="served", **gateway_kw)
        gw.healthy[target] = True
        runner = app_runner(gw)   # served as main() serves it
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        try:
            async with aiohttp.ClientSession() as s:
                await scenario(s, f"http://127.0.0.1:{runner.addresses[0][1]}", gw, seen)
        finally:
            await runner.cleanup()
            await backend.close()

    asyncio.run(main())


async def _chat(s: aiohttp.ClientSession, base: str, key: str, **body) -> tuple[int, str]:
    async with s.post(f"{base}/v1/chat/completions", json={"model": "served", **body},
                      headers={"Authorization": f"Bearer {key}"}) as r:
        return r.status, await r.text()


# ------------------------------------------------------------------ auth -- #


def test_pushed_key_works_and_a_new_push_revokes_it():
    async def scenario(s, base, gw, seen):
        assert (await _chat(s, base, "k1"))[0] == 401
        async with s.put(f"{base}/gateway/keys", json=_key_set(("ik_1", "k1")),
                         headers=ADMIN) as r:
            assert r.status == 200 and (await r.json())["set_hash"] == "h1"
        assert (await _chat(s, base, "k1"))[0] == 200
        async with s.put(f"{base}/gateway/keys", json=_key_set(set_hash="h2"),
                         headers=ADMIN) as r:
            assert r.status == 200
        assert (await _chat(s, base, "k1"))[0] == 401

    _run(scenario, auth_required=True)


def test_auth_required_with_no_keys_rejects_everything():
    """A gateway that must enforce keys but holds none serves nobody, never everybody."""
    async def scenario(s, base, gw, seen):
        assert (await _chat(s, base, "anything"))[0] == 401
        assert (await _chat(s, base, ""))[0] == 401

    _run(scenario, auth_required=True)


def test_seeded_key_set_works_before_any_push():
    async def scenario(s, base, gw, seen):
        assert (await _chat(s, base, "k1"))[0] == 200

    _run(scenario, auth_required=True, key_set=_key_set(("ik_1", "k1")))


def test_expired_key_is_rejected():
    async def scenario(s, base, gw, seen):
        assert (await _chat(s, base, "old"))[0] == 401

    _run(scenario, auth_required=True,
         key_set=_key_set(("ik_old", "old"), expires_at=time.time() - 1))


def test_legacy_plaintext_keys_still_work():
    async def scenario(s, base, gw, seen):
        assert (await _chat(s, base, "sk-legacy"))[0] == 200
        assert (await _chat(s, base, "nope"))[0] == 401

    _run(scenario, api_keys=["sk-legacy"])


def test_legacy_keys_survive_the_seeded_set_and_pushes():
    async def scenario(s, base, gw, seen):
        assert (await _chat(s, base, "sk-legacy"))[0] == 200
        async with s.put(f"{base}/gateway/keys", json=_key_set(set_hash="h2"),
                         headers=ADMIN) as r:
            assert r.status == 200
        assert (await _chat(s, base, "sk-legacy"))[0] == 200

    _run(scenario, api_keys=["sk-legacy"], key_set=_key_set(("ik_1", "k1")))


def test_gateway_that_never_held_a_key_serves_open():
    async def scenario(s, base, gw, seen):
        assert (await _chat(s, base, ""))[0] == 200

    _run(scenario)


@pytest.mark.parametrize("seeded", [True, False])
def test_revoking_the_last_key_does_not_open_the_gateway(seeded):
    """Without --auth-required, an empty set once meant 'serve open'."""
    async def scenario(s, base, gw, seen):
        for keys in ([] if seeded else [("ik_1", "k1")], []):
            async with s.put(f"{base}/gateway/keys", json=_key_set(*keys),
                             headers=ADMIN) as r:
                assert r.status == 200
        assert (await _chat(s, base, ""))[0] == 401

    _run(scenario, key_set=_key_set(("ik_1", "k1")) if seeded else None)


@pytest.mark.parametrize("route", ["/gateway/keys", "/gateway/usage", "/gateway/health",
                                   "/gateway/probe"])
def test_admin_routes_refuse_a_client_key(route):
    async def scenario(s, base, gw, seen):
        method = {"/gateway/keys": s.put, "/gateway/probe": s.post}.get(route, s.get)
        kwargs = {"json": _key_set()} if route == "/gateway/keys" else {}
        async with method(f"{base}{route}", headers={"Authorization": "Bearer k1"},
                          **kwargs) as r:
            assert r.status == 401

    _run(scenario, auth_required=True, key_set=_key_set(("ik_1", "k1")))


def test_malformed_key_push_keeps_the_current_keys():
    async def scenario(s, base, gw, seen):
        async with s.put(f"{base}/gateway/keys", json={"keys": [{"sha256": "short"}]},
                         headers=ADMIN) as r:
            assert r.status == 400
        assert (await _chat(s, base, "k1"))[0] == 200

    _run(scenario, auth_required=True, key_set=_key_set(("ik_1", "k1")))


def test_public_health_gives_no_backend_detail_and_admin_health_reports_version():
    async def scenario(s, base, gw, seen):
        async with s.get(f"{base}/health") as r:
            assert r.status == 200 and await r.json() == {"healthy_targets": 1}
        async with s.get(f"{base}/gateway/health", headers=ADMIN) as r:
            body = await r.json()
            assert body["version"] == GATEWAY_VERSION
            assert body["key_set_hash"] == "h1"

    _run(scenario, auth_required=True, key_set=_key_set(("ik_1", "k1")))



def test_admin_health_names_the_gateways_capabilities():
    """The control plane requires the capabilities a run uses before it announces the
    endpoint: this list is that contract."""
    async def scenario(s, base, gw, seen):
        async with s.get(f"{base}/gateway/health", headers=ADMIN) as r:
            body = await r.json()
        assert body["version"] == 7
        assert body["capabilities"] == ["keys-digest", "usage", "draining", "rate-limit",
                                        "request-id", "upstream-guard", "budget-block",
                                        "latency", "cost", "cached-usage", "priority-tiers",
                                        "adapter-metering", "tls", "splice-tools",
                                        "chat-templates", "answer-checks", "probe",
                                        "gpu-health", "lone-gpu-fault",
                                        "goodput",
                                        "target-weights",
                                        "target-caps", "away-replicas",
                                        "pooling",
                                        "session-count",
                                        "trace-capture", "samples", "request-list", "key-networks",
                                        "decisions",
                                        "key-models",
                                        "upstream-key-switch",
                                        "key-limits", "sleep", "names", "name-rules", "name-judge",
                                        "prefix-routing"]

    _run(scenario)


# ----------------------------------------------------------------- usage -- #


async def _usage(s: aiohttp.ClientSession, base: str) -> dict:
    async with s.get(f"{base}/gateway/usage", headers=ADMIN) as r:
        snap = await r.json()
    return {(c["key_id"], c["model"]): c for c in snap["counters"]}


def test_non_streaming_usage_is_metered_per_key_under_the_served_name():
    async def scenario(s, base, gw, seen):
        assert (await _chat(s, base, "k1"))[0] == 200
        row = (await _usage(s, base))[("ik_1", "served")]
        assert (row["requests"], row["input_tokens"], row["output_tokens"],
                row["cached_tokens"]) == (1, 7, 3, 4)

    _run(scenario, auth_required=True, key_set=_key_set(("ik_1", "k1")))


def test_usage_counts_each_keys_distinct_sessions():
    """X-Session-ID, else a coding agent's session header, with agent sessions off;
    a request naming none counts none."""
    async def send(s, base, key, headers):
        async with s.post(f"{base}/v1/chat/completions", json={"model": "served"},
                          headers={"Authorization": f"Bearer {key}", **headers}) as r:
            assert r.status == 200

    async def scenario(s, base, gw, seen):
        for key, headers in [
            ("k1", {"X-Session-ID": "a"}), ("k1", {"x-session-id": "a"}),
            ("k1", {"X-Session-ID": "b"}), ("k1", {}),
            ("k1", {"X-Claude-Code-Session-Id": "c"}),
            ("k1", {"X-Claude-Code-Session-Id": "c", "X-Claude-Code-Agent-Id": "sub"}),
            ("k2", {"X-Session-ID": "a"}),
        ]:
            await send(s, base, key, headers)
        rows = await _usage(s, base)
        assert rows[("ik_1", "served")]["requests"] == 6
        assert rows[("ik_1", "served")]["sessions"] == 4   # a, b, c and c's subagent
        assert rows[("ik_2", "served")]["sessions"] == 1

    _run(scenario, auth_required=True, key_set=_key_set(("ik_1", "k1"), ("ik_2", "k2")))


def test_the_meter_forgets_the_least_recently_seen_session_past_its_bound():
    meter = UsageMeter(max_sessions=2)
    for session in ["a", "b", "a", "c"]:   # a seen again: b is the oldest
        meter.saw_session("k", "m", session)
    assert meter.counts("k", "m").sessions == 3
    meter.saw_session("k", "m", "a")   # remembered
    meter.saw_session("k", "m", "b")   # forgotten: counted again
    assert meter.counts("k", "m").sessions == 4
    meter.saw_session("k", "other", "b")   # another model's row
    assert meter.counts("k", "other").sessions == 1


def test_stream_usage_is_metered_without_the_client_seeing_the_extra_event():
    async def scenario(s, base, gw, seen):
        status, text = await _chat(s, base, "k1", stream=True)
        assert status == 200
        assert seen[-1]["stream_options"] == {"include_usage": True,   # asked for it
                                              "continuous_usage_stats": True}
        assert '"usage": {' not in text  # ...and dropped it
        assert text.endswith("data: [DONE]\n\n")
        row = (await _usage(s, base))[("ik_1", "served")]
        assert (row["output_tokens"], row["incomplete"]) == (3, 0)

    _run(scenario, auth_required=True, key_set=_key_set(("ik_1", "k1")))


def test_stream_usage_the_client_asked_for_reaches_it():
    async def scenario(s, base, gw, seen):
        _status, text = await _chat(s, base, "k1", stream=True,
                                    stream_options={"include_usage": True})
        assert '"usage": {' in text
        assert (await _usage(s, base))[("ik_1", "served")]["output_tokens"] == 3

    _run(scenario, auth_required=True, key_set=_key_set(("ik_1", "k1")))


def test_non_json_response_is_not_teed_for_usage():
    async def scenario(s, base, gw, seen):
        async with s.post(f"{base}/tokenize", json={},
                          headers={"Authorization": "Bearer k1"}) as r:
            assert r.status == 200
        row = (await _usage(s, base))[("ik_1", "served")]
        assert (row["requests"], row["input_tokens"]) == (1, 0)

    _run(scenario, auth_required=True, key_set=_key_set(("ik_1", "k1")))


def test_backend_dying_mid_stream_counts_as_an_error():
    async def scenario(s, base, gw, seen):
        await _chat(s, base, "k1", stream=True, die=True)
        row = (await _usage(s, base))[("ik_1", "served")]
        assert (row["errors"], row["incomplete"]) == (1, 1)

    _run(scenario, auth_required=True, key_set=_key_set(("ik_1", "k1")))


def test_stream_cut_off_after_partial_usage_is_incomplete():
    async def scenario(s, base, gw, seen):
        async with s.post(f"{base}/v1/messages", json={"stream": True},
                          headers={"Authorization": "Bearer k1"}) as r:
            await r.read()
        row = (await _usage(s, base))[("ik_1", "served")]
        assert (row["incomplete"], row["input_tokens"]) == (1, 0)

    _run(scenario, auth_required=True, key_set=_key_set(("ik_1", "k1")))


def test_client_hanging_up_mid_stream_is_no_backend_error():
    async def scenario(s, base, gw, seen):
        async with s.post(f"{base}/v1/chat/completions",
                          json={"model": "served", "stream": True, "slow": True},
                          headers={"Authorization": "Bearer k1"}) as r:
            await r.content.readany()
            r.close()
        deadline = time.monotonic() + 5
        while any(gw.inflight.values()) and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        assert all(gw.healthy.values())
        assert (await _usage(s, base))[("ik_1", "served")]["errors"] == 0

    _run(scenario, auth_required=True, key_set=_key_set(("ik_1", "k1")))


def test_admin_reads_are_not_metered():
    """The dashboard polls /v1/models and /metrics with the admin token every few
    seconds; counting those would drown the endpoint's real traffic."""
    async def scenario(s, base, gw, seen):
        async with s.get(f"{base}/v1/models", headers=ADMIN) as r:
            assert r.status == 200
        assert (ADMIN_KEY_ID, "served") not in await _usage(s, base)

    _run(scenario, auth_required=True, key_set=_key_set(("ik_1", "k1")))


def test_usage_snapshot_is_cumulative_with_a_stable_instance():
    async def scenario(s, base, gw, seen):
        await _chat(s, base, "k1")
        async with s.get(f"{base}/gateway/usage", headers=ADMIN) as r:
            first = await r.json()
        await _chat(s, base, "k1")
        async with s.get(f"{base}/gateway/usage", headers=ADMIN) as r:
            second = await r.json()
        assert first["instance"] == second["instance"]
        assert second["counters"][0]["requests"] == 2

    _run(scenario, auth_required=True, key_set=_key_set(("ik_1", "k1")))


# ----------------------------------------------------- metering helpers -- #


def test_stream_ending_without_usage_is_incomplete():
    sse = SseUsageFilter(strip=Strip.FINAL)
    out = sse.feed(b'data: {"choices": [{"delta": {"content": "x"}}]}\n\n')
    assert out.startswith(b"data:") and sse.usage is None


def test_sse_filter_handles_an_event_split_across_chunks():
    sse = SseUsageFilter(strip=Strip.FINAL)
    event = f"data: {json.dumps(_usage_chunk())}\n\n".encode()
    assert sse.feed(event[:10]) == b""
    assert sse.feed(event[10:]) == b""  # usage-only event dropped
    assert sse.usage == USAGE


def test_sse_filter_splits_crlf_framed_events():
    sse = SseUsageFilter(strip=Strip.FINAL)
    first = b'data: {"choices": [{"delta": {"content": "x"}}]}\r\n\r\n'
    usage = f"data: {json.dumps(_usage_chunk())}\r\n\r\n".encode()
    assert sse.feed(first + usage) == first
    assert sse.usage == USAGE


def test_sse_filter_gives_up_on_an_event_past_the_cap():
    sse = SseUsageFilter(strip=Strip.FINAL)
    sse.feed(f"data: {json.dumps(_usage_chunk())}\n\n".encode())
    blob = b"data: " + b"x" * (1024 * 1024)
    assert sse.feed(blob) == blob
    assert sse.usage is None  # counted incomplete


def test_sse_filter_never_drops_a_non_openai_usage_event():
    sse = SseUsageFilter(strip=Strip.FINAL)
    event = (b'event: message_delta\ndata: {"type": "message_delta", "delta": {},'
             b' "usage": {"output_tokens": 15}}\n\n')
    assert sse.feed(event) == event


@pytest.mark.parametrize(
    "events",
    [
        # Anthropic: cumulative counts in message_start, then message_delta
        [{"type": "message_start",
          "message": {"usage": {"input_tokens": 25, "output_tokens": 1}}},
         {"type": "message_delta",
          "usage": {"input_tokens": None, "output_tokens": 15}}],
        # Responses API: the whole record in response.completed
        [{"type": "response.completed",
          "response": {"usage": {"input_tokens": 25, "output_tokens": 15}}}],
    ],
)
def test_sse_filter_merges_one_streams_usage_events(events):
    sse = SseUsageFilter(strip=Strip.FINAL)
    for event in events:
        sse.feed(f"data: {json.dumps(event)}\n\n".encode())
    counts = Counts()
    counts.add_usage(sse.usage)
    assert (counts.input_tokens, counts.output_tokens) == (25, 15)


def test_add_usage_reads_input_output_token_names():
    counts = Counts()
    counts.add_usage({"input_tokens": 7, "output_tokens": 3,
                      "input_tokens_details": {"cached_tokens": 4}})
    assert (counts.input_tokens, counts.output_tokens, counts.cached_tokens) == (7, 3, 4)


@pytest.mark.parametrize(
    ("path", "body", "strip"),
    [
        ("/v1/chat/completions", b'{"stream": false}', Strip.NONE),
        ("/v1/chat/completions",
         b'{"stream": true, "stream_options": {"include_usage": true}}', Strip.RUNNING),
        ("/v1/chat/completions", b'{"stream": true, "stream_options": '
         b'{"include_usage": true, "continuous_usage_stats": true}}', Strip.NONE),
        ("/v1/chat/completions", b"[1]", Strip.NONE),
        ("/v1/chat/completions", b'{"stream": true}', Strip.FINAL | Strip.RUNNING),
        ("/v1/completions", b'{"stream": true}', Strip.FINAL | Strip.RUNNING),
        ("/v1/messages", b'{"stream": true}', Strip.NONE),
        ("/v1/responses", b'{"stream": true}', Strip.NONE),
    ],
)
def test_ask_for_stream_usage_only_rewrites_openai_streams_that_did_not_ask(
        path, body, strip):
    out, stripped = ask_for_stream_usage(path, json.loads(body), body)
    assert stripped == strip
    assert (out != body) is bool(strip)


# ------------------------------------------- backend behind the gateway -- #


@pytest.mark.parametrize(
    ("path", "auth", "status"),
    [
        ("/v1/models", "", 401),
        ("/v1/models", "Bearer wrong", 401),
        ("/v1/models", "Bearer up-key", 200),
        ("/health", "", 200),  # readiness probes carry no key
    ],
)
def test_upstream_key_middleware_guards_only_v1(path, auth, status):
    """The splice's stage 0 binds a public port: /v1/* must answer only the gateway."""

    async def main() -> None:
        app = web.Application(middlewares=[upstream_key_middleware("up-key")])
        app.add_routes([web.get("/v1/models", lambda r: web.json_response({})),
                        web.get("/health", lambda r: web.Response(text="ok"))])
        server = TestServer(app)
        await server.start_server()
        try:
            async with aiohttp.ClientSession() as s, s.get(
                f"http://127.0.0.1:{server.port}{path}",
                headers={"Authorization": auth} if auth else {},
            ) as r:
                assert r.status == status
        finally:
            await server.close()

    asyncio.run(main())


def test_the_gateway_may_open_as_many_files_as_its_hard_limit_allows():
    """Two sockets per request in flight: a soft limit of 1024 would fail requests with
    502 at about 500 in flight."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (min(1024, hard), hard))
    try:
        raise_open_files_limit()
        assert resource.getrlimit(resource.RLIMIT_NOFILE) == (hard, hard)
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


@pytest.mark.parametrize("error", [ValueError("hard limit is RLIM_INFINITY"),
                                   OSError("not permitted")])
def test_a_host_that_refuses_a_higher_open_file_limit_still_starts_the_gateway(error, caplog):
    """macOS refuses RLIM_INFINITY as a soft limit (ValueError), a sandbox any change
    (OSError): the gateway serves on at the limit it has, and says so."""
    def refuse(resource_id: int, limits: tuple[int, int]) -> None:
        raise error

    raise_open_files_limit(setrlimit=refuse, getrlimit=lambda _: (1024, 4096))
    assert "open-file limit" in caplog.text
