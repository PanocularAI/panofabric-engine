# Copyright (c) Panocular AI.
#
# Gateway auth by key digest, the admin routes, and usage metering — against a fake
# OpenAI backend over real sockets. Needs only aiohttp (no torch), unlike
# test_serve.py.

from __future__ import annotations

import asyncio
import json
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
from panoengine.serve.metering import SseUsageFilter, ask_for_stream_usage

ADMIN = {"Authorization": "Bearer adm"}
USAGE = {"prompt_tokens": 7, "completion_tokens": 3,
         "prompt_tokens_details": {"cached_tokens": 4}}


def _key_set(*keys: tuple[str, str], expires_at: float | None = None,
             set_hash: str = "h1") -> dict:
    return {"set_hash": set_hash,
            "keys": [{"key_id": kid, "sha256": key_digest(raw), "expires_at": expires_at}
                     for kid, raw in keys]}


def _openai_backend(seen: list[dict]) -> web.Application:
    """A fake vLLM: JSON completions with usage; SSE when `stream`, with the usage
    event only when the request asked for it."""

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
        for tok in ("h", "i"):
            event = {"choices": [{"delta": {"content": tok}}], "usage": None}
            await resp.write(f"data: {json.dumps(event)}\n\n".encode())
        if (body.get("stream_options") or {}).get("include_usage"):
            await resp.write(f"data: {json.dumps({'choices': [], 'usage': USAGE})}\n\n".encode())
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp

    app = web.Application()
    app.add_routes([web.get("/health", health), web.get("/v1/models", models),
                    web.post("/v1/chat/completions", chat)])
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
        server = TestServer(gw.app())
        await server.start_server()
        try:
            async with aiohttp.ClientSession() as s:
                await scenario(s, f"http://127.0.0.1:{server.port}", gw, seen)
        finally:
            await server.close()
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


@pytest.mark.parametrize("route", ["/gateway/keys", "/gateway/usage", "/gateway/health"])
def test_admin_routes_refuse_a_client_key(route):
    async def scenario(s, base, gw, seen):
        method = s.put if route == "/gateway/keys" else s.get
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


def test_stream_usage_is_metered_without_the_client_seeing_the_extra_event():
    async def scenario(s, base, gw, seen):
        status, text = await _chat(s, base, "k1", stream=True)
        assert status == 200
        assert seen[-1]["stream_options"] == {"include_usage": True}  # asked for it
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
    sse = SseUsageFilter(strip=True)
    out = sse.feed(b'data: {"choices": [{"delta": {"content": "x"}}]}\n\n')
    assert out.startswith(b"data:") and sse.usage is None


def test_sse_filter_handles_an_event_split_across_chunks():
    sse = SseUsageFilter(strip=True)
    event = f"data: {json.dumps({'choices': [], 'usage': USAGE})}\n\n".encode()
    assert sse.feed(event[:10]) == b""
    assert sse.feed(event[10:]) == b""  # usage-only event dropped
    assert sse.usage == USAGE


@pytest.mark.parametrize(
    ("body", "strip"),
    [
        (b'{"stream": false}', False),
        (b'{"stream": true, "stream_options": {"include_usage": true}}', False),
        (b"not json", False),
        (b'{"stream": true}', True),
    ],
)
def test_ask_for_stream_usage_only_rewrites_streams_that_did_not_ask(body, strip):
    out, stripped = ask_for_stream_usage(body)
    assert stripped is strip
    assert (out != body) is strip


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
