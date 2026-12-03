# Copyright (c) Panocular AI.
#
# UpstreamKeyGuard: the upstream key on every route of a replica's server, driven
# with raw ASGI calls (no server, no network).

from __future__ import annotations

import asyncio

import pytest

from panoengine.serve.upstream_guard import UpstreamKeyGuard

KEY = "internal-key"


def _call(scope: dict) -> tuple[list[dict], list[str]]:
    """(what the guard sent, the scope types the wrapped app was called with)."""
    called: list[str] = []
    sent: list[dict] = []

    async def app(scope, receive, send):
        called.append(scope["type"])
        if scope["type"] == "http":
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok"})

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    asyncio.run(UpstreamKeyGuard(app)(scope, receive, send))
    return sent, called


def _http(method: str, path: str, auth: str | None = None) -> dict:
    headers = [(b"host", b"replica")]
    if auth is not None:
        headers.append((b"authorization", auth.encode()))
    return {"type": "http", "method": method, "path": path, "headers": headers}


@pytest.mark.parametrize(("method", "path", "auth", "status"), [
    ("GET", "/health", None, 200),               # the gateway's probe
    ("GET", "/metrics", None, 200),              # read-only, generate nothing
    ("GET", "/version", None, 200),
    ("GET", "/v1/models", None, 401),
    ("POST", "/invocations", None, 401),
    ("GET", "/invocations", None, 401),
    ("POST", "/health", None, 401),               # only their GETs are open
    ("POST", "/metrics", None, 401),
    ("POST", "/invocations", "Bearer wrong", 401),
    ("POST", "/invocations", KEY, 401),           # the scheme is part of it
    ("POST", "/invocations", f"Bearer {KEY}", 200),
])
def test_every_route_but_the_read_only_gets_needs_the_upstream_key(
        monkeypatch, method, path, auth, status):
    monkeypatch.setenv("VLLM_API_KEY", KEY)
    sent, called = _call(_http(method, path, auth))
    assert sent[0]["status"] == status
    assert called == (["http"] if status == 200 else [])


def test_a_refusal_is_a_small_json_body(monkeypatch):
    monkeypatch.setenv("VLLM_API_KEY", KEY)
    sent, _ = _call(_http("POST", "/invocations"))
    assert (b"content-type", b"application/json") in sent[0]["headers"]
    assert sent[1]["body"] == b'{"error": "invalid or missing API key"}'


def test_without_a_key_everything_passes(monkeypatch):
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    sent, called = _call(_http("POST", "/invocations"))
    assert (sent[0]["status"], called) == (200, ["http"])


def test_lifespan_passes(monkeypatch):
    monkeypatch.setenv("VLLM_API_KEY", KEY)
    assert _call({"type": "lifespan"})[1] == ["lifespan"]


@pytest.mark.parametrize(("auth", "passes"), [(None, False), (f"Bearer {KEY}", True)])
def test_a_websocket_needs_the_key_too(monkeypatch, auth, passes):
    monkeypatch.setenv("VLLM_API_KEY", KEY)
    scope = {**_http("GET", "/v1/realtime", auth), "type": "websocket"}
    sent, called = _call(scope)
    assert called == (["websocket"] if passes else [])
    if not passes:
        assert sent == [{"type": "websocket.close", "code": 1008}]
