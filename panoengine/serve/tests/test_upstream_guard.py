# Copyright (c) Panocular AI.
#
# UpstreamKeyGuard: the upstream key on every route of a replica's server, and
# switching it, driven with raw ASGI calls (no server, no network).

from __future__ import annotations

import asyncio
import json
import logging

import pytest

from panoengine.serve.upstream_guard import SWITCH_PATH, UpstreamKeyGuard

KEY = "internal-key"   # the launch key: what vLLM itself checks
NEW = "next-upstream-key-" + "0123456789" * 3   # 48 characters
DENIED = b'{"error": "invalid or missing API key"}'


class Replica:
    """A guard over an app that answers 200 and keeps the scope of each call."""

    def __init__(self) -> None:
        self.scopes: list[dict] = []

        async def app(scope, receive, send):
            self.scopes.append(scope)
            if scope["type"] == "http":
                await send({"type": "http.response.start", "status": 200, "headers": []})
                await send({"type": "http.response.body", "body": b"ok"})

        self.guard = UpstreamKeyGuard(app)

    def call(self, scope: dict, body: bytes | list[bytes] = b"") -> list[dict]:
        """What the guard sent for one request with `body` (a list: in those pieces)."""
        sent: list[dict] = []
        pieces = list(body) if isinstance(body, list) else [body]

        async def receive():
            return {"type": "http.request", "body": pieces.pop(0), "more_body": bool(pieces)}

        async def send(message):
            sent.append(message)

        asyncio.run(self.guard(scope, receive, send))
        return sent

    def status(self, method: str, path: str, auth: str | None = None) -> int:
        return self.call(_http(method, path, auth))[0]["status"]

    def switch(self, auth: str | None, body: bytes | dict) -> list[dict]:
        raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        return self.call(_http("PUT", SWITCH_PATH, auth), raw)


def _call(scope: dict) -> tuple[list[dict], list[str]]:
    """(what the guard sent, the scope types the wrapped app was called with)."""
    replica = Replica()
    sent = replica.call(scope)
    return sent, [s["type"] for s in replica.scopes]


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


# ------------------------------------------------------------- switching -- #


def _auths(scope: dict) -> list[bytes]:
    return [v for k, v in scope["headers"] if k == b"authorization"]


def test_a_switch_makes_the_new_key_the_only_one(monkeypatch):
    monkeypatch.setenv("VLLM_API_KEY", KEY)
    replica = Replica()
    sent = replica.switch(f"Bearer {KEY}", {"key": NEW})
    assert sent == [{"type": "http.response.start", "status": 204, "headers": []},
                    {"type": "http.response.body", "body": b""}]
    assert replica.scopes == []   # answered by the guard
    assert replica.status("POST", "/v1/chat/completions", f"Bearer {NEW}") == 200
    sent = replica.call(_http("POST", "/v1/chat/completions", f"Bearer {KEY}"))
    assert (sent[0]["status"], sent[1]["body"]) == (401, DENIED)   # the usual refusal


def test_the_same_key_again_changes_nothing_and_only_a_switch_is_logged(
        monkeypatch, caplog):
    monkeypatch.setenv("VLLM_API_KEY", KEY)
    replica = Replica()
    with caplog.at_level(logging.INFO, logger="panoengine.serve.upstream_guard"):
        assert replica.switch(f"Bearer {KEY}", {"key": NEW})[0]["status"] == 204
        assert replica.switch(f"Bearer {NEW}", {"key": NEW})[0]["status"] == 204
    assert replica.status("POST", "/invocations", f"Bearer {NEW}") == 200
    assert [r.getMessage() for r in caplog.records] == [
        "upstream key switched: the previous key is refused from now on"]
    assert NEW not in caplog.text and KEY not in caplog.text


@pytest.mark.parametrize("auth", [None, "Bearer wrong", KEY, f"Bearer {NEW}"])
def test_a_switch_needs_the_key_the_guard_holds(monkeypatch, auth):
    monkeypatch.setenv("VLLM_API_KEY", KEY)
    replica = Replica()
    sent = replica.switch(auth, {"key": NEW})
    assert (sent[0]["status"], sent[1]["body"]) == (401, DENIED)
    assert replica.status("POST", "/invocations", f"Bearer {KEY}") == 200
    assert replica.status("POST", "/invocations", f"Bearer {NEW}") == 401


def test_after_a_switch_the_old_key_cannot_switch_back(monkeypatch):
    monkeypatch.setenv("VLLM_API_KEY", KEY)
    replica = Replica()
    replica.switch(f"Bearer {KEY}", {"key": NEW})
    sent = replica.switch(f"Bearer {KEY}", {"key": "k" * 40})
    assert (sent[0]["status"], sent[1]["body"]) == (401, DENIED)   # says nothing more
    assert replica.status("POST", "/invocations", f"Bearer {NEW}") == 200


@pytest.mark.parametrize("body", [
    b"", b"not json", b"[]", b'"key"', b"{}", b'{"key": null}', b'{"key": 1}',
    b'{"key": ""}', b'{"other": "' + b"a" * 40 + b'"}',
    json.dumps({"key": ["a"] * 40}).encode(),               # not a string
    json.dumps({"key": "a" * 31}).encode(),                 # too short
    json.dumps({"key": "a" * 513}).encode(),                # too long
    json.dumps({"key": "a" * 39 + " "}).encode(),           # a space
    json.dumps({"key": "a" * 39 + "\x7f"}).encode(),        # a control character
    json.dumps({"key": "a" * 39 + "\u00e9"}).encode(),      # not ASCII
    json.dumps({"key": "a" * 40, "pad": "p" * 2048}).encode(),   # past the body limit
    b"[" * 2000,                                             # deep, unterminated
])
def test_a_bad_body_is_refused_and_leaves_the_key_as_it_was(monkeypatch, body):
    monkeypatch.setenv("VLLM_API_KEY", KEY)
    replica = Replica()
    sent = replica.switch(f"Bearer {KEY}", body)
    assert sent[0]["status"] == 400
    assert (b"content-type", b"application/json") in sent[0]["headers"]
    assert replica.status("POST", "/invocations", f"Bearer {KEY}") == 200
    assert replica.scopes[0]["path"] == "/invocations"   # the PUT never reached the app


@pytest.mark.parametrize("key", ["!" * 32, "~" * 512, "Az09-_.~+/=" * 3 + "xyz"])
def test_any_visible_ascii_key_of_32_to_512_characters_is_taken(monkeypatch, key):
    monkeypatch.setenv("VLLM_API_KEY", KEY)
    replica = Replica()
    assert replica.switch(f"Bearer {KEY}", {"key": key})[0]["status"] == 204
    assert replica.status("POST", "/invocations", f"Bearer {key}") == 200


def test_a_switch_body_may_arrive_in_pieces(monkeypatch):
    monkeypatch.setenv("VLLM_API_KEY", KEY)
    replica = Replica()
    raw = json.dumps({"key": NEW}).encode()
    sent = replica.call(_http("PUT", SWITCH_PATH, f"Bearer {KEY}"), [raw[:5], raw[5:9], raw[9:]])
    assert sent[0]["status"] == 204
    assert replica.status("POST", "/invocations", f"Bearer {NEW}") == 200


def test_a_switch_without_the_key_is_refused_before_its_body_arrives(monkeypatch):
    """A caller without the key cannot hold the route open by never sending a body."""
    monkeypatch.setenv("VLLM_API_KEY", KEY)
    guard = Replica().guard

    async def main() -> list[dict]:
        sent: list[dict] = []

        async def never():
            await asyncio.Event().wait()

        async def send(message):
            sent.append(message)

        await asyncio.wait_for(guard(_http("PUT", SWITCH_PATH, "Bearer wrong"), never, send),
                               timeout=5)
        return sent

    sent = asyncio.run(main())
    assert (sent[0]["status"], sent[1]["body"]) == (401, DENIED)


def test_a_switch_whose_body_arrives_after_another_switch_is_refused(monkeypatch):
    """The old gateway's PUT, authorized before the new one's switch landed, must not
    switch back once its body arrives."""
    monkeypatch.setenv("VLLM_API_KEY", KEY)
    replica = Replica()

    async def main() -> list[dict]:
        arrived = asyncio.Event()
        sent: list[dict] = []

        async def late_body():
            await arrived.wait()
            return {"type": "http.request", "body": json.dumps({"key": KEY}).encode()}

        async def send(message):
            sent.append(message)

        late = asyncio.ensure_future(replica.guard(
            _http("PUT", SWITCH_PATH, f"Bearer {KEY}"), late_body, send))
        await asyncio.sleep(0)   # authorized, now waiting for its body
        assert sent == []

        async def body():
            return {"type": "http.request", "body": json.dumps({"key": NEW}).encode()}

        async def ignore(message):
            pass

        await replica.guard(_http("PUT", SWITCH_PATH, f"Bearer {KEY}"), body, ignore)
        arrived.set()
        await late
        return sent

    sent = asyncio.run(main())
    assert (sent[0]["status"], sent[1]["body"]) == (401, DENIED)
    assert replica.status("POST", "/invocations", f"Bearer {NEW}") == 200
    assert replica.status("POST", "/invocations", f"Bearer {KEY}") == 401


def test_the_open_get_says_the_guard_can_switch(monkeypatch):
    monkeypatch.setenv("VLLM_API_KEY", KEY)
    replica = Replica()
    sent = replica.call(_http("GET", SWITCH_PATH))
    assert (sent[0]["status"], json.loads(sent[1]["body"])) == (200, {"switch": True})
    assert replica.scopes == []


@pytest.mark.parametrize(("method", "auth", "status"), [
    ("POST", None, 401), ("DELETE", None, 401), ("POST", f"Bearer {KEY}", 200)])
def test_other_methods_on_the_switch_route_are_any_route(monkeypatch, method, auth, status):
    monkeypatch.setenv("VLLM_API_KEY", KEY)
    replica = Replica()
    assert replica.status(method, SWITCH_PATH, auth) == status
    assert len(replica.scopes) == (status == 200)


@pytest.mark.parametrize("method", ["GET", "PUT"])
def test_without_a_key_the_switch_route_is_the_apps(monkeypatch, method):
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    replica = Replica()
    sent = replica.call(_http(method, SWITCH_PATH), json.dumps({"key": NEW}).encode())
    assert (sent[0]["status"], [s["path"] for s in replica.scopes]) == (200, [SWITCH_PATH])


@pytest.mark.parametrize("switched", [False, True])
@pytest.mark.parametrize("kind", ["http", "websocket"])
def test_a_request_that_passes_reaches_the_app_with_the_launch_key(
        monkeypatch, switched, kind):
    """vLLM checks its API prefixes against its launch key itself: it must see that
    key, whichever one the guard holds now."""
    monkeypatch.setenv("VLLM_API_KEY", KEY)
    replica = Replica()
    held = KEY
    if switched:
        replica.switch(f"Bearer {KEY}", {"key": NEW})
        held = NEW
    scope = {**_http("POST", "/v1/chat/completions"), "type": kind,
             "headers": [(b"host", b"replica"), (b"authorization", f"Bearer {held}".encode()),
                         (b"x-request-id", b"r1"), (b"authorization", b"Bearer extra")]}
    replica.call(scope)
    (seen,) = replica.scopes
    assert _auths(seen) == [f"Bearer {KEY}".encode()]   # one, the launch key
    assert (b"host", b"replica") in seen["headers"]
    assert (b"x-request-id", b"r1") in seen["headers"]
    assert scope["headers"][1] == (b"authorization", f"Bearer {held}".encode())   # a copy


def test_a_websocket_with_the_old_key_is_refused_after_a_switch(monkeypatch):
    monkeypatch.setenv("VLLM_API_KEY", KEY)
    replica = Replica()
    replica.switch(f"Bearer {KEY}", {"key": NEW})
    sent = replica.call({**_http("GET", "/v1/realtime", f"Bearer {KEY}"), "type": "websocket"})
    assert (sent, replica.scopes) == ([{"type": "websocket.close", "code": 1008}], [])


@pytest.mark.parametrize("switched", [False, True])
@pytest.mark.parametrize("path", ["/health", "/metrics", "/version"])
def test_open_gets_stay_open_and_pass_untouched(monkeypatch, switched, path):
    monkeypatch.setenv("VLLM_API_KEY", KEY)
    replica = Replica()
    if switched:
        replica.switch(f"Bearer {KEY}", {"key": NEW})
    bare = _http("GET", path)
    with_key = _http("GET", path, f"Bearer {NEW}")
    assert replica.call(bare)[0]["status"] == 200
    assert replica.call(with_key)[0]["status"] == 200
    assert replica.scopes[0] is bare and replica.scopes[1] is with_key
