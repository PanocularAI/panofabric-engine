# Copyright (c) Panocular AI.
#
# Gateway auth by key digest, the admin routes, and usage metering — against a fake
# OpenAI backend over real sockets. Needs only aiohttp (no torch), unlike
# test_serve.py.

from __future__ import annotations

import asyncio
import json
import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Awaitable, Callable
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from panoengine.serve.gateway import (
    ADMIN_KEY_ID,
    GATEWAY_VERSION,
    Gateway,
    _serve_with_backend,
    key_digest,
    split_backend_argv,
    upstream_key_middleware,
)
from panoengine.serve.metering import Counts, SseUsageFilter, ask_for_stream_usage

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
                    web.post("/v1/chat/completions", chat), web.post("/v1/plain", plain),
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
        # Served as main() serves it: a TestServer would cancel the handler when
        # its client hangs up, which the real gateway's runner does not.
        runner = web.AppRunner(gw.app())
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


def test_non_json_response_is_not_teed_for_usage():
    async def scenario(s, base, gw, seen):
        async with s.post(f"{base}/v1/plain", json={},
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
    sse = SseUsageFilter(strip=True)
    out = sse.feed(b'data: {"choices": [{"delta": {"content": "x"}}]}\n\n')
    assert out.startswith(b"data:") and sse.usage is None


def test_sse_filter_handles_an_event_split_across_chunks():
    sse = SseUsageFilter(strip=True)
    event = f"data: {json.dumps(_usage_chunk())}\n\n".encode()
    assert sse.feed(event[:10]) == b""
    assert sse.feed(event[10:]) == b""  # usage-only event dropped
    assert sse.usage == USAGE


def test_sse_filter_splits_crlf_framed_events():
    sse = SseUsageFilter(strip=True)
    first = b'data: {"choices": [{"delta": {"content": "x"}}]}\r\n\r\n'
    usage = f"data: {json.dumps(_usage_chunk())}\r\n\r\n".encode()
    assert sse.feed(first + usage) == first
    assert sse.usage == USAGE


def test_sse_filter_gives_up_on_an_event_past_the_cap():
    sse = SseUsageFilter(strip=True)
    sse.feed(f"data: {json.dumps(_usage_chunk())}\n\n".encode())
    blob = b"data: " + b"x" * (1024 * 1024)
    assert sse.feed(blob) == blob
    assert sse.usage is None  # counted incomplete


def test_sse_filter_never_drops_a_non_openai_usage_event():
    sse = SseUsageFilter(strip=True)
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
    sse = SseUsageFilter(strip=True)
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
        ("/v1/chat/completions", b'{"stream": false}', False),
        ("/v1/chat/completions",
         b'{"stream": true, "stream_options": {"include_usage": true}}', False),
        ("/v1/chat/completions", b"not json", False),
        ("/v1/chat/completions", b'{"stream": true}', True),
        ("/v1/completions", b'{"stream": true}', True),
        ("/v1/messages", b'{"stream": true}', False),
        ("/v1/responses", b'{"stream": true}', False),
    ],
)
def test_ask_for_stream_usage_only_rewrites_openai_streams_that_did_not_ask(
        path, body, strip):
    out, stripped = ask_for_stream_usage(path, body)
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


# ------------------------------------------------- co-located backend -- #

# A stand-in backend: serves /health on argv[1], 200 only once <dir>/healthy
# exists, records which gateway env it inherited (never the values) and its pid,
# and exits with the code written to <dir>/exit (a negative one: killed by that
# signal).
_STUB = """
import http.server, json, os, sys, threading, time
port, d = int(sys.argv[1]), sys.argv[2]
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if os.path.exists(os.path.join(d, "healthy")) else 503)
        self.end_headers()
    def log_message(self, *a):
        pass
srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
names = ("PANOFABRIC_GATEWAY_ADMIN_TOKEN", "PANOFABRIC_GATEWAY_KEY_SET", "VLLM_API_KEY")
with open(os.path.join(d, "env.tmp"), "w") as f:
    json.dump({"pid": os.getpid(), "has": {n: n in os.environ for n in names}}, f)
os.rename(os.path.join(d, "env.tmp"), os.path.join(d, "env.json"))
while not os.path.exists(os.path.join(d, "exit")):
    time.sleep(0.02)
code = int(open(os.path.join(d, "exit")).read())
if code < 0:
    os.kill(os.getpid(), -code)
sys.exit(code)
"""
_SECRET_ENV = {"PANOFABRIC_GATEWAY_ADMIN_TOKEN": "adm",
               "PANOFABRIC_GATEWAY_KEY_SET": '{"set_hash": "", "keys": []}',
               "VLLM_API_KEY": "up"}


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _listening(port: int) -> bool:
    try:
        socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
    except OSError:
        return False
    return True


async def _until(cond: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 10
    while not cond():
        assert time.monotonic() < deadline, "timed out"
        await asyncio.sleep(0.02)


def _stub(tmp_path: Path, backend_port: int) -> list[str]:
    return [sys.executable, "-c", _STUB, str(backend_port), str(tmp_path)]


def _colocated(tmp_path: Path, scenario: Callable[[int], Awaitable[None]]) -> None:
    """Run the co-located gateway in-process around `scenario(port)`."""
    async def main() -> None:
        port, backend_port = _free_port(), _free_port()
        gw = Gateway([f"http://127.0.0.1:{backend_port}"])
        task = asyncio.create_task(_serve_with_backend(
            "127.0.0.1", port, gw, _stub(tmp_path, backend_port), poll_s=0.05))
        try:
            await _until(lambda: (tmp_path / "env.json").exists())
            await scenario(port)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(main())


def test_colocated_gateway_binds_only_once_the_backend_is_healthy(tmp_path):
    """The control plane reads a TCP connect to the port as "endpoint ready"."""
    async def scenario(port):
        await asyncio.sleep(0.3)  # several polls answered 503
        assert not _listening(port)
        (tmp_path / "healthy").touch()
        await _until(lambda: _listening(port))

    _colocated(tmp_path, scenario)


def test_colocated_backend_does_not_inherit_the_gateway_secrets(tmp_path, monkeypatch):
    for name, value in _SECRET_ENV.items():
        monkeypatch.setenv(name, value)

    async def scenario(port):
        has = json.loads((tmp_path / "env.json").read_text())["has"]
        assert has == {"PANOFABRIC_GATEWAY_ADMIN_TOKEN": False,
                       "PANOFABRIC_GATEWAY_KEY_SET": False, "VLLM_API_KEY": True}

    _colocated(tmp_path, scenario)


def _gateway_cli(tmp_path: Path) -> tuple[subprocess.Popen, int]:
    port, backend_port = _free_port(), _free_port()
    repo = Path(__file__).resolve().parents[3]
    proc = subprocess.Popen(
        [sys.executable, "-m", "panoengine.serve.gateway", "--host", "127.0.0.1",
         "--port", str(port), "--targets", f"http://127.0.0.1:{backend_port}",
         "--served-name", "x", "--", *_stub(tmp_path, backend_port)],
        env={**os.environ, **_SECRET_ENV, "PYTHONPATH": str(repo)},
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return proc, port


def _stop(proc: subprocess.Popen, tmp_path: Path) -> None:
    """After a failed test too: kill the gateway, tell any orphaned stub to exit."""
    proc.kill()
    proc.wait()
    if not (tmp_path / "exit").exists():
        (tmp_path / "exit").write_text("0")


@pytest.mark.parametrize(
    ("bind_first", "child_code", "gateway_code"),
    [(False, 3, 3), (True, 0, 1), (False, -signal.SIGKILL, 128 + signal.SIGKILL)],
)
def test_colocated_gateway_exits_when_its_backend_does(
        tmp_path, bind_first, child_code, gateway_code):
    """Exit 0 is a failure too: a serving backend never finishes on its own."""
    proc, port = _gateway_cli(tmp_path)
    try:
        asyncio.run(_until(lambda: (tmp_path / "env.json").exists()))
        if bind_first:
            (tmp_path / "healthy").touch()
            asyncio.run(_until(lambda: _listening(port)))
        (tmp_path / "exit").write_text(str(child_code))
        assert proc.wait(timeout=10) == gateway_code
    finally:
        _stop(proc, tmp_path)


def test_colocated_gateway_stops_its_backend_on_sigterm(tmp_path):
    proc, _port = _gateway_cli(tmp_path)
    try:
        asyncio.run(_until(lambda: (tmp_path / "env.json").exists()))
        child = json.loads((tmp_path / "env.json").read_text())["pid"]
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=15) == 128 + signal.SIGTERM
        with pytest.raises(ProcessLookupError):
            os.kill(child, 0)
    finally:
        _stop(proc, tmp_path)


def test_backend_command_keeps_its_own_double_dash():
    argv = ["--port", "8000", "--", "python", "-m", "panoengine.serve.weights",
            "--dest", "/w", "--", "--port", "8001"]
    assert split_backend_argv(argv) == (
        ["--port", "8000"],
        ["python", "-m", "panoengine.serve.weights", "--dest", "/w", "--",
         "--port", "8001"])
