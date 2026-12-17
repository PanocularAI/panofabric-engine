# Copyright (c) Panocular AI.
#
# A gateway that replaces another switches each replica's guard to its own upstream
# key before routing to it (gateway/fleet.py, serve/upstream_guard.py), against fake
# replicas over real sockets (the harness of test_gateway_routing.py).

from __future__ import annotations

import asyncio
import json
import logging

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from panoengine.serve.gateway import fleet as fleet_module
from panoengine.serve.gateway.app import app_runner
from panoengine.serve.gateway.cli import launch_from
from panoengine.serve.tests.test_gateway_gpu_health import GpuBackend, _sick
from panoengine.serve.tests.test_gateway_probe import BODY, _probe
from panoengine.serve.tests.test_gateway_routing import (
    Backend,
    Clock,
    _chat,
    _health,
    _run,
    _until,
)
from panoengine.serve.upstream_guard import SWITCH_PATH, UpstreamKeyGuard

NEW = "upstream-key-of-this-gateway-" + "1" * 20   # this gateway's own
OLD = "upstream-key-of-the-last-one-" + "2" * 20   # the gateway it replaces
OLDER = "upstream-key-of-an-older-one-" + "3" * 20
STRAY = "a-key-no-gateway-here-knows-" + "4" * 20
ENV = "PANOFABRIC_GATEWAY_UPSTREAM_KEYS_PREVIOUS"


class GuardedBackend(Backend):
    """A fake replica behind the key guard (serve/upstream_guard.py): it holds `key`,
    switches to the key named by a PUT of the switch route authorized by it, and
    refuses anything else without it but its open GETs. `switchable` False: a guard
    from before switching, to which the switch route is any other route; `put_status`
    set: the PUT gets that answer instead. Counts the GETs of the switch route and keeps
    the bearer of each PUT; each waits for its method's gate before it is answered.
    While `answers` lasts, each GET takes the next one instead: a status, "odd" (some
    other JSON), "junk" (not JSON), "drop" (the connection cut mid-answer) or "hang"
    (no answer for a second)."""

    def __init__(self, name: str, key: str, *, switchable: bool = True,
                 put_status: int | None = None) -> None:
        self.key = key
        self.switchable = switchable
        self.put_status = put_status
        self.gets = 0
        self.answers: list[int | str] = []
        self.puts: list[str | None] = []
        self.gates = {"GET": asyncio.Event(), "PUT": asyncio.Event()}
        for gate in self.gates.values():
            gate.set()
        super().__init__(name)

    def _app(self) -> web.Application:
        app = super()._app()

        @web.middleware
        async def guard(request, handler):
            switch = self.switchable and request.path == SWITCH_PATH
            if request.method == "GET" and request.path in ("/health", "/metrics"):
                return await handler(request)
            if request.method == "GET" and request.path == SWITCH_PATH:
                self.gets += 1
                answer = self.answers.pop(0) if self.answers else None
                if answer == "hang":
                    await asyncio.sleep(1)
                elif answer == "odd":
                    return web.json_response({"switch": "yes"})
                elif answer == "junk":
                    return web.Response(text="not json")
                elif answer == "drop":
                    cut = web.StreamResponse(headers={"Content-Length": "20"})
                    await cut.prepare(request)
                    await cut.write(b'{"switch"')
                    request.transport.close()
                    return cut
                elif answer is not None:
                    return web.Response(status=answer)
            if switch and request.method == "GET":
                await self.gates["GET"].wait()
                return web.json_response({"switch": True})
            auth = request.headers.get("Authorization")
            if request.path == SWITCH_PATH and request.method == "PUT":
                self.puts.append(auth)
                await self.gates["PUT"].wait()
                if self.put_status is not None:
                    return web.Response(status=self.put_status)
            if auth != f"Bearer {self.key}":
                return web.json_response({"error": "invalid or missing API key"},
                                         status=401)
            if switch and request.method == "PUT":
                self.key = (await request.json())["key"]
                return web.Response(status=204)
            return await handler(request)

        app.middlewares.append(guard)
        return app


class GuardedGpu(GuardedBackend, GpuBackend):
    """A guarded replica that also serves /gpu/health, behind its guard."""


def _targets(health: dict) -> dict:
    return {t: (v["keyed"], v["switchable"]) for t, v in health["targets"].items()}


def test_a_replacing_gateway_keys_every_replica_before_routing_to_it(caplog):
    async def scenario(s, base, gw, fleet):
        a, b = fleet
        assert _targets(await _health(s, base)) == {a.url: (False, False),
                                                    b.url: (False, False)}
        async with s.get(f"{base}/health") as r:   # healthy, but not keyed
            assert (r.status, await r.json()) == (503, {"healthy_targets": 0})
        for healthy in (True, False):   # nor as a cold start's fallback
            for t in gw.targets:
                gw.healthy[t] = healthy
            assert (await _chat(s, base))[0] == 429
        assert a.seen == b.seen == 0

        with caplog.at_level(logging.INFO):
            await gw.probe_once()
        assert (a.key, b.key) == (NEW, NEW)
        assert a.puts == b.puts == [f"Bearer {NEW}", f"Bearer {OLD}"]   # its own first
        assert _targets(await _health(s, base)) == {a.url: (True, True),
                                                    b.url: (True, True)}
        served = {(await _chat(s, base))[1]["backend"] for _ in range(2)}
        assert served == {"a", "b"}
        async with s.get(f"{base}/health") as r:
            assert (r.status, await r.json()) == (200, {"healthy_targets": 2})
        async with s.post(f"{a.url}/v1/chat/completions", json={},
                          headers={"Authorization": f"Bearer {OLD}"}) as r:
            assert r.status == 401   # the old gateway's key is refused there now
        await gw.probe_once()
        assert len(a.puts) == 2   # keyed once
        assert "keyed" in caplog.text
        assert NEW not in caplog.text and OLD not in caplog.text

    _run(scenario, lambda: [GuardedBackend("a", OLD), GuardedBackend("b", OLD)],
         upstream_key=NEW, previous_upstream_keys=(OLD,))


def test_earlier_keys_are_tried_newest_first_and_a_replica_on_this_key_takes_one_put():
    async def scenario(s, base, gw, fleet):
        current, older = fleet
        await gw.probe_once()
        assert current.puts == [f"Bearer {NEW}"]
        assert older.puts == [f"Bearer {NEW}", f"Bearer {OLD}", f"Bearer {OLDER}"]
        assert (current.key, older.key) == (NEW, NEW)

    _run(scenario, lambda: [GuardedBackend("current", NEW), GuardedBackend("older", OLDER)],
         upstream_key=NEW, previous_upstream_keys=(OLD, OLDER))


def test_a_replica_refusing_every_key_stays_out_of_rotation_and_is_retried_with_backoff():
    clock = Clock()

    async def scenario(s, base, gw, fleet):
        stray, good = fleet
        gw.fleet.health_interval_s = 5.0
        await gw.probe_once()
        assert stray.puts == [f"Bearer {NEW}", f"Bearer {OLD}"]
        assert _targets(await _health(s, base)) == {stray.url: (False, True),
                                                    good.url: (True, True)}
        for _ in range(4):
            assert (await _chat(s, base))[1]["backend"] == "good"
        assert stray.seen == 0
        # Tried again after the probe interval, then twice as long each time, to 60 s.
        tries = 1
        for at in (5.0, 15.0, 35.0, 75.0, 135.0, 195.0):
            clock.now = at - 0.5
            await gw.probe_once()
            assert len(stray.puts) == 2 * tries
            clock.now = at
            await gw.probe_once()
            tries += 1
            assert len(stray.puts) == 2 * tries
        assert len(good.puts) == 2   # keyed once
        stray.key = OLD
        clock.now = 255.0
        await gw.probe_once()
        assert (stray.key, _targets(await _health(s, base))[stray.url]) == (NEW, (True, True))
        assert {(await _chat(s, base))[1]["backend"] for _ in range(2)} == {"stray", "good"}

    _run(scenario, lambda: [GuardedBackend("stray", STRAY), GuardedBackend("good", OLD)],
         upstream_key=NEW, previous_upstream_keys=(OLD,), clock=clock)


class OtherAnswer(Backend):
    """A replica whose server answers the switch route's GET with something else, and
    its PUT with 401. Keeps the bearer of each PUT."""

    def __init__(self, name: str) -> None:
        self.puts: list[str | None] = []
        super().__init__(name)

    def _app(self) -> web.Application:
        app = super()._app()

        async def other(request):
            return web.json_response({"switch": False})

        async def refuse(request):
            self.puts.append(request.headers.get("Authorization"))
            return web.Response(status=401)

        app.router.add_get(SWITCH_PATH, other)
        app.router.add_put(SWITCH_PATH, refuse)
        return app


@pytest.mark.parametrize("old_engine", [
    lambda: GuardedBackend("old", OLD, switchable=False),   # its guard refuses the GET
    lambda: Backend("old"),                                 # no guard: the app's 404
    lambda: OtherAnswer("old"),
])
def test_a_replica_that_cannot_switch_is_sent_no_key_and_never_routed_to(old_engine):
    async def scenario(s, base, gw, fleet):
        old, new = fleet
        await gw.probe_once()
        assert getattr(old, "puts", []) == []
        assert _targets(await _health(s, base)) == {old.url: (False, False),
                                                    new.url: (True, True)}
        for _ in range(4):
            assert (await _chat(s, base))[1]["backend"] == "new"

    _run(scenario, lambda: [old_engine(), GuardedBackend("new", OLD)],
         upstream_key=NEW, previous_upstream_keys=(OLD,))


@pytest.mark.parametrize("back", ["up", "listed"])
@pytest.mark.parametrize("status", [404, 405])
def test_a_replica_whose_put_is_not_found_cannot_switch(status, back):
    clock = Clock()

    async def scenario(s, base, gw, fleet):
        gone, other = fleet
        for at in (0.0, 3600.0):   # the PUT's answer holds while it stays up
            clock.now = at
            await gw.probe_once()
            assert gone.puts == [f"Bearer {NEW}"]   # no earlier key is tried
            assert _targets(await _health(s, base))[gone.url] == (False, False)
        # Back up, or dropped and listed again: perhaps a new replica, which may switch.
        gone.put_status = None
        if back == "up":   # its GET then says nothing: the GET's last answer stands
            gone.health_status = 503
            await gw.probe_once()
            gone.health_status, gone.answers = 200, [502]
        else:
            gw.retarget([other.url])
            gw.retarget([gone.url, other.url])
            gw.healthy[gone.url] = True
        await gw.probe_once()
        assert _targets(await _health(s, base))[gone.url] == (True, True)

    _run(scenario, lambda: [GuardedBackend("gone", OLD, put_status=status),
                            GuardedBackend("other", OLD)],
         upstream_key=NEW, previous_upstream_keys=(OLD,), clock=clock)


def test_a_target_that_leaves_and_comes_back_is_keyed_again():
    async def scenario(s, base, gw, fleet):
        a, b = fleet
        await gw.probe_once()
        gw.retarget([b.url])
        gw.retarget([a.url, b.url])
        gw.healthy[a.url] = True
        assert _targets(await _health(s, base))[a.url] == (False, False)
        await gw.probe_once()
        assert a.puts == [f"Bearer {NEW}", f"Bearer {OLD}", f"Bearer {NEW}"]
        assert _targets(await _health(s, base))[a.url] == (True, True)

    _run(scenario, lambda: [GuardedBackend("a", OLD), GuardedBackend("b", OLD)],
         upstream_key=NEW, previous_upstream_keys=(OLD,))


def test_a_401_on_a_request_unkeys_the_replica_until_the_next_probe_keys_it_again():
    async def scenario(s, base, gw, fleet):
        restarted, other = fleet
        await gw.probe_once()
        restarted.key = OLD   # its guard started again from its launch key
        gw.inflight[other.url] = 1   # the request goes to `restarted` first
        status, body, _ = await _chat(s, base)
        assert (status, body, gw.num_retries) == (200, {"backend": "other"}, 1)
        assert _targets(await _health(s, base))[restarted.url] == (False, True)
        gw.inflight[other.url] = 0
        for _ in range(2):
            assert (await _chat(s, base))[1]["backend"] == "other"
        await gw.probe_once()
        assert restarted.key == NEW
        assert _targets(await _health(s, base))[restarted.url] == (True, True)

    _run(scenario, lambda: [GuardedBackend("restarted", OLD), GuardedBackend("other", OLD)],
         upstream_key=NEW, previous_upstream_keys=(OLD,))


def test_a_guard_that_restarted_is_keyed_again_on_the_next_probe():
    """Its /gpu/health probe carries this gateway's key: a 401 there unkeys it, and the
    same probe keys it again, before any client request meets the refusal."""
    async def scenario(s, base, gw, fleet):
        restarted, _ = fleet
        await gw.probe_once()
        restarted.key = OLD   # started again from its launch key
        await gw.probe_once()
        assert restarted.key == NEW
        assert restarted.puts == [f"Bearer {NEW}", f"Bearer {OLD}"] * 2
        assert _targets(await _health(s, base))[restarted.url] == (True, True)

    _run(scenario, lambda: [GuardedGpu("restarted", OLD), GuardedGpu("other", OLD)],
         upstream_key=NEW, previous_upstream_keys=(OLD,))


def test_a_gpu_fault_on_the_only_keyed_target_does_not_hold_it():
    """An unkeyed target cannot take its requests (fleet.py: the last target that can
    serve is never held)."""
    async def scenario(s, base, gw, fleet):
        sick, stray = fleet
        await gw.probe_once()
        sick.gpu = _sick()
        await gw.probe_once()
        assert gw.fleet.held == {}
        assert (await _chat(s, base))[1]["backend"] == "sick"

    _run(scenario, lambda: [GuardedGpu("sick", OLD), GuardedGpu("stray", STRAY)],
         upstream_key=NEW, previous_upstream_keys=(OLD,))


def test_a_request_every_replica_refuses_for_the_key_gets_a_503_to_retry():
    """Not the replica's 401: the client's own key is fine, and SDKs read a 401 as final."""
    async def scenario(s, base, gw, fleet):
        await gw.probe_once()
        for b in fleet:
            b.key = OLD   # every guard restarted on its launch key
        status, body, headers = await _chat(s, base)
        tried = min(len(fleet), 3)   # retried twice at most, as ever
        assert (status, gw.num_retries) == (503, tried - 1)
        assert body["error"].endswith("is switching keys; retry shortly")
        assert headers["Retry-After"] == "1"
        assert gw.meter.snapshot()["counters"][0]["errors"] == 1
        keyed = [k for k, _ in _targets(await _health(s, base)).values()]
        assert keyed.count(False) == tried
        await gw.probe_once()
        assert (await _chat(s, base))[0] == 200

    for n in (1, 4):   # one: no other to try; four: the third try answers it
        _run(scenario, lambda: [GuardedBackend(str(i), OLD) for i in range(n)],
             upstream_key=NEW, previous_upstream_keys=(OLD,))


def test_the_switch_route_is_read_once_and_again_when_the_target_comes_back_up():
    async def scenario(s, base, gw, fleet):
        (a,) = fleet
        for _ in range(3):
            await gw.probe_once()
        assert a.gets == 1
        a.health_status = 503
        await gw.probe_once()
        a.health_status = 200
        await gw.probe_once()
        await gw.probe_once()
        assert a.gets == 2

    for keys in ((), (OLD,)):
        _run(scenario, lambda: [GuardedBackend("a", NEW)], upstream_key=NEW,
             previous_upstream_keys=keys)


@pytest.mark.parametrize("answer", [502, "odd", "junk", "drop"])
def test_an_unsure_answer_from_the_switch_route_is_read_again(answer):
    """Something other than the guard answered, or nothing did: it says nothing either
    way, and the next probe reads the route again."""
    async def scenario(s, base, gw, fleet):
        flaky, _ = fleet
        flaky.answers = [answer]
        await gw.probe_once()
        assert (_targets(await _health(s, base))[flaky.url], flaky.gets) == (
            (False, False), 1)
        await gw.probe_once()
        assert (_targets(await _health(s, base))[flaky.url], flaky.gets) == (
            (True, True), 2)
        assert {(await _chat(s, base))[1]["backend"] for _ in range(2)} == {"flaky",
                                                                           "good"}
        await gw.probe_once()
        assert flaky.gets == 2   # answered for sure: not read again while it stays up

    _run(scenario, lambda: [GuardedBackend("flaky", OLD), GuardedBackend("good", OLD)],
         upstream_key=NEW, previous_upstream_keys=(OLD,))


def test_no_answer_once_back_up_keeps_the_last_sure_one(monkeypatch):
    monkeypatch.setattr(fleet_module, "PROBE_TIMEOUT_S", 0.2)

    async def scenario(s, base, gw, fleet):
        (a,) = fleet
        await gw.probe_once()
        a.health_status = 503
        await gw.probe_once()
        a.health_status, a.answers = 200, ["hang"]
        await gw.probe_once()   # back up: read again, no answer in time
        assert (_targets(await _health(s, base))[a.url], a.gets) == ((True, True), 2)
        await gw.probe_once()   # read again
        await gw.probe_once()
        assert a.gets == 3

    _run(scenario, lambda: [GuardedBackend("a", OLD)], upstream_key=NEW,
         previous_upstream_keys=(OLD,))


@pytest.mark.parametrize("status", [401, 404, 405])
def test_a_sure_no_from_the_switch_route_is_not_read_again_while_up(status):
    """An older guard (401) or no such route (404, 405): one GET per time it is up."""
    async def scenario(s, base, gw, fleet):
        old, _ = fleet
        old.answers = [status] * 3
        for _ in range(3):
            await gw.probe_once()
        assert (old.gets, old.puts) == (1, [])
        assert _targets(await _health(s, base))[old.url] == (False, False)
        old.health_status = 503
        await gw.probe_once()
        old.health_status = 200
        await gw.probe_once()
        assert old.gets == 2

    _run(scenario, lambda: [GuardedBackend("old", OLD), GuardedBackend("new", OLD)],
         upstream_key=NEW, previous_upstream_keys=(OLD,))


@pytest.mark.parametrize("stalls", ["get", "put"])
def test_an_answer_for_a_target_dropped_meanwhile_is_ignored(stalls):
    """A replica at the same address listed again is asked afresh: the old one's 405
    (or its switch route's answer) says nothing about it."""
    async def scenario(s, base, gw, fleet):
        a, b = fleet
        if stalls == "put":
            a.put_status = 405
        a.gates[stalls.upper()].clear()
        probing = asyncio.ensure_future(gw.probe_once())
        await _until(lambda: (a.gets if stalls == "get" else len(a.puts)) == 1)
        gw.retarget([b.url])
        gw.retarget([a.url, b.url])
        gw.healthy[a.url] = True
        a.switchable, a.put_status = stalls == "put", None   # the replica there now
        a.gates[stalls.upper()].set()
        await probing
        assert _targets(await _health(s, base))[a.url] == (False, False)
        await gw.probe_once()
        assert _targets(await _health(s, base))[a.url] == (
            (True, True) if stalls == "put" else (False, False))

    _run(scenario, lambda: [GuardedBackend("a", OLD), GuardedBackend("b", OLD)],
         upstream_key=NEW, previous_upstream_keys=(OLD,))


def test_a_probe_chat_goes_only_to_keyed_targets():
    async def scenario(s, base, gw, fleet):
        _, good = fleet
        await gw.probe_once()
        status, got = await _probe(s, base, BODY)
        assert (status, list(got["replies"])) == (200, [good.url])

    _run(scenario, lambda: [GuardedBackend("stray", STRAY), GuardedBackend("good", OLD)],
         upstream_key=NEW, previous_upstream_keys=(OLD,))


def test_without_earlier_keys_nothing_is_keyed_and_routing_is_as_before():
    async def scenario(s, base, gw, fleet):
        guarded, plain = fleet
        assert _targets(await _health(s, base)) == {guarded.url: (True, False),
                                                    plain.url: (True, False)}
        assert {(await _chat(s, base))[1]["backend"] for _ in range(2)} == {"guarded",
                                                                           "plain"}
        await gw.probe_once()   # every target is still probed
        assert _targets(await _health(s, base)) == {guarded.url: (True, True),
                                                    plain.url: (True, False)}
        assert guarded.puts == []
        guarded.key = OLD
        gw.inflight[plain.url] = 1
        status, _, _ = await _chat(s, base)
        assert (status, gw.num_retries) == (401, 0)   # relayed, as before
        assert _targets(await _health(s, base))[guarded.url] == (True, True)

    _run(scenario, lambda: [GuardedBackend("guarded", NEW), Backend("plain")],
         upstream_key=NEW)


def test_a_draining_target_shows_its_key_state():
    async def scenario(s, base, gw, fleet):
        a, b = fleet
        await gw.probe_once()
        gw.inflight[b.url] = 1
        gw.retarget([a.url], draining=[b.url])
        assert _targets(await _health(s, base))[b.url] == (True, True)

    _run(scenario, lambda: [GuardedBackend("a", OLD), GuardedBackend("b", OLD)],
         upstream_key=NEW, previous_upstream_keys=(OLD,))


# ------------------------------------------------- the real guard, served -- #

LAUNCH = "launch-key-of-the-replica-" + "5" * 20   # its VLLM_API_KEY


async def _vllm_like(scope, receive, send) -> None:
    """vLLM's own check (entrypoints/serve/middleware/authenticate.py): its API prefixes
    need `Authorization: Bearer <launch key>`, the first such header."""
    auth = next((v for k, v in scope["headers"] if k == b"authorization"), b"")
    if scope["path"].startswith("/v1") and auth != f"Bearer {LAUNCH}".encode():
        status, body = 401, b'{"error": "Unauthorized"}'
    elif scope["path"] in ("/health", "/v1/chat/completions"):
        status, body = 200, b'{"backend": "real"}'
    else:
        status, body = 404, b'{"detail": "Not Found"}'
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"application/json"),
                            (b"content-length", str(len(body)).encode())]})
    await send({"type": "http.response.body", "body": body})


async def _asgi_server(app) -> TestServer:
    """`app` (ASGI) served over real sockets by aiohttp (the engine's serve install has
    no ASGI server): each request's scope, its body in the pieces it arrives in, and the
    app's answer as it sends it."""
    async def handle(request: web.Request) -> web.StreamResponse:
        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
                 "method": request.method, "path": request.path, "root_path": "",
                 "raw_path": request.raw_path.encode(),
                 "query_string": request.query_string.encode(),
                 "headers": [(k.lower(), v) for k, v in request.raw_headers]}
        resp = web.StreamResponse()

        async def receive():
            chunk = await request.content.readany()
            return {"type": "http.request", "body": chunk,
                    "more_body": not request.content.at_eof()}

        async def send(message):
            if message["type"] == "http.response.start":
                resp.set_status(message["status"])
                resp.headers.update({k.decode(): v.decode()
                                     for k, v in message.get("headers", [])})
                await resp.prepare(request)
            else:
                await resp.write(message.get("body", b""))
                if not message.get("more_body"):
                    await resp.write_eof()

        await app(scope, receive, send)
        return resp

    served = web.Application()
    served.router.add_route("*", "/{path:.*}", handle)
    server = TestServer(served)
    await server.start_server()
    return server


def test_the_real_guard_served_behind_the_real_gateway(monkeypatch):
    monkeypatch.setenv("VLLM_API_KEY", LAUNCH)

    async def main() -> None:
        replica = await _asgi_server(UpstreamKeyGuard(_vllm_like))
        url = f"http://127.0.0.1:{replica.port}"
        env = {"PANOFABRIC_GATEWAY_API_KEYS": "k", "PANOFABRIC_GATEWAY_ADMIN_TOKEN": "adm",
               "PANOFABRIC_GATEWAY_UPSTREAM_KEY": NEW, ENV: json.dumps([LAUNCH])}
        gw = launch_from(["--targets", url], env).gateway
        runner = app_runner(gw)   # its own health loop keys the replica
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        base = f"http://127.0.0.1:{runner.addresses[0][1]}"
        try:
            await _until(lambda: gw.fleet.holds_key(url))
            async with aiohttp.ClientSession() as s:
                assert (await _chat(s, base))[:2] == (200, {"backend": "real"})
                for key, status in ((LAUNCH, 401), (NEW, 200)):
                    async with s.post(f"{url}/v1/chat/completions", json={},
                                      headers={"Authorization": f"Bearer {key}"}) as r:
                        assert r.status == status
                assert _targets(await _health(s, base)) == {url: (True, True)}
        finally:
            await runner.cleanup()
            await replica.close()

    asyncio.run(main())


# --------------------------------------------------------------- launch -- #

TARGETS = ["--targets", "http://127.0.0.1:1"]


def test_earlier_keys_come_from_the_environment():
    env = {"PANOFABRIC_GATEWAY_UPSTREAM_KEY": NEW, ENV: json.dumps([OLD, OLDER])}
    fleet = launch_from(TARGETS, env).gateway.fleet
    assert not fleet.holds_key("http://127.0.0.1:1")   # keyed before it is routed to
    for unset in ({}, {ENV: "[]"}):   # an empty list is as unset
        fleet = launch_from(TARGETS, {"PANOFABRIC_GATEWAY_UPSTREAM_KEY": NEW, **unset}
                            ).gateway.fleet
        assert fleet.holds_key("http://127.0.0.1:1")


@pytest.mark.parametrize("flag", ["--small-targets", "--prefill-targets"])
def test_earlier_keys_refuse_servers_that_are_not_keyed(flag, capsys):
    env = {"PANOFABRIC_GATEWAY_UPSTREAM_KEY": NEW, ENV: json.dumps([OLD])}
    with pytest.raises(SystemExit) as exit_:
        launch_from([*TARGETS, flag, "http://127.0.0.1:2"], env)
    err = capsys.readouterr().err
    assert exit_.value.code == 2 and flag in err and OLD not in err
    assert launch_from([*TARGETS, flag, "http://127.0.0.1:2"], {}).gateway   # alone: fine


@pytest.mark.parametrize(("raw", "own"), [
    ("not json", NEW), (json.dumps([OLD] * 4), NEW),
    (json.dumps(OLD), NEW), (json.dumps({"key": OLD}), NEW), ("[1]", NEW),
    (json.dumps([OLD, "short"]), NEW),
    (json.dumps([OLD]), ""), (json.dumps([OLD]), "short"),   # this gateway's own key
])
def test_bad_earlier_keys_exit_2_without_showing_a_key(raw, own, capsys):
    env = {ENV: raw, **({"PANOFABRIC_GATEWAY_UPSTREAM_KEY": own} if own else {})}
    with pytest.raises(SystemExit) as exit_:
        launch_from(TARGETS, env)
    assert exit_.value.code == 2
    err = capsys.readouterr().err
    assert ENV in err
    assert OLD not in err and NEW not in err and "short" not in err
