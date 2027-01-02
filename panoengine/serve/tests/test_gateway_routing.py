# Copyright (c) Panocular AI.
#
# Gateway routing on a replica fleet: retries, sticky sessions, admission control,
# draining targets and the fleet's /metrics — against fake backends over real
# sockets. Needs only aiohttp (no torch).

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Awaitable, Callable

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from panoengine.serve.gateway import (
    GATEWAY_VERSION,
    SESSION_HEADER,
    Gateway,
    merge_metrics,
    monotonic_only,
)
from panoengine.serve.gateway.app import app_runner

ADMIN = {"Authorization": "Bearer adm"}
KEY = {"Authorization": "Bearer k"}


class Backend:
    """A fake replica: answers chat, messages and responses with its name (or
    `status`), holds a request while `hold` is clear (and a health probe while
    `health_hold` is), and serves `metrics` on
    /metrics and a model list on /v1/models. /v1/completions sends its headers, then
    one event once `first` is set, a second once `tick` is, and ends once `hold` is.
    `ended` counts the requests whose caller hung up before their answer was done
    (vLLM then stops generating)."""

    def __init__(self, name: str, *, status: int = 200, metrics: str = "") -> None:
        self.name = name
        self.status = status
        self.metrics = metrics
        self.hold = asyncio.Event()
        self.hold.set()
        self.first = asyncio.Event()
        self.first.set()
        self.tick = asyncio.Event()
        self.tick.set()
        self.health_status = 200
        self.health_hold = asyncio.Event()
        self.health_hold.set()
        self.seen = 0
        self.ended = 0
        self.server = TestServer(self._app())   # cancels a handler whose caller left

    def _app(self) -> web.Application:
        async def health(request):
            await self.health_hold.wait()
            return web.Response(status=self.health_status)

        async def chat(request):
            self.seen += 1
            try:
                await self.hold.wait()
            except asyncio.CancelledError:
                self.ended += 1
                raise
            if self.status != 200:
                return web.json_response({"error": self.name}, status=self.status)
            return web.json_response({"backend": self.name})

        async def metrics(request):
            return web.Response(text=self.metrics)

        async def models(request):
            return web.json_response({"data": [{"id": self.name}]})

        async def stream(request):
            self.seen += 1
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            try:
                await self.first.wait()
                await resp.write(b"data: 1\n\n")
                await self.tick.wait()
                await resp.write(b"data: 2\n\n")
                await self.hold.wait()
            except asyncio.CancelledError:
                self.ended += 1
                raise
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        app = web.Application()
        app.add_routes([web.get("/health", health), web.get("/metrics", metrics),
                        web.get("/v1/models", models),
                        web.post("/v1/chat/completions", chat),
                        web.post("/v1/messages", chat), web.post("/v1/responses", chat),
                        web.post("/v1/completions", stream)])
        return app

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.port}"


Scenario = Callable[[aiohttp.ClientSession, str, Gateway, list[Backend]], Awaitable[None]]


def _run(scenario: Scenario, backends: list[Backend] | Callable[[], list[Backend]],
         *, dead: int = 0, **gateway_kw) -> None:
    """Serve a gateway over the backends (plus `dead` targets that refuse
    connections, listed first), all marked healthy, and run the scenario."""

    async def main() -> None:
        fleet = backends() if callable(backends) else backends
        dead_targets = [f"http://127.0.0.1:{9 + i}" for i in range(dead)]
        await _serve(scenario, fleet, extra=dead_targets, **gateway_kw)

    asyncio.run(main())


async def _serve(scenario: Scenario, fleet: list[Backend], *, extra: list[str],
                 **gateway_kw) -> None:
    """The body of _run, for a scenario that brings its own event loop: `extra`
    targets (listed first) are not Backends."""
    for b in fleet:
        await b.server.start_server()
    targets = [*extra, *(b.url for b in fleet)]
    gw = Gateway(targets, api_keys=["k"], admin_token="adm", served_name="m",
                 health_interval_s=3600, **gateway_kw)
    runner = app_runner(gw)
    await runner.setup()
    runner.app["prober"].cancel()   # health is the scenario's to set
    for t in targets:
        gw.healthy[t] = True
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    try:
        async with aiohttp.ClientSession() as s:
            await scenario(s, f"http://127.0.0.1:{runner.addresses[0][1]}", gw, fleet)
    finally:
        await runner.cleanup()
        for b in fleet:
            await b.server.close()


async def _chat(s: aiohttp.ClientSession, base: str, *, session: str | None = None,
                headers: dict | None = None) -> tuple[int, dict, dict]:
    hdrs = {**(headers or KEY), **({SESSION_HEADER: session} if session else {})}
    async with s.post(f"{base}/v1/chat/completions", json={"m": 1}, headers=hdrs) as r:
        return r.status, await r.json(), dict(r.headers)


async def _push(s: aiohttp.ClientSession, base: str, targets: list[str],
                draining: list[str] | None = None) -> dict:
    body = {"targets": targets, **({"draining": draining} if draining is not None else {})}
    async with s.post(f"{base}/gateway/targets", json=body, headers=ADMIN) as r:
        assert r.status == 200
        return await r.json()


async def _health(s: aiohttp.ClientSession, base: str) -> dict:
    async with s.get(f"{base}/gateway/health", headers=ADMIN) as r:
        return await r.json()


class Clock:
    """The gateway's clock, moved by hand."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


async def _until(pred: Callable[[], bool]) -> None:
    for _ in range(500):
        if pred():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("timed out")


# ------------------------------------------------------------------ retries -- #


def test_connect_error_is_retried_on_another_target():
    async def scenario(s, base, gw, fleet):
        gw.inflight[fleet[0].url] = 1   # least-loaded picks the dead target first
        status, body, _ = await _chat(s, base)
        assert (status, body["backend"]) == (200, "b")
        assert gw.num_retries == 1
        assert gw.healthy["http://127.0.0.1:9"] is False
        snap = gw.meter.snapshot()["counters"][0]
        assert (snap["requests"], snap["errors"]) == (1, 0)   # one client request

    _run(scenario, lambda: [Backend("b")], dead=1)


@pytest.mark.parametrize("status", [502, 503])
def test_unavailable_status_is_retried_on_another_target(status):
    async def scenario(s, base, gw, fleet):
        down, up = fleet
        gw.inflight[up.url] = 1   # least-loaded picks `down` first
        got, body, _ = await _chat(s, base)
        assert (got, body["backend"]) == (200, "up")
        assert (down.seen, up.seen, gw.num_retries) == (1, 1, 1)

    _run(scenario, lambda: [Backend("down", status=status), Backend("up")])


def test_retries_stop_after_two_and_relay_the_last_answer():
    async def scenario(s, base, gw, fleet):
        got, body, _ = await _chat(s, base)
        assert got == 503
        assert sum(b.seen for b in fleet) == 3   # the first try and two retries
        assert gw.num_retries == 2

    _run(scenario, lambda: [Backend(f"b{i}", status=503) for i in range(4)])


def test_other_errors_are_not_retried():
    async def scenario(s, base, gw, fleet):
        got, _, _ = await _chat(s, base)
        assert got == 500
        assert (sum(b.seen for b in fleet), gw.num_retries) == (1, 0)

    _run(scenario, lambda: [Backend(f"b{i}", status=500) for i in range(2)])


def test_a_failed_attempt_with_no_target_left_relays_the_backends_own_answer():
    """The other target filled up while the first attempt failed: the client gets
    that failure as the backend sent it, not a made-up 502, and no retry counts."""
    async def scenario(s, base, gw, fleet):
        down, up = fleet
        down.hold.clear()
        up.hold.clear()
        gw.healthy[up.url] = False   # the first request goes to `down`...
        first = asyncio.ensure_future(_chat(s, base))
        await _until(lambda: down.seen == 1)
        gw.healthy[up.url] = True    # ...and a second one fills `up` meanwhile
        second = asyncio.ensure_future(_chat(s, base))
        await _until(lambda: up.seen == 1)
        down.hold.set()
        status, body, _ = await first
        assert (status, body) == (503, {"error": "down"})
        assert gw.num_retries == 0
        up.hold.set()
        assert (await second)[0] == 200

    _run(scenario, lambda: [Backend("down", status=503), Backend("up")], max_inflight=1)


def test_a_backend_that_drops_the_connection_before_answering_is_not_retried():
    """It may have run the completion: only a refused connect is retried."""
    async def scenario(s, base, gw, fleet):
        (ok,) = fleet
        gw.inflight[ok.url] = 1   # least-loaded picks the dropping backend first
        status, body, _ = await _chat(s, base)
        assert status == 502
        assert body == {"error": f"replica {gw.replica_label(gw.targets[0])} unavailable"}
        assert (ok.seen, gw.num_retries) == (0, 0)

    async def drop(reader, writer):
        await reader.readuntil(b"\r\n\r\n")
        writer.close()

    async def main():
        server = await asyncio.start_server(drop, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        try:
            await _serve(scenario, [Backend("ok")], extra=[f"http://127.0.0.1:{port}"])
        finally:
            server.close()

    asyncio.run(main())


def test_an_unreachable_replica_is_named_by_its_label_not_its_address():
    """Backend addresses are for the admin routes only."""
    async def scenario(s, base, gw, fleet):
        status, body, _ = await _chat(s, base)
        assert status == 502
        assert body == {"error": f"replica {gw.replica_label(gw.targets[0])} unavailable"}

    _run(scenario, [], dead=1)


def test_a_failed_answer_is_kept_whole_when_it_arrives_in_parts():
    async def slow_503(request):
        resp = web.StreamResponse(status=503, headers={"Content-Type": "application/json"})
        await resp.prepare(request)
        await resp.write(b'{"error": ')
        await asyncio.sleep(0.05)   # the rest of the body trails
        await resp.write(b'"busy"}')
        await resp.write_eof()
        return resp

    async def scenario(s, base, gw, fleet):
        async with s.post(f"{base}/v1/chat/completions", json={}, headers=KEY) as r:
            assert (r.status, await r.text()) == (503, '{"error": "busy"}')

    async def main():
        app = web.Application()
        app.add_routes([web.post("/v1/chat/completions", slow_503)])
        server = TestServer(app)
        await server.start_server()
        try:
            await _serve(scenario, [], extra=[f"http://127.0.0.1:{server.port}"])
        finally:
            await server.close()

    asyncio.run(main())


# ------------------------------------------------------------------- sticky -- #


def test_a_session_sticks_to_one_replica_while_others_spread():
    async def scenario(s, base, gw, fleet):
        first = {(await _chat(s, base, session="alice"))[1]["backend"] for _ in range(5)}
        assert len(first) == 1
        spread = {(await _chat(s, base, session=f"user-{i}"))[1]["backend"]
                  for i in range(20)}
        assert len(spread) > 1

    _run(scenario, lambda: [Backend(f"b{i}") for i in range(3)])


def test_a_session_moves_only_when_its_replica_leaves():
    async def scenario(s, base, gw, fleet):
        home = {(await _chat(s, base, session=f"u{i}"))[1]["backend"]: i
                for i in range(30)}
        by_name = {b.name: b for b in fleet}
        gone = next(iter(home))
        await _push(s, base, [b.url for b in fleet if b.name != gone])
        for name, i in home.items():
            now = (await _chat(s, base, session=f"u{i}"))[1]["backend"]
            assert now != gone
            if name != gone:
                assert now == name   # sessions of the other replicas stay put
        assert by_name[gone].url not in gw.inflight

    _run(scenario, lambda: [Backend(f"b{i}") for i in range(3)])


def test_without_a_session_the_least_loaded_replica_wins():
    gw = Gateway(["http://a", "http://b"])
    gw.healthy.update({"http://a": True, "http://b": True})
    gw.inflight["http://a"] = 2
    assert gw.pick() == "http://b"


def test_an_idle_fleet_takes_turns():
    gw = Gateway(["http://a", "http://b", "http://c"])
    gw.healthy.update(dict.fromkeys(gw.targets, True))
    assert sorted(gw.pick() for _ in range(6)) == ["http://a", "http://a", "http://b",
                                                  "http://b", "http://c", "http://c"]


def test_sequential_requests_alternate_over_two_replicas():
    async def scenario(s, base, gw, fleet):
        served = [(await _chat(s, base))[1]["backend"] for _ in range(4)]
        assert sorted(served) == ["a", "a", "b", "b"]

    _run(scenario, lambda: [Backend("a"), Backend("b")])


# ---------------------------------------------------------------- admission -- #


def test_a_full_fleet_answers_429_with_retry_after_and_admin_reads_pass():
    async def scenario(s, base, gw, fleet):
        (b,) = fleet
        b.hold.clear()
        pending = asyncio.ensure_future(_chat(s, base))
        await _until(lambda: gw.inflight[b.url] == 1)
        got, _, headers = await _chat(s, base)
        assert got == 429 and headers["Retry-After"] == "1"
        async with s.get(f"{base}/metrics", headers=ADMIN) as r:
            assert r.status == 200   # the dashboard still sees the fleet
        b.hold.set()
        assert (await pending)[0] == 200
        assert (await _chat(s, base))[0] == 200
        assert (await _health(s, base))["overloaded"] == 1

    _run(scenario, lambda: [Backend("b")], max_inflight=1)


def test_a_burst_takes_only_the_slots_there_are():
    """Every request of a burst arrives before any is forwarded, its body trailing
    its headers as a real client's may: the cap must hold for all of them, not
    only once one is already in flight."""
    async def call(base: str) -> int:
        reader, writer = await asyncio.open_connection("127.0.0.1", int(base.rsplit(":", 1)[1]))
        body = b'{"m": 1}'
        writer.write(b"POST /v1/chat/completions HTTP/1.1\r\nHost: gw\r\n"
                     b"Authorization: Bearer k\r\nContent-Type: application/json\r\n"
                     b"Content-Length: %d\r\nConnection: close\r\n\r\n" % len(body))
        await writer.drain()
        await asyncio.sleep(0.05)   # the body trails the headers
        writer.write(body)
        await writer.drain()
        status = int((await reader.readline()).split()[1])
        await reader.read()
        writer.close()
        return status

    async def scenario(s, base, gw, fleet):
        (b,) = fleet
        b.hold.clear()
        burst = [asyncio.ensure_future(call(base)) for _ in range(6)]
        await _until(lambda: sum(f.done() for f in burst) == 4)
        b.hold.set()
        assert sorted([await f for f in burst]) == [200, 200, 429, 429, 429, 429]
        assert b.seen == 2

    _run(scenario, lambda: [Backend("b")], max_inflight=2)


# ------------------------------------------------------------- slow or dead -- #


def test_a_long_silent_generation_on_a_healthy_backend_is_not_cut_off():
    """vLLM sends a non-streaming answer only once the whole generation is done:
    silence from a backend whose health holds is no reason to give up on it."""
    async def scenario(s, base, gw, fleet):
        (b,) = fleet
        b.hold.clear()
        call = asyncio.ensure_future(_chat(s, base))
        await _until(lambda: b.seen == 1)
        for _ in range(3):
            await gw.probe_once()   # it stays healthy while it works
        b.hold.set()
        assert (await call)[0] == 200

    _run(scenario, lambda: [Backend("b")])


def test_requests_hung_on_a_backend_that_stops_answering_its_health_are_ended():
    """A wedged engine that keeps its connections open would otherwise pin every
    request (and its in-flight slot) forever: after 3 failed probes in a row the
    gateway gives up on what has heard nothing from it for a while, and tells
    the client so."""
    clock = Clock()

    async def scenario(s, base, gw, fleet):
        (b,) = fleet
        b.hold.clear()
        call = asyncio.ensure_future(_chat(s, base))
        await _until(lambda: b.seen == 1)
        b.health_status = 503
        clock.now = 60.0
        for _ in range(2):
            await gw.probe_once()
        await asyncio.sleep(0.05)
        assert not call.done()   # one or two bad probes may be a blip
        await gw.probe_once()
        status, body, _ = await asyncio.wait_for(call, 5)
        assert (status, body) == (502, {"error": f"replica {gw.replica_label(b.url)} unavailable"})
        assert gw.inflight[b.url] == 0
        snap = gw.meter.snapshot()["counters"][0]
        assert (snap["requests"], snap["errors"], snap["incomplete"]) == (1, 1, 0)
        b.hold.set()

    _run(scenario, lambda: [Backend("b")], clock=clock)


def test_a_request_sent_to_a_target_that_stays_dead_is_ended_too():
    """The third failed probe is not the only one that ends requests: one sent
    later to a target that never came back must not hang either."""
    clock = Clock()

    async def scenario(s, base, gw, fleet):
        (b,) = fleet
        b.hold.clear()
        b.health_status = 503
        for _ in range(3):
            await gw.probe_once()
        late = asyncio.ensure_future(_chat(s, base))   # the only target: still tried
        await _until(lambda: b.seen == 1)
        await gw.probe_once()
        await asyncio.sleep(0.05)
        assert not late.done()   # just sent: not silent for long yet
        clock.now = 60.0
        await gw.probe_once()
        assert (await asyncio.wait_for(late, 5))[0] == 502
        b.hold.set()

    _run(scenario, lambda: [Backend("b")], clock=clock)


def test_a_stream_still_receiving_survives_failed_probes_while_a_silent_request_ends():
    """A replica whose health answers slowly under load must not lose the streams
    it is still sending: only what heard nothing for a while is ended."""
    clock = Clock()

    async def scenario(s, base, gw, fleet):
        (b,) = fleet
        b.hold.clear()
        b.tick.clear()
        silent = asyncio.ensure_future(_chat(s, base))
        await _until(lambda: b.seen == 1)
        async with s.post(f"{base}/v1/completions", json={"stream": True},
                          headers=KEY) as r:
            assert await r.content.readline() == b"data: 1\n"
            clock.now = 60.0
            b.tick.set()   # the stream makes progress at t=60; `silent` does not
            while await r.content.readline() != b"data: 2\n":
                pass
            b.health_status = 503
            for _ in range(3):
                await gw.probe_once()
            assert (await asyncio.wait_for(silent, 5))[0] == 502
            b.hold.set()
            assert r.status == 200
            assert b"[DONE]" in await r.read()

    _run(scenario, lambda: [Backend("b")], clock=clock)


def test_a_hung_backend_whose_health_still_passes_times_out_with_504():
    """A backend can hang while its /health keeps answering (a pipeline's first
    stage answers it for the whole pipeline): the read timeout ends the request."""
    async def scenario(s, base, gw, fleet):
        (b,) = fleet
        b.hold.clear()
        status, body, _ = await _chat(s, base)
        assert (status, body) == (504, {"error": f"replica {gw.replica_label(b.url)} "
                                                 "sent nothing for 0.2 s"})
        assert gw.inflight[b.url] == 0
        snap = gw.meter.snapshot()["counters"][0]
        assert (snap["requests"], snap["errors"]) == (1, 1)
        b.hold.set()

    _run(scenario, lambda: [Backend("b")], read_timeout_s=0.2)


def test_health_probes_pass_with_more_than_100_requests_in_flight():
    """Probes must not wait behind live requests for a pooled connection, and
    requests must not wait behind each other: a busy healthy fleet stays healthy
    and every request reaches a backend at once."""
    async def scenario(s, base, gw, fleet):
        for b in fleet:
            b.hold.clear()
        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as many:
            calls = [asyncio.ensure_future(_chat(many, base)) for _ in range(105)]
            await _until(lambda: sum(b.seen for b in fleet) >= 100)
            await asyncio.wait_for(gw.probe_once(), 2)
            assert all(gw.healthy.values())
            await _until(lambda: sum(b.seen for b in fleet) == 105)
            for b in fleet:
                b.hold.set()
            assert {(await c)[0] for c in calls} == {200}
        assert gw.num_retries == 0

    _run(scenario, lambda: [Backend("a"), Backend("b")])


# ------------------------------------------------------------ client hang-up -- #


def _usage_row(gw: Gateway) -> dict:
    (row,) = gw.meter.snapshot()["counters"]
    return row


def test_a_client_that_hangs_up_on_a_whole_answer_ends_it_on_the_backend():
    """The backend sees its caller leave (vLLM then stops generating), the in-flight
    slot is free, and the request is metered incomplete (no answer, no usage)."""
    async def scenario(s, base, gw, fleet):
        (b,) = fleet
        b.hold.clear()   # the answer takes as long as a long generation
        with pytest.raises(asyncio.TimeoutError):
            async with s.post(f"{base}/v1/chat/completions", json={}, headers=KEY,
                              timeout=aiohttp.ClientTimeout(total=0.2)) as r:
                await r.read()
        await _until(lambda: b.ended == 1 and gw.inflight[b.url] == 0)
        row = _usage_row(gw)
        assert (row["requests"], row["incomplete"], row["errors"]) == (1, 1, 0)
        assert gw.healthy[b.url]

    _run(scenario, lambda: [Backend("b")])


def test_a_client_that_hangs_up_mid_stream_ends_it_on_the_backend():
    async def scenario(s, base, gw, fleet):
        (b,) = fleet
        b.tick.clear()   # one event, then nothing for as long as the client waits
        async with s.post(f"{base}/v1/completions", json={"stream": True},
                          headers=KEY) as r:
            assert await r.content.readline() == b"data: 1\n"
            r.close()
        await _until(lambda: b.ended == 1 and gw.inflight[b.url] == 0)
        row = _usage_row(gw)
        assert (row["requests"], row["incomplete"], row["errors"]) == (1, 1, 0)

    _run(scenario, lambda: [Backend("b")])


# ----------------------------------------------------------------- draining -- #


def test_a_draining_target_finishes_its_requests_takes_no_new_ones_then_goes():
    async def scenario(s, base, gw, fleet):
        old, new = fleet
        gw.inflight[new.url] = 1   # the slow request lands on `old`
        old.hold.clear()
        slow = asyncio.ensure_future(_chat(s, base))
        await _until(lambda: old.seen == 1)
        gw.inflight[new.url] = 0
        await _push(s, base, [new.url], draining=[old.url])
        health = await _health(s, base)
        old_health = health["targets"][old.url]
        assert {k: old_health[k] for k in ("healthy", "inflight", "draining")} == {
            "healthy": True, "inflight": 1, "draining": True}
        assert health["version"] == GATEWAY_VERSION
        for _ in range(3):
            assert (await _chat(s, base))[1]["backend"] == "new"
        # a later push that leaves the drain out does not cut it short
        await _push(s, base, [new.url])
        assert old.url in (await _health(s, base))["targets"]
        old.hold.set()
        assert (await slow)[1]["backend"] == "old"
        assert old.url not in (await _health(s, base))["targets"]
        assert old.seen == 1

    _run(scenario, lambda: [Backend("old"), Backend("new")])


def test_an_idle_draining_target_goes_at_once():
    async def scenario(s, base, gw, fleet):
        old, new = fleet
        body = await _push(s, base, [new.url], draining=[old.url])
        assert body == {"targets": [new.url], "draining": [], "weights": {new.url: 1.0}}
        assert old.url not in gw.inflight

    _run(scenario, lambda: [Backend("old"), Backend("new")])


def test_a_drain_that_runs_out_of_time_drops_the_target_and_ends_its_requests():
    clock = Clock()

    async def scenario(s, base, gw, fleet):
        old, new = fleet
        gw.inflight[new.url] = 1
        old.hold.clear()
        slow = asyncio.ensure_future(_chat(s, base))
        await _until(lambda: old.seen == 1)
        await _push(s, base, [new.url], draining=[old.url])
        clock.now = 119.0
        assert old.url in (await _health(s, base))["targets"]
        clock.now = 120.0
        assert old.url not in (await _health(s, base))["targets"]
        assert (await asyncio.wait_for(slow, 5))[0] == 502
        assert old.url not in gw.inflight   # the late finish resurrects nothing
        old.hold.set()

    _run(scenario, lambda: [Backend("old"), Backend("new")], clock=clock)


def test_requests_to_a_target_a_push_drops_are_ended():
    async def scenario(s, base, gw, fleet):
        old, new = fleet
        gw.inflight[new.url] = 1
        old.hold.clear()
        slow = asyncio.ensure_future(_chat(s, base))
        await _until(lambda: old.seen == 1)
        await _push(s, base, [new.url])
        assert (await asyncio.wait_for(slow, 5))[0] == 502
        assert old.url not in gw.inflight
        old.hold.set()

    _run(scenario, lambda: [Backend("old"), Backend("new")])


def test_a_stream_cut_when_its_target_is_dropped_counts_as_an_error_and_incomplete():
    async def scenario(s, base, gw, fleet):
        old, new = fleet
        gw.inflight[new.url] = 1
        old.tick.clear()
        async with s.post(f"{base}/v1/completions", json={"stream": True},
                          headers=KEY) as r:
            assert await r.content.readline() == b"data: 1\n"
            await _push(s, base, [new.url])
            assert b"[DONE]" not in await r.read()
        snap = gw.meter.snapshot()["counters"][0]
        assert (snap["requests"], snap["errors"], snap["incomplete"]) == (1, 1, 1)
        old.tick.set()

    _run(scenario, lambda: [Backend("old"), Backend("new")])


def test_a_draining_target_is_still_probed():
    """A draining replica that dies must not hold its last requests (and the
    drain) until the drain runs out of time."""
    clock = Clock()

    async def scenario(s, base, gw, fleet):
        old, new = fleet
        gw.inflight[new.url] = 1
        old.hold.clear()
        slow = asyncio.ensure_future(_chat(s, base))
        await _until(lambda: old.seen == 1)
        await _push(s, base, [new.url], draining=[old.url])
        old.health_status = 503
        clock.now = 60.0
        for _ in range(3):
            await gw.probe_once()
        assert (await asyncio.wait_for(slow, 5))[0] == 502
        assert old.url not in (await _health(s, base))["targets"]
        old.hold.set()

    _run(scenario, lambda: [Backend("old"), Backend("new")], clock=clock)


def test_listing_a_draining_target_again_brings_it_back():
    gw = Gateway(["http://a", "http://b"], health_interval_s=3600)
    gw.inflight["http://a"] = 1
    gw.retarget(["http://b"], ["http://a"])
    assert gw.draining.keys() == {"http://a"}
    gw.retarget(["http://a", "http://b"])
    assert not gw.draining and gw.targets == ["http://a", "http://b"]


def test_draining_an_unknown_target_is_ignored():
    gw = Gateway(["http://a"], health_interval_s=3600)
    gw.retarget(["http://a"], ["http://elsewhere"])
    assert not gw.draining and "http://elsewhere" not in gw.inflight


# ------------------------------------------------------------------ metrics -- #


VLLM_METRICS = """# HELP vllm:num_requests_running Number of requests running.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{model_name="m"} 2.0
# HELP vllm:e2e_request_latency_seconds Latency.
# TYPE vllm:e2e_request_latency_seconds histogram
vllm:e2e_request_latency_seconds_bucket{le="1.0",model_name="m"} 3.0
vllm:e2e_request_latency_seconds_count{model_name="m"} 3.0
"""


def test_fleet_metrics_label_every_replica_and_add_the_routers_own():
    async def scenario(s, base, gw, fleet):
        async with s.get(f"{base}/metrics", headers=KEY) as r:
            assert r.status == 200
            text = await r.text()
        lines = text.splitlines()
        a, b = (gw.replica_label(x.url) for x in fleet)
        assert lines.count("# TYPE vllm:num_requests_running gauge") == 1
        assert f'vllm:num_requests_running{{replica="{a}",model_name="m"}} 2.0' in lines
        assert f'vllm:num_requests_running{{replica="{b}",model_name="m"}} 2.0' in lines
        # a histogram's series stay under their family's header
        hist = lines.index("# TYPE vllm:e2e_request_latency_seconds histogram")
        assert lines[hist + 1].startswith(
            f'vllm:e2e_request_latency_seconds_bucket{{replica="{a}"')
        assert f'panofabric_gateway_inflight{{replica="{b}"}} 0' in lines
        assert 'panofabric_gateway_rejected_total{reason="capacity"} 0' in lines
        assert "127.0.0.1" not in text   # no backend addresses
        async with s.get(f"{base}/metrics") as r:
            assert r.status == 401

    _run(scenario, lambda: [Backend("a", metrics=VLLM_METRICS),
                            Backend("b", metrics=VLLM_METRICS)])


def test_a_replica_whose_metrics_fail_is_left_out():
    async def scenario(s, base, gw, fleet):
        async with s.get(f"{base}/metrics", headers=ADMIN) as r:
            text = await r.text()
        (b,) = fleet
        label = gw.replica_label(b.url)
        assert f'vllm:num_requests_running{{replica="{label}",model_name="m"}} 2.0' in text
        assert text.count(',model_name="m"} 2.0') == 1   # nothing for the dead one

    _run(scenario, lambda: [Backend("b", metrics=VLLM_METRICS)], dead=1)


def test_an_unhealthy_replica_is_not_scraped():
    """A replica the health probe gave up on may be blackholed: scraping it would
    hold the whole reply past the dashboard proxy's timeout."""
    async def scenario(s, base, gw, fleet):
        down, up = fleet
        gw.healthy[down.url] = False
        down.metrics = "never read"
        async with s.get(f"{base}/metrics", headers=ADMIN) as r:
            text = await r.text()
        assert "never read" not in text
        label = gw.replica_label(up.url)
        assert f'vllm:num_requests_running{{replica="{label}",model_name="m"}} 2.0' in text

    _run(scenario, lambda: [Backend("down", metrics=VLLM_METRICS),
                            Backend("up", metrics=VLLM_METRICS)])


def test_a_replicas_label_survives_a_fleet_change():
    """A label is the target's own, not its place in the list: a scale-down that
    shifts the list must not hand one replica's series to another."""
    async def scenario(s, base, gw, fleet):
        first, second = fleet
        await _push(s, base, [second.url])
        async with s.get(f"{base}/metrics", headers=ADMIN) as r:
            text = await r.text()
        assert f'replica="{gw.replica_label(second.url)}",model_name' in text
        assert gw.replica_label(first.url) != gw.replica_label(second.url)

    _run(scenario, lambda: [Backend("a", metrics=VLLM_METRICS),
                            Backend("b", metrics=VLLM_METRICS)])


def test_a_replica_that_stops_answering_keeps_its_counters_not_its_gauges():
    """Summed fleet counters must not dip and spike when one replica flaps."""
    async def scenario(s, base, gw, fleet):
        (b,) = fleet
        series = f'vllm:e2e_request_latency_seconds_count{{replica="{gw.replica_label(b.url)}",'
        async with s.get(f"{base}/metrics", headers=ADMIN) as r:
            assert series in await r.text()
        gw.healthy[b.url] = False
        async with s.get(f"{base}/metrics", headers=ADMIN) as r:
            text = await r.text()
        assert series in text
        assert "vllm:num_requests_running{" not in text   # a gauge would be stale

    _run(scenario, lambda: [Backend("b", metrics=VLLM_METRICS)])


@pytest.mark.parametrize(("sample", "labelled"), [
    ("x 1", 'x{replica="7"} 1'),
    ("x{} 1", 'x{replica="7"} 1'),
    ('x{a="b"} 1 123', 'x{replica="7",a="b"} 1 123'),
])
def test_merge_metrics_adds_the_replica_label(sample, labelled):
    assert merge_metrics([("7", sample)]).splitlines() == [labelled]


def test_merge_metrics_of_nothing_is_empty():
    assert merge_metrics([]) == ""


def test_monotonic_only_keeps_a_kept_familys_help_and_no_other():
    text = ("# HELP g a gauge\n# TYPE g gauge\ng 1\n"
            "# HELP c a counter\n# TYPE c counter\nc_total 5\n"
            "# HELP g2 another gauge\n# TYPE g2 gauge\ng2 3\n")
    assert monotonic_only(text) == "# HELP c a counter\n# TYPE c counter\nc_total 5"


def test_replica_labels_are_keyed_with_the_gateway_secret():
    """Stable for one gateway's secret, opaque without it."""
    t = "http://10.0.0.1:8000"
    one = Gateway([t], admin_token="one")
    assert one.replica_label(t) == Gateway([t], admin_token="one").replica_label(t)
    assert one.replica_label(t) != Gateway([t], admin_token="two").replica_label(t)
    assert one.replica_label(t) != hashlib.sha256(t.encode()).hexdigest()[:8]
    # with no admin token, a secret of its own
    assert Gateway([t]).replica_label(t) != Gateway([t]).replica_label(t)
