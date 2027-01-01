# Copyright (c) Panocular AI.
#
# The gateway holds a replica that reports a GPU fault (gateway/fleet.py): no new
# requests, the ones in flight finish (ended at the drain deadline), shown as draining
# with the fault's code in /gateway/health and /metrics. Fake backends over real
# sockets, serving the replica's GET /gpu/health as serve/gpu_health.py does.

from __future__ import annotations

import asyncio

from aiohttp import web

from panoengine.serve.gateway import Gateway
from panoengine.serve.gateway.fleet import gpu_fault, gpu_loads, gpu_report
from panoengine.serve.tests.test_gateway_routing import (
    ADMIN,
    KEY,
    Backend,
    Clock,
    _chat,
    _health,
    _push,
    _run,
    _until,
)

HEALTHY = {"state": "healthy", "fault": None, "detail": None, "gpus": []}


def _sick(fault: str = "gpu_ecc") -> dict:
    return {"state": "unhealthy", "fault": fault, "detail": "GPU 0: 2 uncorrectable",
            "gpus": []}


class GpuBackend(Backend):
    """A fake replica that also serves /gpu/health (`gpu`; None: 404, an older
    engine), and remembers the bearer each GPU probe sent."""

    def __init__(self, name: str, **kw) -> None:
        self.gpu: dict | None = HEALTHY
        self.gpu_auth: list[str | None] = []
        super().__init__(name, **kw)

    def _app(self) -> web.Application:
        app = super()._app()

        async def gpu(request):
            self.gpu_auth.append(request.headers.get("Authorization"))
            if self.gpu is None:
                return web.Response(status=404)
            return web.json_response(self.gpu)

        app.router.add_get("/gpu/health", gpu)
        return app


def _pair() -> list[Backend]:
    return [GpuBackend("sick"), GpuBackend("well")]


def test_a_replica_with_a_gpu_fault_takes_no_new_requests_and_its_last_ones_finish():
    async def scenario(s, base, gw, fleet):
        sick, well = fleet
        gw.inflight[well.url] = 1   # the slow request lands on `sick`
        sick.hold.clear()
        slow = asyncio.ensure_future(_chat(s, base))
        await _until(lambda: sick.seen == 1)
        gw.inflight[well.url] = 0
        sick.gpu = _sick()
        await gw.probe_once()
        assert sick.gpu_auth[-1] == "Bearer up"   # the replica's route is behind the key
        health = (await _health(s, base))["targets"]
        assert {k: health[sick.url][k] for k in ("healthy", "inflight", "draining",
                                                 "drain_reason")} == {
            "healthy": True, "inflight": 1, "draining": True, "drain_reason": "gpu_ecc"}
        assert (health[well.url]["draining"], health[well.url]["drain_reason"]) == (
            False, None)
        for _ in range(4):
            assert (await _chat(s, base))[1]["backend"] == "well"
        sick.hold.set()
        assert (await slow)[:2] == (200, {"backend": "sick"})   # it finished
        assert sick.seen == 1
        # held, not dropped: the control plane's list is the control plane's
        assert gw.targets == [sick.url, well.url]
        assert gw.fleet.held[sick.url].fault == "gpu_ecc"

    _run(scenario, _pair, upstream_key="up")


def test_a_held_replica_shows_in_metrics_and_public_health():
    async def scenario(s, base, gw, fleet):
        sick, well = fleet
        sick.gpu = _sick("gpu_row_remap")
        await gw.probe_once()
        async with s.get(f"{base}/metrics", headers=KEY) as r:
            text = await r.text()
        label = gw.replica_label(sick.url)
        assert f'panofabric_gateway_replica_draining{{replica="{label}"}} 1' in text
        other = gw.replica_label(well.url)
        assert f'panofabric_gateway_replica_draining{{replica="{other}"}} 0' in text
        assert (f'panofabric_gateway_replica_gpu_fault{{replica="{label}",'
                'fault="gpu_row_remap"} 1') in text
        assert "panofabric_gateway_draining 1" in text
        async with s.get(f"{base}/health") as r:
            assert (await r.json()) == {"healthy_targets": 1}
        async with s.get(f"{base}/gateway/health", headers=ADMIN) as r:
            assert "gpu-health" in (await r.json())["capabilities"]

    _run(scenario, _pair)


def test_what_a_held_replica_still_has_in_flight_is_ended_at_the_deadline():
    clock = Clock()

    async def scenario(s, base, gw, fleet):
        sick, well = fleet
        gw.inflight[well.url] = 1
        sick.hold.clear()
        slow = asyncio.ensure_future(_chat(s, base))
        await _until(lambda: sick.seen == 1)
        gw.inflight[well.url] = 0
        sick.gpu = _sick("gpu_lost")
        await gw.probe_once()
        clock.now = 119.0
        await _health(s, base)   # each read (and each health pass) finishes drains
        await asyncio.sleep(0.05)
        assert not slow.done()
        clock.now = 120.0
        await _health(s, base)
        assert (await asyncio.wait_for(slow, 5))[0] == 502
        assert sick.url in gw.targets   # still held, still listed
        sick.hold.set()

    _run(scenario, _pair, clock=clock)


def test_the_last_healthy_replica_is_not_held_until_another_is_there():
    async def scenario(s, base, gw, fleet):
        sick, well = fleet
        gw.healthy[well.url] = False   # cold-starting
        well.health_status = 503
        sick.gpu = _sick()
        await gw.probe_once()
        assert not gw.fleet.held
        assert (await _chat(s, base))[1]["backend"] == "sick"

        async def said() -> tuple:
            target = (await _health(s, base))["targets"][sick.url]
            return target["draining"], target["drain_reason"], target["gpu_fault"]

        # not held, but its fault is there for the control plane to read
        assert await said() == (False, None, "gpu_ecc")
        assert (await _health(s, base))["targets"][well.url]["gpu_fault"] is None
        well.health_status = 200
        await gw.probe_once()   # `sick` is probed before `well` is seen healthy again
        assert not gw.fleet.held
        await gw.probe_once()
        assert sick.url in gw.fleet.held and not gw.fleet.spared
        assert await said() == (True, "gpu_ecc", "gpu_ecc")
        assert (await _chat(s, base))[1]["backend"] == "well"

    _run(scenario, _pair)


def test_a_hold_is_one_way_until_the_target_is_dropped():
    async def scenario(s, base, gw, fleet):
        sick, well = fleet
        sick.gpu = _sick("gpu_throttle")
        await gw.probe_once()
        sick.gpu = HEALTHY   # the slowdown passed: it stays held
        await gw.probe_once()
        assert sick.url in gw.fleet.held
        await _push(s, base, [sick.url, well.url])   # listed again: still held
        assert sick.url in gw.fleet.held
        # the control plane drains it: shown with its reason until it is dropped
        sick.hold.clear()
        gw.inflight[sick.url] = 1
        body = await _push(s, base, [well.url], draining=[sick.url])
        assert body["targets"] == [well.url]
        target = (await _health(s, base))["targets"][sick.url]
        assert (target["draining"], target["drain_reason"]) == (True, "gpu_throttle")
        gw.inflight[sick.url] = 0
        await _push(s, base, [well.url])
        assert sick.url not in gw.fleet.held and sick.url not in gw.inflight
        sick.hold.set()

    _run(scenario, _pair)


def test_an_older_replica_or_an_unknown_report_holds_nothing():
    async def scenario(s, base, gw, fleet):
        sick, well = fleet
        too_big = {"state": "unhealthy", "fault": "gpu_ecc", "detail": "x" * 70_000}
        reports = (None, {"state": "unknown", "fault": None},
                   {"state": "unhealthy", "fault": "gpu_on_fire"}, too_big)
        for report in reports:
            sick.gpu = report
            await gw.probe_once()
            assert not gw.fleet.held
        well.health_status = 503   # `sick` is the last one left: nor is a fault reported
        for report in reports:
            sick.gpu = report
            await gw.probe_once()
            assert not gw.fleet.spared
            assert (await _health(s, base))["targets"][sick.url]["gpu_fault"] is None

    _run(scenario, _pair)


def test_a_replica_that_fails_health_is_not_read_for_gpu_faults():
    async def scenario(s, base, gw, fleet):
        sick, well = fleet
        sick.health_status = 503
        sick.gpu = _sick()
        await gw.probe_once()
        assert not gw.fleet.held and not sick.gpu_auth

    _run(scenario, _pair)


def test_each_probe_keeps_how_hard_a_replicas_gpus_work_also_while_it_is_held():
    async def scenario(s, base, gw, fleet):
        sick, well = fleet
        gpu = {"index": 0, "uuid": "GPU-a", "load": 0.5, "memory_used": 1, "memory_total": 2,
               "temperature_c": 60, "power_w": 300.0}
        said = {k: v for k, v in gpu.items() if k != "uuid"}
        sick.gpu, well.gpu = {**_sick(), "gpus": [gpu]}, None   # an older engine's 404
        await gw.probe_once()
        assert gw.fleet.held and gw.fleet.gpus == {sick.url: [said], well.url: []}
        sick.gpu = {**_sick(), "gpus": [{**gpu, "load": 0.0}]}
        await gw.probe_once()
        assert gw.fleet.gpus[sick.url] == [{**said, "load": 0.0}]
        await _push(s, base, [well.url])
        assert sick.url not in gw.fleet.gpus

    _run(scenario, _pair)


def test_gpu_loads_reads_numbers_only():
    odd = {"index": 0, "load": "high", "memory_used": float("nan"), "power_w": 1}
    assert gpu_loads({"gpus": [odd, 3, {"index": 1}]}) == [
        {"index": 0, "load": None, "memory_used": None, "memory_total": None,
         "temperature_c": None, "power_w": 1}]
    assert gpu_loads({"gpus": "x"}) == gpu_loads({}) == []


def test_gpu_fault_reads_only_known_codes():
    assert gpu_fault(gpu_report(b'{"state": "unhealthy", "fault": "gpu_ecc", "detail": "x"}')) == (
        "gpu_ecc", "x")
    assert gpu_fault(gpu_report(b'{"state": "unhealthy", "fault": "gpu_lost"}')) == ("gpu_lost", "")
    long = '{"state": "unhealthy", "fault": "gpu_ecc", "detail": "' + "d" * 999 + '"}'
    assert gpu_fault(gpu_report(long.encode())) == ("gpu_ecc", "d" * 300)
    for body in (b"", b"[]", b"not json", b'{"state": "healthy", "fault": "gpu_ecc"}',
                 b'{"state": "unhealthy", "fault": 3}'):
        assert gpu_fault(gpu_report(body)) is None


def test_a_held_target_is_kept_through_a_retarget_that_keeps_it():
    gw = Gateway(["http://a", "http://b"], health_interval_s=3600)
    gw.healthy.update({"http://a": True, "http://b": True})
    gw.fleet._hold("http://a", "gpu_ecc", "")
    assert gw.pick() == "http://b"
    gw.retarget(["http://a", "http://b", "http://c"])
    assert "http://a" in gw.fleet.held
    gw.retarget(["http://b"])
    assert not gw.fleet.held
