# Copyright (c) Panocular AI.
#
# Machines that come and go (gateway/fleet.py): a replica that answered its probes once
# and then fails one is away. When the probe could not connect, its requests with no
# answer yet go to another replica at once; a probe answered late ends nothing early. It
# is skipped until a probe finds it back, a fleet whose every replica has failed three
# probes answers 503 with Retry-After, and a targets push may give a replica its own
# admission cap. Fake backends over real sockets; needs only aiohttp (no torch).

from __future__ import annotations

import asyncio

import pytest

from panoengine.serve.gateway import Gateway
from panoengine.serve.gateway import fleet as fleet_mod
from panoengine.serve.gateway.sleep import UNAVAILABLE_HEADER
from panoengine.serve.tests.test_gateway_routing import (
    ADMIN,
    Backend,
    _chat,
    _run,
    _serve,
    _until,
)


def _pair() -> list[Backend]:
    return [Backend("pc"), Backend("other")]


async def _switch_off(backend: Backend) -> None:
    """Its machine goes away: nothing takes a new connection (what it holds stays)."""
    for site in list(backend.server.runner.sites):
        await site.stop()


def test_a_request_to_a_replica_that_went_away_is_answered_by_another_at_once():
    async def scenario(s, base, gw, fleet):
        pc, other = fleet
        await gw.probe_once()   # both answer: both proven
        gw.inflight[other.url] = 1   # the request lands on the PC
        pc.hold.clear()
        waiting = asyncio.ensure_future(_chat(s, base))
        await _until(lambda: pc.seen == 1)
        gw.inflight[other.url] = 0
        await _switch_off(pc)
        await gw.probe_once()   # its first failed probe, not its third
        status, body, _ = await asyncio.wait_for(waiting, 5)
        assert (status, body) == (200, {"backend": "other"})
        assert (await _chat(s, base))[1] == {"backend": "other"}   # skipped while away
        pc.hold.set()

    _run(scenario, _pair)


def test_a_replica_that_answers_its_probe_late_keeps_its_requests(monkeypatch):
    """A busy card, or a network hiccup: it is still working on the request, so sending
    it elsewhere would only compute it twice."""
    monkeypatch.setattr(fleet_mod, "PROBE_TIMEOUT_S", 0.2)

    async def scenario(s, base, gw, fleet):
        pc, other = fleet
        await gw.probe_once()
        gw.inflight[other.url] = 1
        pc.hold.clear()
        waiting = asyncio.ensure_future(_chat(s, base))
        await _until(lambda: pc.seen == 1)
        pc.health_hold.clear()
        await gw.probe_once()   # times out: a miss, but it connected
        assert gw.healthy[pc.url] is False
        await asyncio.sleep(0.05)
        assert not waiting.done()
        pc.health_hold.set()
        pc.hold.set()
        assert (await asyncio.wait_for(waiting, 5))[:2] == (200, {"backend": "pc"})
        assert other.seen == 0

    _run(scenario, _pair)


def test_a_probe_that_hangs_does_not_delay_another_targets_miss():
    async def scenario(s, base, gw, fleet):
        slow, off = fleet   # probed in this order
        await gw.probe_once()
        slow.health_hold.clear()
        await _switch_off(off)
        probing = asyncio.ensure_future(gw.probe_once())
        await asyncio.wait_for(_until(lambda: gw.healthy[off.url] is False), 2)
        assert not probing.done()   # the slow one is still being asked
        slow.health_hold.set()
        await probing

    _run(scenario, lambda: [Backend("slow"), Backend("off")])


def test_a_replica_that_comes_back_takes_requests_again():
    async def scenario(s, base, gw, fleet):
        pc, other = fleet
        await gw.probe_once()
        pc.health_status = 503
        await gw.probe_once()
        pc.health_status = 200
        await gw.probe_once()
        gw.inflight[other.url] = 1
        assert (await _chat(s, base))[1] == {"backend": "pc"}

    _run(scenario, _pair)


def test_a_fleet_whose_every_replica_is_gone_answers_503_with_retry_after():
    async def scenario(s, base, gw, fleet):
        (pc,) = fleet
        await gw.probe_once()
        pc.health_status = 503
        for _ in range(2):
            await gw.probe_once()
            assert (await _chat(s, base))[0] == 200   # one missed probe turns none away
        await gw.probe_once()
        seen = pc.seen
        status, body, headers = await _chat(s, base)
        assert status == 503
        assert body["error"]["type"] == "endpoint_unavailable"
        assert headers[UNAVAILABLE_HEADER] == "away"
        assert f"in {int(headers['Retry-After'])} seconds" in body["error"]["message"]
        assert pc.seen == seen   # nothing more was sent into a machine that is not there

    _run(scenario, [Backend("pc")])


def test_a_lone_replica_keeps_what_it_has_in_flight_through_one_failed_probe():
    """Nothing else could take it: a replica that misses one probe but still answers
    keeps its requests (only the third failed probe in a row ends them)."""

    async def scenario(s, base, gw, fleet):
        (pc,) = fleet
        await gw.probe_once()
        pc.hold.clear()
        waiting = asyncio.ensure_future(_chat(s, base))
        await _until(lambda: pc.seen == 1)
        pc.health_status = 503
        await gw.probe_once()
        await asyncio.sleep(0.05)
        assert not waiting.done()
        pc.hold.set()
        assert (await asyncio.wait_for(waiting, 5))[:2] == (200, {"backend": "pc"})

    _run(scenario, [Backend("pc")])


def test_a_replica_that_never_answered_still_gets_requests():
    """A cold start is no machine that went away: with nothing else, it is tried."""

    async def scenario(s, base, gw, fleet):
        (pc,) = fleet
        gw.healthy[pc.url] = False   # never probed healthy
        assert (await _chat(s, base))[:2] == (200, {"backend": "pc"})

    _run(scenario, [Backend("pc")])


def test_a_small_model_that_went_away_hands_its_request_to_the_large_one():
    async def scenario(s, base, gw, fleet):
        large, small = fleet
        gw.retarget([large.url])
        gw.healthy[large.url] = True
        await gw.small.probe_once()
        small.hold.clear()
        waiting = asyncio.ensure_future(_chat(s, base))
        await _until(lambda: small.seen == 1)
        await _switch_off(small)
        await gw.small.probe_once()
        status, body, headers = await asyncio.wait_for(waiting, 5)
        assert (status, body) == (200, {"backend": "large"})
        assert headers["X-Model-Route"] == "escalated"
        small.hold.set()

    async def main():
        large, small = Backend("large"), Backend("small")
        await small.server.start_server()   # its address goes in the gateway's arguments
        await _serve(scenario, [large, small], extra=[], small_targets=[small.url],
                     small_max_bytes=1 << 20)

    asyncio.run(main())


def test_a_replica_with_a_cap_of_its_own_takes_no_more_than_that():
    async def scenario(s, base, gw, fleet):
        small_card, big = fleet
        async with s.post(f"{base}/gateway/targets", headers=ADMIN, json={
                "targets": [small_card.url, big.url], "caps": {small_card.url: 1}}) as r:
            assert r.status == 200
        gw.healthy.update(dict.fromkeys(gw.targets, True))
        gw.inflight[small_card.url] = 1
        gw.inflight[big.url] = 5
        assert gw.fleet.pick(cap=8) == big.url   # the small card is at its own cap
        assert gw.fleet.slots(8) == (3, 9)
        gw.inflight[big.url] = 8
        assert gw.fleet.pick(cap=8) is None
        assert gw.fleet.pick(cap=0) is not None   # the control plane's reads: no cap

    _run(scenario, _pair, max_inflight=8)


@pytest.mark.parametrize("cap", [0, -1, 1.5, "2"])
def test_a_cap_that_is_no_whole_number_above_zero_is_refused(cap):
    gw = Gateway(["http://a"])
    with pytest.raises(ValueError, match="target cap"):
        gw.fleet.retarget(["http://a"], caps={"http://a": cap})
