# Copyright (c) Panocular AI.
#
# Target weights on a replica fleet (fleet.py): a heavier target wins its share of
# sessions and prefix homes and takes more of the least-loaded picks; equal weights
# route exactly as unweighted hashing did. Needs only aiohttp (no torch).

from __future__ import annotations

import asyncio
import hashlib
from collections import Counter

import aiohttp
import pytest
from aiohttp import web

from panoengine.serve.gateway import Gateway
from panoengine.serve.gateway.app import app_runner
from panoengine.serve.gateway.fleet import PREFIX_SLACK, _rendezvous

ADMIN = {"Authorization": "Bearer adm"}
TARGETS = ["http://r0", "http://r1", "http://r2"]


def _fleet(weights: dict[str, float] | None = None) -> Gateway:
    gw = Gateway(list(TARGETS))
    gw.fleet.retarget(list(TARGETS), weights=weights)
    gw.healthy.update(dict.fromkeys(gw.targets, True))
    return gw


def _homes(gw: Gateway, n: int = 6000) -> Counter[str]:
    return Counter(gw.fleet.pick(prefix=f"conversation {i}") for i in range(n))


def test_prefix_homes_follow_the_weights():
    homes = _homes(_fleet({"http://r0": 4.0, "http://r1": 2.0}))   # r2 weighs 1
    total = sum(homes.values())
    for target, share in (("http://r0", 4 / 7), ("http://r1", 2 / 7), ("http://r2", 1 / 7)):
        assert abs(homes[target] / total - share) < 0.02, (target, homes)


def test_sessions_follow_the_weights_too():
    gw = _fleet({"http://r0": 3.0})
    picks = Counter(gw.fleet.pick(f"session {i}") for i in range(5000))
    assert abs(picks["http://r0"] / 5000 - 3 / 5) < 0.02


def test_equal_weights_keep_the_homes_unweighted_hashing_picked():
    """Unweighted rendezvous took the target with the largest digest: equal weights
    must not move a single conversation when a fleet's gateway is upgraded."""
    gw = _fleet()
    for i in range(500):
        key = f"conversation {i}"
        old = max(TARGETS, key=lambda t: hashlib.sha256(f"{key}\0{t}".encode()).digest())
        assert gw.fleet.pick(prefix=key) == old


def test_adding_a_target_moves_only_the_keys_it_wins():
    weights = {"http://r0": 2.0, "http://r1": 1.0, "http://r2": 1.0}
    gw = _fleet(weights)
    before = {i: gw.fleet.pick(prefix=f"k{i}") for i in range(3000)}
    gw.fleet.retarget([*TARGETS, "http://r3"], weights={**weights, "http://r3": 2.0})
    gw.healthy["http://r3"] = True
    after = {i: gw.fleet.pick(prefix=f"k{i}") for i in range(3000)}
    moved = [i for i in before if after[i] != before[i]]
    assert all(after[i] == "http://r3" for i in moved)
    assert abs(len(moved) / 3000 - 2 / 6) < 0.03


def test_least_loaded_compares_load_per_unit_of_weight():
    gw = _fleet({"http://r0": 2.0})
    gw.inflight.update({"http://r0": 3, "http://r1": 2, "http://r2": 2})
    assert gw.fleet.pick() == "http://r0"   # 1.5 per unit against 2
    gw.inflight["http://r0"] = 5
    assert gw.fleet.pick() in ("http://r1", "http://r2")   # 2.5 against 2


def test_a_heavy_home_keeps_its_prefix_up_to_its_share_of_the_load_plus_the_slack():
    gw = _fleet({"http://r0": 4.0})
    key = next(f"p{i}" for i in range(100) if gw.fleet.pick(prefix=f"p{i}") == "http://r0")
    gw.inflight.update({"http://r1": 2, "http://r2": 2})   # least loaded: 2 per unit
    gw.inflight["http://r0"] = 4 * 2 + PREFIX_SLACK
    assert gw.fleet.pick(prefix=key) == "http://r0"
    gw.inflight["http://r0"] = 4 * 2 + PREFIX_SLACK + 1
    assert gw.fleet.pick(prefix=key) != "http://r0"


def test_a_push_without_weights_weighs_every_target_one():
    gw = _fleet({"http://r0": 5.0})
    gw.fleet.retarget(list(TARGETS))
    assert gw.fleet.weights == dict.fromkeys(TARGETS, 1.0)


@pytest.mark.parametrize("bad", [0, -1, float("inf"), float("nan")])
def test_a_weight_that_is_not_a_positive_number_is_refused(bad):
    gw = _fleet()
    with pytest.raises(ValueError, match="positive number"):
        gw.fleet.retarget(list(TARGETS), weights={"http://r0": bad})


def test_the_score_rises_with_the_weight():
    assert _rendezvous("k", "t", 2.0) == pytest.approx(2 * _rendezvous("k", "t"))


def test_the_targets_route_takes_weights_and_health_reports_them():
    asyncio.run(_targets_route_takes_weights())


async def _targets_route_takes_weights():
    gw = Gateway(list(TARGETS), api_keys=["k"], admin_token="adm", served_name="m",
                 health_interval_s=3600)
    runner = app_runner(gw)
    await runner.setup()
    runner.app["prober"].cancel()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    base = f"http://127.0.0.1:{runner.addresses[0][1]}"
    try:
        async with aiohttp.ClientSession() as s:
            body = {"targets": TARGETS[:2], "weights": {"http://r0/": 2.5}}
            async with s.post(f"{base}/gateway/targets", json=body, headers=ADMIN) as r:
                assert r.status == 200
                assert (await r.json())["weights"] == {"http://r0": 2.5, "http://r1": 1.0}
            async with s.get(f"{base}/gateway/health", headers=ADMIN) as r:
                targets = (await r.json())["targets"]
            assert [targets[t]["weight"] for t in TARGETS[:2]] == [2.5, 1.0]
            bad = {"targets": TARGETS, "weights": {"http://r0": 0}}
            async with s.post(f"{base}/gateway/targets", json=bad, headers=ADMIN) as r:
                assert r.status == 400
            assert gw.fleet.weights == {"http://r0": 2.5, "http://r1": 1.0}
    finally:
        await runner.cleanup()
