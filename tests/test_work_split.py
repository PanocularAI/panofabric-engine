# Copyright (c) Panocular AI.
#
# How the rollout queue splits a generator pool's groups in flight between its
# workers, by their measured speeds. Needs only aiohttp -- no torch, vLLM or Monarch.

import asyncio
import itertools
import random

import aiohttp
from aiohttp.test_utils import TestServer

import panoengine.decentralized.rollout_queue as rq
from panoengine.decentralized.rollout_queue import (
    GROUPS_HEADER,
    ROLLOUT_FORMAT,
    SECONDS_HEADER,
    SHARE_HEADER,
    SPEED_HEADER,
    SPLIT_HEADER,
    VERSION_HEADER,
    WORKER_ID_HEADER,
    Pace,
    RolloutQueuePopClient,
    RolloutQueueServer,
    split_groups,
)


def test_work_goes_in_proportion_to_speed():
    # Two workers of 4 groups each; one generates three times as fast.
    fast, slow = Pace(4, 300.0, 10.0), Pace(4, 100.0, 30.0)
    assert split_groups({0: fast, 1: slow}) == {0: 6, 1: 2}
    # At 6 and 2 in flight both take about as long per group: they finish together,
    # and the split stays where it is.
    assert split_groups({0: Pace(4, 300.0, 15.0), 1: Pace(4, 100.0, 15.0)}) == {0: 6, 1: 2}


def test_a_worker_set_to_even_keeps_its_own_number():
    paces = {0: Pace(4, 300.0, 10.0), 1: Pace(4, 100.0, 30.0), 2: Pace(4, 30.0, 90.0, "even")}
    assert split_groups(paces) == {0: 6, 1: 2, 2: 4}
    # Alone among workers set to "even", the one fast worker has nobody to share with.
    paces = {0: Pace(4, 300.0, 10.0), 1: Pace(4, 100.0, 30.0, "even")}
    assert split_groups(paces) == {0: 4, 1: 4}


def test_close_speeds_keep_each_workers_own_number():
    # Within a quarter of each other: noise, not a slower GPU.
    paces = {0: Pace(4, 300.0, 10.0), 1: Pace(4, 250.0, 12.0), 2: Pace(6, 260.0, 15.0)}
    assert split_groups(paces) == {0: 4, 1: 4, 2: 6}
    assert split_groups({}) == {}


def test_every_worker_keeps_a_whole_group():
    # Two far too slow for even one group of their share: each still runs one, and
    # the fast one gives back what that costs.
    paces = {0: Pace(3, 1000.0, 0.3), 1: Pace(1, 1.0, 100.0), 2: Pace(1, 1.0, 100.0)}
    assert split_groups(paces) == {0: 3, 1: 1, 2: 1}
    paces = {0: Pace(2, 200.0, 1.0), 1: Pace(2, 180.0, 1.1), 2: Pace(2, 2.0, 100.0)}
    assert split_groups(paces) == {0: 3, 1: 2, 2: 1}


def test_the_total_never_changes():
    rng = random.Random(0)
    for _ in range(500):
        paces = {
            w: Pace(rng.randint(1, 8), rng.uniform(1, 5000), rng.uniform(0.1, 300),
                    rng.choice(["speed", "speed", "even"]))
            for w in range(rng.randint(1, 6))
        }
        shares = split_groups(paces)
        assert sum(shares.values()) == sum(p.groups for p in paces.values())
        assert all(isinstance(n, int) and n >= 1 for n in shares.values())
        assert all(shares[w] == p.groups for w, p in paces.items() if p.split == "even")


def _push_headers(worker_id, pace=None):
    headers = {WORKER_ID_HEADER: str(worker_id), VERSION_HEADER: "1"}
    if pace is not None:
        headers |= {
            GROUPS_HEADER: str(pace.groups),
            SPEED_HEADER: str(pace.speed),
            SECONDS_HEADER: str(pace.seconds),
            SPLIT_HEADER: pace.split,
        }
    return headers


def test_workers_join_and_leave(monkeypatch):
    """The queue answers a push that reports a pace with that worker's share. A worker
    that reports none keeps its own number and stays out of the split; one that stops
    pushing leaves it, and its groups with it."""
    clock = itertools.count(1000.0, 1.0)
    monkeypatch.setattr(rq.time, "monotonic", lambda: next(clock))

    async def scenario():
        server = RolloutQueueServer(maxsize=1000)
        test_server = TestServer(server.app())
        await test_server.start_server()
        base = f"http://{test_server.host}:{test_server.port}"
        payload = f'{{"format": "{ROLLOUT_FORMAT}"}}'.encode()
        try:
            async with aiohttp.ClientSession() as session:
                async def push(worker_id, pace=None):
                    async with session.post(f"{base}/rollouts", data=payload,
                                            headers=_push_headers(worker_id, pace)) as resp:
                        assert resp.status == 204
                        share = resp.headers.get(SHARE_HEADER)
                        return int(share) if share is not None else None

                # Alone, a worker keeps its own number.
                assert await push(0, Pace(4, 300.0, 10.0)) == 4
                # A slower one joins: the pool of 8 splits 6 to 2.
                assert await push(1, Pace(4, 100.0, 30.0)) == 2
                assert server.shares() == {0: 6, 1: 2}
                # One that reports no pace (an older worker, or one still measuring)
                # gets no answer and leaves the others' split alone; so does one set
                # to "even", which the queue answers with its own number.
                assert await push(2) is None
                assert await push(3, Pace(4, 30.0, 90.0, "even")) == 4
                assert server.shares() == {0: 6, 1: 2, 3: 4}
                # Worker 1 stops pushing; once it is gone its 4 leave the total.
                for _ in range(rq._GONE_GROUP_TIMES * 30):
                    await push(0, Pace(4, 300.0, 15.0))
                    await push(3, Pace(4, 30.0, 90.0, "even"))
                assert server.shares() == {0: 4, 3: 4}
                async with session.get(f"{base}/stats") as resp:
                    stats = await resp.json()
                assert stats["generators"] == {
                    "0": {"share": 4, "seconds": 15.0, "tokens_per_s": 300.0},
                    "3": {"share": 4, "seconds": 90.0, "tokens_per_s": 30.0},
                }
        finally:
            await test_server.close()

    asyncio.run(scenario())


def test_a_bad_pace_is_ignored_not_the_batch():
    async def scenario():
        server = RolloutQueueServer()
        test_server = TestServer(server.app())
        await test_server.start_server()
        base = f"http://{test_server.host}:{test_server.port}"
        payload = f'{{"format": "{ROLLOUT_FORMAT}"}}'.encode()
        try:
            async with aiohttp.ClientSession() as session:
                for bad in ({SECONDS_HEADER: "0"}, {SPEED_HEADER: "nan"},
                            {GROUPS_HEADER: "0"}, {SECONDS_HEADER: "x"},
                            {SPLIT_HEADER: "fair"}):
                    headers = _push_headers(0, Pace(4, 300.0, 10.0)) | bad
                    async with session.post(f"{base}/rollouts", data=payload,
                                            headers=headers) as resp:
                        assert resp.status == 204
                        assert SHARE_HEADER not in resp.headers
            assert server.num_received == 5 and server.shares() == {}
        finally:
            await test_server.close()

    asyncio.run(scenario())


def test_trainer_reads_the_split_for_its_window_metrics():
    async def scenario():
        server = RolloutQueueServer()
        test_server = TestServer(server.app())
        await test_server.start_server()
        base = f"http://{test_server.host}:{test_server.port}"
        try:
            popper = RolloutQueuePopClient(base)
            assert await popper.generator_metrics() == {}  # nobody reports a pace yet
            server._paces = {0: (Pace(4, 300.0, 12.0), rq.time.monotonic()),
                             1: (Pace(4, 100.0, 15.5), rq.time.monotonic())}
            assert await popper.generator_metrics() == {
                "generator_share/0": 0.75, "generator_share/1": 0.25, "finish_spread_s": 3.5,
            }
        finally:
            await test_server.close()
        # The queue gone: no metric, and no error for the trainer.
        assert await popper.generator_metrics() == {}

    asyncio.run(scenario())
