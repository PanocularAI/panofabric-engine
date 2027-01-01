# Copyright (c) Panocular AI.
#
# How the rollout queue splits a generator pool's groups in flight between its
# workers, by how long their groups take. Needs only aiohttp -- no torch, vLLM or
# Monarch.

import asyncio
import contextlib
import dataclasses
import random

import aiohttp
import pytest
from aiohttp.test_utils import TestServer

import panoengine.decentralized.rollout_queue as rq
from panoengine.decentralized.rollout_queue import (
    GROUPS_HEADER,
    IN_FLIGHT_HEADER,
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


def _pace(groups, seconds, in_flight=None, split="speed", speed=100.0):
    """A pace measured at ``in_flight`` groups, its own number by default."""
    return Pace(groups, speed, seconds, groups if in_flight is None else in_flight, split)


def test_one_group_moves_from_the_slowest_to_the_quickest():
    # Two workers of 4 groups each; one's groups take three times as long.
    assert split_groups({0: _pace(4, 10.0), 1: _pace(4, 30.0)}, {}) == {0: 5, 1: 3}
    # Nothing more moves until both have measured their new share...
    paces = {0: _pace(4, 10.0, 5), 1: _pace(4, 30.0, 4)}
    assert split_groups(paces, {0: 5, 1: 3}) == {0: 5, 1: 3}
    # ... then the next group does, while one still takes a quarter longer or more.
    paces = {0: _pace(4, 12.0, 5), 1: _pace(4, 26.0, 3)}
    assert split_groups(paces, {0: 5, 1: 3}) == {0: 6, 1: 2}
    # Closer than that their groups finish together: the split stays.
    paces = {0: _pace(4, 14.0, 6), 1: _pace(4, 17.0, 2)}
    assert split_groups(paces, {0: 6, 1: 2}) == {0: 6, 1: 2}
    assert split_groups({}, {}) == {}


def _settle(throughput, shares, rounds=40):
    """The split after ``rounds`` steps of a model GPU pool: a worker running k
    groups makes throughput[w](k) tokens per second, so a group of 1000 tokens takes
    k * 1000 / throughput[w](k) seconds. Returns the split and the slowest worker's
    group time over the quickest's."""
    for _ in range(rounds):
        seconds = {w: k * 1000 / throughput[w](k) for w, k in shares.items()}
        shares = split_groups({w: _pace(4, seconds[w], k) for w, k in shares.items()}, shares)
    seconds = {w: k * 1000 / throughput[w](k) for w, k in shares.items()}
    return shares, max(seconds.values()) / min(seconds.values())


@pytest.mark.parametrize("alpha", [0.3, 0.5, 0.7, 0.9])
def test_identical_gpus_find_their_way_back_after_a_slow_patch(alpha):
    # A GPU makes more tokens per second the more groups it runs, as k ** alpha. One
    # had a slow patch and was left with 2 groups to the other's 6. A split by tokens
    # per second kept that: with fewer groups it measures slower.
    def gpu(k):
        return 100 * k**alpha

    shares, spread = _settle({0: gpu, 1: gpu}, {0: 6, 1: 2})
    assert spread < rq._UNEVEN
    if alpha <= 0.5:
        assert shares == {0: 4, 1: 4}


def test_a_gpu_three_times_slower_still_gets_less():
    shares, spread = _settle({0: lambda k: 300 * k**0.5, 1: lambda k: 100 * k**0.5},
                             {0: 4, 1: 4})
    assert shares == {0: 7, 1: 1} and spread < rq._UNEVEN


def test_a_worker_set_to_even_keeps_its_own_number():
    paces = {0: _pace(4, 10.0), 1: _pace(4, 30.0), 2: _pace(4, 90.0, split="even")}
    assert split_groups(paces, {}) == {0: 5, 1: 3, 2: 4}
    # Alone among workers set to "even", the one quick worker has nobody to share with.
    assert split_groups({0: _pace(4, 10.0), 1: _pace(4, 30.0, split="even")}, {}) == {0: 4, 1: 4}


def test_at_least_one_group_and_at_most_twice_its_own():
    # The slow one is down to one: it keeps it.
    paces = {0: _pace(4, 10.0, 7), 1: _pace(4, 100.0, 1)}
    assert split_groups(paces, {0: 7, 1: 1}) == {0: 7, 1: 1}
    # The quickest already runs twice its own: the next quickest takes the group.
    paces = {0: _pace(2, 1.0, 4), 1: _pace(4, 5.0, 4), 2: _pace(4, 100.0, 2)}
    assert split_groups(paces, {0: 4, 1: 4, 2: 2}) == {0: 4, 1: 5, 2: 1}


def test_the_total_never_changes():
    """Workers join, leave, change their number and measure late; the split always
    adds up to their own numbers, in whole groups within the bounds."""
    rng = random.Random(0)
    own, shares = {}, {}
    for _ in range(3000):
        if rng.random() < 0.1:
            own[rng.randrange(6)] = rng.randint(1, 8)  # joins, or changes its number
        if rng.random() < 0.05 and own:
            del own[rng.choice(list(own))]  # leaves
        paces = {
            w: _pace(n, rng.uniform(0.1, 300),
                     shares.get(w, n) if rng.random() < 0.9 else rng.randint(1, 2 * n),
                     rng.choice(["speed"] * 5 + ["even"]))
            for w, n in own.items()
        }
        shares = split_groups(paces, shares)
        assert sum(shares.values()) == sum(own.values())
        assert all(1 <= shares[w] <= rq.SHARE_CAP * n for w, n in own.items())
        assert all(shares[w] == p.groups for w, p in paces.items() if p.split == "even")


def test_a_liar_takes_at_most_twice_its_own():
    # Worker 0 says its groups take no time at all. It takes one group at a time, up to
    # twice its own; two honest workers, whose groups take longer the more they run,
    # share what is left evenly.
    def honest(k):
        return 10.0 * k**0.5

    shares = {0: 4, 1: 4, 2: 4}
    for _ in range(40):
        paces = {0: _pace(4, 1e-6, shares[0])}
        paces |= {w: _pace(4, honest(shares[w]), shares[w]) for w in (1, 2)}
        shares = split_groups(paces, shares)
    assert shares == {0: 8, 1: 2, 2: 2}
    # Worker 0 says it has a million groups and they all take long. Its number is cut
    # to 1024, and the honest worker it gives them to runs at most twice its own.
    liar = rq._read_pace(_push_headers(0, _pace(10**6, 3000.0, 1)))
    assert liar.groups == 1024
    shares = {}
    for _ in range(40):
        paces = {0: dataclasses.replace(liar, in_flight=shares.get(0, 1024)),
                 1: _pace(4, 10.0, shares.get(1, 4))}
        shares = split_groups(paces, shares)
    assert shares == {0: 1020, 1: 8}


def _push_headers(worker_id, pace=None):
    headers = {WORKER_ID_HEADER: str(worker_id), VERSION_HEADER: "1"}
    if pace is not None:
        headers |= {
            GROUPS_HEADER: str(pace.groups),
            IN_FLIGHT_HEADER: str(pace.in_flight),
            SPEED_HEADER: str(pace.speed),
            SECONDS_HEADER: str(pace.seconds),
            SPLIT_HEADER: pace.split,
        }
    return headers


@pytest.mark.parametrize(
    "header, value, field, ceiling",
    [
        (GROUPS_HEADER, "1000000", "groups", 1024),
        (SPEED_HEADER, "1e308", "speed", 1e9),
        (SECONDS_HEADER, "1e12", "seconds", 3600.0),
        (IN_FLIGHT_HEADER, "1000000", "in_flight", 8),  # twice its own 4
    ],
)
def test_each_value_is_cut_to_its_ceiling(header, value, field, ceiling):
    pace = rq._read_pace(_push_headers(0, _pace(4, 10.0)) | {header: value})
    assert getattr(pace, field) == ceiling


@contextlib.asynccontextmanager
async def _queue(server):
    """``push(worker_id, pace=None, **headers)`` against ``server``, returning the
    status and the share it answers; ``stats()``; and the queue's address."""
    test_server = TestServer(server.app())
    await test_server.start_server()
    base = f"http://{test_server.host}:{test_server.port}"
    payload = f'{{"format": "{ROLLOUT_FORMAT}"}}'.encode()
    try:
        async with aiohttp.ClientSession() as session:
            async def push(worker_id, pace=None, **headers):
                async with session.post(f"{base}/rollouts", data=payload,
                                        headers=_push_headers(worker_id, pace) | headers) as resp:
                    share = resp.headers.get(SHARE_HEADER)
                    return resp.status, int(share) if share is not None else None

            async def stats():
                async with session.get(f"{base}/stats") as resp:
                    assert resp.status == 200
                    return await resp.json()

            yield push, stats, base
    finally:
        await test_server.close()


def test_workers_join_and_leave(monkeypatch):
    """The queue answers a push that reports a pace with that worker's share. A worker
    that reports none keeps its own number and stays out of the split; once one stops
    pushing, every worker goes back to its own number."""
    now = [1000.0]
    monkeypatch.setattr(rq.time, "monotonic", lambda: now[0])

    async def scenario():
        async with _queue(RolloutQueueServer(maxsize=1000)) as (push, stats, _):
            # Alone, a worker keeps its own number.
            assert await push(0, _pace(4, 10.0)) == (204, 4)
            # A slower one joins at its own number, measured there: one group moves.
            assert await push(1, _pace(4, 30.0)) == (204, 3)
            # Worker 0 has not measured its new share yet: nothing more moves.
            assert await push(0, _pace(4, 10.0)) == (204, 5)
            # One that reports no pace (an older worker, or one still measuring) gets
            # no answer; one set to "even" is answered with its own number.
            assert await push(2) == (204, None)
            assert await push(3, _pace(4, 90.0, split="even")) == (204, 4)
            # Worker 1 stops pushing; once it is gone, the others go back to their own.
            for _ in range(40):
                now[0] += 10
                await push(0, _pace(4, 10.0, 5))
                await push(3, _pace(4, 90.0, split="even"))
            assert (await stats())["generators"] == {
                "0": {"share": 4, "seconds": 10.0, "tokens_per_s": 100.0},
                "3": {"share": 4, "seconds": 90.0, "tokens_per_s": 100.0},
            }

    asyncio.run(scenario())


def test_a_gone_worker_leaves_by_the_queues_own_clock(monkeypatch):
    """Not by its reported seconds: a worker that said its groups take a lifetime and
    went quiet leaves after five minutes. One whose pushes came far apart may stay
    quiet four times as long."""
    now = [1000.0]
    monkeypatch.setattr(rq.time, "monotonic", lambda: now[0])

    async def scenario():
        server = RolloutQueueServer(maxsize=1000)
        async with _queue(server) as (push, _, _):
            async def wait(seconds):  # while worker 1 pushes every 10 s
                for _ in range(int(seconds) // 10):
                    now[0] += 10
                    await push(1, _pace(4, 10.0))

            await push(7, _pace(4, 1e12))
            await push(5, _pace(4, 10.0))
            now[0] += 200
            await push(5)  # without a pace: worker 5 is still there
            await wait(rq._GONE_MIN_S + 10)
            assert set(server.shares()) == {1, 5}
            await wait(4 * 200 - rq._GONE_MIN_S)
            assert set(server.shares()) == {1}

    asyncio.run(scenario())


def test_a_bad_pace_is_ignored_not_the_batch():
    async def scenario():
        server = RolloutQueueServer()
        async with _queue(server) as (push, _, _):
            for bad in ({SECONDS_HEADER: "0"}, {SPEED_HEADER: "nan"},
                        {SECONDS_HEADER: "inf"}, {SPEED_HEADER: "-inf"},
                        {GROUPS_HEADER: "0"}, {IN_FLIGHT_HEADER: "-1"},
                        {SECONDS_HEADER: "x"}, {SPLIT_HEADER: "fair"}):
                assert await push(0, _pace(4, 10.0), **bad) == (204, None)
        assert server.num_received == 8 and server.shares() == {}

    asyncio.run(scenario())


def test_the_queue_keeps_answering_after_a_wild_pace():
    async def scenario():
        server = RolloutQueueServer(maxsize=100)
        async with _queue(server) as (push, stats, _):
            assert await push(0, _pace(4, 10.0)) == (204, 4)
            wild = {GROUPS_HEADER: "1000000", SPEED_HEADER: "1e308", SECONDS_HEADER: "1e12"}
            assert (await push(9, _pace(4, 10.0), **wild))[0] == 204
            for _ in range(3):
                status, share = await push(0, _pace(4, 10.0))
                assert status == 204 and 1 <= share <= 8
            assert (await stats())["generators"]["9"] == {
                "share": 1024, "seconds": 3600.0, "tokens_per_s": 1e9,
            }
        assert server.qsize() == 5

    asyncio.run(scenario())


def test_trainer_reads_the_split_for_its_window_metrics():
    async def scenario():
        server = RolloutQueueServer()
        async with _queue(server) as (push, _, base):
            popper = RolloutQueuePopClient(base)
            assert await popper.generator_metrics() == {}  # nobody reports a pace yet
            await push(0, _pace(4, 12.0))
            await push(1, _pace(4, 15.5))
            # 15.5 s is over a quarter longer than 12 s: one group moved, 5 to 3.
            assert await popper.generator_metrics() == {
                "generator_share/0": 0.625, "generator_share/1": 0.375, "finish_spread_s": 3.5,
            }
        # The queue gone: no metric, and no error for the trainer.
        assert await popper.generator_metrics() == {}

    asyncio.run(scenario())
