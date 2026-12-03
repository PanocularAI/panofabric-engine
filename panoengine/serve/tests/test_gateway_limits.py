# Copyright (c) Panocular AI.
#
# The gateway's per-key requests/min limit, its X-Request-Id, and how it meters the
# control plane's playground chats.

from __future__ import annotations

import pytest

from panoengine.serve.gateway import (
    PLAYGROUND_KEY_ID,
    KeyRateLimiter,
    key_digest,
    parse_key_set,
)
from panoengine.serve.tests.test_gateway import ADMIN, _chat, _run, _usage


def _limited(rpm: int | None, *, key_id: str = "ik_1", raw: str = "k1") -> dict:
    return {"set_hash": "h", "keys": [
        {"key_id": key_id, "sha256": key_digest(raw), "expires_at": None, "rpm_limit": rpm}]}


# ------------------------------------------------------------ rate limit -- #


class _Clock:
    t = 100.0

    def __call__(self) -> float:
        return self.t


def test_a_bucket_allows_the_limit_at_once_then_one_per_refill():
    clock = _Clock()
    limiter = KeyRateLimiter(clock=clock)
    assert [limiter.wait("ik_1", 2) for _ in range(2)] == [0.0, 0.0]
    assert limiter.wait("ik_1", 2) == pytest.approx(30.0)  # 2/min: a token every 30 s
    clock.t += 30.0
    assert limiter.wait("ik_1", 2) == 0.0


def test_buckets_are_per_key_and_follow_a_changed_limit():
    limiter = KeyRateLimiter(clock=_Clock())
    assert limiter.wait("ik_1", 1) == 0.0
    assert limiter.wait("ik_2", 1) == 0.0  # another key, its own bucket
    assert limiter.wait("ik_1", 1) > 0
    assert limiter.wait("ik_1", 5) == 0.0  # a raised limit starts a fresh bucket


@pytest.mark.parametrize("rpm", [0, -1, 1.5, "60", True])
def test_a_key_set_with_a_bad_rate_limit_is_refused(rpm):
    with pytest.raises(ValueError, match="rpm_limit"):
        parse_key_set(_limited(rpm))


def test_a_key_over_its_limit_gets_429_with_retry_after_and_is_metered():
    async def scenario(s, base, gw, seen):
        assert [(await _chat(s, base, "k1"))[0] for _ in range(2)] == [200, 200]
        async with s.post(f"{base}/v1/chat/completions", json={"model": "served"},
                          headers={"Authorization": "Bearer k1"}) as r:
            assert r.status == 429
            assert int(r.headers["Retry-After"]) >= 1
        assert len(seen) == 2  # the third never reached the backend
        row = (await _usage(s, base))[("ik_1", "served")]
        assert (row["requests"], row["errors"]) == (3, 1)

    _run(scenario, auth_required=True, key_set=_limited(2))


def test_a_key_without_a_limit_is_not_limited():
    async def scenario(s, base, gw, seen):
        assert {(await _chat(s, base, "k1"))[0] for _ in range(5)} == {200}

    _run(scenario, auth_required=True, key_set=_limited(None))


def test_a_pushed_limit_applies_to_the_next_request():
    async def scenario(s, base, gw, seen):
        assert (await _chat(s, base, "k1"))[0] == 200
        async with s.put(f"{base}/gateway/keys", json=_limited(1), headers=ADMIN) as r:
            assert r.status == 200
        assert (await _chat(s, base, "k1"))[0] == 200  # a new limit: a fresh bucket
        assert (await _chat(s, base, "k1"))[0] == 429

    _run(scenario, auth_required=True, key_set=_limited(None))


# ------------------------------------------------------------ request id -- #


def test_every_proxied_response_carries_a_request_id_the_backend_saw_too():
    async def scenario(s, base, gw, seen):
        async with s.post(f"{base}/v1/chat/completions", json={"model": "served"},
                          headers={"Authorization": "Bearer k1"}) as r:
            first = r.headers["X-Request-Id"]
        async with s.post(f"{base}/v1/chat/completions", json={"model": "served"},
                          headers={"Authorization": "Bearer k1"}) as r:
            assert r.headers["X-Request-Id"] != first
        assert len(first) >= 16

    _run(scenario, auth_required=True, key_set=_limited(None))


def test_a_clients_own_request_id_is_echoed():
    async def scenario(s, base, gw, seen):
        async with s.post(f"{base}/v1/chat/completions", json={"model": "served"},
                          headers={"Authorization": "Bearer k1",
                                   "X-Request-Id": "client-42"}) as r:
            assert r.headers["X-Request-Id"] == "client-42"

    _run(scenario, auth_required=True, key_set=_limited(None))


@pytest.mark.parametrize("bad", ["x" * 200, "has space", "new\tline"])
def test_an_unusable_client_request_id_is_replaced(bad):
    async def scenario(s, base, gw, seen):
        async with s.post(f"{base}/v1/chat/completions", json={"model": "served"},
                          headers={"Authorization": "Bearer k1", "X-Request-Id": bad}) as r:
            assert r.headers["X-Request-Id"] not in ("", bad)

    _run(scenario, auth_required=True, key_set=_limited(None))


@pytest.mark.parametrize(("key", "status"), [("wrong", 401), ("k1", 429)])
def test_a_refused_request_carries_a_request_id_too(key, status):
    async def scenario(s, base, gw, seen):
        await _chat(s, base, "k1")  # spend the one request a minute
        async with s.post(f"{base}/v1/chat/completions", json={"model": "served"},
                          headers={"Authorization": f"Bearer {key}"}) as r:
            assert r.status == status
            assert r.headers["X-Request-Id"]

    _run(scenario, auth_required=True, key_set=_limited(1))


# ------------------------------------------------------------ playground -- #


def test_the_control_planes_chats_are_metered_as_the_playground():
    async def scenario(s, base, gw, seen):
        for _ in range(3):  # the admin token is never rate limited
            async with s.post(f"{base}/v1/chat/completions", json={"model": "served"},
                              headers=ADMIN) as r:
                assert r.status == 200
        usage = await _usage(s, base)
        assert usage[(PLAYGROUND_KEY_ID, "served")]["requests"] == 3
        assert ("_admin", "served") not in usage

    _run(scenario, auth_required=True, key_set=_limited(1))
