# Copyright (c) Panocular AI.
#
# The gateway's per-key requests/min limit, its X-Request-Id, and how it meters the
# control plane's playground chats.

from __future__ import annotations

import asyncio
import json
import logging
import re

import pytest
from aiohttp import web
from aiohttp.test_utils import make_mocked_request

from panoengine.serve.gateway import (
    PLAYGROUND_KEY_ID,
    KeyRateLimiter,
    key_digest,
    parse_key_set,
)
from panoengine.serve.gateway.app import FailedRequestLog
from panoengine.serve.tests.test_gateway import ADMIN, _chat, _run, _usage
from panoengine.serve.tests.test_gateway_routing import Backend, _until
from panoengine.serve.tests.test_gateway_routing import _chat as _fleet_chat
from panoengine.serve.tests.test_gateway_routing import _run as _run_fleet


_K2 = {"Authorization": "Bearer k2"}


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


# ---------------------------------------------------------- budget block -- #

_BUDGET = {"error": {"message": "This key's workspace is over its budget; it is accepted "
                                "again once the budget is raised or renewed.",
                     "type": "budget_exceeded"}}


def _with_blocked(rpm: int | None = None, *, blocked: object = "budget") -> dict:
    """k1 (limited to `rpm`), and kb carrying `blocked` (by default: over its
    workspace's budget)."""
    doc = _limited(rpm)
    doc["keys"].append({"key_id": "ik_b", "sha256": key_digest("kb"), "expires_at": None,
                        "blocked": blocked})
    return doc


@pytest.mark.parametrize("blocked", [True, 1, ["budget"], {"reason": "budget"}])
def test_a_key_set_with_a_block_that_is_not_a_string_is_refused(blocked):
    with pytest.raises(ValueError, match="blocked"):
        parse_key_set(_with_blocked(blocked=blocked))


def test_a_key_marked_null_is_not_blocked():
    _, keys = parse_key_set(_with_blocked(blocked=None))
    assert keys[key_digest("kb")].blocked is None


def test_a_push_with_a_malformed_block_is_refused_and_the_current_keys_kept():
    async def scenario(s, base, gw, seen):
        async with s.put(f"{base}/gateway/keys", json=_with_blocked(blocked=True),
                         headers=ADMIN) as r:
            assert r.status == 400
        assert (await _chat(s, base, "k1"))[0] == 200
        assert (await _chat(s, base, "kb"))[0] == 401   # the refused set never landed

    _run(scenario, auth_required=True, key_set=_limited(None))


def test_a_blocked_key_gets_402_without_reaching_a_backend_and_is_metered():
    async def scenario(s, base, gw, seen):
        status, text = await _chat(s, base, "kb")
        assert (status, json.loads(text)) == (402, _BUDGET)
        assert seen == []
        row = (await _usage(s, base))[("ik_b", "served")]
        assert (row["requests"], row["errors"]) == (1, 1)
        assert (await _chat(s, base, "k1"))[0] == 200   # other keys are untouched

    _run(scenario, auth_required=True, key_set=_with_blocked())


def test_a_key_over_its_makers_limit_says_whose_it_is():
    async def scenario(s, base, gw, seen):
        status, text = await _chat(s, base, "kb")
        error = json.loads(text)["error"]
        assert (status, error["type"]) == (402, "budget_exceeded")
        assert "The person who made this key" in error["message"]

    _run(scenario, auth_required=True, key_set=_with_blocked(blocked="member-limit"))


@pytest.mark.parametrize("reason", ["suspended", ""])
def test_a_key_blocked_for_another_reason_gets_a_generic_402(reason):
    """A reason this gateway does not know still blocks that key (fail closed), and
    the rest of the set still lands."""
    async def scenario(s, base, gw, seen):
        status, text = await _chat(s, base, "kb")
        assert status == 402
        assert json.loads(text)["error"]["type"] == "key_blocked"
        assert seen == []
        row = (await _usage(s, base))[("ik_b", "served")]
        assert (row["requests"], row["errors"]) == (1, 1)
        assert (await _chat(s, base, "k1"))[0] == 200

    _run(scenario, auth_required=True, key_set=_with_blocked(blocked=reason))


def test_blocking_a_key_that_is_serving_refuses_its_next_request():
    async def scenario(s, base, gw, seen):
        assert (await _chat(s, base, "kb"))[0] == 200
        async with s.put(f"{base}/gateway/keys", json=_with_blocked(), headers=ADMIN) as r:
            assert r.status == 200
        status, text = await _chat(s, base, "kb")
        assert (status, json.loads(text)) == (402, _BUDGET)
        assert len(seen) == 1

    _run(scenario, auth_required=True, key_set=_with_blocked(blocked=None))


@pytest.mark.parametrize(("method", "path", "key", "status"), [
    ("POST", "/v1/chat/completions", "kb", 402),
    ("POST", "/v1/chat/completions", "k1", 429),
    ("GET", "/metrics", "kb", 402),
    ("GET", "/gateway/health", "k1", 401),
    ("GET", "/gateway/usage", "k1", 401),
    ("PUT", "/gateway/keys", "k1", 401),
    ("POST", "/gateway/targets", "k1", 401),
])
def test_refusals_hold_where_a_fresh_response_is_falsy(monkeypatch, method, path, key, status):
    """Where aiohttp's StreamResponse has no __bool__, a fresh response is an empty
    mapping and so falsy: no refusal may depend on a response's truth value."""
    monkeypatch.delattr(web.StreamResponse, "__bool__")

    async def scenario(s, base, gw, seen):
        await _chat(s, base, "k1")  # spend the one request a minute
        async with s.request(method, f"{base}{path}", json={"model": "served"},
                             headers={"Authorization": f"Bearer {key}"}) as r:
            assert r.status == status
        assert len(seen) == 1

    _run(scenario, auth_required=True, key_set=_with_blocked(1))


def test_a_blocked_key_spends_none_of_its_rate_limit():
    """The block is checked before the rate limit: once lifted, the key still has
    its whole bucket."""
    async def scenario(s, base, gw, seen):
        assert (await _chat(s, base, "kb"))[0] == 402
        doc = _with_blocked(blocked=None)
        doc["keys"][1]["rpm_limit"] = 1
        async with s.put(f"{base}/gateway/keys", json=doc, headers=ADMIN) as r:
            assert r.status == 200
        assert (await _chat(s, base, "kb"))[0] == 200

    blocked = _with_blocked()
    blocked["keys"][1]["rpm_limit"] = 1
    _run(scenario, auth_required=True, key_set=blocked)


def test_the_next_push_without_the_mark_lifts_the_block():
    async def scenario(s, base, gw, seen):
        assert (await _chat(s, base, "kb"))[0] == 402
        async with s.put(f"{base}/gateway/keys", json=_with_blocked(blocked=None),
                         headers=ADMIN) as r:
            assert r.status == 200
        assert (await _chat(s, base, "kb"))[0] == 200

    _run(scenario, auth_required=True, key_set=_with_blocked())


def test_a_blocked_keys_metrics_reads_are_refused_too():
    async def scenario(s, base, gw, seen):
        async with s.get(f"{base}/metrics", headers={"Authorization": "Bearer kb"}) as r:
            assert r.status == 402
            assert await r.json() == _BUDGET

    _run(scenario, auth_required=True, key_set=_with_blocked())


def test_blocked_requests_count_in_requests_total_and_rejected_total():
    async def scenario(s, base, gw, seen):
        assert (await _chat(s, base, "kb"))[0] == 402
        async with s.get(f"{base}/metrics", headers=ADMIN) as r:
            lines = (await r.text()).splitlines()
        assert "panofabric_gateway_requests_total 1" in lines
        assert 'panofabric_gateway_rejected_total{reason="blocked"} 1' in lines

    _run(scenario, auth_required=True, key_set=_with_blocked())


# ------------------------------------------------------------ request id -- #


def _rid(headers: dict) -> str:
    return next(v for k, v in headers.items() if k.lower() == "x-request-id")


class _Recording(Backend):
    """A fake replica that also records the X-Request-Id of each /v1 request."""

    def __init__(self) -> None:
        self.ids: list[str] = []
        super().__init__("b")

    def _app(self) -> web.Application:
        app = super()._app()

        @web.middleware
        async def record(request, handler):
            if request.path.startswith("/v1/"):
                self.ids.append(request.headers.get("X-Request-Id", ""))
            return await handler(request)

        app.middlewares.append(record)
        return app


def test_a_request_id_the_gateway_assigns_is_the_one_the_backend_gets():
    async def scenario(s, base, gw, fleet):
        (b,) = fleet
        first = _rid((await _fleet_chat(s, base))[2])
        second = _rid((await _fleet_chat(s, base))[2])
        assert first != second
        assert len(first) >= 16
        assert b.ids == [first, second]

    _run_fleet(scenario, lambda: [_Recording()])


def test_a_clients_own_request_id_is_echoed_and_made_unique_for_the_backend():
    """vLLM takes X-Request-Id as its engine request id: two clients sending the same
    id at once must not collide in the shared backend."""
    async def scenario(s, base, gw, fleet):
        (b,) = fleet
        mine = {"Authorization": "Bearer k", "X-Request-Id": "client-42"}
        replies = await asyncio.gather(*(_fleet_chat(s, base, headers=mine) for _ in range(2)))
        assert [_rid(h) for _, _, h in replies] == ["client-42", "client-42"]
        assert all(re.fullmatch(r"client-42-[0-9a-f]{8}", i) for i in b.ids)
        assert len(set(b.ids)) == 2

    _run_fleet(scenario, lambda: [_Recording()])


@pytest.mark.parametrize("bad", ["x" * 200, "has space", "new\tline"])
def test_an_unusable_client_request_id_is_replaced(bad):
    async def scenario(s, base, gw, seen):
        async with s.post(f"{base}/v1/chat/completions", json={"model": "served"},
                          headers={"Authorization": "Bearer k1", "X-Request-Id": bad}) as r:
            assert r.headers["X-Request-Id"] not in ("", bad)

    _run(scenario, auth_required=True, key_set=_limited(None))


@pytest.mark.parametrize(("key", "status"), [("wrong", 401), ("k1", 429), ("kb", 402)])
def test_a_refused_request_carries_a_request_id_too(key, status):
    async def scenario(s, base, gw, seen):
        await _chat(s, base, "k1")  # spend the one request a minute
        async with s.post(f"{base}/v1/chat/completions", json={"model": "served"},
                          headers={"Authorization": f"Bearer {key}"}) as r:
            assert r.status == status
            assert r.headers["X-Request-Id"]

    _run(scenario, auth_required=True, key_set=_with_blocked(1))


# ------------------------------------------------------- the gateway's log -- #


def test_only_a_failed_request_is_logged_by_the_id_its_client_got(caplog):
    caplog.set_level("INFO")
    replies = []

    async def scenario(s, base, gw, fleet):
        (b,) = fleet
        for status in (200, 400, 500):
            b.status = status
            replies.append(await _fleet_chat(s, base))

    _run_fleet(scenario, lambda: [Backend("b")])
    assert [status for status, _, _ in replies] == [200, 400, 500]
    lines = [(r.name, r.getMessage()) for r in caplog.records
             if "/v1/chat/completions" in r.getMessage()]
    (failed,) = [said for name, said in lines if name == "panoengine.serve.gateway.app"]
    assert failed.startswith(f"request {_rid(replies[2][2])}: POST /v1/chat/completions "
                             "answered 500 after ")
    assert len(lines) == 1 + 3   # and the fake replica's own, one per request


def test_a_logged_path_is_one_line_without_its_query(caplog):
    request = make_mocked_request("GET", "/v1/a%0Ab?token=mine")
    FailedRequestLog(logging.getLogger("gw"), "").log(request, web.Response(status=502), 0.5)
    assert "request -: GET /v1/a%0Ab answered 502 after 0.5 s" in caplog.messages


def test_a_key_set_is_logged_once_however_often_it_is_pushed(caplog):
    caplog.set_level("INFO")

    async def scenario(s, base, gw, seen):
        for _ in range(3):   # the control plane pushes it every few seconds
            async with s.put(f"{base}/gateway/keys", json=_limited(5),
                             headers=ADMIN) as r:
                assert r.status == 200

    _run(scenario, auth_required=True)
    assert len([m for m in caplog.messages if m.startswith("key set ")]) == 1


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


def test_playground_chats_take_a_place_in_a_full_fleet_like_any_other():
    """Only the control plane's READS skip admission: a playground chat is real load."""
    async def scenario(s, base, gw, fleet):
        (b,) = fleet
        b.hold.clear()
        pending = asyncio.ensure_future(_fleet_chat(s, base))
        await _until(lambda: gw.inflight[b.url] == 1)
        status, _, headers = await _fleet_chat(s, base, headers=ADMIN)
        assert status == 429 and headers["Retry-After"] == "1"
        async with s.get(f"{base}/metrics", headers=ADMIN) as r:
            assert r.status == 200
        b.hold.set()
        assert (await pending)[0] == 200

    _run_fleet(scenario, lambda: [Backend("b")], max_inflight=1)


# ------------------------------------------------ limits and the counters -- #


def test_a_key_holders_metrics_reads_take_from_its_rate_limit():
    """Each /metrics read scrapes every replica: a key holder's count against its
    limit like its chats do. The admin token is never limited."""
    async def scenario(s, base, gw, seen):
        async with s.get(f"{base}/metrics", headers={"Authorization": "Bearer k1"}) as r:
            assert r.status == 200
        async with s.get(f"{base}/metrics", headers={"Authorization": "Bearer k1"}) as r:
            assert r.status == 429
            assert int(r.headers["Retry-After"]) >= 1
        assert (await _chat(s, base, "k1"))[0] == 429   # one bucket for both
        for _ in range(3):
            async with s.get(f"{base}/metrics", headers=ADMIN) as r:
                assert r.status == 200

    _run(scenario, auth_required=True, key_set=_limited(1))


def test_a_request_refused_for_capacity_spends_none_of_its_keys_rate_limit():
    async def scenario(s, base, gw, fleet):
        (b,) = fleet
        b.hold.clear()
        pending = asyncio.ensure_future(_fleet_chat(s, base, headers=_K2))
        await _until(lambda: gw.inflight[b.url] == 1)
        assert (await _fleet_chat(s, base, headers=_K2))[0] == 429   # the fleet is full
        b.hold.set()
        assert (await pending)[0] == 200
        assert (await _fleet_chat(s, base, headers=_K2))[0] == 200   # its 2nd request

    _run_fleet(scenario, lambda: [Backend("b")], max_inflight=1,
               key_set=_limited(2, raw="k2"))


def test_rate_limited_requests_count_in_requests_total_as_capacity_refusals_do():
    async def scenario(s, base, gw, seen):
        assert [(await _chat(s, base, "k1"))[0] for _ in range(2)] == [200, 429]
        async with s.get(f"{base}/metrics", headers=ADMIN) as r:
            lines = (await r.text()).splitlines()
        assert "panofabric_gateway_requests_total 2" in lines
        assert 'panofabric_gateway_rejected_total{reason="rate_limit"} 1' in lines

    _run(scenario, auth_required=True, key_set=_limited(1))
