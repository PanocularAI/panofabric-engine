# Copyright (c) Panocular AI.
#
# An endpoint that sleeps (gateway/sleep.py): its gateway serves on with no replica,
# turns requests away as "starting", and says who waits and for how long nobody asked.

from __future__ import annotations

import pytest

from panoengine.serve.gateway import key_digest
from panoengine.serve.gateway.app import Gateway
from panoengine.serve.gateway.cli import launch_from
from panoengine.serve.gateway.rewrite import Rewrites
from panoengine.serve.gateway.sleep import SLEEP_ENV, UNAVAILABLE_HEADER
from panoengine.serve.tests.test_gateway_routing import ADMIN, KEY, Backend, _chat, _run

STARTING = "This endpoint was asleep and is starting now. Try again in a few minutes."


class Clock:
    """A clock the scenario moves."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


async def _push(s, base: str, targets: list[str], **more) -> int:
    async with s.post(f"{base}/gateway/targets", json={"targets": targets, **more},
                      headers=ADMIN) as r:
        return r.status


async def _sleep_report(s, base: str) -> dict:
    async with s.get(f"{base}/gateway/health", headers=ADMIN) as r:
        return (await r.json())["sleep"]


def _sleepy(scenario, **gateway_kw) -> None:
    _run(scenario, lambda: [Backend("a")], may_sleep=True, **gateway_kw)


@pytest.mark.parametrize(("path", "error"), [
    ("/v1/chat/completions",
     {"error": {"message": STARTING, "type": "endpoint_starting"}}),
    ("/v1/messages",
     {"type": "error", "error": {"type": "overloaded_error", "message": STARTING}}),
])
def test_a_request_to_a_sleeping_endpoint_is_told_it_starts_and_wakes_it(path, error):
    async def scenario(s, base, gw, fleet):
        assert await _push(s, base, []) == 200
        assert (await _sleep_report(s, base))["waiting"] is False
        async with s.post(f"{base}{path}", json={}, headers=KEY) as r:
            assert (r.status, await r.json()) == (503, error)
            assert int(r.headers["Retry-After"]) > 0
            assert r.headers[UNAVAILABLE_HEADER] == "starting"
        report = await _sleep_report(s, base)
        assert (report["asleep"], report["waiting"]) == (True, True)
        assert fleet[0].seen == 0

    _sleepy(scenario)


def test_it_answers_again_once_a_replica_passed_its_health_check():
    async def scenario(s, base, gw, fleet):
        await _push(s, base, [])
        await _chat(s, base)
        await _push(s, base, [fleet[0].url])   # started, its model still loading
        assert (await _chat(s, base))[0] == 503
        await gw.probe_once()
        assert (await _chat(s, base))[0] == 200
        report = await _sleep_report(s, base)
        assert (report["asleep"], report["waiting"]) == (False, False)

    _sleepy(scenario)


def test_a_replica_that_fails_a_health_check_later_does_not_put_it_to_sleep():
    async def scenario(s, base, gw, fleet):
        await gw.probe_once()
        fleet[0].health_status = 500
        await gw.probe_once()
        assert (await _chat(s, base))[0] == 200   # sent on, as without sleeping

    _sleepy(scenario)


def test_the_answer_says_why_it_can_not_start_until_it_can():
    async def scenario(s, base, gw, fleet):
        await _push(s, base, [], note="no free H200 on this server.")
        body = (await _chat(s, base))[1]
        assert body["error"]["message"].endswith("can't start now: no free H200 on this server.")
        await _push(s, base, [])
        assert (await _chat(s, base))[1]["error"]["message"] == STARTING

    _sleepy(scenario)


def test_asleep_it_lists_its_models_without_waking():
    key_set = {"set_hash": "h", "keys": [
        {"key_id": "k1", "sha256": key_digest("one"), "models": ["bot", "elsewhere"]}]}

    async def scenario(s, base, gw, fleet):
        await _push(s, base, [])
        for headers, names in ((KEY, ["m", "bot"]), ({"Authorization": "Bearer one"}, ["bot"])):
            async with s.get(f"{base}/v1/models", headers=headers) as r:
                assert [m["id"] for m in (await r.json())["data"]] == names
        assert (await _sleep_report(s, base))["waiting"] is False
        async with s.get(f"{base}/health") as r:
            assert (r.status, await r.json()) == (200, {"healthy_targets": 0, "asleep": True})

    _sleepy(scenario, key_set=key_set, rewrites=Rewrites(adapters=frozenset({"bot"})))


def test_it_reports_how_long_nobody_asked_for_an_answer():
    clock = Clock()

    async def scenario(s, base, gw, fleet):
        await gw.probe_once()
        clock.now += 60
        assert (await _sleep_report(s, base))["idle_s"] == 60.0   # reading it is no request
        await _chat(s, base)
        assert (await _sleep_report(s, base))["idle_s"] == 0.0

    _sleepy(scenario, clock=clock)


def test_the_key_and_the_model_are_checked_before_it_wakes():
    async def scenario(s, base, gw, fleet):
        await _push(s, base, [])
        assert (await _chat(s, base, headers={"Authorization": "Bearer no"}))[0] == 401
        assert (await _sleep_report(s, base))["waiting"] is False

    _sleepy(scenario)


def test_an_endpoint_that_never_sleeps_refuses_an_empty_push_and_reports_no_sleep():
    async def scenario(s, base, gw, fleet):
        assert await _push(s, base, []) == 400
        assert await _sleep_report(s, base) is None

    _run(scenario, lambda: [Backend("a")])


def test_a_full_endpoint_says_so_in_the_header():
    async def scenario(s, base, gw, fleet):
        gw.fleet.inflight[fleet[0].url] = 1
        status, _, headers = await _chat(s, base)
        assert (status, headers[UNAVAILABLE_HEADER]) == (429, "full")

    _run(scenario, lambda: [Backend("a")], max_inflight=1)


@pytest.mark.parametrize(("value", "may_sleep"), [("on", True), ("off", False), ("", False)])
def test_the_environment_lets_it_sleep(value, may_sleep):
    gw = launch_from(["--targets", "http://127.0.0.1:1"], {SLEEP_ENV: value}).gateway
    assert (gw.sleep is not None) is may_sleep


def test_only_a_gateway_that_may_sleep_starts_without_targets():
    assert launch_from(["--targets", ""], {SLEEP_ENV: "on"}).gateway.targets == []
    with pytest.raises(ValueError, match="at least one target"):
        launch_from(["--targets", ""], {})
    with pytest.raises(ValueError, match="can't sleep"):
        Gateway(["http://127.0.0.1:1"], small_targets=["http://127.0.0.1:2"], may_sleep=True)
