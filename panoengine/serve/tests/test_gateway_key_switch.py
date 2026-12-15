# Copyright (c) Panocular AI.
#
# A gateway that replaces another switches each replica's guard to its own upstream
# key before routing to it (gateway/fleet.py, serve/upstream_guard.py), against fake
# replicas over real sockets (the harness of test_gateway_routing.py).

from __future__ import annotations

import json
import logging

import pytest
from aiohttp import web

from panoengine.serve.gateway.cli import launch_from
from panoengine.serve.tests.test_gateway_gpu_health import GpuBackend, _sick
from panoengine.serve.tests.test_gateway_routing import (
    Backend,
    Clock,
    _chat,
    _health,
    _run,
)
from panoengine.serve.upstream_guard import SWITCH_PATH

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
    set: the PUT gets that answer instead. Keeps the bearer of each PUT."""

    def __init__(self, name: str, key: str, *, switchable: bool = True,
                 put_status: int | None = None) -> None:
        self.key = key
        self.switchable = switchable
        self.put_status = put_status
        self.puts: list[str | None] = []
        super().__init__(name)

    def _app(self) -> web.Application:
        app = super()._app()

        @web.middleware
        async def guard(request, handler):
            switch = self.switchable and request.path == SWITCH_PATH
            if request.method == "GET" and request.path in ("/health", "/metrics"):
                return await handler(request)
            if switch and request.method == "GET":
                return web.json_response({"switch": True})
            auth = request.headers.get("Authorization")
            if request.path == SWITCH_PATH and request.method == "PUT":
                self.puts.append(auth)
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


@pytest.mark.parametrize("status", [404, 405])
def test_a_replica_whose_put_is_not_found_cannot_switch(status):
    clock = Clock()

    async def scenario(s, base, gw, fleet):
        gone, other = fleet
        for at in (0.0, 3600.0):   # its GET still says it can: the PUT's answer holds
            clock.now = at
            await gw.probe_once()
            assert gone.puts == [f"Bearer {NEW}"]   # no earlier key is tried
            assert _targets(await _health(s, base))[gone.url] == (False, False)
        # Dropped, then listed again: a new replica there may switch.
        gone.put_status = None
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
