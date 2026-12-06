# Copyright (c) Panocular AI.
#
# Routing for coding agents: their session headers (sessions.py), load counted by
# request size (fleet.py) and KV-pressure admission of new sessions (admission.py).
# The rules are pure; the rest runs against fake backends over real sockets (the
# harness of test_gateway_routing.py).

from __future__ import annotations

import asyncio

import pytest

from panoengine.serve.gateway import Gateway
from panoengine.serve.gateway.admission import BYTES_PER_TOKEN, KvAdmission, kv_capacity
from panoengine.serve.gateway.cli import launch_from
from panoengine.serve.gateway.fleet import PREFIX_SLACK
from panoengine.serve.gateway.sessions import AGENT_HEADERS, session_of
from panoengine.serve.tests.test_gateway_prefix import _messages, _send, _three
from panoengine.serve.tests.test_gateway_routing import (
    ADMIN,
    KEY,
    Backend,
    Clock,
    _health,
    _run,
    _until,
)

CLAUDE = "X-Claude-Code-Session-Id"
CLAUDE_AGENT = "X-Claude-Code-Agent-Id"

# ------------------------------------------------------------ agent sessions -- #


@pytest.mark.parametrize(("headers", "expected"), [
    ({"X-Session-ID": "s", CLAUDE: "c"}, "s"),   # the explicit header comes first
    ({CLAUDE: "c"}, "c"),
    ({CLAUDE: "c", CLAUDE_AGENT: "a1"}, "c\0a1"),   # a subagent: its own key
    ({"Thread-Id": "t", "Session-Id": "root"}, "t"),   # Codex: the agent's thread
    ({"X-OpenCode-Session-Id": "o"}, "o"),
    ({CLAUDE: "c", "Thread-Id": "t"}, "c"),   # the first agent header wins
    ({CLAUDE_AGENT: "a1"}, None),   # an agent id alone names no session
    ({}, None),
])
def test_an_agents_session_header_names_its_session(headers, expected):
    assert session_of(headers, AGENT_HEADERS) == expected


def test_without_agent_headers_only_x_session_id_names_a_session():
    assert session_of({CLAUDE: "c", "Thread-Id": "t"}) is None
    assert session_of({"X-Session-ID": "s"}) == "s"


def _conversation(i: int) -> dict:
    """Conversations that all open alike (one system prompt, one first message), as an
    agent's do when its task comes later: one prefix key for all of them."""
    return {"messages": _messages("Read the repository.", "Done.", f"Task {i}.")}


def test_with_agent_sessions_on_each_agent_session_sticks_to_one_replica():
    async def scenario(s, base, gw, fleet):
        homes = []
        for i in range(12):
            headers = {**KEY, CLAUDE: f"session-{i}"}
            served = {await _send(s, base, _conversation(i), headers=headers)
                      for _ in range(3)}
            assert len(served) == 1
            homes += served
        assert len(set(homes)) > 1   # sessions spread over the fleet

    _run(scenario, _three, agent_headers=AGENT_HEADERS)


def test_subagents_of_one_session_are_routed_apart_and_each_sticks():
    async def scenario(s, base, gw, fleet):
        def headers(agent: int) -> dict:
            return {**KEY, CLAUDE: "one-session", CLAUDE_AGENT: f"agent-{agent}"}

        homes = {}
        for a in range(12):
            served = {await _send(s, base, _conversation(a), headers=headers(a))
                      for _ in range(3)}
            assert len(served) == 1
            homes[a] = served.pop()
        assert len(set(homes.values())) > 1

    _run(scenario, _three, agent_headers=AGENT_HEADERS)


def test_with_agent_sessions_off_an_agents_header_is_not_a_session():
    async def scenario(s, base, gw, fleet):
        for b in fleet:
            b.hold.clear()
        # one prefix key, its request in flight: the next one goes least-loaded,
        # where a session would stick to its replica
        first = asyncio.ensure_future(
            _send(s, base, _conversation(0), headers={**KEY, CLAUDE: "c"}))
        await _until(lambda: sum(gw.inflight.values()) == 1)
        second = asyncio.ensure_future(
            _send(s, base, _conversation(0), headers={**KEY, CLAUDE: "c"}))
        await _until(lambda: sum(gw.inflight.values()) == 2)
        for b in fleet:
            b.hold.set()
        assert await first != await second

    _run(scenario, lambda: [Backend("a"), Backend("b")])


def test_x_session_id_in_any_case_is_a_session():
    """OpenCode sends X-Session-Id: header names are matched without regard to case."""
    async def scenario(s, base, gw, fleet):
        served = {await _send(s, base, {"m": 1}, headers={**KEY, "X-Session-Id": "o"})
                  for _ in range(4)}
        assert len(served) == 1

    _run(scenario, _three)


# -------------------------------------------------------------- load by size -- #


def _fleet(load_by: str = "size") -> Gateway:
    gw = Gateway(["http://a", "http://b"], load_by=load_by)
    gw.healthy.update(dict.fromkeys(gw.targets, True))
    return gw


def test_by_size_a_home_busier_by_more_than_the_slack_in_bytes_is_passed_over():
    gw = _fleet()
    home = gw.fleet.pick(prefix="p", size=100)
    gw.fleet.inflight_bytes[home] = PREFIX_SLACK * 100   # within 4 requests like this one
    assert gw.fleet.pick(prefix="p", size=100) == home
    gw.fleet.inflight_bytes[home] = PREFIX_SLACK * 100 + 1
    assert gw.fleet.pick(prefix="p", size=100) != home
    # a longer prompt has more cache to lose: the same load is within its slack
    assert gw.fleet.pick(prefix="p", size=1000) == home


def test_by_size_one_long_request_outweighs_several_short_ones():
    gw = _fleet()
    a, b = gw.targets
    gw.inflight.update({a: 3, b: 1})
    gw.fleet.inflight_bytes.update({a: 300, b: 10_000})
    assert gw.pick() == a
    by_requests = _fleet("requests")
    by_requests.inflight.update({a: 3, b: 1})
    by_requests.fleet.inflight_bytes.update({a: 300, b: 10_000})
    assert by_requests.pick() == b


def test_a_requests_bytes_are_in_flight_until_it_ends():
    async def main() -> None:   # a flight's deadline needs a running loop
        gw = _fleet()
        flight = gw.fleet.begin("http://a", 500)
        assert (gw.inflight["http://a"], gw.fleet.inflight_bytes["http://a"]) == (1, 500)
        gw.fleet.end("http://a", flight)
        assert (gw.inflight["http://a"], gw.fleet.inflight_bytes["http://a"]) == (0, 0)

    asyncio.run(main())


def test_a_forwarded_request_is_in_flight_with_its_bodys_bytes():
    async def scenario(s, base, gw, fleet):
        (b,) = fleet
        b.hold.clear()
        pending = asyncio.ensure_future(_send(s, base, {"m": "x" * 100}))
        await _until(lambda: gw.inflight[b.url] == 1)
        assert gw.fleet.inflight_bytes[b.url] == len('{"m": "' + "x" * 100 + '"}')
        b.hold.set()
        await pending
        assert gw.fleet.inflight_bytes[b.url] == 0

    _run(scenario, lambda: [Backend("b")], load_by="size")


# ------------------------------------------------------------- KV admission -- #


def _info(**labels: str) -> str:
    inner = ",".join(f'{k}="{v}"' for k, v in labels.items())
    return f"# TYPE vllm:cache_config_info gauge\nvllm:cache_config_info{{{inner}}} 1.0\n"


@pytest.mark.parametrize(("text", "expected"), [
    (_info(block_size="16", kv_cache_size_tokens="1000", num_gpu_blocks="70"), 1000),
    (_info(block_size="16", kv_cache_size_tokens="None", num_gpu_blocks="70"), 1120),
    (_info(block_size="16", engine="0", kv_cache_size_tokens="500")
     + _info(block_size="16", engine="1", kv_cache_size_tokens="700"), 1200),
    (_info(block_size="16"), None),
    ("vllm:num_requests_running 3.0\n", None),
])
def test_kv_capacity_is_read_from_vllms_cache_config(text, expected):
    assert kv_capacity(text) == expected


def _admission(clock: Clock) -> KvAdmission:
    adm = KvAdmission(0.9, 0.5, clock=clock, ttl_s=60)
    adm.set_capacity("a", 1000)
    return adm


def _tokens(n: int) -> int:
    """The body size that stands for `n` prompt tokens."""
    return n * BYTES_PER_TOKEN


def test_a_replica_is_pressed_from_the_high_mark_until_the_low_mark():
    clock = Clock()
    adm = _admission(clock)
    adm.saw("s1", "a", _tokens(890))
    assert not adm.pressed(["a"])
    adm.saw("s2", "a", _tokens(10))   # 900: the high mark
    assert adm.pressed(["a"])
    adm.saw("s1", "a", _tokens(500))   # 510: between the marks, still pressed
    assert adm.pressed(["a"])
    adm.saw("s1", "a", _tokens(490))   # 500: the low mark
    assert not adm.pressed(["a"])


def test_a_session_counts_only_its_latest_request_and_only_where_it_went():
    clock = Clock()
    adm = _admission(clock)
    adm.saw("s", "a", _tokens(400))
    adm.saw("s", "a", _tokens(600))
    assert adm.working_set("a") == 600
    adm.saw("s", "b", _tokens(700))
    assert (adm.working_set("a"), adm.working_set("b")) == (0, 700)


def test_a_session_expires_after_the_ttl_and_is_new_again():
    clock = Clock()
    adm = _admission(clock)
    adm.saw("s", "a", _tokens(950))
    assert adm.pressed(["a"]) and not adm.is_new("s")
    clock.now = 59.0
    assert adm.pressed(["a"])
    clock.now = 60.0
    assert not adm.pressed(["a"]) and adm.is_new("s")


def test_pressure_needs_every_replica_pressed_and_a_known_capacity():
    clock = Clock()
    adm = _admission(clock)
    adm.saw("s", "a", _tokens(950))
    adm.saw("t", "b", _tokens(10**6))   # b's capacity is unknown: never pressed
    assert adm.pressed(["a"]) and not adm.pressed(["a", "b"])
    adm.set_capacity("b", 1000)
    assert adm.pressed(["a", "b"])
    assert not adm.pressed([])


def test_marks_out_of_order_are_refused():
    with pytest.raises(ValueError, match="low < high"):
        KvAdmission(0.5, 0.9, clock=Clock())


def _pressed_gateway(gw: Gateway, fleet: list[Backend]) -> None:
    """Every replica's cache full of one live session each; holds of 0.5 s."""
    gw.admission.hold_s = 0.5
    for i, b in enumerate(fleet):
        gw.admission.set_capacity(b.url, 100)
        gw.admission.saw(f"live-{i}", b.url, _tokens(100))


async def _post(s, base: str, body: dict, headers: dict | None = None) -> tuple[int, dict]:
    async with s.post(f"{base}/v1/chat/completions", json=body,
                      headers=headers or KEY) as r:
        return r.status, dict(r.headers)


def test_a_new_session_on_a_pressed_fleet_waits_then_gets_429():
    async def scenario(s, base, gw, fleet):
        _pressed_gateway(gw, fleet)
        status, headers = await _post(s, base, _conversation(0),
                                      headers={**KEY, "X-Session-ID": "new"})
        assert status == 429 and headers["Retry-After"] == "1"
        assert [b.seen for b in fleet] == [0, 0]
        health = await _health(s, base)
        assert (health["kv_held"], health["overloaded"]) == (1, 0)
        async with s.get(f"{base}/metrics", headers=ADMIN) as r:
            assert 'rejected_total{reason="kv_pressure"} 1' in await r.text()

    _run(scenario, lambda: [Backend("a"), Backend("b")], kv_admission=(0.9, 0.5))


def test_a_live_sessions_next_turn_is_never_held():
    async def scenario(s, base, gw, fleet):
        _pressed_gateway(gw, fleet)
        status, _ = await _post(s, base, _conversation(0),
                                headers={**KEY, "X-Session-ID": "live-0"})
        assert status == 200

    _run(scenario, lambda: [Backend("a"), Backend("b")], kv_admission=(0.9, 0.5))


def test_a_held_session_goes_once_a_replica_leaves_pressure():
    async def scenario(s, base, gw, fleet):
        _pressed_gateway(gw, fleet)
        gw.admission.hold_s = 30
        pending = asyncio.ensure_future(_post(s, base, _conversation(0)))
        await asyncio.sleep(0.3)
        assert not pending.done()
        gw.admission.saw("live-0", fleet[0].url, _tokens(10))   # its context compacted
        assert (await pending)[0] == 200

    _run(scenario, lambda: [Backend("a"), Backend("b")], kv_admission=(0.9, 0.5))


def test_a_request_that_is_no_session_is_never_held():
    async def scenario(s, base, gw, fleet):
        _pressed_gateway(gw, fleet)
        assert (await _post(s, base, {"m": 1}))[0] == 200   # no messages: no prefix key

    _run(scenario, lambda: [Backend("a"), Backend("b")], kv_admission=(0.9, 0.5))


def test_admission_knows_a_conversation_by_its_prefix_on_one_replica():
    """Prefix routing keys nothing on one replica, but a conversation is still a
    session to admission: its first turn is held, its next one is not."""
    async def scenario(s, base, gw, fleet):
        (b,) = fleet
        gw.admission.set_capacity(b.url, 100)
        assert (await _post(s, base, _conversation(0)))[0] == 200
        gw.admission.saw("someone", b.url, _tokens(1000))   # now pressed
        gw.admission.hold_s = 0.1
        assert (await _post(s, base, _conversation(0)))[0] == 200
        another = {"messages": _messages("Another task.")}
        assert (await _post(s, base, another))[0] == 429

    _run(scenario, lambda: [Backend("b")], kv_admission=(0.9, 0.5))


def test_capacity_is_read_from_each_replicas_metrics():
    info = _info(block_size="16", kv_cache_size_tokens="4096")

    async def scenario(s, base, gw, fleet):
        await gw.read_capacity()
        assert gw.admission.capacity == {fleet[0].url: 4096}   # b serves no capacity

    _run(scenario, lambda: [Backend("a", metrics=info), Backend("b")],
         kv_admission=(0.9, 0.5))


# ------------------------------------------------------------------- config -- #


TARGETS = ["--targets", "http://a,http://b"]


def test_every_agent_setting_is_off_by_default():
    gw = launch_from(TARGETS, {}).gateway
    assert (gw.agent_headers, gw.fleet.load_by, gw.admission) == ((), "requests", None)


@pytest.mark.parametrize(("argv", "env"), [
    (["--agent-sessions", "on", "--load-by", "size", "--kv-admission", "0.95,0.8"], {}),
    (["--agent-sessions", "off", "--kv-admission", "off"],   # the environment wins
     {"PANOFABRIC_GATEWAY_AGENT_SESSIONS": "on", "PANOFABRIC_GATEWAY_LOAD_BY": "size",
      "PANOFABRIC_GATEWAY_KV_ADMISSION": "0.95,0.8"}),
])
def test_the_command_line_turns_the_agent_settings_on(argv, env):
    gw = launch_from([*TARGETS, *argv], env).gateway
    assert gw.agent_headers == AGENT_HEADERS
    assert gw.fleet.load_by == "size"
    assert (gw.admission.high, gw.admission.low) == (0.95, 0.8)


@pytest.mark.parametrize(("argv", "env", "named"), [
    (["--agent-sessions", "yes"], {}, "--agent-sessions"),
    ([], {"PANOFABRIC_GATEWAY_LOAD_BY": "tokens"}, "PANOFABRIC_GATEWAY_LOAD_BY"),
    (["--kv-admission", "0.8,0.95"], {}, "--kv-admission"),
    (["--kv-admission", "0.9"], {}, "--kv-admission"),
    ([], {"PANOFABRIC_GATEWAY_KV_ADMISSION": "high,low"}, "PANOFABRIC_GATEWAY_KV_ADMISSION"),
])
def test_a_bad_agent_setting_exits_2_naming_it(argv, env, named, capsys):
    with pytest.raises(SystemExit) as exit_:
        launch_from([*TARGETS, *argv], env)
    assert exit_.value.code == 2
    assert named in capsys.readouterr().err
