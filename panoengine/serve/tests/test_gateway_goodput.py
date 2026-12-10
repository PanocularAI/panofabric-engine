# Copyright (c) Panocular AI.
#
# The gateway's goodput: each timed answer that reports its tokens, judged against a
# first-token and a per-token target (latency.py), per replica in /gateway/health and
# as counters in /metrics. The judgement and the window run on a hand-moved clock; the
# judging of real answers runs against a fake backend over real sockets (the harness
# of test_gateway_routing.py).

from __future__ import annotations

import asyncio
import contextlib
import json

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from panoengine.serve.gateway.cli import launch_from
from panoengine.serve.gateway.latency import Goodput, Slo
from panoengine.serve.tests.test_gateway_routing import (
    KEY,
    Clock,
    _health,
    _run,
    _until,
)

T = "http://a"
SLO = Slo(first_token_s=2.0, token_s=0.05)


# ------------------------------------------------------------ the judgement -- #


@pytest.mark.parametrize(("first_s", "total_s", "tokens", "met"), [
    (1.0, 1.0 + 99 * 0.05, 100, True),     # on both targets exactly
    (2.5, 3.0, 100, False),                # first token late
    (0.5, 0.5 + 99 * 0.06, 100, False),    # decode too slow
    (1.9, 1.9, 1, True),                   # one token: only the first counts
    (2.1, 2.1, 1, False),
    (0.2, 0.2, 0, True),                   # none at all
])
def test_a_streamed_answer_meets_both_targets_or_neither(first_s, total_s, tokens, met):
    assert SLO.met("stream", first_s, total_s, tokens) is met


@pytest.mark.parametrize(("total_s", "tokens", "met"), [
    (2.0 + 99 * 0.05, 100, True),   # the same budget, all at once
    (2.0 + 99 * 0.05 + 0.01, 100, False),
    (2.0, 1, True),
])
def test_a_whole_answer_is_judged_on_its_total_against_the_same_budget(total_s, tokens, met):
    # A whole answer's first byte comes at its end: it says nothing of a first token.
    assert SLO.met("whole", total_s, total_s, tokens) is met


@pytest.mark.parametrize("bad", [(0.0, 0.05), (2.0, -1.0)])
def test_targets_must_be_positive(bad):
    with pytest.raises(ValueError, match="positive"):
        Slo(*bad)


# --------------------------------------------------------------- the window -- #


def test_the_window_counts_met_and_judged_answers_then_lets_them_go():
    clock = Clock()
    gp = Goodput(clock, SLO, window_s=10.0)
    gp.record(T, "stream", 0.5, 0.9, 10)   # met: 9 tokens in 0.4 s
    gp.record(T, "stream", 3.0, 3.5, 10)   # first token late
    clock.now = 5.0
    gp.record(T, "whole", 9.0, 9.0, 10)    # over 2 s + 9 x 50 ms
    assert gp.report(T) == {"met": 1, "judged": 3}
    clock.now = 12.0   # the first two are out of the window
    assert gp.report(T) == {"met": 0, "judged": 1}
    assert gp.report("http://b") == {"met": 0, "judged": 0}


def test_counters_count_since_start_and_a_forgotten_target_starts_over():
    clock = Clock()
    gp = Goodput(clock, SLO, window_s=10.0)
    gp.record(T, "stream", 0.5, 0.9, 10)
    gp.record(T, "stream", 3.0, 3.5, 10)
    clock.now = 100.0   # long past the window: the counters keep them
    lines = gp.exposition({T: "r1", "http://b": "r2"})
    assert lines[1] == "# TYPE panofabric_gateway_goodput_total counter"
    assert lines[2:] == [
        'panofabric_gateway_goodput_total{replica="r1",met="yes"} 1',
        'panofabric_gateway_goodput_total{replica="r1",met="no"} 1',
        'panofabric_gateway_goodput_total{replica="r2",met="yes"} 0',
        'panofabric_gateway_goodput_total{replica="r2",met="no"} 0',
    ]
    gp.forget(T)
    assert gp.exposition({T: "r1"})[2:] == [
        'panofabric_gateway_goodput_total{replica="r1",met="yes"} 0',
        'panofabric_gateway_goodput_total{replica="r1",met="no"} 0',
    ]


# ------------------------------------------------- judging real answers -- #


class Replica:
    """A fake vLLM: chat completions that report `tokens` generated. Streamed: its
    headers at once, its first chunk once `first` is set, its usage and end once
    `done` is. Whole: the answer once `done` is. `usage` False leaves the usage record
    out; `cut` drops a stream before its end."""

    def __init__(self, tokens: int = 100) -> None:
        self.tokens = tokens
        self.usage = True
        self.cut = False
        self.first = asyncio.Event()
        self.done = asyncio.Event()
        self.server = TestServer(self._app())

    def _usage(self) -> dict:
        return {"prompt_tokens": 10, "completion_tokens": self.tokens,
                "total_tokens": 10 + self.tokens} if self.usage else {}

    def _app(self) -> web.Application:
        async def chat(request):
            body = await request.json()
            if not body.get("stream"):
                await self.done.wait()
                return web.json_response({"choices": [], **(
                    {"usage": self._usage()} if self.usage else {})})
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            await self.first.wait()
            chunk = {"object": "chat.completion.chunk", "choices": [{"delta": {"content": "x"}}]}
            await resp.write(f"data: {json.dumps(chunk)}\n\n".encode())
            await self.done.wait()
            if self.cut:
                request.transport.close()
                return resp
            if self.usage:
                end = {"object": "chat.completion.chunk", "choices": [], "usage": self._usage()}
                await resp.write(f"data: {json.dumps(end)}\n\n".encode())
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        async def health(request):
            return web.Response()

        app = web.Application()
        app.add_routes([web.post("/v1/chat/completions", chat), web.get("/health", health)])
        return app

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.port}"


async def _streamed(s, base: str, r: Replica, clock: Clock, *, first_s: float,
                    total_s: float) -> None:
    r.first.clear()
    r.done.clear()
    body = {"stream": True, "messages": [{"role": "user", "content": "hi"}]}
    async with s.post(f"{base}/v1/chat/completions", json=body, headers=KEY) as resp:
        assert resp.status == 200
        clock.now = first_s
        r.first.set()
        await resp.content.readline()
        clock.now = total_s
        r.done.set()
        await resp.read()


async def _goodput(s, base: str, r: Replica) -> dict:
    return (await _health(s, base))["targets"][r.url]["goodput"]


def _serve(scenario, replica: Replica, clock: Clock, **gateway_kw) -> None:
    """Run `scenario` on a gateway whose one target is `replica` (the routing harness
    serves its own Backends: this replica takes the place of a dead one)."""

    async def run(s, base, gw, fleet):
        await replica.server.start_server()
        gw.fleet.retarget([replica.url])
        gw.healthy[replica.url] = True
        await scenario(s, base, gw)
        await replica.server.close()

    _run(run, [], dead=1, clock=clock, **gateway_kw)


def test_streamed_answers_are_judged_on_first_token_and_tokens_after_it():
    clock = Clock()
    r = Replica(tokens=100)

    async def scenario(s, base, gw):
        # first token at 1 s, 99 more by 5.95 s: 50 ms each, on target
        await _streamed(s, base, r, clock, first_s=1.0, total_s=5.95)
        assert await _goodput(s, base, r) == {"met": 1, "judged": 1}
        clock.now = 10.0
        # sent at 10 s: first token at 13 s, over 2 s
        await _streamed(s, base, r, clock, first_s=13.0, total_s=14.0)
        # sent at 14 s: first token at 14.5 s, then 99 tokens in 9.9 s: 100 ms each
        await _streamed(s, base, r, clock, first_s=14.5, total_s=24.4)
        assert await _goodput(s, base, r) == {"met": 1, "judged": 3}
        health = await _health(s, base)
        assert health["goodput_targets"] == {"first_token_ms": 2000.0, "token_ms": 50.0}
        assert "goodput" in health["capabilities"]

    _serve(scenario, r, clock)


def test_a_whole_answer_is_judged_on_its_total():
    clock = Clock()
    r = Replica(tokens=11)

    async def scenario(s, base, gw):
        r.done.clear()
        call = asyncio.ensure_future(s.post(f"{base}/v1/chat/completions",
                                            json={"messages": []}, headers=KEY))
        await _until(lambda: gw.fleet.inflight.get(r.url) == 1)
        clock.now = 2.4   # 2 s + 10 x 50 ms = 2.5 s
        r.done.set()
        resp = await call
        assert resp.status == 200
        await resp.read()
        assert await _goodput(s, base, r) == {"met": 1, "judged": 1}

    _serve(scenario, r, clock)


def test_the_targets_come_from_the_gateways_settings():
    clock = Clock()
    r = Replica(tokens=100)

    async def scenario(s, base, gw):
        await _streamed(s, base, r, clock, first_s=1.0, total_s=5.95)   # 50 ms a token
        assert await _goodput(s, base, r) == {"met": 0, "judged": 1}

    _serve(scenario, r, clock, slo=Slo(first_token_s=2.0, token_s=0.04))


def test_an_answer_without_its_usage_or_cut_off_is_not_judged():
    clock = Clock()
    r = Replica(tokens=100)

    async def scenario(s, base, gw):
        r.usage = False
        await _streamed(s, base, r, clock, first_s=1.0, total_s=2.0)
        r.usage, r.cut = True, True
        clock.now = 3.0
        r.first.clear()
        r.done.clear()
        body = {"stream": True, "messages": []}
        async with s.post(f"{base}/v1/chat/completions", json=body, headers=KEY) as resp:
            r.first.set()
            await resp.content.readline()
            r.done.set()
            with contextlib.suppress(aiohttp.ClientError):   # it breaks off
                await resp.read()
        await _until(lambda: not gw.fleet.inflight.get(r.url))
        assert await _goodput(s, base, r) == {"met": 0, "judged": 0}

    _serve(scenario, r, clock)


# ---------------------------------------------------------- the settings -- #


TARGETS = ["--targets", "http://127.0.0.1:9"]


def test_the_default_targets():
    assert launch_from(TARGETS, {}).gateway.fleet.goodput.slo == Slo(2.0, 0.05)


@pytest.mark.parametrize(("argv", "env"), [
    (["--goodput-first-token-ms", "500", "--goodput-token-ms", "20"], {}),
    (["--goodput-first-token-ms", "9000"],   # the environment wins
     {"PANOFABRIC_GATEWAY_GOODPUT_FIRST_TOKEN_MS": "500",
      "PANOFABRIC_GATEWAY_GOODPUT_TOKEN_MS": "20"}),
])
def test_the_command_line_sets_the_targets(argv, env):
    assert launch_from([*TARGETS, *argv], env).gateway.fleet.goodput.slo == Slo(0.5, 0.02)


@pytest.mark.parametrize(("argv", "env", "named"), [
    (["--goodput-token-ms", "0"], {}, "--goodput-token-ms"),
    ([], {"PANOFABRIC_GATEWAY_GOODPUT_FIRST_TOKEN_MS": "fast"},
     "PANOFABRIC_GATEWAY_GOODPUT_FIRST_TOKEN_MS"),
    ([], {"PANOFABRIC_GATEWAY_GOODPUT_TOKEN_MS": "inf"}, "PANOFABRIC_GATEWAY_GOODPUT_TOKEN_MS"),
])
def test_a_bad_target_exits_2_naming_it(argv, env, named, capsys):
    with pytest.raises(SystemExit) as exit_:
        launch_from([*TARGETS, *argv], env)
    assert exit_.value.code == 2
    assert named in capsys.readouterr().err
