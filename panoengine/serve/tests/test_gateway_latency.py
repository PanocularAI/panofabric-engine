# Copyright (c) Panocular AI.
#
# The gateway's per-replica latency: the sliding window behind /gateway/health and
# the histograms in /metrics, streamed and non-streamed answers apart. The window's
# math runs on a hand-moved clock; the sampling runs against fake backends over real
# sockets (the harness of test_gateway_routing.py).

from __future__ import annotations

import asyncio
import contextlib

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from panoengine.serve.gateway import Gateway
from panoengine.serve.gateway.latency import Latency
from panoengine.serve.tests.test_gateway_routing import (
    ADMIN,
    KEY,
    Backend,
    Clock,
    _chat,
    _health,
    _push,
    _run,
    _serve,
    _until,
)

T = "http://a"


def _stream(lat: Latency, target: str = T) -> dict:
    return lat.report(target)["stream"]


def _whole(lat: Latency, target: str = T) -> dict:
    return lat.report(target)["whole"]


# --------------------------------------------------------------- the window -- #


def test_percentiles_are_the_nearest_rank_of_the_windows_samples():
    lat = Latency(Clock())
    for ms in range(20, 0, -1):   # 20 ms .. 1 ms, out of order
        lat.record(T, "whole", ms / 1000)
    assert _whole(lat) == {"total_ms_p50": 10.0, "total_ms_p95": 19.0, "samples": 20}


def test_a_single_sample_is_both_percentiles():
    lat = Latency(Clock())
    lat.record(T, "stream", 0.0425)
    assert _stream(lat) == {"ttfb_ms_p50": 42.5, "ttfb_ms_p95": 42.5, "samples": 1}


def test_an_empty_window_reports_no_percentiles():
    """0 ms would read as instant: no samples means no number."""
    lat = Latency(Clock())
    assert lat.report(T) == {
        "stream": {"ttfb_ms_p50": None, "ttfb_ms_p95": None, "samples": 0},
        "whole": {"total_ms_p50": None, "total_ms_p95": None, "samples": 0},
    }


def test_samples_leave_the_window_once_it_has_passed():
    clock = Clock()
    lat = Latency(clock, window_s=300.0)
    lat.record(T, "whole", 1.0)
    clock.now = 100.0
    lat.record(T, "whole", 3.0)
    clock.now = 299.9
    assert _whole(lat)["samples"] == 2
    clock.now = 300.0   # a sample is in while it is younger than the window
    assert _whole(lat) == {"total_ms_p50": 3000.0, "total_ms_p95": 3000.0, "samples": 1}
    clock.now = 400.0
    assert _whole(lat) == {"total_ms_p50": None, "total_ms_p95": None, "samples": 0}


def test_the_window_holds_at_most_its_size_newest_first():
    lat = Latency(Clock(), size=4)
    for ms in (900, 1, 2, 3, 4):
        lat.record(T, "stream", ms / 1000)
    assert _stream(lat) == {"ttfb_ms_p50": 2.0, "ttfb_ms_p95": 4.0, "samples": 4}


def test_streamed_and_whole_answers_and_targets_are_kept_apart():
    lat = Latency(Clock())
    lat.record(T, "stream", 0.1)
    lat.record("http://b", "whole", 2.0)
    assert (_stream(lat)["samples"], _whole(lat)["samples"]) == (1, 0)
    assert (_stream(lat, "http://b")["samples"], _whole(lat, "http://b")["samples"]) == (0, 1)


def test_a_forgotten_target_starts_over():
    lat = Latency(Clock())
    lat.record(T, "stream", 0.1)
    lat.forget(T)
    assert _stream(lat)["samples"] == 0
    assert 'panofabric_gateway_latency_seconds_count{replica="x",kind="stream"} 0' \
        in lat.exposition({T: "x"})


# --------------------------------------------------------------- histograms -- #


def test_histograms_count_every_sample_since_start_cumulatively():
    """Prometheus histograms are cumulative and never windowed: rate() makes the
    window, so a sample past the health window still counts."""
    clock = Clock()
    lat = Latency(clock, window_s=10.0)
    for s in (0.02, 0.3, 0.3, 700.0):
        lat.record(T, "whole", s)
    clock.now = 1000.0
    lines = lat.exposition({T: "r1"})
    whole = [line for line in lines if 'kind="whole"' in line]
    assert 'panofabric_gateway_latency_seconds_bucket{replica="r1",kind="whole",le="0.025"} 1' \
        in whole
    assert 'panofabric_gateway_latency_seconds_bucket{replica="r1",kind="whole",le="0.25"} 1' \
        in whole
    assert 'panofabric_gateway_latency_seconds_bucket{replica="r1",kind="whole",le="0.5"} 3' \
        in whole
    assert 'panofabric_gateway_latency_seconds_bucket{replica="r1",kind="whole",le="600"} 3' \
        in whole
    assert 'panofabric_gateway_latency_seconds_bucket{replica="r1",kind="whole",le="+Inf"} 4' \
        in whole
    assert 'panofabric_gateway_latency_seconds_count{replica="r1",kind="whole"} 4' in whole
    assert 'panofabric_gateway_latency_seconds_sum{replica="r1",kind="whole"} 700.62' in whole


def test_histograms_have_one_header_and_zeroed_series_for_every_replica_and_kind():
    lines = Latency(Clock()).exposition({"http://a": "r1", "http://b": "r2"})
    assert lines[0].startswith("# HELP panofabric_gateway_latency_seconds ")
    assert lines[1] == "# TYPE panofabric_gateway_latency_seconds histogram"
    assert sum(line.startswith("#") for line in lines) == 2
    for label in ("r1", "r2"):
        for kind in ("stream", "whole"):
            assert (f'panofabric_gateway_latency_seconds_count{{replica="{label}",'
                    f'kind="{kind}"}} 0') in lines


# ------------------------------------------------------- what gets sampled -- #


async def _stream_call(s, base: str, b: Backend, clock: Clock) -> None:
    """A streamed answer whose headers come at once, its first event at 0.25 s and
    its end at 5 s."""
    b.first.clear()
    b.hold.clear()
    async with s.post(f"{base}/v1/completions", json={"stream": True}, headers=KEY) as r:
        assert r.status == 200   # the headers are here; no body byte yet
        clock.now = 0.25
        b.first.set()
        assert await r.content.readline() == b"data: 1\n"
        clock.now = 5.0
        b.hold.set()
        await r.read()


def test_a_streamed_answer_is_timed_to_its_first_byte_not_its_headers_or_end():
    clock = Clock()

    async def scenario(s, base, gw, fleet):
        (b,) = fleet
        await _stream_call(s, base, b, clock)
        latency = (await _health(s, base))["targets"][b.url]["latency"]
        assert latency == {
            "stream": {"ttfb_ms_p50": 250.0, "ttfb_ms_p95": 250.0, "samples": 1},
            "whole": {"total_ms_p50": None, "total_ms_p95": None, "samples": 0},
        }

    _run(scenario, lambda: [Backend("b")], clock=clock)


def test_a_non_streamed_answer_is_timed_whole():
    """vLLM sends nothing of a non-streamed answer until it is done: its time is
    the whole generation's, so it never mixes with streamed first bytes."""
    clock = Clock()

    async def scenario(s, base, gw, fleet):
        (b,) = fleet
        b.hold.clear()
        call = asyncio.ensure_future(_chat(s, base))
        await _until(lambda: b.seen == 1)
        clock.now = 2.0
        b.hold.set()
        assert (await call)[0] == 200
        latency = (await _health(s, base))["targets"][b.url]["latency"]
        assert latency["whole"] == {"total_ms_p50": 2000.0, "total_ms_p95": 2000.0,
                                    "samples": 1}
        assert latency["stream"]["samples"] == 0

    _run(scenario, lambda: [Backend("b")], clock=clock)


@pytest.mark.parametrize("status", [400, 500])
def test_a_failed_answer_is_not_sampled(status):
    """Errors are counted elsewhere; a fast 4xx/5xx would drag the percentiles down."""
    async def scenario(s, base, gw, fleet):
        (b,) = fleet
        assert (await _chat(s, base))[0] == status
        latency = (await _health(s, base))["targets"][b.url]["latency"]
        assert (latency["stream"]["samples"], latency["whole"]["samples"]) == (0, 0)

    _run(scenario, lambda: [Backend("b", status=status)])


def test_reads_are_not_sampled():
    """A model listing answers at once: it would drag the whole answers' time to 0."""
    async def scenario(s, base, gw, fleet):
        (b,) = fleet
        for headers in (KEY, ADMIN):
            async with s.get(f"{base}/v1/models", headers=headers) as r:
                assert r.status == 200
        assert (await _health(s, base))["targets"][b.url]["latency"]["whole"]["samples"] == 0

    _run(scenario, lambda: [Backend("b")])


def test_a_target_dropped_and_added_again_starts_with_no_samples():
    async def scenario(s, base, gw, fleet):
        first, second = fleet
        gw.inflight[second.url] = 1   # the request lands on `first`
        assert (await _chat(s, base))[0] == 200
        assert (await _health(s, base))["targets"][first.url]["latency"]["whole"][
            "samples"] == 1
        await _push(s, base, [second.url])
        await _push(s, base, [first.url, second.url])
        assert (await _health(s, base))["targets"][first.url]["latency"]["whole"][
            "samples"] == 0

    _run(scenario, lambda: [Backend("a"), Backend("b")])


def test_fleet_metrics_carry_each_replicas_latency_histograms():
    clock = Clock()

    async def scenario(s, base, gw, fleet):
        (b,) = fleet
        await _stream_call(s, base, b, clock)
        assert (await _chat(s, base))[0] == 200
        async with s.get(f"{base}/metrics", headers=ADMIN) as r:
            lines = (await r.text()).splitlines()
        label = gw.replica_label(b.url)
        assert lines.count("# TYPE panofabric_gateway_latency_seconds histogram") == 1
        assert (f'panofabric_gateway_latency_seconds_bucket{{replica="{label}",'
                'kind="stream",le="0.25"} 1') in lines
        assert f'panofabric_gateway_latency_seconds_count{{replica="{label}",kind="stream"}} 1' \
            in lines
        assert f'panofabric_gateway_latency_seconds_count{{replica="{label}",kind="whole"}} 1' \
            in lines

    _run(scenario, lambda: [Backend("b")], clock=clock)


# ----------------------------------------------------------- which routes -- #


def _any_route_backend() -> web.Application:
    """Answers every POST: an event stream when the body asks for one, else JSON."""
    async def answer(request):
        if not (await request.json()).get("stream"):
            return web.json_response({"ok": True})
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        await resp.write(b"data: {}\n\n")
        await resp.write_eof()
        return resp

    app = web.Application()
    app.add_routes([web.post("/{path:.*}", answer)])
    return app


def _with(backend: web.Application, scenario, **gateway_kw) -> None:
    async def main():
        server = TestServer(backend)
        await server.start_server()
        try:
            await _serve(scenario, [], extra=[f"http://127.0.0.1:{server.port}"],
                         **gateway_kw)
        finally:
            await server.close()

    asyncio.run(main())


@pytest.mark.parametrize(("path", "stream", "kind"), [
    ("/v1/chat/completions", False, "whole"),
    ("/v1/chat/completions", True, "stream"),
    ("/v1/completions", False, "whole"),
    ("/v1/completions", True, "stream"),
    ("/v1/messages", False, "whole"),
    ("/v1/messages", True, "stream"),
    ("/v1/responses", False, "whole"),
    # vLLM opens a Responses stream with events sent before it generates
    ("/v1/responses", True, None),
    ("/v1/embeddings", False, None),
    ("/tokenize", False, None),
])
def test_only_generation_routes_are_timed(path, stream, kind):
    async def scenario(s, base, gw, fleet):
        async with s.post(f"{base}{path}", json={"stream": stream}, headers=KEY) as r:
            assert r.status == 200
            await r.read()
        (target,) = gw.targets
        latency = (await _health(s, base))["targets"][target]["latency"]
        assert {k: latency[k]["samples"] for k in ("stream", "whole")} == {
            "stream": int(kind == "stream"), "whole": int(kind == "whole")}

    _with(_any_route_backend(), scenario)


def test_a_whole_answer_cut_off_mid_body_is_not_timed():
    async def cut(request):
        resp = web.StreamResponse(headers={"Content-Type": "application/json"})
        await resp.prepare(request)
        await resp.write(b'{"choices": [')
        request.transport.abort()
        return resp

    app = web.Application()
    app.add_routes([web.post("/v1/chat/completions", cut)])

    async def scenario(s, base, gw, fleet):
        with contextlib.suppress(aiohttp.ClientError):
            async with s.post(f"{base}/v1/chat/completions", json={}, headers=KEY) as r:
                await r.read()
        (target,) = gw.targets
        assert (await _health(s, base))["targets"][target]["latency"]["whole"]["samples"] == 0

    _with(app, scenario)


def test_a_late_answer_from_a_dropped_target_does_not_bring_its_latency_back():
    """A target can be dropped while its answer's last byte is on the way: that
    answer must not leave a sample behind for when the target is added again."""
    async def main():
        gw = Gateway(["http://a", "http://b"])
        flight = gw.fleet.begin("http://a")
        gw.retarget(["http://b"])
        gw.fleet.observe(flight, "whole")
        gw.retarget(["http://a", "http://b"])
        assert gw.fleet.latency.report("http://a")["whole"]["samples"] == 0

    asyncio.run(main())
