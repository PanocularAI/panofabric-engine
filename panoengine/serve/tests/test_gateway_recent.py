# Copyright (c) Panocular AI.
#
# The gateway's last requests and each replica's last minute (gateway/recent.py), against
# fake backends over real sockets (the harness of test_gateway_routing.py).

from __future__ import annotations

import asyncio
import json

import aiohttp
import pytest
from aiohttp import web

from panoengine.serve.gateway.recent import HUNG_UP, Recent, Row, engine_gauges, speeds
from panoengine.serve.metering import SseUsageFilter, Strip, queue_time
from panoengine.serve.tests.test_gateway_routing import (
    ADMIN,
    KEY,
    Backend,
    Clock,
    _run,
    _until,
)

USAGE = {"prompt_tokens": 100, "completion_tokens": 11,
         "prompt_tokens_details": {"cached_tokens": 60}}
SECRET = "the patient's name is Ada"


class Model(Backend):
    """A replica that answers with a usage record and, as vLLM does when asked to, its own
    timings: streamed when the request says so."""

    def _app(self) -> web.Application:
        app = super()._app()
        routes = web.RouteTableDef()

        @routes.post("/v1/embeddings")
        async def embed(request: web.Request) -> web.Response:
            return web.json_response({"error": SECRET}, status=400)

        @routes.post("/v1/chat/completions/batch")
        async def whole(request: web.Request) -> web.Response:
            return web.json_response({"choices": [{"message": {"content": SECRET}}],
                                      "usage": USAGE, "metrics": {"queue_time_ms": 7.5}})

        @routes.post("/v1/rerank")
        async def dies(request: web.Request) -> web.StreamResponse:
            resp = web.StreamResponse(headers={"Content-Type": "application/json"})
            resp.content_length = 1000
            await resp.prepare(request)
            await resp.write(b'{"results": [')
            request.transport.abort()
            return resp

        app.add_routes(routes)
        return app


async def _requests(s: aiohttp.ClientSession, base: str, **asked) -> list[dict]:
    async with s.post(f"{base}/gateway/requests", headers=ADMIN, json=asked) as r:
        assert r.status == 200, await r.text()
        return (await r.json())["requests"]


async def _samples(s: aiohttp.ClientSession, base: str) -> dict:
    async with s.get(f"{base}/gateway/samples", headers=ADMIN) as r:
        assert r.status == 200
        return await r.json()


async def _post(s: aiohttp.ClientSession, base: str, path: str, body: dict,
                headers: dict | None = None) -> int:
    async with s.post(f"{base}{path}", headers=headers or KEY, json=body) as r:
        await r.read()
        return r.status


# ------------------------------------------------------------------ the rows -- #


def test_a_request_leaves_a_row_with_its_tokens_and_queue_time_and_no_text():
    async def scenario(s, base, gw, fleet):
        path = "/v1/chat/completions/batch"
        body = {"model": "m", "messages": [{"role": "user", "content": SECRET}]}
        assert await _post(s, base, path, body) == 200
        assert await _post(s, base, "/v1/embeddings", {"model": "m", "input": SECRET}) == 400
        failed, done = await _requests(s, base)
        assert (done["path"], done["model"], done["status"]) == (path, "m", 200)
        assert (done["input_tokens"], done["output_tokens"], done["cached_tokens"]) == (100, 11, 60)
        assert done["queue_ms"] == 7.5
        assert done["replica"] == fleet[0].url
        assert done["total_ms"] > 0 and not done["cut"] and "started" not in done
        assert (failed["path"], failed["status"], failed["output_tokens"]) == (
            "/v1/embeddings", 400, 0)
        assert SECRET not in json.dumps([failed, done])

    _run(scenario, lambda: [Model("a")])


def test_only_the_keys_asked_for_are_listed_newest_first_and_up_to_the_limit():
    async def scenario(s, base, gw, fleet):
        for _ in range(3):
            await _post(s, base, "/v1/embeddings", {"model": "m", "input": "x"})
        (mine,) = {r["key_id"] for r in await _requests(s, base)}
        assert len(await _requests(s, base, keys=[mine], limit=2)) == 2
        assert await _requests(s, base, keys=["ik_other"]) == []
        assert await _requests(s, base, keys=[]) == []
        ids = [r["id"] for r in await _requests(s, base)]
        assert ids[0] == (await _requests(s, base, limit=1))[0]["id"] != ids[-1]

    _run(scenario, lambda: [Model("a")])


def test_requests_without_a_valid_key_and_reads_leave_no_row():
    async def scenario(s, base, gw, fleet):
        bad = {"Authorization": "Bearer nope"}
        assert await _post(s, base, "/v1/embeddings", {"input": "x"}, bad) == 401
        async with s.get(f"{base}/v1/models", headers=KEY) as r:
            assert r.status == 200
        assert await _requests(s, base) == []

    _run(scenario, lambda: [Model("a")])


@pytest.mark.parametrize("asked", [[], {"keys": "ik_a"}, {"keys": [1]}, {"limit": 0},
                                   {"limit": "9"}, {"limit": 10**6}])
def test_a_list_asked_for_wrongly_is_refused(asked):
    async def scenario(s, base, gw, fleet):
        async with s.post(f"{base}/gateway/requests", headers=ADMIN, json=asked) as r:
            assert r.status == 400

    _run(scenario, lambda: [Model("a")])


@pytest.mark.parametrize(("method", "path"), [("POST", "/gateway/requests"),
                                              ("GET", "/gateway/samples")])
def test_a_clients_key_reads_neither(method, path):
    async def scenario(s, base, gw, fleet):
        async with s.request(method, f"{base}{path}", headers=KEY, json={}) as r:
            assert r.status in (401, 403)

    _run(scenario, lambda: [Model("a")])


def test_a_client_that_hangs_up_is_told_apart_from_an_error_and_a_cut_off_answer():
    async def scenario(s, base, gw, fleet):
        (a,) = fleet
        a.hold.clear()
        with pytest.raises(asyncio.TimeoutError):   # before the answer began
            async with asyncio.timeout(0.2):
                await _post(s, base, "/v1/chat/completions", {"model": "m", "messages": []})
        await _until(lambda: len(gw.recent.since(60)) == 1)
        r = await s.post(f"{base}/v1/completions", headers=KEY, json={"model": "m", "stream": True})
        await r.content.readany()   # it began
        r.close()
        await _until(lambda: len(gw.recent.since(60)) == 2)
        cut, gone = await _requests(s, base)
        assert (gone["status"], gone["cut"]) == (HUNG_UP, False)
        assert cut["cut"] and cut["stream"] and cut["first_ms"] > 0

    _run(scenario, lambda: [Model("a")])


def test_an_answer_whose_replica_failed_midway_is_an_error():
    async def scenario(s, base, gw, fleet):
        with pytest.raises(aiohttp.ClientError):
            await _post(s, base, "/v1/rerank", {"query": "q", "documents": ["a"]})
        await _until(lambda: len(gw.recent.since(60)) == 1)
        (row,) = await _requests(s, base)
        assert (row["status"], row["cut"], row["broken"]) == (200, True, True)
        said = await _samples(s, base)
        assert [t["errors"] for t in said["targets"].values()] == [1]

    _run(scenario, lambda: [Model("a")])


def test_the_ring_keeps_the_newest_rows():
    clock = Clock()
    recent = Recent(clock, size=2, wall=lambda: 1000.0)
    for i in range(3):
        recent.ended(Row(clock(), str(i), "k", "/v1/completions", "m", status=200))
    assert [r["id"] for r in recent.newest(keys=None, limit=9)] == ["2", "1"]


# --------------------------------------------------------------- the samples -- #


def _row(first: float | None, total: float, out: int, status: int = 200, **over) -> Row:
    row = Row(0.0, "r", "k", "/v1/chat/completions", "m", status=status, total_ms=total,
              first_ms=first, output_tokens=out, input_tokens=10, stream=first is not None)
    for name, value in over.items():
        setattr(row, name, value)
    return row


def test_speeds_leave_out_failed_and_cut_off_answers_but_count_them():
    rows = [_row(100, 1100, 11, queue_ms=5.0), _row(300, 1300, 11),
            _row(None, 40, 0, status=429), _row(9000, 9001, 1, cut=True),
            _row(None, 9000, 0, status=HUNG_UP)]
    said = speeds(rows)
    assert (said["requests"], said["errors"], said["output_tokens"]) == (5, 1, 23)
    assert (said["first_ms_p50"], said["first_ms_p95"]) == (100, 300)
    assert said["token_ms_p50"] == 100.0   # 1,000 ms over the 10 tokens after the first
    assert said["queue_ms_p95"] == 5.0


def test_no_answer_has_no_speed():
    said = speeds([])
    assert said["requests"] == 0 and said["first_ms_p50"] is None and said["token_ms_p95"] is None


def test_engine_gauges_sum_the_queues_and_take_the_fullest_cache():
    text = ('# TYPE vllm:num_requests_running gauge\n'
            'vllm:num_requests_running{engine="0"} 3.0\nvllm:num_requests_running{engine="1"} 2.0\n'
            'vllm:num_requests_waiting{engine="0"} 4.0\n'
            'vllm:num_requests_waiting_by_reason{engine="0",reason="capacity"} 9.0\n'
            'vllm:kv_cache_usage_perc{engine="0"} 0.25\nvllm:kv_cache_usage_perc{engine="1"} 0.5\n')
    assert engine_gauges(text) == {"running": 5.0, "waiting": 4.0, "kv_used": 0.5}
    assert engine_gauges("") == {"running": None, "waiting": None, "kv_used": None}


def test_samples_tell_each_replicas_minute_apart_and_the_refused_requests():
    clock = Clock()

    async def scenario(s, base, gw, fleet):
        a, b = fleet
        gw.fleet.gpus[a.url] = [{"index": 0, "load": 0.5}]
        gw.recent.ended(Row(clock(), "old", "k", "/v1/completions", "m", status=200, replica=a.url))
        clock.now += 61
        for replica, status in ((a.url, 200), (a.url, 500), (None, 429)):
            gw.recent.ended(Row(clock(), "x", "k", "/v1/completions", "m", status=status,
                                replica=replica))
        said = await _samples(s, base)
        assert [said["targets"][t]["requests"] for t in (a.url, b.url)] == [2, 0]
        assert said["targets"][a.url]["errors"] == 1
        assert said["targets"][a.url]["waiting"] == 2.0
        assert said["targets"][a.url]["gpus"] == [{"index": 0, "load": 0.5}]
        assert said["targets"][b.url]["gpus"] == [] and said["targets"][b.url]["waiting"] is None
        assert said["elsewhere"]["errors"] == 1
        gw.fleet.healthy[a.url] = False   # its last reading says nothing of now
        assert (await _samples(s, base))["targets"][a.url]["gpus"] == []

    _run(scenario, lambda: [Model("a", metrics="vllm:num_requests_waiting 2.0\n"), Model("b")],
         clock=clock)


# ------------------------------------------------- what vLLM says of the queue -- #


def test_the_queue_time_is_never_read_from_an_answers_text():
    body = {"choices": [{"message": {"content": '"queue_time_ms": 99'}}], "usage": USAGE}
    assert queue_time(json.dumps(body).encode()) is None
    assert queue_time(json.dumps({**body, "metrics": {"queue_time_ms": 1.5e-3}}).encode()) == 0.0015
    assert queue_time(b'{"metrics": {"queue_time_ms": null}}') is None


def test_a_streams_queue_time_comes_with_its_last_event_even_when_that_is_taken_out():
    sse = SseUsageFilter(strip=Strip.FINAL)
    last = {"object": "chat.completion.chunk", "choices": [], "usage": USAGE,
            "metrics": {"queue_time_ms": 12.0}}
    assert sse.feed(b"data: " + json.dumps(last).encode() + b"\n\n") == b""
    assert (sse.queue_ms, sse.usage["completion_tokens"]) == (12.0, 11)
