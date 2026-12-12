# Copyright (c) Panocular AI.
#
# A pooling model's routes (gateway/routes.py POOLING_ROUTES): forwarded with a key,
# metered from the usage record each answers with, priced, refused as raw bytes, and
# kept out of what only generation takes: prefix routing, timing, answer checks, the
# prefill/decode split, model routing and asking a stream for its usage. A fake vLLM
# over real sockets answers with what the engine image's vLLM (0.34.0) answered,
# trimmed.

from __future__ import annotations

import asyncio
import json

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from panoengine.serve.gateway import Gateway
from panoengine.serve.gateway.app import app_runner
from panoengine.serve.gateway.cost import COST_HEADER, Prices
from panoengine.serve.gateway.rewrite import Rewrites
from panoengine.serve.gateway.routes import POOLING_ROUTES
from panoengine.serve.metering import ENDS, usage_from_ends

KEY = {"Authorization": "Bearer k"}
ADMIN = {"Authorization": "Bearer adm"}
PRICES = Prices(input=0.2, output=0.6, cached_input=0.2)

# The image's vLLM's answers, as it wrote them (compact JSON), with fewer numbers:
# embeddings, score and classify end with their usage, a rerank has it third.
EMBEDDING = (b'{"id":"embd-8c921a5f2feb49a9","object":"list","created":1796999384,'
             b'"model":"Qwen/Qwen3-Embedding-0.6B","data":[{"index":0,"object":"embedding",'
             b'"embedding":[-0.0146836825,0.017620418,-0.011830852]}],"usage":{'
             b'"prompt_tokens":8,"total_tokens":8,"completion_tokens":0,'
             b'"completion_tokens_details":null}}')
RERANK = (b'{"id":"score-95c68ea7aecdb8ac","model":"BAAI/bge-reranker-v2-m3","usage":{'
          b'"prompt_tokens":30,"total_tokens":30},"results":[{"index":0,"document":{'
          b'"text":"a fox is an animal","multi_modal":null},'
          b'"relevance_score":0.9970313310623169},{"index":1,"document":{'
          b'"text":"paris is in france","multi_modal":null},'
          b'"relevance_score":2.4948236386990175e-05}]}')
SCORE = (b'{"id":"score-a7bb1891fbd8c659","object":"list","created":1796999393,'
         b'"model":"BAAI/bge-reranker-v2-m3","data":[{"index":0,"object":"score",'
         b'"score":0.9970313310623169},{"index":1,"object":"score",'
         b'"score":2.4948332793428563e-05}],"usage":{"prompt_tokens":30,"total_tokens":30,'
         b'"completion_tokens":0,"completion_tokens_details":null}}')
CLASSIFY = (b'{"id":"classify-a303c77cce2dfb9a","object":"list","created":1796999393,'
            b'"model":"BAAI/bge-reranker-v2-m3","data":[{"index":0,"label":"LABEL_0",'
            b'"probs":[0.11870124191045761],"num_classes":1}],"usage":{"prompt_tokens":16,'
            b'"total_tokens":16,"completion_tokens":0,"completion_tokens_details":null}}')
ANSWERS = {"/v1/embeddings": EMBEDDING, "/classify": CLASSIFY, "/score": SCORE,
           "/v1/score": SCORE, "/rerank": RERANK, "/v1/rerank": RERANK, "/v2/rerank": RERANK}
# What a generation request would carry, to show none of it is acted on.
REQUEST = {"model": "m", "input": ["a fox"], "query": "what is a fox",
           "documents": ["a fox is an animal"], "stream": True,
           "messages": [{"role": "user", "content": "x" * 300}],
           "tools": [{"type": "function", "function": {"name": "f"}}]}
# Past the gateway's tee limit (8 MiB).
BIG = 9 * 1024 * 1024


def _big(answer: bytes) -> bytes:
    """`answer` with its results padded past the tee limit, its members in place."""
    obj = json.loads(answer)
    rows = "data" if "data" in obj else "results"
    obj[rows] = obj[rows] * (BIG // len(json.dumps(obj[rows][0], separators=(",", ":"))))
    return json.dumps(obj, separators=(",", ":")).encode()


def test_every_pooling_route_has_an_answer_here():
    assert set(ANSWERS) == POOLING_ROUTES


def _app(seen: list[tuple[str, bytes]]) -> web.Application:
    """A fake pooling model: each route answers with its ANSWERS entry (padded past the
    tee limit when the request says `big`), and records what it got."""

    async def health(request):
        return web.Response()

    async def pooling(request):
        raw = await request.read()
        seen.append((request.path, raw))
        answer = ANSWERS[request.path]
        if json.loads(raw).get("big"):
            answer = _big(answer)
        return web.Response(body=answer, content_type="application/json")

    app = web.Application()
    app.add_routes([web.get("/health", health), web.post("/{path:.*}", pooling)])
    return app


def _run(scenario, backend=_app, **gateway_kw) -> None:
    """`scenario(s, base, gw, large, other)` against a gateway with prefix routing over
    two large-model replicas, a small model and a prefill server (model routing and the
    prefill/decode split on), each a `backend` fake: `large` records what the large
    replicas got, `other` what the small model and the prefill server got."""
    async def main() -> None:
        large: list[tuple[str, bytes]] = []
        other: list[tuple[str, bytes]] = []
        servers = [TestServer(backend(large)), TestServer(backend(large)),
                   TestServer(backend(other)), TestServer(backend(other))]
        for server in servers:
            await server.start_server()
        url = [f"http://127.0.0.1:{server.port}" for server in servers]
        gw = Gateway(url[:2], small_targets=[url[2]], prefill_targets=[url[3]],
                     api_keys=["k"], admin_token="adm", served_name="m",
                     health_interval_s=3600, **gateway_kw)
        runner = app_runner(gw)
        await runner.setup()
        for prober in ("prober", "small_prober", "prefill_prober"):
            runner.app[prober].cancel()
        for fleet in (gw.fleet, gw.small, gw.prefill.fleet):
            fleet.healthy.update(dict.fromkeys(fleet.targets, True))
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        try:
            async with aiohttp.ClientSession() as s:
                await scenario(s, f"http://127.0.0.1:{runner.addresses[0][1]}", gw,
                               large, other)
        finally:
            await runner.cleanup()
            for server in servers:
                await server.close()

    asyncio.run(main())


def _row(gw: Gateway, model: str = "m") -> dict:
    return {(c["key_id"], c["model"]): c for c in gw.meter.snapshot()["counters"]}[
        ("legacy", model)]


@pytest.mark.parametrize("path", sorted(POOLING_ROUTES))
def test_a_pooling_route_is_forwarded_as_sent_metered_and_priced(path):
    prompt = json.loads(ANSWERS[path])["usage"]["prompt_tokens"]
    sent = json.dumps(REQUEST).encode()

    async def scenario(s, base, gw, large, other):
        async with s.post(f"{base}{path}", data=sent, headers=KEY) as r:
            assert r.status == 200
            answer = await r.json()
            cost = r.headers[COST_HEADER]
        assert large == [(path, sent)]   # no usage asked for, no hand-off parameters
        assert other == []   # neither the small model nor the prefill server
        assert answer["usage"]["prompt_tokens"] == prompt
        assert float(cost) == answer["usage"]["cost"] == pytest.approx(prompt * 0.2 / 1e6)
        row = _row(gw)
        assert (row["requests"], row["errors"], row["incomplete"]) == (1, 0, 0)
        assert (row["input_tokens"], row["output_tokens"]) == (prompt, 0)
        assert (row["answers"], row["tool_offers"]) == (0, 0)   # not checked
        assert (gw.fleet.prefix_hits, gw.fleet.prefix_misses) == (0, 0)
        assert (gw.routes.small, gw.routes.large, gw.routes.escalated) == (0, 0, 0)
        assert (gw.prefill.handed_off, gw.prefill.whole) == (0, 0)
        assert all(kind["samples"] == 0 for t in gw.targets
                   for kind in gw.fleet.latency.report(t).values())   # not timed

    _run(scenario, prices=PRICES)


def test_a_pooling_request_is_metered_under_the_adapter_its_body_names():
    async def scenario(s, base, gw, large, other):
        async with s.post(f"{base}/v1/embeddings", json={"model": "m-lora", "input": "x"},
                          headers=KEY) as r:
            assert r.status == 200
        assert _row(gw, "m-lora")["input_tokens"] == 8

    _run(scenario, rewrites=Rewrites(adapters=frozenset({"m-lora"})))


@pytest.mark.parametrize("path", sorted(POOLING_ROUTES))
def test_a_clients_own_priority_never_reaches_a_pooling_backend(path):
    """vLLM's pooling routes read the priority from the body only: the key's tier sets
    it there (standard: 0)."""
    async def scenario(s, base, gw, large, other):
        async with s.post(f"{base}{path}", json={"input": "x", "priority": -100},
                          headers=KEY) as r:
            assert r.status == 200
        assert json.loads(large[0][1])["priority"] == 0

    _run(scenario, rewrites=Rewrites(priority=True))


@pytest.mark.parametrize("encoding", ["bytes", "bytes_only", None, ["float"], {"a": 1}])
def test_an_answer_asked_for_as_raw_bytes_is_refused_unmetered(encoding):
    """Its usage would come in a header, or not at all: it never reaches a backend."""
    async def scenario(s, base, gw, large, other):
        async with s.post(f"{base}/v1/embeddings", headers=KEY,
                          json={"input": "x", "encoding_format": encoding}) as r:
            assert r.status == 400
            assert (await r.json())["error"]["param"] == "encoding_format"
        assert large == []
        row = _row(gw)
        assert (row["requests"], row["errors"], row["input_tokens"]) == (1, 1, 0)

    _run(scenario)


@pytest.mark.parametrize("encoding", ["float", "base64"])
def test_an_answer_asked_for_as_json_passes(encoding):
    async def scenario(s, base, gw, large, other):
        async with s.post(f"{base}/v1/embeddings", headers=KEY,
                          json={"input": "x", "encoding_format": encoding}) as r:
            assert r.status == 200
        assert _row(gw)["input_tokens"] == 8

    _run(scenario)


def test_a_pooling_body_that_is_not_json_is_refused():
    async def scenario(s, base, gw, large, other):
        async with s.post(f"{base}/v1/embeddings", data=b"not json", headers=KEY) as r:
            assert r.status == 400
        assert large == []

    _run(scenario)


@pytest.mark.parametrize("path", ["/v1/embeddings", "/rerank"])
@pytest.mark.parametrize("prices", [None, PRICES], ids=["unpriced", "priced"])
def test_an_answer_past_the_tee_limit_is_metered_without_a_cost(path, prices):
    """Embeddings end with their usage, a rerank leads with it: either is read from the
    answer's ends. Its headers went out before its usage was seen: no cost."""
    prompt = json.loads(ANSWERS[path])["usage"]["prompt_tokens"]

    async def scenario(s, base, gw, large, other):
        async with s.post(f"{base}{path}", json={"big": True}, headers=KEY) as r:
            assert r.status == 200
            assert COST_HEADER not in r.headers
            body = await r.read()
        assert len(body) > BIG
        assert "cost" not in json.loads(body)["usage"]
        row = _row(gw)
        assert (row["input_tokens"], row["incomplete"]) == (prompt, 0)

    _run(scenario, prices=prices)


@pytest.mark.parametrize("path", ["/pooling", "/v2/embed"])
def test_the_pooling_routes_left_out_get_404(path):
    async def scenario(s, base, gw, large, other):
        async with s.post(f"{base}{path}", json={"input": "x"}, headers=KEY) as r:
            assert r.status == 404
        assert large == []

    _run(scenario)


def test_admin_health_reports_the_pooling_capability():
    async def scenario(s, base, gw, large, other):
        async with s.get(f"{base}/gateway/health", headers=ADMIN) as r:
            assert "pooling" in (await r.json())["capabilities"]

    _run(scenario)


# --------------------------------------------- usage from an answer's two ends -- #


def _ends(body: bytes) -> dict | None:
    return usage_from_ends(body[:ENDS], body[-ENDS:])


USAGE = {"prompt_tokens": 5, "total_tokens": 5}


@pytest.mark.parametrize("body", [
    b'{"data":[' + b"0.1," * 5000 + b'0.1],"usage":{"prompt_tokens":5,"total_tokens":5}}',
    b'{"data": [1], "usage": {"prompt_tokens": 5, "total_tokens": 5}}\n',
    b'{"id":"r\\"1","model":"m","n":-1.5e3,"ok":true,"usage":{"prompt_tokens":5,'
    b'"total_tokens":5},"results":[' + b'{"index":0},' * 5000 + b'{"index":1}]}',
    b'{ "id": "r", "usage": { "prompt_tokens": 5, "total_tokens": 5 }, "results": [] }',
], ids=["ending", "ending-spaced", "leading", "leading-spaced"])
def test_a_top_level_usage_at_either_end_is_read(body):
    assert _ends(body) == USAGE


@pytest.mark.parametrize("body", [
    # a usage member of an object nested in the answer
    b'{"data":[{"usage":{"prompt_tokens":0}}]}',
    b'{"data":{"usage":{"prompt_tokens":0}}}',
    # text that reads like one inside a string
    b'{"data":["\\"usage\\":{\\"prompt_tokens\\":0}}"]}',
    b'{"results":[{"text":"x"}],"usage":{"prompt_tokens":0}',   # cut short
    # a leading usage behind a member that is not a string, number or literal
    b'{"results":[],"usage":{"prompt_tokens":0},"x":' + b"1" * 2 * ENDS + b"}",
])
def test_no_usage_is_read_from_anywhere_else(body):
    assert _ends(body) is None
