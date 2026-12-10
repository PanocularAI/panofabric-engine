# Copyright (c) Panocular AI.
#
# POST /gateway/probe: the control plane's own chat request to every replica, against
# fake backends over real sockets (the harness of test_gateway_routing.py).

from __future__ import annotations

import asyncio

from aiohttp import web
from aiohttp.test_utils import TestServer

from panoengine.serve.gateway.probe import MAX_PROBE_BODY
from panoengine.serve.tests.test_gateway_routing import (
    ADMIN,
    KEY,
    Backend,
    _run,
    _serve,
)

BODY = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "temperature": 0}


async def _probe(s, base, body=BODY, headers=ADMIN) -> tuple[int, dict]:
    async with s.post(f"{base}/gateway/probe", json=body, headers=headers) as r:
        return r.status, await r.json()


def test_a_probe_reaches_every_healthy_replica_and_returns_each_reply():
    async def scenario(s, base, gw, fleet):
        status, got = await _probe(s, base)
        assert status == 200
        assert got == {"replies": {b.url: {"status": 200, "body": {"backend": b.name}}
                                   for b in fleet}}

    _run(scenario, [Backend("a"), Backend("b")])


def test_a_probe_is_not_metered_or_counted():
    async def scenario(s, base, gw, fleet):
        await _probe(s, base)
        assert gw.meter.snapshot()["counters"] == []
        assert gw.num_requests == 0
        assert gw.fleet.latency.report(fleet[0].url)["whole"]["samples"] == 0

    _run(scenario, [Backend("a")])


def test_unhealthy_and_draining_replicas_are_skipped():
    async def scenario(s, base, gw, fleet):
        a, b, c = fleet
        gw.healthy[b.url] = False
        gw.retarget([a.url, b.url], draining=[c.url])
        _, got = await _probe(s, base)
        assert list(got["replies"]) == [a.url]

    _run(scenario, [Backend("a"), Backend("b"), Backend("c")])


def test_a_failing_replica_is_one_entry_not_a_failed_probe():
    async def scenario(s, base, gw, fleet):
        status, got = await _probe(s, base)
        assert status == 200
        dead, live = got["replies"].values()
        assert dead["status"] == 0
        assert "error" in dead
        assert live == {"status": 503, "body": {"error": "b"}}

    _run(scenario, [Backend("b", status=503)], dead=1)


def test_a_probe_carries_the_upstream_key_not_the_admin_token():
    seen: list[str | None] = []

    async def chat(request):
        seen.append(request.headers.get("Authorization"))
        return web.json_response({})

    async def health(request):
        return web.Response()

    async def main():
        app = web.Application()
        app.add_routes([web.post("/v1/chat/completions", chat), web.get("/health", health)])
        backend = TestServer(app)
        await backend.start_server()
        try:
            async def scenario(s, base, gw, fleet):
                await _probe(s, base)
            await _serve(scenario, [], extra=[f"http://127.0.0.1:{backend.port}"],
                         upstream_key="up")
        finally:
            await backend.close()

    asyncio.run(main())
    assert seen == ["Bearer up"]


def test_a_bad_body_is_refused():
    async def scenario(s, base, gw, fleet):
        for body in ([1], {**BODY, "stream": True}):
            assert (await _probe(s, base, body))[0] == 400
        async with s.post(f"{base}/gateway/probe", data=b"x" * (MAX_PROBE_BODY + 1),
                          headers=ADMIN) as r:
            assert r.status == 400
        assert fleet[0].seen == 0

    _run(scenario, [Backend("a")])


def test_a_client_key_cannot_probe():
    async def scenario(s, base, gw, fleet):
        assert (await _probe(s, base, headers=KEY))[0] == 401
        assert fleet[0].seen == 0

    _run(scenario, [Backend("a")])
