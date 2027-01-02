# Copyright (c) Panocular AI.
#
# The gateway reads each replica's build identity (serve/identity.py) when it comes up
# and reports it in /gateway/health (gateway/fleet.py). Fake backends over real sockets.

from __future__ import annotations

from aiohttp import web

from panoengine.serve.tests.test_gateway_routing import ADMIN, Backend, _health, _run

Q8 = {"weights": "8" * 64, "quantization": "fp8", "vllm": "0.34.0"}


class IdBackend(Backend):
    """A fake replica that also serves its identity (`identity`; None: 404, an older
    engine) and counts the reads."""

    def __init__(self, name: str, identity: dict | None) -> None:
        self.identity = identity
        self.reads = 0
        super().__init__(name)

    def _app(self) -> web.Application:
        app = super()._app()

        async def route(request):
            self.reads += 1
            if self.identity is None:
                return web.Response(status=404)
            return web.json_response(self.identity)

        app.router.add_get("/panoengine/identity", route)
        return app


def test_health_reports_each_replicas_identity_and_none_for_an_older_one():
    async def scenario(s, base, gw, fleet):
        new, old = fleet
        await gw.probe_once()
        report = await _health(s, base)
        assert "identity" in report["capabilities"]
        assert report["targets"][new.url]["identity"] == Q8
        assert report["targets"][old.url]["identity"] is None
        await gw.probe_once()
        assert (new.reads, old.reads) == (1, 1)   # once while it stays up

    _run(scenario, lambda: [IdBackend("new", Q8), IdBackend("old", None)])


def test_a_replica_that_comes_back_up_is_asked_again():
    async def scenario(s, base, gw, fleet):
        (replica,) = fleet
        await gw.probe_once()
        replica.health_status = 503
        await gw.probe_once()
        replica.identity = {**Q8, "weights": "4" * 64}   # its files swapped while it was down
        replica.health_status = 200
        await gw.probe_once()
        assert (await _health(s, base))["targets"][replica.url]["identity"]["weights"] == "4" * 64

    _run(scenario, lambda: [IdBackend("r", Q8)])


def test_the_identity_read_sends_the_upstream_key():
    seen: list[str | None] = []

    class Keyed(IdBackend):
        def _app(self) -> web.Application:
            app = web.Application()

            async def health(request):
                return web.Response(status=200)

            async def route(request):
                seen.append(request.headers.get("Authorization"))
                return web.json_response(Q8)

            app.router.add_get("/health", health)
            app.router.add_get("/panoengine/identity", route)
            return app

    async def scenario(s, base, gw, fleet):
        await gw.probe_once()
        assert seen == ["Bearer up"]
        async with s.get(f"{base}/gateway/health", headers=ADMIN) as r:
            assert (await r.json())["targets"][fleet[0].url]["identity"] == Q8

    _run(scenario, lambda: [Keyed("k", Q8)], upstream_key="up")
