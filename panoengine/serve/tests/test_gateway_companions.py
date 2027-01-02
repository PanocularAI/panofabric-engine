# Copyright (c) Panocular AI.
#
# Companions: other models on the endpoint's GPUs, behind its gateway (gateway/app.py),
# against fake servers that say which of them answered.

from __future__ import annotations

import asyncio

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from panoengine.serve.gateway import Gateway, key_digest
from panoengine.serve.gateway.app import app_runner
from panoengine.serve.gateway.cli import launch_from
from panoengine.serve.gateway.cost import parse_prices
from panoengine.serve.gateway.rewrite import Rewrites

KEYS = {"set_hash": "h", "keys": [
    {"key_id": "all", "sha256": key_digest("all")},
    {"key_id": "find", "sha256": key_digest("find"), "models": ["embed"]},
]}
USAGE = {"prompt_tokens": 7, "completion_tokens": 0, "total_tokens": 7}


class Endpoint:
    """A gateway for `main`, with the companions `embed` and `rank`."""

    async def __aenter__(self) -> Endpoint:
        self.got: list[tuple[str, str, dict]] = []   # (who, path, headers)
        self.bodies: list[tuple[str, dict]] = []   # (who, body)
        self.servers: dict[str, TestServer] = {}
        for who in ("main", "embed", "rank"):
            self.servers[who] = await self._server(who)
        url = {w: f"http://127.0.0.1:{s.port}" for w, s in self.servers.items()}
        self.gw = Gateway([url["main"]], companions={w: url[w] for w in ("embed", "rank")},
                          key_set=KEYS, admin_token="adm", upstream_key="up",
                          served_name="main", health_interval_s=3600,
                          prices=parse_prices('{"input": 1, "output": 1}'))
        self.runner = app_runner(self.gw)
        await self.runner.setup()
        await web.TCPSite(self.runner, "127.0.0.1", 0).start()
        self.url = f"http://127.0.0.1:{self.runner.addresses[0][1]}"
        self.http = aiohttp.ClientSession()
        for fleet in (self.gw.fleet, *self.gw.companions.values()):
            await fleet.probe_once()
        return self

    async def _server(self, who: str) -> TestServer:
        async def answer(request: web.Request) -> web.Response:
            self.got.append((who, request.path, dict(request.headers)))
            self.bodies.append((who, await request.json()))
            return web.json_response({"from": who, "usage": USAGE})

        app = web.Application()
        app.add_routes([
            web.get("/health", lambda r: web.Response()),
            web.get("/v1/models", lambda r: web.json_response({"data": [{"id": who}]})),
            web.post("/{path:.*}", answer)])
        server = TestServer(app)
        await server.start_server()
        return server

    async def __aexit__(self, *exc) -> None:
        await self.http.close()
        await self.runner.cleanup()
        for s in self.servers.values():
            await s.close()

    async def ask(self, path: str = "/v1/embeddings", key: str = "all", **body):
        async with self.http.post(self.url + path, json={"input": "a", **body},
                                  headers={"Authorization": f"Bearer {key}"}) as r:
            return r.status, await r.json(), dict(r.headers)

    async def models(self, key: str) -> list[str]:
        async with self.http.get(self.url + "/v1/models",
                                 headers={"Authorization": f"Bearer {key}"}) as r:
            return [m["id"] for m in (await r.json())["data"]]


def _run(scenario) -> None:
    async def main() -> None:
        async with Endpoint() as e:
            await scenario(e)

    asyncio.run(main())


def test_a_request_goes_to_the_model_it_names_and_is_metered_under_it():
    async def scenario(e):
        for asked, by in (("embed", "embed"), ("rank", "rank"), ("main", "main")):
            assert (await e.ask(model=asked))[1]["from"] == by
        assert (await e.ask())[1]["from"] == "main"   # no model: the endpoint's own
        assert (await e.ask("/tokenize", model="embed"))[1]["from"] == "embed"
        assert {h["Authorization"] for _, _, h in e.got} == {"Bearer up"}
        counted = {c["model"]: (c["requests"], c["input_tokens"])
                   for c in e.gw.meter.snapshot()["counters"]}
        assert counted == {"embed": (2, 14), "rank": (1, 7), "main": (2, 14)}
        # the endpoint's prices are its own model's
        assert "X-PanoFabric-Cost" not in (await e.ask(model="embed"))[2]
        assert e.gw.fleet.inflight == {t: 0 for t in e.gw.fleet.targets}

    _run(scenario)


def test_a_companion_gets_none_of_the_endpoints_sampling_settings():
    """They are the endpoint's own model's (rewrite.py); another model has its own."""
    async def scenario(e):
        e.gw.rewrites = Rewrites(sampling={"temperature": 0.6})
        for model in ("rank", "main"):
            await e.ask("/v1/chat/completions", model=model, messages=[])
        assert [(who, b.get("temperature")) for who, b in e.bodies] == [
            ("rank", None), ("main", 0.6)]

    _run(scenario)


def test_the_model_list_names_the_companions_and_a_key_may_be_held_to_one():
    async def scenario(e):
        assert await e.models("all") == ["main", "embed", "rank"]
        assert await e.models("find") == ["embed"]
        assert (await e.ask(key="find", model="embed"))[0] == 200
        assert (await e.ask(key="find", model="rank"))[0] == 403
        assert (await e.ask(key="find"))[0] == 403

    _run(scenario)


def test_a_companion_that_is_down_says_so_and_leaves_the_others_alone():
    async def scenario(e):
        await e.servers["embed"].close()
        assert (await e.ask(model="embed"))[0] == 502
        assert (await e.ask(model="main"))[0] == 200
        async with e.http.get(e.url + "/gateway/health",
                              headers={"Authorization": "Bearer adm"}) as r:
            report = await r.json()
        assert report["companions"] == {"embed": {"healthy": False, "inflight": 0},
                                        "rank": {"healthy": True, "inflight": 0}}
        assert "companions" in report["capabilities"]

    _run(scenario)


def test_one_key_leaves_a_companions_last_slots_to_the_others():
    async def scenario(e):
        e.gw.max_inflight = 4
        assert (await e.ask(key="find", model="embed"))[0] == 200   # both asked lately
        assert (await e.ask(model="embed"))[0] == 200
        embed = e.gw.companions["embed"]
        embed.inflight[embed.targets[0]] = 3
        e.gw.aside_slots["embed"]["all"] = 3
        assert (await e.ask(model="embed"))[0] == 429
        assert (await e.ask(key="find", model="embed"))[0] == 200
        assert (await e.ask(model="main"))[0] == 200   # its share there is untouched

    _run(scenario)


ARGV = ["--targets", "http://127.0.0.1:1", "--served-name", "main"]


def test_each_companion_gets_its_server_in_order():
    launch = launch_from([*ARGV, "--companion", "embed=http://127.0.0.1:2",
                          "--companion", "rank=http://127.0.0.1:3",
                          "--companion-backend", "-m vllm --model e",
                          "--companion-backend", "-m vllm --model 'r 1'",
                          "--", "vllm"], {})
    assert [argv[1:] for argv in launch.companions.values()] == [
        ["-m", "vllm", "--model", "e"], ["-m", "vllm", "--model", "r 1"]]
    assert list(launch.gateway.companions) == ["embed", "rank"]


@pytest.mark.parametrize("bad", [
    ["--companion", "embed"], ["--companion", "=http://a"], ["--companion", "main=http://a"],
    ["--companion", "e=http://a", "--companion", "e=http://b"],
    ["--companion", "e=http://a", "--companion-backend", "x"],   # nothing after `--`
])
def test_a_companion_that_does_not_read_is_refused(bad):
    with pytest.raises(SystemExit):
        launch_from([*ARGV, *bad], {})
