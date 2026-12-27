# Copyright (c) Panocular AI.
#
# Names (gateway/names.py): one address for several endpoints. Every endpoint here is a
# real gateway with its own fake replica; the outside provider is a server of its own.

from __future__ import annotations

import asyncio
import json
from collections import Counter

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from panoengine.serve.gateway import app as app_module
from panoengine.serve.gateway import key_digest
from panoengine.serve.gateway.app import Gateway, app_runner
from panoengine.serve.gateway.names import (
    ENDPOINT_HEADER,
    ROUTED_HEADER,
    SERVED_BY_HEADER,
    Outside,
    outside_headers,
    outside_request,
    parse_names,
)
from panoengine.serve.gateway.sleep import UNAVAILABLE_HEADER
from panoengine.serve.tests.test_gateway_routing import ADMIN

CHAT = "/v1/chat/completions"
ANN = {"Authorization": "Bearer ann"}   # may be answered outside
BOB = {"Authorization": "Bearer bob"}
KEYS = {"set_hash": "h", "keys": [
    {"key_id": "ann", "sha256": key_digest("ann"), "outside": True},
    {"key_id": "bob", "sha256": key_digest("bob")},
    {"key_id": "cat", "sha256": key_digest("cat"), "models": ["coder"]},
    {"key_id": "dan", "sha256": key_digest("dan"), "models": ["front"]},
]}
USAGE = {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}


class Endpoint:
    """A gateway in front of one fake replica, which records the bodies it gets."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.status = 200
        self.got: list[tuple[dict, dict]] = []   # (body, headers)

    async def start(self) -> None:
        async def answer(request: web.Request) -> web.StreamResponse:
            body = await request.json()
            self.got.append((body, dict(request.headers)))
            if self.status != 200:
                return web.json_response({"error": self.name}, status=self.status)
            return web.json_response({"from": self.name, "usage": USAGE})

        app = web.Application()
        app.add_routes([web.post("/{path:.*}", answer),
                        web.get("/v1/models", lambda r: web.json_response(
                            {"object": "list", "data": [{"id": self.name, "max_model_len": 9}]}))])
        self.replica = TestServer(app)
        await self.replica.start_server()
        self.target = f"http://127.0.0.1:{self.replica.port}"
        self.gw = Gateway([self.target], key_set=KEYS, admin_token="adm", upstream_key="up",
                          served_name=self.name, health_interval_s=3600, may_sleep=True)
        self.runner = app_runner(self.gw)
        await self.runner.setup()
        self.runner.app["prober"].cancel()   # health is the scenario's to set
        self.up()
        await web.TCPSite(self.runner, "127.0.0.1", 0).start()
        self.url = f"http://127.0.0.1:{self.runner.addresses[0][1]}"

    def up(self) -> None:
        self.gw.fleet.healthy[self.target] = True
        self.gw.fleet._proven.add(self.target)

    def sleep(self, note: str = "") -> None:
        self.gw.fleet.retarget([])
        self.gw.sleep.note = note

    def usage(self) -> dict[tuple[str, str], int]:
        return {(c["key_id"], c["model"]): c["requests"]
                for c in self.gw.meter.snapshot()["counters"]}

    async def stop(self) -> None:
        await self.runner.cleanup()
        await self.replica.close()


class Provider:
    """The outside provider: answers whole or as a stream, and records what it got."""

    def __init__(self) -> None:
        self.status = 200
        self.got: list[tuple[str, dict, dict]] = []   # (path, body, headers)

    async def start(self) -> None:
        async def answer(request: web.Request) -> web.StreamResponse:
            body = await request.json()
            self.got.append((request.path, body, dict(request.headers)))
            if self.status != 200:
                return web.json_response({"error": "provider"}, status=self.status)
            if not body.get("stream"):
                return web.json_response({"from": "provider", "usage": USAGE})
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            text = {"object": "chat.completion.chunk", "choices": [{"delta": {"content": "hi"}}]}
            last = {"object": "chat.completion.chunk", "choices": [], "usage": USAGE}
            for event in (text, last):
                await resp.write(f"data: {json.dumps(event)}\n\n".encode())
            await resp.write(b"data: [DONE]\n\n")
            return resp

        app = web.Application()
        app.add_routes([web.post("/{path:.*}", answer)])
        self.server = TestServer(app)
        await self.server.start_server()
        self.url = f"http://127.0.0.1:{self.server.port}/api/v1"


class World:
    """Three endpoints (`front` answers for the names) and an outside provider."""

    async def start(self) -> None:
        self.front, self.old, self.new = (Endpoint(n) for n in ("front", "old", "new"))
        self.outside = Provider()
        for part in (self.front, self.old, self.new, self.outside):
            await part.start()
        self.s = aiohttp.ClientSession()

    async def stop(self) -> None:
        await self.s.close()
        for e in (self.front, self.old, self.new):
            await e.stop()
        await self.outside.server.close()

    def target(self, e: Endpoint, weight: float) -> dict:
        return {"endpoint": f"id-{e.name}", "model": e.name, "weight": weight,
                **({} if e is self.front else {"url": e.url})}

    async def point(self, *targets: tuple[Endpoint, float], outside: bool = False,
                    apis: tuple[str, ...] = ("chat", "messages")) -> None:
        doc = {"targets": [self.target(e, w) for e, w in targets]}
        if outside:
            doc["outside"] = {"name": "acme", "url": self.outside.url, "model": "big",
                              "key": "sk-1", "apis": list(apis)}
        async with self.s.put(f"{self.front.url}/gateway/names", headers=ADMIN,
                              json={"set_hash": "n1", "names": {"coder": doc}}) as r:
            assert (r.status, await r.json()) == (200, {"set_hash": "n1"})

    async def ask(self, headers: dict = BOB, *, path: str = CHAT, model: str = "coder",
                  text: str = "hi", **more) -> tuple[int, dict, dict]:
        body = {"model": model, "messages": [{"role": "user", "content": text}], **more}
        async with self.s.post(f"{self.front.url}{path}", json=body, headers=headers) as r:
            return r.status, await r.json(), dict(r.headers)


def _world(scenario) -> None:
    async def main() -> None:
        w = World()
        await w.start()
        try:
            await scenario(w)
        finally:
            await w.stop()

    asyncio.run(main())


def test_a_name_leads_to_another_endpoint_with_the_callers_own_key():
    async def scenario(w):
        await w.point((w.old, 1))
        status, body, headers = await w.ask({**BOB, "X-Session-ID": "s1", "Cookie": "c"})
        assert (status, body["from"], headers[SERVED_BY_HEADER]) == (200, "old", "id-old")
        assert w.old.got[0][0]["model"] == "old"   # what that endpoint serves
        assert w.old.usage() == {("bob", "old"): 1}   # counted there, under the caller
        assert w.front.usage() == {}
        assert "Cookie" not in w.old.got[0][1]

    _world(scenario)


def test_what_another_endpoint_answered_is_not_this_ones_traffic():
    async def scenario(w):
        await w.point((w.old, 1), outside=True)
        await w.ask(ANN)
        w.old.sleep()
        await w.ask(ANN)   # the outside provider answers
        w.outside.status = 500
        assert (await w.ask(ANN))[0] == 503   # nobody could
        async with w.s.get(f"{w.front.url}/gateway/samples", headers=ADMIN) as r:
            said = (await r.json())["elsewhere"]
        assert (said["requests"], said["errors"]) == (1, 1)
        async with w.s.post(f"{w.front.url}/gateway/requests", headers=ADMIN,
                            json={"keys": None, "limit": 9}) as r:
            rows = (await r.json())["requests"]
        assert [(row["model"], row["status"], row["replica"]) for row in rows[1:]] == [
            ("outside/acme", 200, None), ("old", 200, None)]

    _world(scenario)


def test_a_name_may_lead_to_the_endpoint_that_answers_for_it():
    async def scenario(w):
        await w.point((w.front, 1))
        status, body, headers = await w.ask()
        assert (status, body["from"]) == (200, "front")
        assert SERVED_BY_HEADER not in headers
        assert w.front.got[0][0]["model"] == "front"
        assert w.front.usage() == {("bob", "front"): 1}

    _world(scenario)


def test_conversations_split_by_weight_and_each_stays_with_one_endpoint():
    async def scenario(w):
        async def who(chat: int) -> str:
            return (await w.ask(text=f"chat {chat}"))[1]["from"]

        await w.point((w.old, 3), (w.new, 1))
        first = [await who(i) for i in range(80)]
        assert [await who(i) for i in range(80)] == first
        assert 8 <= Counter(first)["new"] <= 34
        await w.point((w.old, 1), (w.new, 1))
        moved = [await who(i) for i in range(80)]
        assert all(b == "new" for a, b in zip(first, moved, strict=True) if a == "new")

    _world(scenario)


def test_a_new_endpoint_can_be_tried_before_it_gets_traffic():
    async def scenario(w):
        await w.point((w.old, 1), (w.new, 0))
        assert {(await w.ask(text=str(i)))[1]["from"] for i in range(20)} == {"old"}
        assert (await w.ask({**BOB, ENDPOINT_HEADER: "id-new"}))[1]["from"] == "new"
        assert (await w.ask({**BOB, ENDPOINT_HEADER: "id-other"}))[0] == 400

    _world(scenario)


@pytest.mark.parametrize("trouble", ["asleep", "gone", "broken", "full"])
def test_an_endpoint_that_can_not_answer_leaves_it_to_the_next(trouble):
    async def scenario(w):
        await w.point((w.old, 1000), (w.new, 0.001))
        if trouble == "asleep":
            w.old.sleep()
        elif trouble == "gone":
            await w.old.stop()
        elif trouble == "broken":
            w.old.status = 503
        else:
            w.old.gw.max_inflight = 1
            w.old.gw.fleet.inflight[w.old.target] = 1
        status, body, headers = await w.ask()
        assert (status, body["from"], headers[SERVED_BY_HEADER]) == (200, "new", "id-new")

    _world(scenario)


def test_a_request_at_fault_is_answered_as_it_is_and_never_goes_outside():
    async def scenario(w):
        await w.point((w.old, 1), outside=True)
        w.old.status = 400
        status, body, _ = await w.ask(ANN)
        assert (status, body) == (400, {"error": "old"})
        assert not w.outside.got

    _world(scenario)


def test_the_outside_provider_answers_when_none_of_ours_can():
    async def scenario(w):
        await w.point((w.old, 1), outside=True)
        w.old.sleep()
        status, body, headers = await w.ask({**ANN, "X-Session-ID": "s1"}, max_tokens=5)
        assert (status, body["from"], headers[SERVED_BY_HEADER]) == (
            200, "provider", "outside/acme")
        path, sent, got = w.outside.got[0]
        assert (path, sent["model"], sent["max_tokens"]) == (
            "/api/v1/chat/completions", "big", 5)
        assert got["Authorization"] == "Bearer sk-1"
        assert "ann" not in json.dumps(got) and "s1" not in got.values()
        assert w.front.usage()["ann", "outside/acme"] == 1
        counted = w.front.gw.meter.snapshot()["counters"][0]
        assert (counted["input_tokens"], counted["output_tokens"]) == (7, 3)

    _world(scenario)


def test_a_reason_reaches_the_client_in_the_shape_of_its_api():
    async def scenario(w):
        await w.point((w.old, 1))
        w.old.sleep(note="no GPU is free.")
        status, body, got = await w.ask(path="/v1/messages", max_tokens=5)
        assert (status, body["type"]) == (503, "error")
        assert "no GPU is free" in body["error"]["message"]
        assert got[UNAVAILABLE_HEADER] == "starting"
        await w.point()
        assert (await w.ask(path="/v1/messages", max_tokens=5))[1]["type"] == "error"

    _world(scenario)


def test_an_endpoint_that_lacks_the_key_leaves_it_to_the_next_and_never_to_the_outside():
    async def scenario(w):
        await w.point((w.old, 1), (w.new, 1), outside=True)
        w.old.gw.auth.replace({"set_hash": "none", "keys": []})
        for i in range(8):   # some belong to each of the two
            assert (await w.ask({**ANN, "X-Session-ID": f"s{i}"}))[1]["from"] == "new"
        await w.point((w.old, 1))
        status, body, got = await w.ask(ANN)
        assert (status, body["error"]["type"]) == (503, "key_not_ready")
        assert "coder" in body["error"]["message"] and int(got["Retry-After"]) > 0

    _world(scenario)


def test_answers_of_other_endpoints_do_not_keep_the_one_at_the_address_awake():
    async def scenario(w):
        w.front.sleep()
        w.front.gw.sleep._asked_at -= 1000
        await w.point((w.old, 1))
        assert (await w.ask())[0] == 200
        assert w.front.gw.sleep.report()["idle_s"] >= 1000
        await w.point((w.front, 1))
        assert (await w.ask())[0] == 503
        assert w.front.gw.sleep.report() == {"waiting": True, "idle_s": 0.0}

    _world(scenario)


def test_a_parsed_request_is_not_kept_while_its_answer_runs(monkeypatch):
    kept = []
    real = app_module.Names.send

    async def send(self, request, url, headers, body, *, relay=None):
        answer = await real(self, request, url, headers, body, relay=relay)
        kept.append(app_module.ASKED in request)
        return answer

    monkeypatch.setattr(app_module.Names, "send", send)

    async def scenario(w):
        await w.point((w.old, 1), outside=True)
        await w.ask(ANN)
        w.old.sleep()
        await w.ask(ANN)
        assert kept == [False, True, False]   # answered; refused; answered outside

    _world(scenario)


def test_a_name_whose_endpoints_are_all_gone_still_answers():
    async def scenario(w):
        await w.point(outside=True)
        assert (await w.ask(ANN))[1]["from"] == "provider"
        await w.point()
        status, body, got = await w.ask(ANN)
        assert (status, "coder" in body["error"]["message"]) == (503, True)
        assert int(got["Retry-After"]) > 0

    _world(scenario)


@pytest.mark.parametrize(("headers", "path", "status_of_provider"), [
    (BOB, CHAT, 200),               # the key does not allow it
    (ANN, "/v1/responses", 200),    # the provider does not offer that API
    (ANN, CHAT, 401),               # it does not answer: ours says what is wrong
    ({**ANN, ENDPOINT_HEADER: "id-old"}, CHAT, 200),   # asked for that endpoint
])
def test_else_the_client_hears_that_ours_can_not_answer(headers, path, status_of_provider):
    async def scenario(w):
        await w.point((w.old, 1), outside=True)
        w.old.sleep()
        w.outside.status = status_of_provider
        status, body, got = await w.ask(headers, path=path)
        # the endpoint's own answer: it says why
        assert status == 503 and "asleep" in body["error"]["message"]
        assert int(got["Retry-After"]) > 0 and SERVED_BY_HEADER not in got
        assert not w.front.usage().get(("ann", "outside/acme"))

    _world(scenario)


@pytest.mark.parametrize("asked", [True, False])
def test_an_outside_stream_is_metered_and_shows_usage_only_when_asked_for(asked):
    async def scenario(w):
        await w.point((w.old, 1), outside=True)
        w.old.sleep()
        body = {"model": "coder", "messages": [], "stream": True,
                **({"stream_options": {"include_usage": True}} if asked else {})}
        async with w.s.post(f"{w.front.url}{CHAT}", json=body, headers=ANN) as r:
            text = await r.text()
        assert ('"usage"' in text) is asked and "[DONE]" in text
        assert w.outside.got[0][1]["stream_options"] == {"include_usage": True}
        assert w.front.gw.meter.snapshot()["counters"][0]["output_tokens"] == 3

    _world(scenario)


def test_a_key_held_to_models_needs_the_name_among_them():
    async def scenario(w):
        await w.point((w.front, 1))
        assert (await w.ask({"Authorization": "Bearer cat"}))[0] == 200
        assert (await w.ask({"Authorization": "Bearer dan"}))[0] == 403
        for key, names in (("cat", ["coder"]), ("dan", ["front"]), ("bob", ["front", "coder"])):
            async with w.s.get(f"{w.front.url}/v1/models",
                               headers={"Authorization": f"Bearer {key}"}) as r:
                listed = (await r.json())["data"]
            assert [m["id"] for m in listed] == names
        assert listed[0]["max_model_len"] == 9   # as the replica said it

    _world(scenario)


def test_a_request_that_came_through_a_name_goes_no_further():
    async def scenario(w):
        await w.point((w.old, 1))
        await w.ask({**BOB, ROUTED_HEADER: "1"})
        assert w.front.got[0][0]["model"] == "coder"   # its own replica says it has none
        assert not w.old.got

    _world(scenario)


def test_the_health_report_says_who_answered():
    async def scenario(w):
        await w.point((w.old, 1), outside=True)
        await w.ask(ANN)
        w.old.sleep()
        await w.ask(ANN)
        async with w.s.get(f"{w.front.url}/gateway/health", headers=ADMIN) as r:
            assert (await r.json())["names"] == {
                "set_hash": "n1", "answered": {"coder": {"id-old": 1, "outside/acme": 1}},
                "judge": {"asked": 0, "unanswered": 0}}

    _world(scenario)


def test_a_push_needs_the_admin_token_and_a_bad_one_changes_nothing():
    async def scenario(w):
        await w.point((w.old, 1))
        for headers, status in ((BOB, 401), (ADMIN, 400)):
            async with w.s.put(f"{w.front.url}/gateway/names", headers=headers,
                               json={"names": {"coder": {"targets": {}}}}) as r:
                assert r.status == status
        assert (await w.ask())[1]["from"] == "old"

    _world(scenario)


TARGET = {"endpoint": "e", "model": "m", "weight": 1, "url": "https://e.example:8800"}
OUTSIDE = {"name": "a", "url": "https://api.example/v1", "model": "m", "key": "k",
           "apis": ["chat"]}


@pytest.mark.parametrize("doc", [
    [], {}, {"names": []}, {"names": {"": {"targets": [TARGET]}}},
    {"names": {"c": {"targets": None}}},
    {"names": {"c": {"targets": [TARGET, TARGET]}}},
    *({"names": {"c": {"targets": [{**TARGET, **bad}]}}} for bad in (
        {"weight": -1}, {"weight": True}, {"weight": float("nan")}, {"model": ""},
        {"url": "ftp://e"}, {"url": "https://user:pw@e.example"}, {"endpoint": 3})),
    *({"names": {"c": {"targets": [TARGET], "outside": {**OUTSIDE, **bad}}}} for bad in (
        {"apis": []}, {"apis": ["images"]}, {"apis": [1]}, {"key": ""}, {"url": None})),
])
def test_a_document_that_does_not_read_is_refused(doc):
    with pytest.raises(ValueError):
        parse_names(doc)


def test_an_outside_provider_gets_its_own_key_and_no_header_of_the_callers():
    outside = Outside("a", "https://api.example/v1", "m", "k", frozenset())
    assert outside_headers(outside, {"Content-Type": "application/json", "Accept": "*/*",
                                     "X-Api-Key": "ann", "User-Agent": "tool"}) == {
        "Content-Type": "application/json", "Accept": "*/*", "Authorization": "Bearer k",
        "x-api-key": "k"}


def test_an_outside_request_keeps_the_clients_settings():
    req = {"model": "coder", "stream": True, "temperature": 0}
    assert outside_request(CHAT, req, "m") == (
        {**req, "model": "m", "stream_options": {"include_usage": True}}, False)
    who = {"metadata": {"user_id": "u_1"}, "user": "ann", "safety_identifier": "a",
           "prompt_cache_key": "s1"}
    assert outside_request("/v1/messages", {**req, **who}, "m") == ({**req, "model": "m"}, True)
