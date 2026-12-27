# Copyright (c) Panocular AI.
#
# A judge chooses inside a name (gateway/judge.py), with the endpoints of
# test_gateway_names.py and a judge that says what the test wants.

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from panoengine.serve.gateway import judge as judge_module
from panoengine.serve.gateway.judge import first_words
from panoengine.serve.tests.test_gateway_names import BOB, _world
from panoengine.serve.tests.test_gateway_routing import ADMIN

HARD, SHORT = "a bug across several files", "a short question"


@asynccontextmanager
async def _judged(w, *, before: tuple[dict, ...] = ()):
    """`coder` leads to old; hard requests to new and short ones to front, says the judge:
    an app whose `says` is its choice, or a status."""
    said = {"says": "other", "got": []}

    async def answer(request: web.Request) -> web.Response:
        said["got"].append((await request.json(), request.headers.copy()))
        says = said["says"]
        if says == "late":
            await asyncio.sleep(5)
        if says == "slow":
            await asyncio.sleep(0.3)
            says = "kind_1"
        if isinstance(says, int):
            return web.json_response({}, status=says)
        return web.json_response({"answers": {"kind": {"type": "choice", "choice": says}}})

    app = web.Application()
    app.add_routes([web.post("/v1/systemone", answer)])
    server = TestServer(app)
    await server.start_server()
    url = f"http://127.0.0.1:{server.port}"
    doc = {"targets": [w.target(w.old, 1)],
           "rules": [*before, {"when": {"judged": HARD}, "target": w.target(w.new, 1)},
                     {"when": {"judged": SHORT}, "target": w.target(w.front, 1)}],
           "judge": {"endpoint": "id-judge", "url": url, "model": "judge", "weight": 1}}
    async with w.s.put(f"{w.front.url}/gateway/names", headers=ADMIN,
                       json={"set_hash": "n1", "names": {"coder": doc}}) as r:
        assert r.status == 200
    try:
        yield said
    finally:
        await server.close()


async def _who(w, text: str = "hi", **more) -> str:
    return (await w.ask(BOB, text=text, **more))[1]["from"]


def test_the_judge_picks_the_rule_and_is_asked_once_per_conversation():
    async def scenario(w):
        async with _judged(w) as said:
            for says, by in (("kind_0", "new"), ("kind_1", "front"), ("other", "old")):
                said["says"] = says
                first = {"role": "user", "content": f"chat {says}"}
                assert await _who(w, messages=[first]) == by
                said["says"] = "other"   # a later turn does not ask again
                turns = [first, {"role": "assistant", "content": "a"},
                         {"role": "user", "content": "go on"}]
                assert await _who(w, messages=turns) == by
            assert len(said["got"]) == 3
            body, headers = said["got"][0]
            assert body["state"] == {"request": "chat kind_0"}
            assert list(body["questions"]["kind"]["criteria"].values())[:2] == [HARD, SHORT]
            assert (body["model"], headers["Authorization"]) == ("judge", "Bearer bob")

    _world(scenario)


@pytest.mark.parametrize("says", ["late", 500, 400, 403, "kind_7"])
def test_without_an_answer_the_shares_decide_and_a_judge_that_is_down_rests(says, monkeypatch):
    monkeypatch.setattr(judge_module, "_WAIT_S", 0.05)

    async def scenario(w):
        async with _judged(w) as said:
            said["says"] = says
            assert await _who(w, "one") == "old"
            assert w.front.gw.names.report()["judge"] == {"asked": 1, "unanswered": 1}
            said["says"] = "kind_0"
            # refused for this caller's key or opening only, it is asked again at once
            assert await _who(w, "two") == ("new" if says in (400, 403) else "old")
            w.front.gw.names.judge._clock = lambda: 1e12
            assert await _who(w, "one") == "old"   # a conversation keeps its model
            assert await _who(w, "three") == "new"

    _world(scenario)


def test_names_that_change_while_the_judge_thinks_do_not_keep_what_it_said():
    async def scenario(w):
        async with _judged(w) as said:
            said["says"] = "slow"
            asked = asyncio.create_task(_who(w, "one"))
            while not said["got"]:
                await asyncio.sleep(0.01)
            doc = {"targets": [w.target(w.old, 1)]}   # the rules are gone
            async with w.s.put(f"{w.front.url}/gateway/names", headers=ADMIN,
                               json={"set_hash": "n2", "names": {"coder": doc}}) as r:
                assert r.status == 200
            assert await asked == "front"   # as it was when the request came
            assert await _who(w, "one") == "old"
            assert w.front.gw.names.judge._known == {}

    _world(scenario)


def test_an_earlier_rule_spares_the_judge():
    async def scenario(w):
        plain = {"when": {"longer_than": 100}, "target": w.target(w.old, 1)}
        async with _judged(w, before=(plain,)) as said:
            said["says"] = "kind_0"
            assert await _who(w, "word " * 200) == "old"
            assert said["got"] == []
            assert await _who(w, "word") == "new"

    _world(scenario)


@pytest.mark.parametrize(("req", "text"), [
    ({"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]}, "q"),
    ({"messages": [{"role": "user", "content": [
        {"type": "text", "text": "a"}, {"type": "image_url", "image_url": {"url": "data:x"}},
        {"type": "text", "text": "b"}]}]}, "a\nb"),
    ({"input": "q"}, "q"),
    ({"input": [{"role": "user", "content": [{"type": "input_text", "text": "q"}]}]}, "q"),
    ({"prompt": "q"}, "q"),
    ({"messages": [{"role": "user", "content": "\ud800"}]}, "?"),
    ({"messages": [{"role": "assistant", "content": "a"}]}, ""),
    ({"prompt": [1, 2]}, ""),
    ({}, ""),
])
def test_the_judge_reads_the_first_thing_a_person_said(req, text):
    assert first_words(req) == text


def test_the_judge_reads_the_ends_of_a_long_opening():
    read = first_words({"prompt": "a" * 9000 + "the question"})
    assert len(read) < 8100
    assert read.endswith("the question")
