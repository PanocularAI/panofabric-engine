# Copyright (c) Panocular AI.
#
# Rules inside a name (gateway/rules.py), with the endpoints of test_gateway_names.py.

from __future__ import annotations

import threading

import pytest

from panoengine.serve.gateway.keys import prompt_text
from panoengine.serve.gateway.names import ENDPOINT_HEADER, parse_names
from panoengine.serve.gateway import app as app_module
from panoengine.serve.gateway import rules as rules_module
from panoengine.serve.gateway.rules import When, fits, has_pictures, read_body
from panoengine.serve.tests.test_gateway_names import ANN, BOB, _world
from panoengine.serve.tests.test_gateway_routing import ADMIN

PNG = "data:image/png;base64,iVBORw0KGgo="
CHAT_PICTURE = [{"role": "user", "content": [
    {"type": "text", "text": "what is this"}, {"type": "image_url", "image_url": {"url": PNG}}]}]


async def _rules(w, *rules: tuple[dict, object], outside: bool = False) -> None:
    """`coder` leads to old, but for `rules`: (what, the endpoint; None: not up)."""
    doc = {"targets": [w.target(w.old, 1)], "rules": [
        {"when": when, **({} if e is None else {"target": w.target(e, 1)})} for when, e in rules]}
    if outside:
        doc["outside"] = {"name": "acme", "url": w.outside.url, "model": "big", "key": "sk-1",
                          "apis": ["chat"]}
    async with w.s.put(f"{w.front.url}/gateway/names", headers=ADMIN,
                       json={"set_hash": "n1", "names": {"coder": doc}}) as r:
        assert r.status == 200


def test_the_first_rule_that_fits_says_where_a_request_goes():
    async def scenario(w):
        await _rules(w, ({"header": ["X-Team", "legal"]}, w.front), ({"pictures": True}, w.new),
                     ({"longer_than": 1000}, w.front))

        async def who(headers=BOB, **body) -> str:
            return (await w.ask(headers, **body))[1]["from"]

        assert await who() == "old"
        assert await who(messages=CHAT_PICTURE) == "new"
        assert await who(text="word " * 1000) == "front"
        assert await who({**BOB, "X-Team": "legal"}, messages=CHAT_PICTURE) == "front"
        assert await who({**BOB, "X-Team": "Legal"}) == "old"
        # and a request may still ask for one of them itself
        assert await who({**BOB, ENDPOINT_HEADER: "id-new"}) == "new"

    _world(scenario)


@pytest.mark.parametrize("up", [True, False])
def test_a_rules_request_goes_to_no_other_endpoint_when_its_own_can_not_answer(up):
    async def scenario(w):
        w.new.sleep()
        await _rules(w, ({"pictures": True}, w.new if up else None), outside=True)
        assert (await w.ask(BOB, messages=CHAT_PICTURE))[0] == 503
        assert w.old.got == []
        # the outside provider may, for a key that allows it
        assert (await w.ask(ANN, messages=CHAT_PICTURE))[1]["from"] == "provider"

    _world(scenario)


@pytest.mark.parametrize("req", [
    {"messages": CHAT_PICTURE},
    {"messages": [*CHAT_PICTURE, {"role": "assistant", "content": "a cat"}]},
    {"messages": [{"role": "user", "content": [{"image_url": PNG}]}]},
    {"messages": [{"role": "user", "content": [{"type": "tool_result", "content": [
        {"type": "image", "source": {"type": "base64", "data": "iVBO"}}]}]}]},
    {"input": [{"role": "user", "content": [{"type": "input_image", "image_url": PNG}]}]},
    {"input": [{"type": "function_call_output", "output": [{"type": "input_image"}]}]},
])
def test_a_picture_is_seen_wherever_an_api_puts_it(req):
    assert has_pictures(req)


def test_text_about_pictures_is_no_picture_and_media_is_no_long_prompt():
    assert not has_pictures({"messages": [{"role": "user", "content": "image_url"}],
                             "tools": [{"type": "image_url"}]})
    assert not has_pictures({"input": "image"})
    big = [{"role": "user", "content": [{"type": "image_url",
                                         "image_url": {"url": PNG + "A" * 9000}}]}]
    long = When(longer_than=1000)
    assert not fits(long, read_body([long], {"messages": big}), {})


@pytest.mark.parametrize("big", [False, True])
def test_many_rules_read_a_body_once_and_a_big_one_off_the_event_loop(big, monkeypatch):
    reads = []

    def counted(req):
        reads.append(threading.current_thread() is threading.main_thread())
        return prompt_text(req)

    monkeypatch.setattr(rules_module, "prompt_text", counted)
    if big:
        monkeypatch.setattr(app_module, "_THREAD_BODY", 100)

    async def scenario(w):
        await _rules(w, *(({"longer_than": 9000 - i}, w.new) for i in range(8)))
        assert (await w.ask(text="word " * 100))[1]["from"] == "old"
        assert reads == [not big]

    _world(scenario)


@pytest.mark.parametrize("when", [
    None, {}, {"pictures": False}, {"longer_than": 0}, {"longer_than": True},
    {"header": ["X-Team"]}, {"header": ["", "x"]}, {"moon": "full"}, {"judged": ""},
    {"pictures": True, "longer_than": 5},
])
def test_a_rule_this_gateway_does_not_know_refuses_the_push(when):
    with pytest.raises(ValueError, match="rule"):
        parse_names({"names": {"coder": {"targets": [], "rules": [{"when": when}]}}})
