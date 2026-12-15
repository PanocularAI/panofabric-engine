# Copyright (c) Panocular AI.
#
# Keys held to models (keys.py, app.py): which requests they may send, what their model
# list shows, and how a malformed list is refused. A fake backend over real sockets
# records what reaches it.

from __future__ import annotations

import asyncio
import json
import threading
from dataclasses import dataclass, field

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from panoengine.serve.gateway import app as gateway_app
from panoengine.serve.gateway import key_digest, parse_key_set
from panoengine.serve.gateway.cost import Prices
from panoengine.serve.gateway.rewrite import Rewrites
from panoengine.serve.gateway.routes import FORWARDED
from panoengine.serve.tests.test_gateway_routing import ADMIN, _serve

CHAT = "/v1/chat/completions"
BATCH = "/v1/chat/completions/batch"
MESSAGES = "/v1/messages"
LEGACY = {"Authorization": "Bearer k"}   # _serve's legacy plaintext key
BASE = {"Authorization": "Bearer kb"}       # held to the served name, "m"
ADAPTER = {"Authorization": "Bearer ka"}    # held to the adapter, "ad"
MADE_UP = {"Authorization": "Bearer kn"}    # held to a name nothing serves
OPEN = {"Authorization": "Bearer ku"}       # no model list
TEXT = {"Authorization": "Bearer kt"}       # held to names a non-string reads as
BOTH = {"Authorization": "Bearer k2"}       # held to the served name and the adapter
PARTLY = {"Authorization": "Bearer kp"}     # held to the adapter and a name not served
KEY_SET = {"set_hash": "h", "keys": [
    {"key_id": "base", "sha256": key_digest("kb"), "models": ["m"]},
    {"key_id": "adapter", "sha256": key_digest("ka"), "models": ["ad"]},
    {"key_id": "made-up", "sha256": key_digest("kn"), "models": ["nothing-serves-this"]},
    {"key_id": "open", "sha256": key_digest("ku")},
    {"key_id": "text", "sha256": key_digest("kt"), "models": ["1", "True", "['m']", "{}"]},
    {"key_id": "both", "sha256": key_digest("k2"), "models": ["m", "ad"]},
    {"key_id": "partly", "sha256": key_digest("kp"), "models": ["ad", "other"]},
]}
REFUSED = b'{"error":{"message":"This key can\'t use that model.","type":"permission_error"}}'
USAGE = {"prompt_tokens": 7, "completion_tokens": 3}
# vLLM's model list: the base model, an adapter whose parent it is, and a model the
# gateway does not know this endpoint serves.
LISTED = [{"id": "m", "object": "model", "root": "/models/m", "parent": None},
          {"id": "ad", "object": "model", "root": "/adapters/ad", "parent": "m"},
          {"id": "other", "object": "model", "root": "/models/other", "parent": None}]
POSTS = sorted(path for method, path in FORWARDED if method == "POST")


@dataclass
class Seen:
    """What reached the backends: (backend, path, raw body) per request, and what the
    model list answers."""

    got: list[tuple[str, str, bytes]] = field(default_factory=list)
    models: bytes = json.dumps({"object": "list", "data": LISTED}).encode()
    models_status: int = 200

    def paths(self) -> list[str]:
        return [path for _, path, _ in self.got]


def _backend(name: str, seen: Seen) -> web.Application:
    async def health(request):
        return web.Response(status=200)

    async def models(request):
        return web.Response(body=seen.models, status=seen.models_status,
                            content_type="application/json")

    async def answer(request):
        seen.got.append((name, request.path, await request.read()))
        return web.json_response({"choices": [], "usage": USAGE})

    app = web.Application(client_max_size=64 * 1024 * 1024)
    app.add_routes([web.get("/health", health), web.get("/v1/models", models),
                    web.post("/{path:.*}", answer)])
    return app


def _with(scenario, *, small: bool = False, adapters: frozenset[str] = frozenset({"ad"}),
          **gateway_kw) -> None:
    """Run `scenario(s, base, gw, seen)` against a gateway (served name "m", `adapters`,
    keys KEY_SET plus the legacy "k") over a fake backend, and with `small` a small
    model's too (model routing)."""
    seen = Seen()

    async def main() -> None:
        servers = [TestServer(_backend(n, seen)) for n in ("large", "small")[:1 + small]]
        for server in servers:
            await server.start_server()
        urls = [f"http://127.0.0.1:{s.port}" for s in servers]
        if small:
            gateway_kw.update(small_targets=urls[1:], small_max_bytes=1 << 20)
        try:
            await _serve(lambda s, base, gw, fleet: scenario(s, base, gw, seen), [],
                         extra=urls[:1], key_set=KEY_SET,
                         rewrites=Rewrites(adapters=adapters), **gateway_kw)
        finally:
            for server in servers:
                await server.close()

    asyncio.run(main())


async def _post(s, base: str, body: object, headers: dict, *, path: str = CHAT,
                raw: bytes | None = None) -> tuple[int, bytes]:
    data = raw if raw is not None else json.dumps(body).encode()
    async with s.post(f"{base}{path}", data=data,
                      headers={"Content-Type": "application/json", **headers}) as r:
        return r.status, await r.read()


async def _listed(s, base: str, headers: dict) -> tuple[int, dict]:
    async with s.get(f"{base}/v1/models", headers=headers) as r:
        return r.status, json.loads(await r.read())


def _rows(gw) -> dict[tuple[str, str], dict]:
    return {(c["key_id"], c["model"]): c for c in gw.meter.snapshot()["counters"]}


# ------------------------------------------------------------- the key set -- #


def _one_key(**fields) -> dict:
    return {"set_hash": "h", "keys": [{"key_id": "a", "sha256": key_digest("ka"),
                                       **fields}]}


def test_a_keys_models_are_read_and_absent_means_every_model():
    _, keys = parse_key_set(_one_key(models=["m", "ad"]))
    assert keys[key_digest("ka")].models == ("m", "ad")
    _, keys = parse_key_set(_one_key())
    assert keys[key_digest("ka")].models is None


def test_a_model_list_may_hold_32_names_of_256_characters():
    names = [f"{i:02d}" + "x" * 254 for i in range(32)]
    _, keys = parse_key_set(_one_key(models=names))
    assert keys[key_digest("ka")].models == tuple(names)


MALFORMED = {
    "a string": "m",
    "an object": {"m": True},
    "null": None,
    "empty": [],
    "33 names": [f"m{i}" for i in range(33)],
    "a repeated name": ["m", "m"],
    "a number": ["m", 1],
    "a list in it": [["m"]],
    "an empty name": [""],
    "a 257-character name": ["x" * 257],
}


@pytest.mark.parametrize("models", MALFORMED.values(), ids=MALFORMED.keys())
def test_a_malformed_model_list_is_refused(models):
    with pytest.raises(ValueError, match="models must be"):
        parse_key_set(_one_key(models=models))


@pytest.mark.parametrize("models", MALFORMED.values(), ids=MALFORMED.keys())
def test_a_push_with_a_malformed_model_list_is_refused_and_the_current_keys_kept(models):
    async def scenario(s, base, gw, seen):
        async with s.put(f"{base}/gateway/keys", json=_one_key(models=models),
                         headers=ADMIN) as r:
            assert r.status == 400
        assert gw.auth.set_hash == "h"
        assert (await _post(s, base, {"model": "ad"}, BASE))[0] == 403   # still held
        assert (await _post(s, base, {"model": "ad"}, ADAPTER))[0] == 200

    _with(scenario)


def test_the_gateway_says_it_holds_keys_to_models():
    async def scenario(s, base, gw, seen):
        async with s.get(f"{base}/gateway/health", headers=ADMIN) as r:
            assert "key-models" in (await r.json())["capabilities"]

    _with(scenario)


# ---------------------------------------------------------------- requests -- #


def test_a_key_may_use_its_models_only_and_learns_nothing_of_the_others():
    """A model it may not use and one nothing serves get the same bytes, naming neither."""
    async def scenario(s, base, gw, seen):
        assert await _post(s, base, {"model": "m"}, BASE) == (
            200, json.dumps({"choices": [], "usage": USAGE}).encode())
        for model in ("ad", "nothing-serves-this"):
            assert await _post(s, base, {"model": model}, BASE) == (403, REFUSED)
        assert seen.paths() == [CHAT]

    _with(scenario)


def test_an_adapter_key_uses_its_adapter_and_is_metered_under_it():
    async def scenario(s, base, gw, seen):
        assert (await _post(s, base, {"model": "ad"}, ADAPTER))[0] == 200
        assert await _post(s, base, {"model": "m"}, ADAPTER) == (403, REFUSED)
        assert len(seen.got) == 1
        assert set(_rows(gw)) == {("adapter", "ad")}
        assert _rows(gw)[("adapter", "ad")]["requests"] == 1

    _with(scenario)


@pytest.mark.parametrize("body", [{}, {"model": None}, [], "text", None],
                         ids=["missing", "null", "a list", "a string", "null body"])
def test_a_body_naming_no_model_asks_for_the_served_name(body):
    async def scenario(s, base, gw, seen):
        assert (await _post(s, base, body, BASE))[0] == 200
        assert await _post(s, base, body, ADAPTER) == (403, REFUSED)
        assert len(seen.got) == 1

    _with(scenario)


@pytest.mark.parametrize("model", [1, True, ["m"], {}, ""],
                         ids=["a number", "true", "a list", "an object", "empty"])
def test_a_model_that_is_not_a_listed_name_is_refused(model):
    """Not the served name either (vLLM would serve "" as the base model), nor a listed
    name it reads as."""
    async def scenario(s, base, gw, seen):
        for key in (BASE, ADAPTER, TEXT):
            assert await _post(s, base, {"model": model}, key) == (403, REFUSED)
        assert seen.got == []

    _with(scenario, adapters=frozenset({"ad", "1", "True", "['m']", "{}"}))


def test_a_listed_name_this_endpoint_does_not_serve_is_refused_here():
    """It would reach vLLM, whose 404 names the models this endpoint serves."""
    async def scenario(s, base, gw, seen):
        assert await _post(s, base, {"model": "other"}, PARTLY) == (403, REFUSED)
        assert await _post(s, base, {"model": "nothing-serves-this"}, MADE_UP) \
            == (403, REFUSED)
        assert seen.got == []
        assert (await _post(s, base, {"model": "ad"}, PARTLY))[0] == 200

    _with(scenario)


@pytest.mark.parametrize("path", POSTS)
def test_every_forwarded_post_holds_a_key_to_its_models(path):
    """The read routes too: /tokenize, /detokenize and /v1/messages/count_tokens."""
    async def scenario(s, base, gw, seen):
        assert await _post(s, base, {"model": "m"}, ADAPTER, path=path) == (403, REFUSED)
        assert await _post(s, base, {}, ADAPTER, path=path) == (403, REFUSED)
        assert seen.got == []
        assert (await _post(s, base, {"model": "ad"}, ADAPTER, path=path))[0] == 200
        assert (await _post(s, base, {}, BASE, path=path))[0] == 200
        assert seen.paths() == [path, path]

    _with(scenario)


DUPLICATES = {
    "allowed first": b'{"model":"m","model":"ad"}',
    "allowed last": b'{"model":"ad","model":"m"}',
    "the same twice": b'{"model":"m","model":"m"}',
    "an escaped name": b'{"model":"ad","mod\\u0065l":"m"}',
}


@pytest.mark.parametrize("raw", DUPLICATES.values(), ids=DUPLICATES.keys())
def test_a_held_key_may_not_name_the_model_twice(raw):
    """The gateway forwards the client's bytes, and a backend's parser could read the
    other one."""
    async def scenario(s, base, gw, seen):
        for path in (CHAT, "/tokenize"):
            status, body = await _post(s, base, None, BASE, path=path, raw=raw)
            assert status == 400
            assert json.loads(body)["error"]["param"] == "model"
        assert seen.got == []
        assert gw.num_model_refused == 2

    _with(scenario)


NOT_REPEATED = {
    "deeper": b'{"model":"m","metadata":{"model":"a","model":"b"},"messages":[{"model":1}]}',
    "in a list body": b'[{"model":"ad","model":"m"}]',
    "another member": b'{"model":"m","messages":[],"messages":[]}',
}


@pytest.mark.parametrize("raw", NOT_REPEATED.values(), ids=NOT_REPEATED.keys())
def test_only_a_model_named_twice_at_the_top_is_refused(raw):
    """Only the top-level object's `model` is the request's (a list body names none)."""
    async def scenario(s, base, gw, seen):
        assert (await _post(s, base, None, BASE, raw=raw))[0] == 200
        assert seen.got[0][2] == raw

    _with(scenario)


def test_keys_with_no_model_list_send_any_body_as_it_came():
    """The admin token (the playground's chats), a pushed key and a legacy key."""
    raw = b'{"model":"ad","model":"other"}'

    async def scenario(s, base, gw, seen):
        for key in (ADMIN, OPEN, LEGACY):
            assert (await _post(s, base, None, key, raw=raw))[0] == 200
            assert (await _post(s, base, {"model": "other"}, key, path="/tokenize"))[0] \
                == 200
        assert [r for _, p, r in seen.got if p == CHAT] == [raw] * 3
        assert gw.num_model_refused == 0
        assert ("_playground", "m") in _rows(gw)

    _with(scenario)


def test_a_refused_request_is_counted_but_never_metered():
    async def scenario(s, base, gw, seen):
        for key in (BASE, ADAPTER, MADE_UP):
            assert (await _post(s, base, {"model": "elsewhere"}, key))[0] == 403
        assert (await _post(s, base, None, BASE, raw=DUPLICATES["allowed first"]))[0] == 400
        assert seen.got == []
        assert _rows(gw) == {}
        assert gw.num_requests == 4
        async with s.get(f"{base}/metrics", headers=ADMIN) as r:
            assert 'panofabric_gateway_rejected_total{reason="model"} 4' in await r.text()

    _with(scenario)


# A part vLLM renders by its other keys, whatever its type, that would run adapter "ad".
SMUGGLED = {"type": "input_ad", "uuid": "u", "tool_reference": True, "name": "x"}
HI = {"type": "text", "text": "hi"}


def _chat(*parts: dict, **fields) -> dict:
    return {"model": "m", "messages": [{"role": "user", "content": [*parts, HI]}], **fields}


PART_TYPED = {
    "chat": (CHAT, _chat(SMUGGLED)),
    "chat, a type up to its _": (CHAT, _chat({"type": "ad_anything", "uuid": "u"})),
    "chat naming no model": (CHAT, {"messages": [{"role": "user", "content": [SMUGGLED]}]}),
    "chat, an assistant's part": (CHAT, {"model": "m", "messages": [
        {"role": "user", "content": "hi"}, {"role": "assistant", "content": [SMUGGLED]}]}),
    "batched chat": (BATCH, {"model": "m", "messages": [
        [{"role": "user", "content": "hi"}], [{"role": "user", "content": [SMUGGLED]}]]}),
    "messages": (MESSAGES, {"model": "m", "max_tokens": 1, "messages": [
        {"role": "user", "content": [SMUGGLED]}]}),
}


@pytest.mark.parametrize(("path", "body"), PART_TYPED.values(), ids=PART_TYPED.keys())
def test_a_part_typed_like_an_adapter_the_key_may_not_use_is_refused(path, body):
    """vLLM runs an adapter named like a content part's type for a request that names
    the base model."""
    async def scenario(s, base, gw, seen):
        assert await _post(s, base, body, BASE, path=path) == (403, REFUSED)
        assert seen.got == []
        assert gw.num_model_refused == 1
        assert _rows(gw) == {}

    _with(scenario)


MESSAGES_AS_CHAT = {
    "an image": ("image", {"type": "image", "source": {"type": "url", "url": "u"}}),
    "a tool result's text": ("text", {"type": "tool_result", "tool_use_id": "t",
                                       "content": "ok"}),
    "a tool result's image": ("image", {"type": "tool_result", "tool_use_id": "t",
                                         "content": [{"type": "image", "source": {}}]}),
    "a tool result's reference": ("tool", {"type": "tool_result", "tool_use_id": "t",
                                            "content": [{"type": "tool_reference",
                                                         "name": "x"}]}),
}


@pytest.mark.parametrize(("adapter", "block"), MESSAGES_AS_CHAT.values(),
                         ids=MESSAGES_AS_CHAT.keys())
def test_a_messages_block_is_typed_as_the_chat_parts_vllm_makes_of_it(adapter, block):
    async def scenario(s, base, gw, seen):
        body = {"model": "m", "max_tokens": 1,
                "messages": [{"role": "user", "content": [block]}]}
        assert await _post(s, base, body, BASE, path=MESSAGES) == (403, REFUSED)
        assert (await _post(s, base, body, BOTH, path=MESSAGES))[0] == 403   # not "ad"
        assert seen.got == []

    _with(scenario, adapters=frozenset({"ad", adapter}))


def test_a_part_typed_like_an_adapter_the_key_may_use_goes_on():
    async def scenario(s, base, gw, seen):
        for path, body in PART_TYPED.values():
            assert (await _post(s, base, body, BOTH, path=path))[0] == 200
        assert [json.loads(raw) for _, _, raw in seen.got] == [
            body for _, body in PART_TYPED.values()]

    _with(scenario)


def test_a_request_naming_its_adapter_is_not_typed_by_its_parts():
    """vLLM runs the adapter a request names, whatever its parts."""
    async def scenario(s, base, gw, seen):
        body = _chat({"type": "input_image", "uuid": "u"}, model="ad")
        assert (await _post(s, base, body, ADAPTER))[0] == 200

    _with(scenario, adapters=frozenset({"ad", "image"}))


@pytest.mark.parametrize("parts", [
    [{"type": "image_url", "image_url": {"url": "u"}}, {"type": "input_audio"}],
    [1, "type", None, {"type": 5}, {"no": "type"}],
], ids=["types naming no adapter", "parts that are not typed objects"])
def test_parts_naming_no_adapter_go_on(parts):
    async def scenario(s, base, gw, seen):
        body = {"model": "m", "messages": [{"role": "user", "content": parts},
                                           {"role": "user", "content": {"type": "ad"}}]}
        assert (await _post(s, base, body, BASE))[0] == 200

    _with(scenario)


@pytest.mark.parametrize("path", sorted(set(POSTS) - {CHAT, BATCH, MESSAGES}))
def test_only_the_routes_vllm_types_by_part_are_checked_for_it(path):
    """Responses, the tokenizer routes, pooling and decisions never pick an adapter by a
    part's type."""
    async def scenario(s, base, gw, seen):
        assert (await _post(s, base, _chat(SMUGGLED), BASE, path=path))[0] == 200

    _with(scenario)


def test_keys_with_no_model_list_send_a_part_typed_like_an_adapter_as_before():
    async def scenario(s, base, gw, seen):
        for key in (ADMIN, OPEN, LEGACY):
            assert (await _post(s, base, _chat(SMUGGLED), key))[0] == 200
        assert len(seen.got) == 3

    _with(scenario)


def test_a_big_body_from_a_held_key_is_parsed_off_the_event_loop(monkeypatch):
    on_loop: list[bool] = []
    parse = gateway_app._parse_naming_model

    def watched(body):
        on_loop.append(threading.current_thread() is threading.main_thread())
        return parse(body)

    monkeypatch.setattr(gateway_app, "_parse_naming_model", watched)
    pad = {"type": "text", "text": "x" * (gateway_app._THREAD_BODY + 1)}
    deep = gateway_app._THREAD_BODY

    async def scenario(s, base, gw, seen):
        assert (await _post(s, base, _chat(pad), BASE))[0] == 200
        assert await _post(s, base, _chat(pad, model="ad"), BASE) == (403, REFUSED)
        assert (await _post(s, base, None, BASE, raw=b'{"model":"m","model":"m","x":"'
                            + b"x" * deep + b'"}'))[0] == 400
        assert (await _post(s, base, _chat(), BASE))[0] == 200
        status, body = await _post(s, base, None, BASE, raw=b"[" * deep + b"]" * deep)
        assert (status, json.loads(body)["error"]["type"]) == (400, "invalid_request_error")
        assert len(seen.got) == 2
        assert on_loop == [False, False, False, True, False]

    _with(scenario)


def test_model_routing_holds_a_key_to_its_models_the_same_way():
    """Routing picks a fleet by the request, not its model: a refused request reaches
    neither fleet, an allowed one is routed as usual."""
    async def scenario(s, base, gw, seen):
        for t in gw.small.targets:
            gw.small.healthy[t] = True
        assert await _post(s, base, {"model": "m"}, ADAPTER) == (403, REFUSED)
        assert seen.got == []
        assert (gw.routes.small, gw.routes.large, gw.routes.escalated) == (0, 0, 0)
        assert (await _post(s, base, {"model": "m"}, BASE))[0] == 200
        assert [(name, path) for name, path, _ in seen.got] == [("small", CHAT)]

    _with(scenario, small=True)


# ------------------------------------------------------------- model lists -- #


BASE_ENTRY = {"id": "m", "object": "model", "root": "m", "parent": None}
ADAPTER_ENTRY = {"id": "ad", "object": "model", "root": "ad", "parent": None}


@pytest.mark.parametrize("prices", [None, Prices(input=0.2, output=0.6, cached_input=0.2)],
                         ids=["no prices", "priced"])
def test_a_held_keys_model_list_shows_only_its_models_this_endpoint_serves(prices):
    """Each entry's root is its own name (an adapter's is where it was loaded from), and
    its parent only one the key may use. "other" is listed by the backend, but not served
    here as far as the gateway knows. Priced answers are read whole too: the filtered
    list is what gets read."""
    async def scenario(s, base, gw, seen):
        for key, data in [(BASE, [BASE_ENTRY]), (ADAPTER, [ADAPTER_ENTRY]),
                          (PARTLY, [ADAPTER_ENTRY]), (MADE_UP, []),
                          (BOTH, [BASE_ENTRY, {**ADAPTER_ENTRY, "parent": "m"}])]:
            assert await _listed(s, base, key) == (200, {"object": "list", "data": data})

    _with(scenario, prices=prices)


def test_a_held_key_may_not_read_the_metrics():
    """They name the served model and the adapters running."""
    async def scenario(s, base, gw, seen):
        for key in (BASE, ADAPTER):
            async with s.get(f"{base}/metrics", headers=key) as r:
                assert (r.status, await r.read()) == (403, REFUSED)
        for key in (ADMIN, OPEN, LEGACY):
            async with s.get(f"{base}/metrics", headers=key) as r:
                assert r.status == 200
        assert gw.num_model_refused == 2

    _with(scenario)


def test_keys_with_no_model_list_see_the_model_list_as_it_came():
    async def scenario(s, base, gw, seen):
        for key in (ADMIN, OPEN, LEGACY):
            async with s.get(f"{base}/v1/models", headers=key) as r:
                assert (r.status, await r.read()) == (200, seen.models)

    _with(scenario)


def test_a_model_list_error_reaches_a_held_key_as_it_came():
    """An error is not a model list: its status and body go on."""
    async def scenario(s, base, gw, seen):
        seen.models, seen.models_status = b'{"error": "down"}', 500
        async with s.get(f"{base}/v1/models", headers=BASE) as r:
            assert (r.status, await r.read()) == (500, b'{"error": "down"}')

    _with(scenario)


@pytest.mark.parametrize("answer", [
    b"not json", b'{"data": "m"}', b'["m"]', b'{"object": "list", "data": ["m"], "m": 1}',
    b'{"data": [' + b'{"id": "m"},' * (1 << 20) + b'{"id": "ad"}]}',
], ids=["not json", "data not a list", "not an object", "no objects", "past the limit"])
def test_a_model_list_that_does_not_read_lists_nothing_for_a_held_key(answer):
    async def scenario(s, base, gw, seen):
        seen.models = answer
        assert await _listed(s, base, BASE) == (200, {"object": "list", "data": []})

    _with(scenario)
