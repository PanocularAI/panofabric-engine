# Copyright (c) Panocular AI.
#
# Inline images (gateway/images.py): a request with a base64 image that is not a PNG,
# JPEG, WebP or GIF gets a 400 from the gateway, on every route it forwards, and never
# reaches a backend; links, data URLs vLLM does not read as base64, video and audio go
# on as sent. Each image is only as long as the check reads: its first bytes.

from __future__ import annotations

import asyncio
import base64
import json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from panoengine.serve.gateway import REQUEST_ID_HEADER, Gateway
from panoengine.serve.gateway.images import refused_image
from panoengine.serve.gateway.routes import FORWARDED
from panoengine.serve.tests.test_gateway_routing import ADMIN, KEY, _serve

PNG = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + bytes(8)
JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00" + bytes(8)
GIF87 = b"GIF87a" + bytes(10)
GIF89 = b"GIF89a" + bytes(10)
WEBP = b"RIFF\x24\x00\x00\x00WEBPVP8 " + bytes(8)
ICNS = b"icns\x00\x00\x00\x20ic07" + bytes(8)
BMP = b"BM" + bytes(20)
TIFF = b"II*\x00" + bytes(16)
ALLOWED = {"png": PNG, "jpeg": JPEG, "gif87a": GIF87, "gif89a": GIF89, "webp": WEBP}
REFUSED = {"icns": ICNS, "bmp": BMP, "tiff": TIFF}

CHAT = "/v1/chat/completions"


def _b64(image: bytes) -> str:
    return base64.b64encode(image).decode()


def _url(image: bytes, media_type: str = "image/png") -> str:
    return f"data:{media_type};base64,{_b64(image)}"


def _chat(*parts: object) -> dict:
    return {"model": "m", "messages": [{"role": "user", "content": [
        {"type": "text", "text": "What is in this picture?"}, *parts]}]}


def _messages(*blocks: object) -> dict:
    return {"model": "m", "max_tokens": 8,
            "messages": [{"role": "user", "content": list(blocks)}]}


def _source(image: bytes, kind: str = "base64", media_type: str = "image/png") -> dict:
    return {"type": "image", "source": {"type": kind, "media_type": media_type,
                                        "data": _b64(image)}}


# Every place vLLM takes an image from: (route, the request with `image` there, the
# field a refusal names).
SHAPES = {
    "chat-part": lambda i: (CHAT, _chat({"type": "image_url", "image_url": {"url": _url(i)}}),
                            "image_url"),
    "chat-part-untyped": lambda i: (CHAT, _chat({"image_url": {"url": _url(i)}}), "image_url"),
    "chat-part-string": lambda i: (CHAT, _chat({"image_url": _url(i)}), "image_url"),
    "responses-input-image": lambda i: (
        "/v1/responses",
        {"model": "m", "input": [{"role": "user", "content": [
            {"type": "input_text", "text": "What is in this picture?"},
            {"type": "input_image", "image_url": _url(i)}]}]},
        "image_url"),
    "messages-base64": lambda i: ("/v1/messages", _messages(_source(i)), "source"),
    # vLLM reads any source type but `url` as base64
    "messages-unknown-type": lambda i: ("/v1/messages", _messages(_source(i, "file")),
                                        "source"),
    "messages-tool-result": lambda i: (
        "/v1/messages",
        _messages({"type": "tool_result", "tool_use_id": "t1", "content": [
            {"type": "text", "text": "the screenshot"}, _source(i)]}),
        "source"),
}


def _send(path: str, sent: bytes | dict) -> tuple[int, dict, list[tuple[str, bytes]], Gateway]:
    """POST `sent` to `path` through a gateway whose one backend records what it gets
    and answers {"ok": true}: (status, answer, what the backend got, the gateway)."""
    data = sent if isinstance(sent, bytes) else json.dumps(sent).encode()
    got: list[tuple[str, bytes]] = []
    out: dict = {}

    async def take(request):
        got.append((request.path, await request.read()))
        return web.json_response({"ok": True})

    app = web.Application()
    app.add_routes([web.post("/{path:.*}", take)])

    async def scenario(s, base, gw, fleet):
        async with s.post(f"{base}{path}", data=data,
                          headers={**KEY, "Content-Type": "application/json"}) as r:
            out.update(status=r.status, answer=await r.json(), gw=gw)

    async def main():
        server = TestServer(app)
        await server.start_server()
        try:
            await _serve(scenario, [], extra=[f"http://127.0.0.1:{server.port}"])
        finally:
            await server.close()

    asyncio.run(main())
    return out["status"], out["answer"], got, out["gw"]


def _passes(path: str, sent: bytes | dict) -> None:
    data = sent if isinstance(sent, bytes) else json.dumps(sent).encode()
    status, _, got, _ = _send(path, data)
    assert status == 200
    assert got == [(path, data)]   # as sent


def _refused(path: str, sent: bytes | dict, field: str = "image_url") -> None:
    status, answer, got, _ = _send(path, sent)
    assert status == 400
    assert answer["error"]["param"] == field
    assert got == []


@pytest.mark.parametrize("image", ALLOWED.values(), ids=ALLOWED.keys())
@pytest.mark.parametrize("shape", SHAPES.values(), ids=SHAPES.keys())
def test_an_allowed_inline_image_passes_in_every_shape(shape, image):
    path, sent, _ = shape(image)
    _passes(path, sent)


@pytest.mark.parametrize("image", REFUSED.values(), ids=REFUSED.keys())
@pytest.mark.parametrize("shape", SHAPES.values(), ids=SHAPES.keys())
def test_another_inline_image_is_refused_in_every_shape(shape, image):
    path, sent, field = shape(image)
    _refused(path, sent, field)


def test_a_refusal_never_reaches_a_backend_and_counts_as_a_bad_request():
    got: list[bytes] = []

    async def take(request):
        got.append(await request.read())
        return web.json_response({"ok": True})

    app = web.Application()
    app.add_routes([web.post("/{path:.*}", take)])

    async def scenario(s, base, gw, fleet):
        sent = _chat({"type": "image_url", "image_url": {"url": _url(ICNS)}})
        async with s.post(f"{base}{CHAT}", json=sent, headers=KEY) as r:
            assert r.status == 400
            assert r.headers[REQUEST_ID_HEADER]
            assert (await r.json())["error"] == {
                "message": "Inline images must be PNG, JPEG, WebP or GIF.",
                "type": "invalid_request_error", "param": "image_url"}
        assert got == []
        snap = gw.meter.snapshot()["counters"][0]
        assert (snap["model"], snap["requests"], snap["errors"]) == ("m", 1, 1)
        async with s.get(f"{base}/metrics", headers=ADMIN) as r:
            text = await r.text()
        assert 'panofabric_gateway_rejected_total{reason="bad_request"} 1' in text
        assert "panofabric_gateway_requests_total 1" in text

    async def main():
        server = TestServer(app)
        await server.start_server()
        try:
            await _serve(scenario, [], extra=[f"http://127.0.0.1:{server.port}"])
        finally:
            await server.close()

    asyncio.run(main())


# Each route the gateway forwards a body on, with the shape vLLM reads there.
POST_ROUTES = sorted(p for m, p in FORWARDED if m == "POST")


def _on(path: str, image: bytes) -> dict:
    if path.startswith("/v1/messages"):
        return SHAPES["messages-base64"](image)[1]
    if path == "/v1/responses":
        return SHAPES["responses-input-image"](image)[1]
    return SHAPES["chat-part"](image)[1]


def test_the_routes_include_the_tokenizer_and_message_counting():
    """vLLM renders images on both (it decodes them to count their tokens)."""
    assert {"/tokenize", "/v1/messages/count_tokens"} <= set(POST_ROUTES)


@pytest.mark.parametrize("path", POST_ROUTES)
def test_every_forwarded_route_is_checked(path):
    _refused(path, _on(path, ICNS), "source" if path.startswith("/v1/messages") else "image_url")
    _passes(path, _on(path, PNG))


@pytest.mark.parametrize(("image", "media_type", "allowed"), [
    (ICNS, "image/png", False),   # vLLM opens the bytes whatever the type says
    (PNG, "text/plain", True),
    (PNG, "image/x-icns", True),
])
def test_the_declared_type_does_not_matter(image, media_type, allowed):
    for path, sent, field in [
            (CHAT, _chat({"type": "image_url", "image_url": {"url": _url(image, media_type)}}),
             "image_url"),
            ("/v1/messages", _messages(_source(image, media_type=media_type)), "source")]:
        if allowed:
            _passes(path, sent)
        else:
            _refused(path, sent, field)


@pytest.mark.parametrize("prefix", ["DATA:image/png;base64,", "Data:image/png;base64,",
                                    "data:image/png;name=x;base64,", "data:;base64,"])
def test_a_data_url_is_read_the_way_vllm_reads_it(prefix):
    """The scheme in any case, parameters before `;base64`, no media type at all."""
    _refused(CHAT, _chat({"type": "image_url", "image_url": {"url": prefix + _b64(ICNS)}}))
    _passes(CHAT, _chat({"type": "image_url", "image_url": {"url": prefix + _b64(PNG)}}))


@pytest.mark.parametrize("payload", [
    "",
    "iVBO",   # three bytes of a PNG: too short to tell
    "!!!!",
    " " + _b64(PNG),   # vLLM decodes strictly: no whitespace
    _b64(PNG)[:11],   # not a whole base64 group
    "aVZCT1J3MEtHZ29BQUFBTlNVaEVVZ0FBQUFF",   # a PNG's base64, encoded again
])
def test_a_payload_too_short_or_not_strict_base64_is_refused(payload):
    _refused(CHAT, _chat({"image_url": {"url": f"data:image/png;base64,{payload}"}}))


@pytest.mark.parametrize("part", [
    {"type": "image_url", "image_url": {"url": "https://example.com/cat.icns"}},
    {"type": "image_url", "image_url": {"url": "http://127.0.0.1:9/x.bmp"}},
    {"type": "image_url", "image_url": {"url": "file:///etc/passwd"}},
    # not base64 by vLLM's parse: vLLM refuses each itself
    {"type": "image_url", "image_url": {"url": "data:image/png,icns"}},
    {"type": "image_url", "image_url": {"url": "data:image/png;BASE64," + _b64(ICNS)}},
    {"type": "image_url", "image_url": {"url": "data:base64," + _b64(ICNS)}},
    {"type": "image_url", "image_url": {"url": "data:image/png;base64" + _b64(ICNS)}},
    {"type": "image_url", "image_url": {"url": " data:image/png;base64," + _b64(ICNS)}},
    # not images
    {"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + _b64(ICNS)}},
    {"type": "input_audio", "input_audio": {"data": _b64(ICNS), "format": "wav"}},
    {"type": "audio_url", "audio_url": {"url": "data:audio/wav;base64," + _b64(ICNS)}},
    # malformed: left to vLLM
    {"type": "image_url", "image_url": {"link": _url(ICNS)}},
    {"type": "image_url", "image_url": None},
    {"type": "image_url", "image_url": 7},
], ids=["https", "http", "file", "no-base64", "BASE64", "no-semicolon", "no-comma",
        "leading-space", "video", "input-audio", "audio-url", "no-url", "null", "number"])
def test_what_is_not_an_inline_image_goes_on_as_sent(part):
    _passes(CHAT, _chat(part))


@pytest.mark.parametrize("block", [
    {"type": "image", "source": {"type": "url", "url": "https://example.com/a.icns"}},
    {"type": "image", "source": {}},   # no source: vLLM skips the block
    {"type": "image", "source": "x"},
    {"type": "document", "source": {"type": "base64", "media_type": "application/pdf",
                                    "data": _b64(ICNS)}},
])
def test_a_messages_block_that_is_not_an_inline_image_goes_on_as_sent(block):
    _passes("/v1/messages", _messages(block))


def test_a_messages_url_source_holding_a_data_url_is_checked():
    """vLLM takes a `url` source's url as it is, a data URL included."""
    block = {"type": "image", "source": {"type": "url", "url": _url(ICNS)}}
    _refused("/v1/messages", _messages(block), "source")


@pytest.mark.parametrize(("part", "allowed"), [
    (b'{"type":"image_url","image_url":{"url":"%s"},"image_url":{"url":"%s"}}'
     % (_url(PNG).encode(), _url(ICNS).encode()), False),
    (b'{"type":"image_url","image_url":{"url":"%s"},"image_url":{"url":"%s"}}'
     % (_url(ICNS).encode(), _url(PNG).encode()), True),
    (b'{"type":"image_url","image_url":{"url":"%s","url":"%s"}}'
     % (_url(ICNS).encode(), _url(PNG).encode()), True),
])
def test_of_duplicate_keys_the_last_is_checked_as_vllm_reads_it(part, allowed):
    """vLLM's server parses with json.loads too: the last value of a key stands."""
    sent = b'{"model":"m","messages":[{"role":"user","content":[' + part + b"]}]}"
    if allowed:
        _passes(CHAT, sent)
    else:
        _refused(CHAT, sent)


@pytest.mark.parametrize("depth", [5000, 100_000])
@pytest.mark.parametrize("where", ["at-the-bottom", "beside"])
@pytest.mark.parametrize("path", [CHAT, "/tokenize", "/v1/messages/count_tokens"])
def test_a_deeply_nested_body_with_an_image_never_reaches_a_backend(path, where, depth):
    """How deep the JSON parser reads depends on the Python (the image's 3.12 reads
    5000 levels, not 10,000): an image the gateway parsed is refused, and a body it
    could not parse is refused whole, never forwarded unchecked."""
    part = b'{"image_url":"' + _url(ICNS).encode() + b'"}'
    deep = b"[" * depth + (part if where == "at-the-bottom" else b"") + b"]" * depth
    sent = b'{"messages":[{"role":"user","content":[' + (
        part + b"]}]," if where == "beside" else b"]}],") + b'"tools":' + deep + b"}"
    status, _, got, _ = _send(path, sent)
    assert status == 400
    assert got == []


def test_the_check_walks_without_recursion():
    body: object = {"image_url": {"url": _url(ICNS)}}
    for _ in range(100_000):
        body = [{"content": body}]
    assert refused_image(body) == "image_url"
