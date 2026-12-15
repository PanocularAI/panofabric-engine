# Copyright (c) Panocular AI.
#
# Inline images: a request whose base64 images are not all PNG, JPEG, WebP or GIF gets
# a 400 from the gateway (app.py), before any backend sees it. vLLM before 0.35 opens
# an image's bytes with any of 37 Pillow formats, whatever type the request declares,
# and one of them, ICNS, skips its pixel limits (GHSA-g284-v48f-44r4). The check reads
# each image's first bytes only.
#
# What that closes: ICNS, and every format whose magic test reads the first bytes, can
# no longer be sent. What it does not: Pillow tries vLLM's formats in list order and
# hands bytes a reader fails on to the next one, and some readers test bytes past the
# few an allowed magic fixes (AVIF, FLI, GBR) or test none (IM, IMT, PhotoCD, SPIDER),
# so crafted bytes that start like an allowed image can still reach those (seen on
# Pillow 13; IPTC and TGA test none either, but their headers rule out those bytes).
#
# Where vLLM (0.34) decodes an image from a request body:
#   - any object with an `image_url`: a string, or {"url": ...} (chat parts with or
#     without a type, a Responses `input_image`, score and rerank content);
#   - any object with a `video_url` whose URL is a base64 data URL of type video/jpeg:
#     each comma-separated frame is opened as an image;
#   - a Messages image block, {"type": "image", "source": {...}}, at the top level or in
#     a tool_result: a `url` source is its `url`, any other becomes
#     data:<media_type>;base64,<data>.
# An image is inline when that URL is a base64 data URL as vLLM parses one. A link, a
# data URL vLLM does not read as base64, another video type and audio are left to vLLM.

from __future__ import annotations

import base64
import binascii

# What an allowed image starts with; a WebP is RIFF, four size bytes, then WEBP.
_MAGIC = (b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"GIF87a", b"GIF89a")

# Where vLLM never decodes an image, so the check does not look: a request's tools and
# output formats (top-level members), and the input a tool_use block echoes back. An
# agent's conversation replays them every turn, so a refusal there would end it.
_NOT_READ = frozenset({"tools", "tool_choice", "response_format", "metadata",
                       "structured_outputs", "guided_json"})
_TOOL_USES = ("tool_use", "server_tool_use")


def refused_image(body: object) -> str | None:
    """The field (`image_url`, `video_url` or `source`) of the first inline image in
    `body`, a parsed request, that is not a PNG, JPEG, WebP or GIF; else None. Walks with
    a stack: a body nested as deep as the parser takes cannot exhaust Python's
    recursion."""
    # ponytail: one Python pass over every value of the body: a 64 MiB body of empty
    # objects takes ~3 s (its parse ~0.6 s), so app.py checks a big body off the event
    # loop. Skip arrays of numbers and empty objects if that shows.
    stack = ([v for k, v in body.items() if k not in _NOT_READ] if isinstance(body, dict)
             else [body])
    while stack:
        node = stack.pop()
        if isinstance(node, list):
            stack.extend(node)
        elif isinstance(node, dict):
            kind = node.get("type")
            if kind in _TOOL_USES:
                stack.extend(v for k, v in node.items() if k != "input")
            else:
                stack.extend(node.values())
            if "image_url" in node and _refused_image(_url(node["image_url"])):
                return "image_url"
            if "video_url" in node and _refused_frames(_url(node["video_url"])):
                return "video_url"
            if kind == "image" and isinstance(source := node.get("source"), dict) and source \
                    and _refused_image(_source_url(source)):
                return "source"
    return None


def _url(value: object) -> object:
    """A part's URL: the value itself, or its `url`."""
    return value.get("url") if isinstance(value, dict) else value


def _source_url(source: dict) -> object:
    """The URL vLLM makes of a Messages image source."""
    if source.get("type") == "url":
        return source.get("url")
    return f"data:{source.get('media_type', 'image/jpeg')};base64,{source.get('data', '')}"


def _base64_data(url: object) -> tuple[str, str] | None:
    """(media type, payload) of `url` when vLLM reads it as a base64 data URL; else None."""
    if not isinstance(url, str) or url[:5].lower() != "data:":
        return None
    spec, comma, data = url[5:].partition(",")
    media_type, semicolon, encoding = spec.rpartition(";")
    if not comma or not semicolon or encoding != "base64":
        return None
    return media_type.partition(";")[0], data


def _refused_image(url: object) -> bool:
    """Whether `url` is a base64 data URL that is not an allowed image (any media type:
    vLLM ignores it for images)."""
    inline = _base64_data(url)
    return inline is not None and not _allowed(inline[1])


def _refused_frames(url: object) -> bool:
    """Whether `url` is a base64 data URL of type video/jpeg, by vLLM's test, with a
    frame that is not an allowed image: vLLM opens each comma-separated frame (all, or
    its first num_frames) as an image."""
    inline = _base64_data(url)
    return inline is not None and inline[0].lower() == "video/jpeg" \
        and not all(map(_allowed, inline[1].split(",")))


def _allowed(data: str) -> bool:
    """Whether a base64 payload starts like a PNG, JPEG, WebP or GIF. 16 characters
    decode to the 12 bytes the longest test reads; a start that is not strict base64 is
    not allowed, as vLLM would refuse it whole."""
    try:
        head = base64.b64decode(data[:16], validate=True)
    except (binascii.Error, ValueError):   # ValueError: not ASCII
        return False
    return head.startswith(_MAGIC) or head[:4] == b"RIFF" and head[8:12] == b"WEBP"
