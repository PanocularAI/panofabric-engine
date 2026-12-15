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
# Where vLLM (0.34) finds an image in a request body:
#   - any object with an `image_url`: a string, or {"url": ...} (chat parts with or
#     without a type, a Responses `input_image`);
#   - a Messages image block, {"type": "image", "source": {...}}, at the top level or in
#     a tool_result: a `url` source is its `url`, any other becomes
#     data:<media_type>;base64,<data>.
# An image is inline when that URL is a base64 data URL as vLLM parses one. A link, or a
# data URL vLLM does not read as base64, is left to vLLM's own rules; video and audio
# parts are not images.

from __future__ import annotations

import base64
import binascii

# What an allowed image starts with; a WebP is RIFF, four size bytes, then WEBP.
_MAGIC = (b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"GIF87a", b"GIF89a")


def refused_image(body: object) -> str | None:
    """The field (`image_url` or `source`) of the first inline image in `body`, a parsed
    request, that is not a PNG, JPEG, WebP or GIF; else None. Walks with a stack: a
    body nested as deep as the parser takes cannot exhaust Python's recursion."""
    # ponytail: one Python pass over every value of the body, ~80 ms per million (a
    # 64 MiB body of numbers is ~1.5 s, about what parsing it costs); skip arrays of
    # numbers if that shows.
    stack = [body]
    while stack:
        node = stack.pop()
        if isinstance(node, list):
            stack.extend(node)
        elif isinstance(node, dict):
            stack.extend(node.values())
            url = node.get("image_url")
            if _refused(url.get("url") if isinstance(url, dict) else url):
                return "image_url"
            source = node.get("source")
            if node.get("type") == "image" and isinstance(source, dict) and source \
                    and _refused(_source_url(source)):
                return "source"
    return None


def _source_url(source: dict) -> object:
    """The URL vLLM makes of a Messages image source."""
    if source.get("type") == "url":
        return source.get("url")
    return f"data:{source.get('media_type', 'image/jpeg')};base64,{source.get('data', '')}"


def _refused(url: object) -> bool:
    """Whether `url` is a base64 data URL, by vLLM's parse, whose payload does not start
    like a PNG, JPEG, WebP or GIF. 16 characters decode to the 12 bytes the longest test
    reads; a start that is not strict base64 is refused, as vLLM would refuse it whole."""
    if not isinstance(url, str) or url[:5].lower() != "data:":
        return False
    spec, comma, data = url[5:].partition(",")
    _, semicolon, encoding = spec.rpartition(";")
    if not comma or not semicolon or encoding != "base64":
        return False
    try:
        head = base64.b64decode(data[:16], validate=True)
    except (binascii.Error, ValueError):   # ValueError: not ASCII
        return True
    return not (head.startswith(_MAGIC) or head[:4] == b"RIFF" and head[8:12] == b"WEBP")
