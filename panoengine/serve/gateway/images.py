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
# Where the engine starts vLLM, image_formats.py narrows vLLM's own list to the four,
# which closes that there.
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
# data URL vLLM does not read as base64, another video type and audio are left to vLLM,
# but on the pooling routes (embeddings, score, rerank, classify) any video or audio part
# is refused: vLLM 0.34 decodes media there before applying per-prompt limits, so a
# limit of no video does not keep video out.

from __future__ import annotations

import base64
import binascii

# What an allowed image starts with; a WebP is RIFF, four size bytes, then WEBP.
_MAGIC = (b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"GIF87a", b"GIF89a")

NOT_AN_IMAGE = "Inline images must be PNG, JPEG, WebP or GIF."
NO_MEDIA = "Video and audio are not accepted on this route."
# A video or audio part: by its key, or its type.
_MEDIA = ("video_url", "input_video", "audio_url", "input_audio")

# Where vLLM never decodes an image, so the check does not look: a request's tools,
# output formats and template arguments (top-level members), the input a tool_use block
# echoes back, and a developer message's tools. An agent's conversation replays them
# every turn, so a refusal there would end it.
_NOT_READ = frozenset({"tools", "tool_choice", "response_format", "metadata",
                       "structured_outputs", "guided_json", "text", "output_config",
                       "chat_template_kwargs"})
_TOOL_USES = ("tool_use", "server_tool_use")


def refused_part(body: object, *, media: bool = True) -> tuple[str, str] | None:
    """(field, message) of the first part of `body`, a parsed request, the gateway
    refuses: an inline image that is not a PNG, JPEG, WebP or GIF (field `image_url`,
    `video_url` or `source`), or without `media` any video or audio part. Else None.
    Walks with a stack: a body nested as deep as the parser takes cannot exhaust
    Python's recursion."""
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
            elif node.get("role") == "developer":
                stack.extend(v for k, v in node.items() if k != "tools")
            else:
                stack.extend(node.values())
            if not media:
                field = kind if kind in _MEDIA else next((k for k in _MEDIA if k in node), None)
                if field is not None:
                    return field, NO_MEDIA
            if "image_url" in node and _refused_image(_url(node["image_url"])):
                return "image_url", NOT_AN_IMAGE
            if "video_url" in node and _refused_frames(_url(node["video_url"])):
                return "video_url", NOT_AN_IMAGE
            if kind == "image" and isinstance(source := node.get("source"), dict) and source \
                    and _refused_source(source):
                return "source", NOT_AN_IMAGE
    return None


def _url(value: object) -> object:
    """A part's URL: the value itself, or its `url`."""
    return value.get("url") if isinstance(value, dict) else value


def _refused_source(source: dict) -> bool:
    """Whether a Messages image source is refused: vLLM makes a `url` source its `url`,
    any other data:<media_type>;base64,<data>. A media_type or data that is not a string
    is refused unread: vLLM would format it into the URL, and formatting a value nested
    deep recurses."""
    if source.get("type") == "url":
        return _refused_image(source.get("url"))
    media_type, data = source.get("media_type", "image/jpeg"), source.get("data", "")
    if not isinstance(media_type, str) or not isinstance(data, str):
        return True
    return _refused_image(f"data:{media_type};base64,{data}")


def _base64_data(url: object) -> tuple[str, int] | None:
    """(media type, where the payload starts in `url`) when vLLM reads `url` as a base64
    data URL; else None. An offset, not a copy: a payload can be most of a 64 MiB body."""
    if not isinstance(url, str) or url[:5].lower() != "data:":
        return None
    comma = url.find(",", 5)
    if comma < 0:
        return None
    media_type, semicolon, encoding = url[5:comma].rpartition(";")
    if not semicolon or encoding != "base64":
        return None
    return media_type.partition(";")[0], comma + 1


def _refused_image(url: object) -> bool:
    """Whether `url` is a base64 data URL that is not an allowed image (any media type:
    vLLM ignores it for images)."""
    inline = _base64_data(url)
    return inline is not None and not _allowed(url[inline[1]:inline[1] + 16])


def _refused_frames(url: object) -> bool:
    """Whether `url` is a base64 data URL of type video/jpeg, by vLLM's test, with a
    frame that is not an allowed image: vLLM opens each comma-separated frame (all, or
    its first num_frames) as an image. Frames are read in place, one at a time."""
    inline = _base64_data(url)
    if inline is None or inline[0].lower() != "video/jpeg":
        return False
    start = inline[1]
    while (end := url.find(",", start)) >= 0:
        if not _allowed(url[start:min(end, start + 16)]):
            return True
        start = end + 1
    return not _allowed(url[start:start + 16])


def _allowed(start: str) -> bool:
    """Whether a base64 payload whose first (up to) 16 characters are `start` begins
    like a PNG, JPEG, WebP or GIF. 16 characters decode to the 12 bytes the longest test
    reads; a start that is not strict base64 is not allowed, as vLLM would refuse it
    whole."""
    try:
        head = base64.b64decode(start, validate=True)
    except (binascii.Error, ValueError):   # ValueError: not ASCII
        return False
    return head.startswith(_MAGIC) or head[:4] == b"RIFF" and head[8:12] == b"WEBP"
