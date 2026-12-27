# Copyright (c) Panocular AI.
#
# Rules inside a name (names.py): requests that need a model of their own, whatever the
# name's shares say. A name has a few of them, in order, and the first one that fits a
# request says where it goes. What a rule can ask:
#   pictures      a picture or video anywhere in the conversation, a tool's result included.
#                 Clients resend the conversation, so once a picture is in it every later
#                 turn fits as well;
#   longer_than   a prompt of more than so many tokens. The gateway has no tokenizer: it
#                 counts four bytes of text a token, tools included and media not, as a
#                 key's tokens a minute are estimated (keys.py). Code and languages other
#                 than English have more tokens than that;
#   header        a header with exactly this value;
#   judged        what kind of request it is, in words: a judge says whether it is one
#                 (judge.py).

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from panoengine.serve.gateway.keys import TOKEN_BYTES, prompt_text

MAX_RULES = 8
MAX_DESCRIPTION = 500
# A content part that is a picture or a video, by its type or, sent without one, its key.
_PICTURES = frozenset({"image", "image_url", "input_image", "image_pil", "image_embeds",
                       "video_url", "input_video"})


@dataclass(frozen=True)
class When:
    """What a request has to have for a rule to fit: exactly one of these."""

    pictures: bool = False
    longer_than: int | None = None
    header: tuple[str, str] | None = None   # its name and value
    judged: str | None = None   # a description


@dataclass(frozen=True)
class Asked:
    """What a name's rules need to know of a request's body, read once for all of them:
    both walk all of it, which for a big one takes a good part of a second."""

    pictures: bool = False
    text: int = 0   # bytes, about


def read_body(rules: Iterable[When], req: Mapping[str, object]) -> Asked:
    """What `rules` ask of a request's body (parsed: `req`); nothing else is looked for."""
    rules = list(rules)
    return Asked(any(w.pictures for w in rules) and has_pictures(req),
                 prompt_text(req) if any(w.longer_than is not None for w in rules) else 0)


def fits(when: When, asked: Asked, headers: Mapping[str, str]) -> bool:
    """Whether a request has what `when` asks for. Never for one a judge decides
    (judge.py)."""
    if when.pictures:
        return asked.pictures
    if when.longer_than is not None:
        return asked.text > when.longer_than * TOKEN_BYTES
    if when.header is not None:
        name, value = when.header
        return headers.get(name) == value
    return False


def has_pictures(req: Mapping[str, object]) -> bool:
    """Whether a picture or video is in the request's messages (or its Responses `input`).
    Walks with a stack: a body nested as deep as the parser takes can't exhaust Python's
    recursion."""
    rest = [req.get("messages"), req.get("input")]
    while rest:
        part = rest.pop()
        if isinstance(part, list):
            rest += part
        elif isinstance(part, dict):
            if part.get("type") in _PICTURES or not _PICTURES.isdisjoint(part):
                return True
            # a message's parts, and a tool result's
            rest += [part.get("content"), part.get("output")]
    return False


def parse_when(name: str, doc: object) -> When:
    """What a rule of `name` asks for, from the pushed document. Raises ValueError on
    anything this gateway does not know: skipped, its requests would go elsewhere."""
    if isinstance(doc, dict) and len(doc) == 1:
        (kind, value), = doc.items()
        if kind == "pictures" and value is True:
            return When(pictures=True)
        if kind == "longer_than" and type(value) is int and value > 0:
            return When(longer_than=value)
        if kind == "header" and isinstance(value, list) and len(value) == 2 \
                and all(isinstance(v, str) and v for v in value):
            return When(header=(value[0], value[1]))
        if kind == "judged" and isinstance(value, str) and 0 < len(value) <= MAX_DESCRIPTION:
            return When(judged=value)
    raise ValueError(f"a rule of {name} asks for something this gateway does not know")
