# Copyright (c) Panocular AI.
#
# Prefix-aware routing's key: requests that share a prompt prefix should reach the
# same replica, so the backend's prefix cache (vLLM's automatic prefix caching)
# holds that prefix once and hits. The key is a digest of the opening of a request:
#   /v1/chat/completions  every message up to and including the first user one
#                         (the system prompt and the message that opens a
#                         conversation), each as its first and its last `chars`
#                         characters; a multimodal message's text parts and the
#                         URL or data of its other parts (an image) count. Every
#                         later turn of a conversation shares the key. Two
#                         conversations differ when their first user messages
#                         differ in their first or last `chars` characters (a
#                         question after a long shared template or context does).
#   /v1/completions       the prompt's first `chars` characters (one string prompt
#                         only): a prompt that grows by appending keeps its key.
# Anything else has no key and is routed as before: another route, a batch or
# token-id prompt, a body that is not a JSON object of the expected shape.
# Fleet.pick turns a key into a replica (see fleet.py); requests that share a key
# without being one conversation (examples before the question, a shared prompt
# preamble) are kept from piling up on one replica there.
#
# Routing by prefix makes it more predictable that a prompt prefix one key sent is
# already cached when another key of the same endpoint sends it (a faster first
# token). Where keys that must not learn about each other's prompts share an
# endpoint, vLLM's per-request `cache_salt` keeps their caches apart.

from __future__ import annotations

import hashlib
import json

# Characters from each end of a leading message (from the start of a prompt) the
# key covers, by default: about 500 tokens.
PREFIX_CHARS = 2048

_CHAT = "/v1/chat/completions"
_COMPLETIONS = "/v1/completions"


def _part(part: object) -> str:
    """A content part as the key sees it: its text, else the URL or data its typed
    field carries (`{"type": "image_url", "image_url": {"url": ...}}`)."""
    if not isinstance(part, dict):
        return ""
    if isinstance(part.get("text"), str):
        return part["text"]
    kind = part.get("type")
    payload = part.get(kind) if isinstance(kind, str) else None
    if isinstance(payload, dict):
        payload = payload.get("url") or payload.get("data")
    return payload if isinstance(payload, str) else ""


def _content(content: object) -> str:
    """A message's content as one string: the string, or its parts joined."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\x1f".join(_part(p) for p in content)
    return ""


def _ends(text: str, chars: int) -> str:
    """`text`'s first and last `chars` characters (all of it when that is shorter)."""
    return text if len(text) <= 2 * chars else f"{text[:chars]}\x1d{text[-chars:]}"


def _chat_head(messages: object, chars: int) -> str | None:
    if not isinstance(messages, list) or not messages:
        return None
    head = []
    for m in messages:
        if not isinstance(m, dict):
            return None
        head.append(f"{m.get('role')}\0{_ends(_content(m.get('content')), chars)}")
        if m.get("role") == "user":
            break
    return "\x1e".join(head)


def _prompt_head(prompt: object, chars: int) -> str | None:
    if isinstance(prompt, list) and len(prompt) == 1:
        prompt = prompt[0]
    return prompt[:chars] if isinstance(prompt, str) and prompt else None


def prefix_key(path: str, body: bytes, *, chars: int) -> str | None:
    """The routing key of a request to `path` with this JSON `body` (see the module
    comment), or None when it has none."""
    if path not in (_CHAT, _COMPLETIONS):
        return None
    # ponytail: a second parse of the body (metering parses it too); share one
    # parse if large bodies ever show up in the gateway's CPU.
    try:
        req = json.loads(body)
    except (ValueError, RecursionError):   # not JSON, or nested past the parser's depth
        return None
    if not isinstance(req, dict):
        return None
    head = (_chat_head(req.get("messages"), chars) if path == _CHAT
            else _prompt_head(req.get("prompt"), chars))
    if head is None:
        return None
    # surrogatepass: JSON may carry a lone surrogate (\ud800), which strict UTF-8 refuses
    return hashlib.sha256(head.encode("utf-8", "surrogatepass")).hexdigest()
