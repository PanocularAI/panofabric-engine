# Copyright (c) Panocular AI.
#
# Prefix-aware routing's key: requests that share a prompt prefix should reach the
# same replica, so the backend's prefix cache (vLLM's automatic prefix caching)
# holds that prefix once and hits. The key is a digest of the head of a request:
#   /v1/chat/completions  every message up to and including the first user one
#                         (the system prompt and the question that opens a
#                         conversation), each cut to its first `chars` characters
#                         (text parts only for a multimodal message). Every later
#                         turn of a conversation shares the key, and conversations
#                         that share only a long system prompt still differ by
#                         their first question.
#   /v1/completions       the prompt's first `chars` characters (one string
#                         prompt only).
# Anything else has no key and is routed as before: another route, a batch or
# token-id prompt, a body that is not a JSON object of the expected shape.
# Fleet.pick turns a key into a replica (see fleet.py).

from __future__ import annotations

import hashlib
import json

# Characters of each leading message (or of a prompt) the key covers, by default:
# about 500 tokens.
PREFIX_CHARS = 2048

_CHAT = "/v1/chat/completions"
_COMPLETIONS = "/v1/completions"


def _text(content: object) -> str:
    """A message's text: its content string, or its text parts joined."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p["text"] for p in content
                       if isinstance(p, dict) and isinstance(p.get("text"), str))
    return ""


def _chat_head(messages: object, chars: int) -> str | None:
    if not isinstance(messages, list) or not messages:
        return None
    head = []
    for m in messages:
        if not isinstance(m, dict):
            return None
        head.append(f"{m.get('role')}\0{_text(m.get('content'))[:chars]}")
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
