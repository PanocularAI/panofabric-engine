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
#   /v1/messages          the same, with the top-level `system` (a string or text
#                         blocks) as a leading system message; an image block
#                         counts by its `source`'s data or URL.
#   /v1/responses         the same over `instructions` (as a leading system
#                         message) and `input` up to and including its first user
#                         item; a string `input` is one user message, so a first
#                         turn sent as a string shares the key of the later turns
#                         that resend it as a list. A request naming a
#                         `previous_response_id` never gets here: the replicas keep
#                         no responses, so the gateway refuses it (app.py). Known
#                         limit: vLLM's `previous_input_messages` (harmony-format
#                         models) carries earlier turns outside `input`, so each
#                         turn sent that way gets a key of its own.
#   /v1/completions       the prompt's first `chars` characters (one string prompt
#                         only): a prompt that grows by appending keeps its key.
# A chat or Responses request that carries a non-empty string `prompt_cache_key` is
# keyed by that value combined with its opening (a digest, in a namespace of its own),
# or by the value alone when the body has no opening. A value per conversation
# separates conversations that open alike: clients that open every conversation with
# the same context message (project instructions, the environment) send one, and the
# content rule alone would give all of their conversations one key. A value shared by
# a user's or an app's conversations leaves the ones that open differently apart;
# those that open alike share a key, which the rules in fleet.py keep from piling up
# on one replica. Known limit: a turn sent with `previous_input_messages` opens
# differently each time (above), so a per-conversation value does not join its turns.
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

# Characters from each end of a leading message (from the start of a prompt) the
# key covers, by default: about 500 tokens.
PREFIX_CHARS = 2048

_CHAT = "/v1/chat/completions"
_COMPLETIONS = "/v1/completions"
_MESSAGES = "/v1/messages"
_RESPONSES = "/v1/responses"
# What a key from `prompt_cache_key` starts with: a content key is a bare digest.
_CACHE_KEY = "cache-key:"


def _part(part: object) -> str:
    """A content part as the key sees it: its text, else the URL or data it carries,
    in chat's typed field (`{"type": "image_url", "image_url": {"url": ...}}`), a
    Messages block's `source` (`{"type": "image", "source": {"data": ...}}`) or a
    Responses part's `image_url` string (`{"type": "input_image", "image_url": ...}`)."""
    if not isinstance(part, dict):
        return ""
    if isinstance(part.get("text"), str):
        return part["text"]
    kind = part.get("type")
    payload = ((part.get(kind) if isinstance(kind, str) else None)
               or part.get("source") or part.get("image_url"))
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


def _led_head(system: object, messages: object, chars: int) -> str | None:
    """_chat_head of `messages` behind `system` (absent when None) as a system message."""
    if not isinstance(messages, list) or not messages:
        return None
    lead = [] if system is None else [{"role": "system", "content": system}]
    return _chat_head([*lead, *messages], chars)


def _responses_head(req: dict, chars: int) -> str | None:
    items = req.get("input")
    if isinstance(items, str) and items:
        items = [{"role": "user", "content": items}]
    return _led_head(req.get("instructions"), items, chars)


def _prompt_head(prompt: object, chars: int) -> str | None:
    if isinstance(prompt, list) and len(prompt) == 1:
        prompt = prompt[0]
    return prompt[:chars] if isinstance(prompt, str) and prompt else None


def prefix_key(path: str, req: object, *, chars: int) -> str | None:
    """The routing key of a request to `path` whose parsed JSON body is `req` (see
    the module comment), or None when it has none."""
    if not isinstance(req, dict):
        return None
    if path == _CHAT:
        head = _chat_head(req.get("messages"), chars)
    elif path == _MESSAGES:
        head = _led_head(req.get("system"), req.get("messages"), chars)
    elif path == _RESPONSES:
        head = _responses_head(req, chars)
    elif path == _COMPLETIONS:
        head = _prompt_head(req.get("prompt"), chars)
    else:
        return None
    cache_key = req.get("prompt_cache_key")
    if path in (_CHAT, _RESPONSES) and isinstance(cache_key, str) and cache_key:
        named = _digest(cache_key)  # fixed width, so `named + head` reads one way only
        return _CACHE_KEY + (named if head is None else _digest(named + head))
    return None if head is None else _digest(head)


def _digest(text: str) -> str:
    # surrogatepass: JSON may carry a lone surrogate (\ud800), which strict UTF-8 refuses
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()
