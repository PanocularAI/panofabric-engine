# Copyright (c) Panocular AI.
#
# POST /gateway/probe (admin token only): one chat completion, sent to every healthy
# target that is not draining as the gateway's own request: with the upstream key, and
# outside the usage meter, the latency window, admission and rate limits. The control
# plane checks its replicas with it (fixed prompts at temperature 0 with
# log-probabilities, compared with their first answers) without a client key of its own.
#
# The body is the chat request as sent to a backend (the gateway changes nothing in it),
# without `stream`: each reply is read whole. The answer is
#   {"replies": {<target>: {"status": <HTTP status, 0 if none>, "body": <its JSON>}
#                          or {"status": ..., "error": "<why there is no body>"}},
#    "small": {<target>: ...}}
# `small` holds the small model's replicas' replies in the same form (model routing,
# model_routing.py), and is there only with a small model: a reader that knows only
# `replies` still gets the endpoint's own model's, never another model's answers.
# A target that fails is one entry with an error, never a failed probe.

from __future__ import annotations

import asyncio
import json

import aiohttp
from aiohttp import web

MAX_PROBE_BODY = 64 * 1024
MAX_REPLY_BYTES = 1024 * 1024
# A probe asks for a short answer; a replica that takes longer is reported, not waited on.
PROBE_TIMEOUT_S = 120.0


async def probe_body(request: web.Request) -> dict:
    """The probe's chat request, read at the trust boundary; ValueError when it is
    too large, not a JSON object, or asks for a stream."""
    raw = await request.content.read(MAX_PROBE_BODY + 1)
    if len(raw) > MAX_PROBE_BODY:
        raise ValueError("probe body too large")
    try:
        body = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"probe body is not JSON: {exc}") from exc
    if not isinstance(body, dict):
        raise ValueError("probe body must be a JSON object")
    if body.get("stream"):
        raise ValueError("a probe is read whole: no stream")
    return body


async def probe_targets(http: aiohttp.ClientSession, targets: list[str], body: dict,
                        headers: dict[str, str]) -> dict[str, dict]:
    """Each target's reply to `body` on /v1/chat/completions, keyed by target."""

    async def one(target: str) -> dict:
        try:
            async with http.post(
                f"{target}/v1/chat/completions", json=body, headers=headers,
                timeout=aiohttp.ClientTimeout(total=PROBE_TIMEOUT_S),
            ) as resp:
                raw = await resp.content.read(MAX_REPLY_BYTES + 1)
                if len(raw) > MAX_REPLY_BYTES:
                    return {"status": resp.status, "error": "reply too large"}
                try:
                    return {"status": resp.status, "body": json.loads(raw)}
                except (ValueError, RecursionError):
                    return {"status": resp.status, "error": "reply is not JSON"}
        except (TimeoutError, aiohttp.ClientError) as exc:
            return {"status": 0, "error": type(exc).__name__}

    replies = await asyncio.gather(*(one(t) for t in targets))
    return dict(zip(targets, replies, strict=True))
