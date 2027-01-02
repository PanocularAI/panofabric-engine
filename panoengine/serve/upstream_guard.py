# Copyright (c) Panocular AI.
#
# ASGI middleware for a replica's vLLM server that sits behind the gateway:
#   python -m vllm.entrypoints.openai.api_server ... \
#       --middleware panoengine.serve.upstream_guard.UpstreamKeyGuard
# With VLLM_API_KEY set, every HTTP route and websocket requires
# `Authorization: Bearer <VLLM_API_KEY>` (the gateway's upstream key), not only
# the API prefixes vLLM checks itself: the server mounts other routes that serve
# the same generation, and its port may be reachable from outside. GET /health,
# GET /metrics and GET /version stay open: read-only, they generate nothing, and
# the gateway's health probe and the control plane's per-replica panels read
# them without the key. Without VLLM_API_KEY everything passes unchanged. A
# refused request never reaches the app.
#
# Switching the key: a gateway that replaces another can retire the old one's key at
# the replicas. `PUT /panoengine/upstream-key` with body `{"key": "<new key>"}`,
# authorized by the key the guard holds now, makes the new key the only one that
# passes from then on (204); the same key again changes nothing (204). A body that is
# not that (the key 32 to 512 visible ASCII characters, no spaces) gets 400, a wrong
# key the usual 401. The open `GET /panoengine/upstream-key` answers 200
# `{"switch": true}`: how a gateway learns a replica can switch. Without VLLM_API_KEY
# neither route exists (both reach the app). vLLM still checks its own API prefixes
# against the key it was launched with, so a request that passes the guard reaches
# the app with its bearer replaced by that launch key (open GETs are passed as they
# came).
#
# The key the guard holds is in memory, per process: a restarted server holds its
# launch key again. A switch reaches one API-server process, so a replica must run
# exactly one. `vllm serve` starts --api-server-count of them, which defaults to the
# --data-parallel-size: a replica behind the gateway sets neither above 1 (the
# `python -m vllm.entrypoints.openai.api_server` form above always runs one).
# Requests and websocket sessions admitted before a switch run until they end.
#
# Sharing weights: with the key, GET and HEAD under /panoengine/weights/ are answered
# here from the replica's copy of its model (the list of its files, then each file;
# weights.py WeightsShare), for a replica of the same fleet that starts: it fetches the
# model from a live one before the Hub (weights.py from_peers). Without the key they get
# the usual 401; without VLLM_API_KEY they reach the app like any other route.

from __future__ import annotations

import hmac
import json
import logging
import os
from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any

from panoengine.serve.weights import WeightsShare

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

logger = logging.getLogger(__name__)

SWITCH_PATH = "/panoengine/upstream-key"
_OPEN_GETS = frozenset({"/health", "/metrics", "/version"})
_DENIED = json.dumps({"error": "invalid or missing API key"}).encode()
_SWITCHABLE = json.dumps({"switch": True}).encode()
_BAD_SWITCH = json.dumps({"error": 'the body must be {"key": "<new key>"}, the key 32 to '
                                   '512 visible ASCII characters'}).encode()
_SWITCH_BODY_LIMIT = 2048
_POLICY_VIOLATION = 1008   # websocket close code


def usable_key(key: object) -> bool:
    """Whether `key` is one the guard switches to: 32 to 512 visible ASCII characters.
    No spaces: a server strips them from the end of a header value, so a key ending in
    one would never match again."""
    return (isinstance(key, str) and 32 <= len(key) <= 512
            and all("!" <= c <= "~" for c in key))


class UpstreamKeyGuard:
    """See the module comment. vLLM builds it as `UpstreamKeyGuard(app)`."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        key = os.environ.get("VLLM_API_KEY", "")
        # What vLLM checks (fixed at launch), and what the guard checks (switches).
        self._launch = f"Bearer {key}".encode() if key else b""
        self._expected = self._launch
        self._share = WeightsShare()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if not self._expected or scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
        elif scope["type"] == "http" and scope.get("path") == SWITCH_PATH \
                and scope.get("method") in ("GET", "PUT"):
            if scope["method"] == "GET":
                await _answer(send, 200, _SWITCHABLE)
            else:
                await self._switch(scope, receive, send)
        elif self._is_open(scope):
            await self.app(scope, receive, send)
        elif WeightsShare.wants(scope) and self._has_key(scope):
            await self._share(scope, receive, send)
        elif self._has_key(scope):
            headers = [(k, v) for k, v in scope.get("headers", ())
                       if k.lower() != b"authorization"]
            await self.app({**scope, "headers": [*headers, (b"authorization", self._launch)]},
                           receive, send)
        elif scope["type"] == "websocket":   # closing before accept refuses the handshake
            await send({"type": "websocket.close", "code": _POLICY_VIOLATION})
        else:
            await _answer(send, 401, _DENIED)

    async def _switch(self, scope: Scope, receive: Receive, send: Send) -> None:
        """PUT SWITCH_PATH (see the module comment)."""
        if not self._has_key(scope):   # before waiting for a body that may never come
            await _answer(send, 401, _DENIED)
            return
        body = b""
        while True:
            message = await receive()
            body += message.get("body", b"")
            if len(body) > _SWITCH_BODY_LIMIT or not message.get("more_body"):
                break
        try:
            key = json.loads(body).get("key") if len(body) <= _SWITCH_BODY_LIMIT else None
        except (ValueError, RecursionError, AttributeError):
            key = None
        # Again: a switch may have landed while the body was arriving.
        if not self._has_key(scope):
            await _answer(send, 401, _DENIED)
            return
        if not usable_key(key):
            await _answer(send, 400, _BAD_SWITCH)
            return
        expected = f"Bearer {key}".encode()
        if not hmac.compare_digest(expected, self._expected):
            self._expected = expected
            # A warning, so it shows without the server configuring this logger.
            logger.warning("upstream key switched: the previous key is refused from now on")
        await _answer(send, 204, b"")

    @staticmethod
    def _is_open(scope: Scope) -> bool:
        return (scope["type"] == "http" and scope.get("method") == "GET"
                and scope.get("path") in _OPEN_GETS)

    def _has_key(self, scope: Scope) -> bool:
        auth = next((v for k, v in scope.get("headers", ()) if k.lower() == b"authorization"),
                    b"")
        return hmac.compare_digest(auth, self._expected)


async def _answer(send: Send, status: int, body: bytes) -> None:
    """An HTTP answer with a JSON `body` (none for a 204)."""
    headers = ([(b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode())] if body else [])
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})
