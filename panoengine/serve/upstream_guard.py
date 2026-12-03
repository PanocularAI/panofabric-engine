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

from __future__ import annotations

import hmac
import json
import os
from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

_OPEN_GETS = frozenset({"/health", "/metrics", "/version"})
_DENIED = json.dumps({"error": "invalid or missing API key"}).encode()
_POLICY_VIOLATION = 1008   # websocket close code


class UpstreamKeyGuard:
    """See the module comment. vLLM builds it as `UpstreamKeyGuard(app)`."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        key = os.environ.get("VLLM_API_KEY", "")
        self._expected = f"Bearer {key}".encode() if key else b""

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (not self._expected or scope["type"] not in ("http", "websocket")
                or self._is_open(scope) or self._has_key(scope)):
            await self.app(scope, receive, send)
            return
        if scope["type"] == "websocket":   # closing before accept refuses the handshake
            await send({"type": "websocket.close", "code": _POLICY_VIOLATION})
            return
        await send({"type": "http.response.start", "status": 401,
                    "headers": [(b"content-type", b"application/json"),
                                (b"content-length", str(len(_DENIED)).encode())]})
        await send({"type": "http.response.body", "body": _DENIED})

    @staticmethod
    def _is_open(scope: Scope) -> bool:
        return (scope["type"] == "http" and scope.get("method") == "GET"
                and scope.get("path") in _OPEN_GETS)

    def _has_key(self, scope: Scope) -> bool:
        auth = next((v for k, v in scope.get("headers", ()) if k.lower() == b"authorization"),
                    b"")
        return hmac.compare_digest(auth, self._expected)
