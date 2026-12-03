# Copyright (c) Panocular AI.
#
# Who may call the gateway.
#
# Auth: every request must carry `Authorization: Bearer <key>` for a key the
# gateway knows. Keys are known by sha256 DIGEST only: the control plane seeds
# the set at launch (PANOFABRIC_GATEWAY_KEY_SET) and replaces it with
# PUT /gateway/keys whenever a key is created, revoked or expires, so revoking a
# key needs no restart and the raw key never reaches the serving host. The
# legacy plaintext `--api-keys` still work: they are hashed on the way in and
# kept apart from the pushed set, so a push never drops them. A gateway serves
# open (`auth: none` endpoints, local demos) only while it has never held a key
# and runs without `--auth-required`; once any key was loaded, revoking the last
# one leaves an empty set that rejects everything.
#
# Rate limits: a key pushed with `rpm_limit` N gets a token bucket of N requests
# a minute (a full minute's worth at once, then one every 60/N s); past it the
# request gets 429 + Retry-After without reaching a backend. GET /metrics reads
# take from the same bucket; a request then refused for capacity gives its
# request back. The bucket lives in THIS gateway, so a key used on three
# endpoints may make 3N a minute.

from __future__ import annotations

import hashlib
import hmac
import time
from collections.abc import Callable
from dataclasses import dataclass

from aiohttp import web

# The key id requests made with the admin token are authenticated as; its reads are
# not metered, and its chats (the playground) are metered under PLAYGROUND_KEY_ID.
ADMIN_KEY_ID = "_admin"
PLAYGROUND_KEY_ID = "_playground"
# Requests to an endpoint that serves open (no keys, auth not required).
OPEN_KEY_ID = ""


def key_digest(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode()).hexdigest()


@dataclass(frozen=True)
class KeyEntry:
    key_id: str
    expires_at: float | None = None  # Unix seconds; None never expires
    rpm_limit: int | None = None     # requests a minute here; None: no limit


def parse_key_set(body: object) -> tuple[str, dict[str, KeyEntry]]:
    """(set_hash, digest -> entry) from the control plane's key-set document:
    {"set_hash": str, "keys": [{"key_id", "sha256", "expires_at"?, "rpm_limit"?}]}.
    Raises ValueError on anything else, so a malformed push never clears the keys."""
    if not isinstance(body, dict) or not isinstance(body.get("keys"), list):
        raise ValueError('key set must be {"set_hash": ..., "keys": [...]}')
    keys: dict[str, KeyEntry] = {}
    for k in body["keys"]:
        if not isinstance(k, dict):
            raise ValueError("each key must be an object")
        digest, key_id = k.get("sha256"), k.get("key_id")
        if not isinstance(digest, str) or len(digest) != 64:
            raise ValueError("each key needs a 64-hex-char sha256")
        if not isinstance(key_id, str) or not key_id:
            raise ValueError("each key needs a key_id")
        expires = k.get("expires_at")
        if expires is not None and not isinstance(expires, (int, float)):
            raise ValueError("expires_at must be Unix seconds or null")
        rpm = k.get("rpm_limit")
        if rpm is not None and (type(rpm) is not int or rpm < 1):
            raise ValueError("rpm_limit must be a positive whole number or null")
        keys[digest.lower()] = KeyEntry(key_id, expires, rpm)
    return str(body.get("set_hash") or ""), keys


class KeyRateLimiter:
    """A token bucket per key: `rpm` requests at once, refilled at rpm/60 a second.
    A key whose limit changes starts a fresh, full bucket. Used only from the event
    loop, so no lock."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._buckets: dict[str, tuple[int, float, float]] = {}  # rpm, tokens, at

    def wait(self, key_id: str, rpm: int) -> float:
        """0.0 and a request is taken, or the seconds until `key_id` may send one."""
        now = self._clock()
        held_rpm, tokens, at = self._buckets.get(key_id, (rpm, float(rpm), now))
        if held_rpm != rpm:
            tokens = float(rpm)
        rate = rpm / 60.0
        tokens = min(float(rpm), tokens + (now - at) * rate)
        if tokens >= 1.0:
            self._buckets[key_id] = (rpm, tokens - 1.0, now)
            return 0.0
        self._buckets[key_id] = (rpm, tokens, now)
        return (1.0 - tokens) / rate

    def refund(self, key_id: str) -> None:
        """Give back the request wait() just took (it was refused before any
        work), never past a full bucket."""
        if (held := self._buckets.get(key_id)) is not None:
            rpm, tokens, at = held
            self._buckets[key_id] = (rpm, min(float(rpm), tokens + 1.0), at)


def upstream_key_middleware(api_key: str):
    """For a backend that sits behind this gateway but binds a public port (the
    splice's stage 0): /v1/* answers only the gateway's upstream key, the same
    contract vLLM replicas get from VLLM_API_KEY. /health stays open for readiness
    probes, and /admin/* keeps its own token. An empty key checks nothing."""

    @web.middleware
    async def check(request: web.Request, handler):
        if api_key and request.path.startswith("/v1/"):
            auth = request.headers.get("Authorization", "")
            if not hmac.compare_digest(auth.encode(), f"Bearer {api_key}".encode()):
                return web.json_response({"error": "invalid or missing API key"},
                                         status=401)
        return await handler(request)

    return check
