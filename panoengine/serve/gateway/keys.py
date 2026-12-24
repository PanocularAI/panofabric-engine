# Copyright (c) Panocular AI.
#
# Who may call the gateway.
#
# Auth: every request must carry a key the gateway knows, as `Authorization: Bearer
# <key>` or, as clients of the Anthropic API send it, as `x-api-key: <key>`. The admin
# token is a bearer only. Keys are known by sha256 DIGEST only: the control plane seeds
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
#
# Tokens: a key pushed with `tpm_limit` N may use N tokens a minute (prompt, cached
# prompt tokens included, plus completion, as metered: metering.py). A request's tokens
# are known once it is over, so a key may start requests while it has tokens left, and
# may overdraw: what is in progress is never cut, and the key then gets 429 +
# Retry-After until what it overdrew is refilled. A burst sent before any of it is
# answered is therefore let in whole; `inflight_limit` bounds it. An answer that ends
# before it reported its usage (its client left, say) counts an ESTIMATE: a token for
# every 4 bytes of text in the request (inline media left out) and in what was sent. Only
# the routes that run the model (routes.scheduled) are held to the limit.
#
# At once: a key pushed with `inflight_limit` N may have N requests in progress here, a
# request being one from its headers to its answer's end; one more gets 429. Like the
# rate limit, both count in THIS gateway only. What a key without limits may take of a
# full endpoint is in app.py (fair shares).
#
# Blocked keys: a key pushed with `"blocked": "<reason>"` gets 402 on every
# request, before its rate limit is consulted, and never reaches a backend. The
# reasons "budget" (its workspace is over its budget) and "member-limit" (whoever made
# it is over theirs) answer `budget_exceeded`; a reason this gateway does not know
# still blocks the key (`key_blocked`), so a newer control plane's reasons fail
# closed instead of refusing the whole set. It stays a known key: the next push without the mark lifts the block.
#
# Tiers: a key pushed with `"tier": "fast"` or `"flex"` (absent: standard) is
# scheduled ahead of or behind standard keys where the gateway sets priorities, and
# pays its tier's multiple of the prices (rewrite.py, cost.py).
#
# Model lists: a key pushed with `"models": [...]` (1 to 32 different served names) may
# use only those this endpoint serves: its requests for any other model get 403 from the
# gateway, its GET /v1/models lists only those, and its GET /metrics gets 403 too
# (app.py). Absent: every model.
#
# Networks: a key pushed with `"networks": ["203.0.113.0/24", ...]` (1 to 32 addresses or
# ranges) is taken only from a client whose address is in one of them; any other gets 403.
# The address is the connection's own: no header a client sends is asked. Where that is
# not the client's (behind a tether, whose agent connects from this machine), the key is
# refused, never let through. A request that came through a name on another gateway comes
# from that gateway, which checked the client: it shows a PASS_HEADER that only the control
# plane could have given it (names.py), made from this gateway's admin token (names_pass).

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import re
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

from aiohttp import web

from panoengine.serve.gateway.rewrite import TIERS

Network = ipaddress.IPv4Network | ipaddress.IPv6Network
PASS_HEADER = "X-PanoFabric-Pass"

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
    blocked: str | None = None       # why it is refused with 402; None: not blocked
    tier: str | None = None          # "fast" or "flex"; None: standard
    models: tuple[str, ...] | None = None  # the served names it may use; None: any
    inflight_limit: int | None = None  # requests in progress here at once; None: no limit
    tpm_limit: int | None = None     # tokens a minute here; None: no limit
    outside: bool = False            # an outside provider may answer it (names.py)
    networks: tuple[Network, ...] | None = None  # where it may be used from; None: anywhere


# A key's model list: how many served names, and how long each may be.
_MAX_MODELS = 32
_MAX_MODEL_NAME = 256


def _model_list(models: object) -> bool:
    """Whether a key's `models` is 1 to _MAX_MODELS different non-empty strings of at
    most _MAX_MODEL_NAME characters (checked for strings before any is hashed)."""
    return (type(models) is list and 1 <= len(models) <= _MAX_MODELS
            and all(type(m) is str and 0 < len(m) <= _MAX_MODEL_NAME for m in models)
            and len(set(models)) == len(models))


_MAX_NETWORKS = 32


def _networks(doc: object) -> tuple[Network, ...]:
    """A key's `networks`, parsed; ValueError for anything but 1 to _MAX_NETWORKS addresses
    or ranges."""
    if type(doc) is not list or not 1 <= len(doc) <= _MAX_NETWORKS \
            or not all(type(n) is str for n in doc):
        raise ValueError(f"networks must be a list of 1 to {_MAX_NETWORKS} addresses or ranges")
    return tuple(ipaddress.ip_network(n) for n in doc)   # a ValueError says which


def from_networks(networks: tuple[Network, ...], address: str | None) -> bool:
    """Whether a connection from `address` is in one of `networks`. An IPv4 client on an
    IPv6 socket counts as the IPv4 address it is."""
    try:
        ip = ipaddress.ip_address((address or "").partition("%")[0])
    except ValueError:
        return False   # no address (a unix socket): not known, so not let through
    ip = getattr(ip, "ipv4_mapped", None) or ip
    return any(ip in n for n in networks)


def names_pass(admin_token: str) -> str:
    """What another gateway shows this one (PASS_HEADER) with a request whose client it
    checked. The control plane, which knows both tokens, gives it out with the names."""
    return hmac.new(admin_token.encode(), b"names-pass", hashlib.sha256).hexdigest()


def parse_key_set(body: object) -> tuple[str, dict[str, KeyEntry]]:
    """(set_hash, digest -> entry) from the control plane's key-set document:
    {"set_hash": str,
     "keys": [{"key_id", "sha256", "expires_at"?, "rpm_limit"?, "blocked"?, "tier"?,
               "models"?, "inflight_limit"?, "tpm_limit"?, "outside"?, "networks"?}]}.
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
        for limit in ("rpm_limit", "inflight_limit", "tpm_limit"):
            n = k.get(limit)
            if n is not None and (type(n) is not int or n < 1):
                raise ValueError(f"{limit} must be a positive whole number or null")
        blocked = k.get("blocked")
        if blocked is not None and not isinstance(blocked, str):
            raise ValueError('blocked must be a reason (a string, such as "budget") or null')
        tier = k.get("tier")
        if tier is not None and tier not in TIERS:
            raise ValueError(f"tier must be {' or '.join(TIERS)} or null, not {tier!r}")
        models = k.get("models")
        if "models" in k and not _model_list(models):
            raise ValueError(f"models must be a list of 1 to {_MAX_MODELS} different served "
                             f"names of 1 to {_MAX_MODEL_NAME} characters")
        keys[digest.lower()] = KeyEntry(key_id, expires, k.get("rpm_limit"), blocked, tier,
                                        tuple(models) if "models" in k else None,
                                        k.get("inflight_limit"), k.get("tpm_limit"),
                                        k.get("outside") is True,
                                        _networks(k["networks"]) if "networks" in k else None)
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


# About how many bytes of text make a token.
_TOKEN_BYTES = 4
# The text in a stream's events, by the members the served APIs send it in: a string, up
# to the quote that ends it.
_ANSWER_TEXT = re.compile(rb'"(?:content|text|delta|thinking|reasoning|reasoning_content'
                          rb'|partial_json|arguments)":"((?:[^"\\]|\\.)+)"')


def prompt_text(req: object) -> int:
    """The bytes of text in a request (its body, parsed), about: inline media (a data
    URL, or base64 in a `data` member) left out, and a token id as long as its token."""
    size, rest = 0, [req]
    while rest:
        part = rest.pop()
        if isinstance(part, dict):
            rest += [v for k, v in part.items() if k != "data" or not isinstance(v, str)]
        elif isinstance(part, list):
            rest += part
        elif isinstance(part, str):
            if not part.startswith("data:"):
                size += len(part.encode(errors="surrogatepass"))
        elif type(part) is int:
            size += _TOKEN_BYTES
    return size


def answer_text(events: bytes) -> int:
    """The bytes of text in a piece of an answer's event stream, about."""
    return sum(map(len, _ANSWER_TEXT.findall(events)))


class KeyTokenLimiter:
    """A bucket of tokens per key: a minute's worth at once, refilled at tpm/60 a second,
    emptied by what the key used (below zero, when a request used more than was left).
    A key whose limit changes starts a fresh, full bucket. Used only from the event
    loop, so no lock."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        # tpm, tokens left, when, and what the key had used by then
        self._buckets: dict[str, tuple[int, float, float, int]] = {}
        self._estimated: Counter[str] = Counter()   # the tokens no usage reported

    def estimate(self, key_id: str, asked: int, sent: int) -> None:
        """An answer of `key_id` ended without its usage: `asked` and `sent` bytes of text
        count against its limit (see the module comment)."""
        self._estimated[key_id] += (asked + sent) // _TOKEN_BYTES

    def wait(self, key_id: str, tpm: int | None, used: int) -> float:
        """0.0 when `key_id`, whose answers reported `used` tokens since this gateway
        started, may start a request, else the seconds until it may."""
        used += self._estimated[key_id]
        if tpm is None:   # what it uses meanwhile must not count once it has a limit
            self._buckets.pop(key_id, None)
            return 0.0
        now, rate = self._clock(), tpm / 60.0
        held_tpm, left, at, seen = self._buckets.get(key_id, (tpm, float(tpm), now, used))
        if held_tpm != tpm:
            left, seen = float(tpm), used
        left = min(float(tpm), left + (now - at) * rate - (used - seen))
        self._buckets[key_id] = (tpm, left, now, used)
        return 0.0 if left >= 1.0 else (1.0 - left) / rate


class KeyRing:
    """The keys one gateway accepts (see the module comment): the pushed set by
    digest, the legacy plaintext keys apart from it, and the admin token."""

    def __init__(self, *, api_keys: list[str], key_set: dict | None,
                 auth_required: bool, admin_token: str) -> None:
        # Legacy plaintext keys live apart from the pushed set: no push replaces them.
        self.legacy_keys: dict[str, KeyEntry] = {
            key_digest(k): KeyEntry("legacy") for k in api_keys}
        self.keys: dict[str, KeyEntry] = {}
        self.set_hash = ""
        if key_set is not None:
            self.set_hash, self.keys = parse_key_set(key_set)
        # Sticky: once any key was loaded, revoking the last one must not open
        # the endpoint to everyone (see replace).
        self.auth_required = auth_required or bool(self.keys or self.legacy_keys)
        self.admin_token = admin_token

    def replace(self, body: object) -> None:
        """A pushed key-set document in place of the current set; a malformed one
        raises ValueError and changes nothing."""
        self.set_hash, self.keys = parse_key_set(body)
        self.auth_required = self.auth_required or bool(self.keys)

    def is_admin(self, request: web.Request) -> bool:
        auth = request.headers.get("Authorization", "")
        return bool(self.admin_token) and hmac.compare_digest(
            auth.encode(), f"Bearer {self.admin_token}".encode())

    def entry_for(self, request: web.Request) -> KeyEntry | None:
        """The key a request is served under, or None to reject it. The admin token
        and an open endpoint's callers are served as pseudo-keys with no limit."""
        if self.is_admin(request):
            return KeyEntry(ADMIN_KEY_ID)
        if not self.auth_required:
            return KeyEntry(OPEN_KEY_ID)
        key = client_key(request)
        if not key:
            return None
        digest = key_digest(key)
        entry = self.keys.get(digest) or self.legacy_keys.get(digest)
        if entry is None:
            return None
        if entry.expires_at is not None and entry.expires_at <= time.time():
            return None
        return entry


def client_key(request: web.Request) -> str:
    """The key a client sent: its bearer, else its `x-api-key` header (what clients of the
    Anthropic API send by default); empty for none. With both, the bearer counts. Neither
    header reaches a backend that has an upstream key (routes.CLIENT_HEADERS)."""
    scheme, _, bearer = request.headers.get("Authorization", "").partition(" ")
    return bearer if scheme == "Bearer" and bearer else request.headers.get("X-Api-Key", "")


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
