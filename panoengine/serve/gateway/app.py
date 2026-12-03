# Copyright (c) Panocular AI.
#
# Distributed-inference gateway: an OpenAI-compatible reverse proxy in
# front of a set of vLLM replica islands. One public port; requests
# are routed to the healthy target with the fewest in-flight requests
# (least-loaded — decode time varies wildly with sequence length, so
# round-robin skews badly). Streaming responses pass through chunk-by-chunk.
# This module is the aiohttp app: auth (keys.py), then rate limits, admission,
# forwarding with retries, and the admin routes.
#
# With `--upstream-key` the backends are dialed with THAT bearer instead of the
# client's (the control plane starts them with VLLM_API_KEY set to it), so a
# replica whose port is publicly reachable — as it is on any cloud launch —
# cannot be used to skip the key check. Health: each target's /health is
# polled in the background, over a connection pool of its own (so probes never
# wait behind live requests); unhealthy targets are skipped (and everything is
# eligible again if every target looks down, so a cold-starting deployment
# still converges instead of 503ing forever). A target that failed 3 probes in a
# row loses the requests that have heard nothing from it for 15 s (each gets a
# 502); a request whose backend sends nothing at all for --read-timeout-s (env
# PANOFABRIC_GATEWAYREAD_TIMEOUT_S, default 1800 s: a non-streaming answer comes
# only once the whole generation is done) gets a 504. GET /health is the public
# liveness probe (healthy-target count only); GET /gateway/health has the per-target
# detail, including backend addresses, so it takes the admin token.
#
# Usage: every forwarded request is metered per (key, served model) — see
# metering.py — and the control plane pulls the counters from GET /gateway/usage.
# The admin token (the control plane's own credential) may also call /v1/*: its
# GETs (the dashboard's model/metrics panels) are not metered, and anything else
# it sends is the dashboard / CLI playground, metered under `_playground`.
#
# Request ids: every /v1/* answer carries `X-Request-Id`, the client's own when it
# sent a usable one (<= 128 visible ASCII characters), else a fresh one. The backend
# gets that id (a client's with a random suffix, as vLLM uses it as its engine
# request id), so a support report leads to the backend's logs.
#
# Routing on a fleet: a request carrying `X-Session-ID` goes to the same replica
# while that replica stays healthy and has room (rendezvous hashing over the
# routable targets, so a fleet change moves only the sessions of the replica that
# left); others go to the least-loaded one, taking turns when equally loaded. A
# connect error, or a 502/503 before any byte reached the client, is retried on
# another target, at most twice. With `--max-inflight-per-target N` (or env
# PANOFABRIC_GATEWAY_MAX_INFLIGHT) a request that finds every replica at N
# in-flight gets 429 + Retry-After instead of queueing without bound (admin
# READS are exempt, so the dashboard still sees a saturated fleet; playground
# chats are not). `POST /gateway/targets` may name targets to DRAIN: they take no
# new requests and are dropped once their in-flight count reaches 0, or after
# 120 s (what is still in flight then is ended, as it is for a target a push
# leaves out). GET /metrics is the fleet's (see fleet_metrics.py).

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import math
import secrets
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass

import aiohttp
from aiohttp import web

from panoengine.serve.gateway.fleet_metrics import merge_metrics, monotonic_only
from panoengine.serve.gateway.keys import (
    ADMIN_KEY_ID,
    OPEN_KEY_ID,
    PLAYGROUND_KEY_ID,
    KeyEntry,
    KeyRateLimiter,
    key_digest,
    parse_key_set,
)
from panoengine.serve.metering import (
    Counts,
    SseUsageFilter,
    UsageMeter,
    ask_for_stream_usage,
    usage_from_json,
)

logger = logging.getLogger(__name__)

_HOP_HEADERS = {"host", "content-length", "transfer-encoding", "connection",
                "keep-alive", "te", "upgrade", "proxy-authorization"}

# A backend may be silent for as long as a generation takes (vLLM, and the splice's
# stage 0, send a non-streaming answer only once the whole generation is done), so
# the read timeout (between two bytes from the backend) is generous. A backend
# that is wedged fails its health probes sooner: once it failed this many in a
# row, each probe it fails ends the requests that have had no byte from it for
# _STALLED_S (a stream still flowing is left alone: its replica may just be busy).
READ_TIMEOUT_S = 1800.0
_DEAD_AFTER_PROBES = 3
_STALLED_S = 15.0
PROBE_TIMEOUT_S = 4.0

# Bumped when the control plane can rely on a new admin route. 2 = digest keys
# (PUT /gateway/keys), usage counters (GET /gateway/usage), admin-only health.
# 3 = draining targets, fleet /metrics, retries, sticky sessions, admission.
# 4 = per-key rpm_limit, X-Request-Id on every /v1/* answer, `_playground` metering.
GATEWAY_VERSION = 4

# Fleet routing (see the module comment).
SESSION_HEADER = "X-Session-ID"
_MAX_RETRIES = 2
_RETRY_STATUSES = frozenset({502, 503})
# Only these failures provably never reached a backend's model: retrying a read
# timeout or a dropped connection could run a completion twice.
_CONNECT_ERRORS = (aiohttp.ClientConnectorError, aiohttp.ConnectionTimeoutError)
_DRAIN_S = 120.0
_RETRY_AFTER_S = 1
_SCRAPE_TIMEOUT_S = 2.0
# How much of a failed answer (a 502/503 body) is kept for the client, and how
# long reading it may take.
_FAILED_BODY_LIMIT = 64 * 1024
_FAILED_BODY_S = 2.0

REQUEST_ID_HEADER = "X-Request-Id"
_MAX_REQUEST_ID = 128

# How much of a non-streaming response is kept to read its usage record: a
# completion's JSON is far smaller; a bigger body (a huge embeddings batch) is
# passed through unmetered rather than held in memory.
_TEE_LIMIT = 8 * 1024 * 1024


def _rendezvous(session: str, target: str) -> bytes:
    """A session's score for a target (highest random weight hashing): the
    session sticks to its top-scoring target, and when targets come or go only
    the sessions whose winner changed move."""
    return hashlib.sha256(f"{session}\0{target}".encode()).digest()


def request_ids(request: web.Request) -> tuple[str, str]:
    """(the id the answer carries, the id the backend gets). The client's own
    X-Request-Id when it is usable, else a fresh one. vLLM takes the header as its
    engine request id, so a client's id reaches the backend with a random suffix:
    two clients sending the same id at once must not collide there."""
    given = request.headers.get(REQUEST_ID_HEADER, "")
    if 0 < len(given) <= _MAX_REQUEST_ID and given.isascii() and given.isprintable() \
            and " " not in given:
        return given, f"{given}-{secrets.token_hex(4)}"
    fresh = secrets.token_hex(16)
    return fresh, fresh


def _uncapped_session() -> aiohttp.ClientSession:
    return aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0))


async def _read_up_to(content: aiohttp.StreamReader, limit: int,
                      timeout_s: float) -> bytes:
    """Up to `limit` bytes of a body: whatever arrived within `timeout_s`."""
    kept = bytearray()
    try:
        async with asyncio.timeout(timeout_s):
            while len(kept) < limit and (chunk := await content.read(limit - len(kept))):
                kept += chunk
    except TimeoutError:
        pass
    return bytes(kept)


@dataclass(eq=False)
class _InFlight:
    """One request in flight to a target: the deadline that ends it early (see
    Gateway._end_requests), and when its backend last sent it a byte."""

    deadline: asyncio.Timeout
    last_byte: float


@dataclass(frozen=True)
class _Upstream:
    """What one client request sends to whichever target serves it."""

    headers: dict[str, str]
    body: bytes
    counts: Counts | None   # None when the request is not metered
    strip_usage: bool


@dataclass(frozen=True)
class _Failed:
    """A target's answer before any byte reached the client, kept in case no other
    target can take the request."""

    status: int
    headers: dict[str, str]
    body: bytes

    def response(self) -> web.Response:
        return web.Response(status=self.status, headers=self.headers, body=self.body)


class Gateway:
    """Routing/health/auth/metering state for one deployment. Counters are mutated
    only from the single aiohttp event loop (no awaits between read and write), so
    no locks."""

    def __init__(self, targets: list[str], *, api_keys: list[str] | None = None,
                 key_set: dict | None = None, auth_required: bool = False,
                 admin_token: str = "", upstream_key: str = "",
                 served_name: str = "", health_interval_s: float = 5.0,
                 max_inflight: int = 0, drain_s: float = _DRAIN_S,
                 read_timeout_s: float = READ_TIMEOUT_S,
                 clock: Callable[[], float] = time.monotonic):
        if not targets:
            raise ValueError("gateway needs at least one target")
        if read_timeout_s <= 0:
            raise ValueError("read timeout must be positive")
        # Legacy plaintext keys live apart from the pushed set: no push replaces them.
        self.legacy_keys: dict[str, KeyEntry] = {
            key_digest(k): KeyEntry("legacy") for k in (api_keys or [])}
        self.keys: dict[str, KeyEntry] = {}
        self.key_set_hash = ""
        if key_set is not None:
            self.key_set_hash, self.keys = parse_key_set(key_set)
        # Sticky: once any key was loaded, revoking the last one must not open
        # the endpoint to everyone (see handle_keys).
        self.auth_required = auth_required or bool(self.keys or self.legacy_keys)
        self.admin_token = admin_token
        # Keys replica labels: see replica_label.
        self._label_key = admin_token.encode() or secrets.token_bytes(32)
        self.upstream_key = upstream_key
        self.served_name = served_name or "default"
        self.health_interval_s = health_interval_s
        self.meter = UsageMeter()
        self.rate = KeyRateLimiter(clock)
        self.num_requests = 0
        self.num_rejected = 0
        self.num_retries = 0
        self.num_overloaded = 0
        self.num_rate_limited = 0
        # Admission: requests in flight per target before the gateway answers
        # 429 instead of forwarding (0 = no cap).
        self.max_inflight = max(0, max_inflight)
        self.drain_s = drain_s
        self.read_timeout_s = read_timeout_s
        self._clock = clock   # monotonic seconds: drain deadlines, last bytes
        # Proxying, and probes + scrapes: separate pools (see _http).
        self._session: aiohttp.ClientSession | None = None
        self._probe_session: aiohttp.ClientSession | None = None
        self.targets: list[str] = []
        # Every known target, routable or draining: in-flight count, health.
        self.inflight: dict[str, int] = {}
        self.healthy: dict[str, bool] = {}
        # Draining target -> when it is dropped whatever is still in flight.
        self.draining: dict[str, float] = {}
        self._turn = 0   # rotates picks among equally loaded targets
        # Requests in flight per target, and its failed health probes in a row.
        self._requests: dict[str, set[_InFlight]] = {}
        self._misses: dict[str, int] = {}
        # Each replica's last good /metrics text (see handle_metrics).
        self._last_metrics: dict[str, str] = {}
        self.retarget(targets)

    def retarget(self, targets: list[str],
                 draining: tuple[str, ...] | list[str] = ()) -> None:
        """Atomically replace the backend set — the control plane pushes the
        REAL island addresses here once they're provisioned (plan-time
        targets are loopback placeholders on cloud launches) and re-points
        after a recovery moves an island to a new node. State for kept
        targets survives; new ones start unproven (health loop promotes).

        A known target named in `draining` takes no new requests and is
        dropped once its in-flight count reaches 0, or after drain_s. The
        gateway owns a drain from then on: a later push that leaves it out does
        not cut it short (pushes come from every fleet change, and one may land
        mid-drain), and only listing it in `targets` again brings it back. Any
        other target left out is dropped at once."""
        clean = [t.rstrip("/") for t in targets]
        if not clean:
            raise ValueError("gateway needs at least one target")
        drain = {d.rstrip("/") for d in draining} - set(clean)
        deadline = self._clock() + self.drain_s
        self.draining = {
            t: self.draining.get(t, deadline)
            for t in [*self.draining, *drain]
            if t not in clean and t in self.inflight
        }
        known = [*clean, *self.draining]
        gone = [t for t in self.inflight if t not in known]
        self.inflight = {t: self.inflight.get(t, 0) for t in known}
        self.healthy = {t: self.healthy.get(t, False) for t in known}
        self.targets = clean
        for t in gone:
            self._forget(t)
        self._finish_drains()

    def _finish_drains(self) -> None:
        """Drop every draining target that has nothing in flight or ran out of time."""
        now = self._clock()
        for t, deadline in list(self.draining.items()):
            if self.inflight.get(t, 0) and now < deadline:
                continue
            del self.draining[t]
            self.inflight.pop(t, None)
            self.healthy.pop(t, None)
            self._forget(t)
            logger.info("target %s drained", t)

    def _forget(self, target: str) -> None:
        """What is left of a dropped target: its requests can only hang now."""
        self._misses.pop(target, None)
        self._end_requests(target, silent_s=0.0)

    def replica_label(self, target: str) -> str:
        """A target's `replica` label in the fleet's metrics and in client-facing
        errors: its own (a scale-down that shifts the target list must not hand
        one replica's series to another), and keyed with this gateway's secret, so
        it gives a key holder nothing to recover the backend address from."""
        return hmac.new(self._label_key, target.encode(), hashlib.sha256).hexdigest()[:8]

    def _http(self) -> aiohttp.ClientSession:
        """The proxy's long-lived session (keep-alive to the backends; a
        per-request session costs a TCP handshake per request). No cap on its
        connections: admission (max_inflight) is the cap, and a pool limit would
        queue requests behind each other, and anything sharing it behind them."""
        if self._session is None or self._session.closed:
            self._session = _uncapped_session()
        return self._session

    def probe_http(self) -> aiohttp.ClientSession:
        """Health probes' and metrics scrapes' own session, so a busy fleet's
        requests never hold them up."""
        if self._probe_session is None or self._probe_session.closed:
            self._probe_session = _uncapped_session()
        return self._probe_session

    async def close(self) -> None:
        for s in (self._session, self._probe_session):
            if s is not None and not s.closed:
                await s.close()

    # ---------------------------- routing ---------------------------- #

    def pick(self, session: str | None = None, *, exclude: frozenset[str] = frozenset(),
             cap: int = 0) -> str | None:
        """The target for a request: among the healthy routable targets not in
        `exclude` (all of them if none is healthy — cold start, or every target
        flapped — so we forward and let the real error surface instead of
        synthesizing 503s), the ones under `cap` in-flight (0 = no cap); of
        those, a session's rendezvous-hash winner, else the least-loaded, taking
        turns among equally loaded ones (an idle fleet would otherwise send
        every request to its first replica). None when nothing is left to try
        or every candidate is full."""
        room = self._room(exclude, cap)
        if not room:
            return None
        if session:
            return max(room, key=lambda t: _rendezvous(session, t))
        low = min(self.inflight[t] for t in room)
        ties = [t for t in room if self.inflight[t] == low]
        self._turn += 1
        return ties[self._turn % len(ties)]

    def _room(self, exclude: frozenset[str], cap: int) -> list[str]:
        """The targets pick() chooses from (see there); no side effects."""
        pool = [t for t in self.targets if t not in exclude]
        pool = [t for t in pool if self.healthy[t]] or pool
        return [t for t in pool if not cap or self.inflight[t] < cap]

    # ------------------------------ auth ----------------------------- #

    def _is_admin(self, request: web.Request) -> bool:
        auth = request.headers.get("Authorization", "")
        return bool(self.admin_token) and hmac.compare_digest(
            auth.encode(), f"Bearer {self.admin_token}".encode())

    def entry_for(self, request: web.Request) -> KeyEntry | None:
        """The key a request is served under, or None to reject it. The admin token
        and an open endpoint's callers are served as pseudo-keys with no limit."""
        if self._is_admin(request):
            return KeyEntry(ADMIN_KEY_ID)
        if not self.auth_required:
            return KeyEntry(OPEN_KEY_ID)
        auth = request.headers.get("Authorization", "")
        if not auth.startswith("Bearer ") or len(auth) == len("Bearer "):
            return None
        digest = key_digest(auth[len("Bearer "):])
        entry = self.keys.get(digest) or self.legacy_keys.get(digest)
        if entry is None:
            return None
        if entry.expires_at is not None and entry.expires_at <= time.time():
            return None
        return entry

    def _rate_limited(self, entry: KeyEntry) -> web.Response | None:
        """A 429 when `entry`'s key is over its requests/min here; else None, and
        one of its requests is taken."""
        if entry.rpm_limit is None:
            return None
        wait = self.rate.wait(entry.key_id, entry.rpm_limit)
        if not wait:
            return None
        self.num_rate_limited += 1
        return web.json_response(
            {"error": f"rate limit: this key may make {entry.rpm_limit} requests "
                      "a minute here; retry shortly"},
            status=429, headers={"Retry-After": str(max(1, math.ceil(wait)))})

    # ---------------------------- proxying ---------------------------- #

    async def handle(self, request: web.Request) -> web.StreamResponse:
        # Stamped on the answer (see app()); the backend gets its own unique one.
        request["request_id"], backend_id = request_ids(request)
        entry = self.entry_for(request)
        if entry is None:
            self.num_rejected += 1
            return web.json_response({"error": "invalid or missing API key"},
                                     status=401)
        key_id = entry.key_id
        admin = key_id == ADMIN_KEY_ID
        metered = not (admin and request.method == "GET")
        # The control plane's own chats are the playground's: counted, but apart.
        meter_id = PLAYGROUND_KEY_ID if admin else key_id
        counts = self.meter.counts(meter_id, self.served_name) if metered else None
        if limited := self._rate_limited(entry):
            # Counted like a capacity 429 below: in requests_total and the meter.
            self.num_requests += 1
            if counts is not None:
                counts.requests += 1
                counts.errors += 1
            return limited
        # Read the body first: from the pick below until _forward counts the
        # request in flight there must be no await, or a burst of requests would
        # all pass the in-flight cap before any of them took its slot.
        body = await request.read()
        strip_usage = False
        if counts is not None and request.method == "POST":
            body, strip_usage = ask_for_stream_usage(request.path, body)
        session = request.headers.get(SESSION_HEADER) or None
        # The control plane's reads skip admission: the dashboard must still see
        # a saturated fleet answering. Its playground chats are real load: capped.
        cap = 0 if admin and request.method == "GET" else self.max_inflight
        target = self.pick(session, cap=cap)
        self.num_requests += 1
        if counts is not None:
            counts.requests += 1
        if target is None:
            self.num_overloaded += 1
            if entry.rpm_limit is not None:
                self.rate.refund(key_id)   # refused before any work: no request spent
            if counts is not None:
                counts.errors += 1
            return web.json_response(
                {"error": "every replica is at capacity; retry shortly"},
                status=429, headers={"Retry-After": str(_RETRY_AFTER_S)})
        # The client's own bearer stops HERE (it was just checked above); with
        # an upstream key the backend gets the internal one it was launched
        # with instead — that key is what makes a replica reachable only
        # THROUGH this gateway, since on a cloud launch its own port is public.
        # Drop every casing of the inbound header, or aiohttp would forward the
        # client's alongside ours.
        drop = (_HOP_HEADERS | {REQUEST_ID_HEADER.lower()}
                | ({"authorization"} if self.upstream_key else set()))
        headers = {k: v for k, v in request.headers.items()
                   if k.lower() not in drop}
        headers[REQUEST_ID_HEADER] = backend_id
        if self.upstream_key:
            headers["Authorization"] = f"Bearer {self.upstream_key}"
        upstream = _Upstream(headers, body, counts, strip_usage)
        tried: set[str] = set()
        while True:
            tried.add(target)
            resp = await self._forward(request, target, upstream,
                                       retries_left=_MAX_RETRIES + 1 - len(tried))
            if not isinstance(resp, _Failed):
                return resp
            # Picked only now: the fleet may have filled up while that attempt ran.
            nxt = self.pick(session, exclude=frozenset(tried), cap=cap)
            if nxt is None:   # nothing left to try: relay that failure as it came
                if counts is not None:
                    counts.errors += 1
                return resp.response()
            self.num_retries += 1
            logger.warning("retrying on %s after %s failed", nxt, target)
            target = nxt

    async def _forward(self, request: web.Request, target: str, up: _Upstream, *,
                       retries_left: int) -> web.StreamResponse | _Failed:
        """Send the request to one target and relay its answer. A _Failed means
        the target failed before answering anything (a connect error, or a
        502/503 status) with `retries_left` to try another one: it holds that
        answer, for the client if nothing else can take the request."""
        url = f"{target}{request.path_qs}"
        counts = up.counts
        self.inflight[target] = self.inflight.get(target, 0) + 1
        flight = _InFlight(asyncio.timeout(None), self._clock())
        resp: web.StreamResponse | None = None
        try:
            async with flight.deadline:
                # Listed only while its deadline is live: _end_requests moves it.
                self._requests.setdefault(target, set()).add(flight)
                async with self._http().request(
                    request.method, url, headers=up.headers, data=up.body,
                    # sock_read: between two bytes, so only a backend that sends
                    # nothing at all for that long times out. connect: DNS and TCP
                    # (the pool has no cap, so nothing waits for a free connection).
                    timeout=aiohttp.ClientTimeout(total=None, connect=10,
                                                  sock_read=self.read_timeout_s),
                ) as upstream:
                    flight.last_byte = self._clock()
                    out_headers = {k: v for k, v in upstream.headers.items()
                                   if k.lower() not in _HOP_HEADERS
                                   and k.lower() != "content-encoding"}
                    if retries_left and upstream.status in _RETRY_STATUSES:
                        logger.warning("target %s answered %d", target, upstream.status)
                        kept = await _read_up_to(upstream.content, _FAILED_BODY_LIMIT,
                                                 _FAILED_BODY_S)
                        return _Failed(upstream.status, out_headers, kept)
                    resp = web.StreamResponse(status=upstream.status,
                                              headers=out_headers)
                    await resp.prepare(request)
                    if counts is not None and upstream.status >= 400:
                        counts.errors += 1
                    await self._relay(upstream, resp, up, flight)
                    await resp.write_eof()
                    return resp
        except (aiohttp.ClientError, TimeoutError) as exc:
            if resp is not None and (request.transport is None
                                     or request.transport.is_closing()):
                # The CLIENT hung up mid-response (aiohttp raises a failed
                # write to it as a ClientError too): the backend is fine.
                return resp
            if target in self.healthy:   # never resurrect a dropped target
                self.healthy[target] = False   # re-probed by the health loop
            # Every timeout is a TimeoutError: which one fired decides the answer.
            ended = flight.deadline.expired()   # by _end_requests
            read_timeout = not ended and isinstance(exc, aiohttp.SocketTimeoutError)
            logger.warning("target %s failed mid-request: %s", target,
                           "ended" if ended else exc)
            if (resp is None and retries_left and not ended
                    and isinstance(exc, _CONNECT_ERRORS)):
                body = json.dumps({"error": self._unavailable(target)}).encode()
                return _Failed(502, {"Content-Type": "application/json"}, body)
            if counts is not None and (resp is None or resp.status < 400):
                counts.errors += 1   # a >= 400 status was counted already
            if resp is not None:
                # response already started (streaming): a 502 body can no
                # longer be sent — close the stream and let the client see a
                # truncated response rather than raising inside aiohttp.
                return resp
            if read_timeout:
                return web.json_response(
                    {"error": f"replica {self.replica_label(target)} sent nothing "
                              f"for {self.read_timeout_s:g} s"}, status=504)
            return web.json_response({"error": self._unavailable(target)}, status=502)
        finally:
            # A retarget mid-request drops this target from the counters
            # (the scheduler re-points the fleet after every recovery, which
            # is exactly when requests to a dead island are in flight), so
            # decrement defensively and never resurrect a removed key.
            self._requests.get(target, set()).discard(flight)
            if target in self.inflight:
                self.inflight[target] = max(0, self.inflight[target] - 1)
                self._finish_drains()

    def _unavailable(self, target: str) -> str:
        return f"replica {self.replica_label(target)} unavailable"

    async def _chunks(self, upstream: aiohttp.ClientResponse,
                      flight: _InFlight) -> AsyncIterator[bytes]:
        """The backend's body as it arrives, noting when (see _end_requests)."""
        async for chunk in upstream.content.iter_any():
            flight.last_byte = self._clock()
            yield chunk

    async def _relay(self, upstream: aiohttp.ClientResponse, resp: web.StreamResponse,
                     up: _Upstream, flight: _InFlight) -> None:
        """Copy the backend's body to the client, picking up its usage record."""
        counts, chunks = up.counts, self._chunks(upstream, flight)
        if counts is None:
            async for chunk in chunks:
                await resp.write(chunk)
            return
        if upstream.content_type == "text/event-stream":
            sse = SseUsageFilter(strip=up.strip_usage)
            ended = False
            try:
                async for chunk in chunks:
                    if out := sse.feed(chunk):
                        await resp.write(out)
                if rest := sse.flush():
                    await resp.write(rest)
                ended = True
            finally:
                # A cut-off stream's tokens are unknown even when it already
                # carried some usage (Anthropic's message_start does).
                if ended and sse.usage is not None:
                    counts.add_usage(sse.usage)
                else:
                    counts.incomplete += 1
            return
        # Only a JSON body can hold a usage record; a body over the limit is
        # dropped from the tee for good, never patched together from what's left.
        kept = bytearray() if upstream.content_type == "application/json" else None
        async for chunk in chunks:
            await resp.write(chunk)
            if kept is not None:
                if len(kept) + len(chunk) <= _TEE_LIMIT:
                    kept += chunk
                else:
                    kept = None
        if kept and (usage := usage_from_json(bytes(kept))):
            counts.add_usage(usage)

    # ---------------------------- admin ------------------------------ #

    def _require_admin(self, request: web.Request) -> web.Response | None:
        if not self._is_admin(request):
            return web.json_response({"error": "admin token required"},
                                     status=401)
        return None

    async def handle_health(self, request: web.Request) -> web.Response:
        """Per-target detail (backend addresses) — the control plane's view. A
        draining target is listed until it is dropped."""
        if denied := self._require_admin(request):
            return denied
        self._finish_drains()
        return web.json_response({
            "version": GATEWAY_VERSION,
            "instance": self.meter.instance,
            "key_set_hash": self.key_set_hash,
            "targets": {t: {"healthy": self.healthy[t],
                            "inflight": self.inflight[t],
                            "draining": t in self.draining}
                        for t in [*self.targets, *self.draining]},
            "requests": self.num_requests,
            "rejected": self.num_rejected,
            "retries": self.num_retries,
            "overloaded": self.num_overloaded,
            "rate_limited": self.num_rate_limited,
            "max_inflight_per_target": self.max_inflight,
        })

    async def handle_public_health(self, request: web.Request) -> web.Response:
        """Liveness for monitors and load balancers: no backend detail."""
        del request
        up = sum(self.healthy[t] for t in self.targets)
        return web.json_response({"healthy_targets": up}, status=200 if up else 503)

    async def handle_metrics(self, request: web.Request) -> web.Response:
        """The fleet's Prometheus metrics: every replica's own (draining ones
        included), each sample labelled replica="<self.replica_label(target)>", then
        the gateway's routing counters. Only healthy replicas are scraped, with a
        short timeout, so one that stopped answering cannot hold up the whole
        reply past the dashboard proxy's own timeout; for one that was not
        scraped or did not answer, the counters of its last good scrape stand in,
        so fleet sums never dip. Same credentials as /v1/*, and a key holder's
        reads take from its rate limit (each one scrapes every replica); never
        metered."""
        entry = self.entry_for(request)
        if entry is None:
            self.num_rejected += 1
            return web.json_response({"error": "invalid or missing API key"},
                                     status=401)
        if limited := self._rate_limited(entry):
            return limited
        known = [*self.targets, *self.draining]
        live = [t for t in known if self.healthy.get(t)]
        texts = await asyncio.gather(*(self._scrape(t) for t in live))
        fresh = {t: text for t, text in zip(live, texts) if text is not None}
        self._last_metrics = {t: self._last_metrics[t] for t in known
                              if t in self._last_metrics} | fresh
        parts = [(self.replica_label(t), fresh[t]) if t in fresh
                 else (self.replica_label(t), monotonic_only(self._last_metrics[t]))
                 for t in known if t in self._last_metrics]
        return web.Response(text=merge_metrics(parts) + self._router_metrics(known),
                            content_type="text/plain")

    async def _scrape(self, target: str) -> str | None:
        headers = ({"Authorization": f"Bearer {self.upstream_key}"}
                   if self.upstream_key else {})
        try:
            async with self.probe_http().get(
                f"{target}/metrics", headers=headers,
                timeout=aiohttp.ClientTimeout(total=_SCRAPE_TIMEOUT_S),
            ) as resp:
                return await resp.text() if resp.status == 200 else None
        except (aiohttp.ClientError, asyncio.TimeoutError):
            return None

    def _router_metrics(self, targets: list[str]) -> str:
        """The gateway's own counters, per replica where they have one."""
        def per_replica(name: str, kind: str, help_: str, value) -> list[str]:
            return [f"# HELP {name} {help_}", f"# TYPE {name} {kind}",
                    *(f'{name}{{replica="{self.replica_label(t)}"}} {value(t)}'
                      for t in targets)]

        def single(name: str, kind: str, help_: str, *samples: str) -> list[str]:
            return [f"# HELP {name} {help_}", f"# TYPE {name} {kind}", *samples]

        lines = [
            *per_replica("panofabric_gateway_inflight", "gauge",
                         "Requests the gateway has in flight to each replica.",
                         lambda t: self.inflight.get(t, 0)),
            *per_replica("panofabric_gateway_replica_healthy", "gauge",
                         "1 when the replica's last health probe passed.",
                         lambda t: int(self.healthy.get(t, False))),
            *single("panofabric_gateway_requests_total", "counter",
                    "Requests to the model API past auth, those then refused for a "
                    "rate limit or capacity included (see rejected_total).",
                    f"panofabric_gateway_requests_total {self.num_requests}"),
            *single("panofabric_gateway_retries_total", "counter",
                    "Requests retried on another replica.",
                    f"panofabric_gateway_retries_total {self.num_retries}"),
            *single("panofabric_gateway_rejected_total", "counter",
                    "Requests refused before reaching a replica.",
                    f'panofabric_gateway_rejected_total{{reason="auth"}} {self.num_rejected}',
                    f'panofabric_gateway_rejected_total{{reason="capacity"}} '
                    f"{self.num_overloaded}",
                    f'panofabric_gateway_rejected_total{{reason="rate_limit"}} '
                    f"{self.num_rate_limited}"),
            *single("panofabric_gateway_draining", "gauge",
                    "Replicas taking no new requests while their last ones finish.",
                    f"panofabric_gateway_draining {len(self.draining)}"),
        ]
        return "\n".join(lines) + "\n"

    async def handle_retarget(self, request: web.Request) -> web.Response:
        """Control-plane push of the live backend set (requires the launch's
        admin token — the plan-time targets are placeholders on cloud
        launches, where island addresses exist only after provisioning), and
        of the targets to drain (see retarget)."""
        if denied := self._require_admin(request):
            return denied
        body = await request.json()
        try:
            self.retarget(list(body["targets"]), list(body.get("draining") or []))
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
        logger.info("retargeted -> %s (draining: %s)", ", ".join(self.targets),
                    ", ".join(self.draining) or "none")
        return web.json_response({"targets": self.targets,
                                  "draining": list(self.draining)})

    async def handle_keys(self, request: web.Request) -> web.Response:
        """Control-plane push of the whole key set, replacing the previous one."""
        if denied := self._require_admin(request):
            return denied
        try:
            self.key_set_hash, self.keys = parse_key_set(await request.json())
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        self.auth_required = self.auth_required or bool(self.keys)
        logger.info("key set %s: %d keys", self.key_set_hash or "-", len(self.keys))
        return web.json_response({"set_hash": self.key_set_hash})

    async def handle_usage(self, request: web.Request) -> web.Response:
        if denied := self._require_admin(request):
            return denied
        return web.json_response(self.meter.snapshot())

    # ---------------------------- health ----------------------------- #

    async def probe_once(self) -> None:
        # Draining targets too: one that dies must not hold its last requests.
        for t in [*self.targets, *self.draining]:
            try:
                async with self.probe_http().get(
                    f"{t}/health", timeout=aiohttp.ClientTimeout(total=PROBE_TIMEOUT_S)
                ) as resp:
                    up = resp.status == 200
            except (aiohttp.ClientError, asyncio.TimeoutError):
                up = False
            # a retarget during the await may have dropped this target:
            # don't resurrect it, and don't abort the rest of the pass
            if t not in self.healthy:
                continue
            if up != self.healthy[t]:
                logger.info("target %s -> %s", t, "up" if up else "down")
            self.healthy[t] = up
            self._misses[t] = 0 if up else self._misses.get(t, 0) + 1
            # Every failed probe from the third on: a request sent to a target
            # that stays dead must not hang either.
            if self._misses[t] >= _DEAD_AFTER_PROBES:
                self._end_requests(t, silent_s=_STALLED_S)

    def _end_requests(self, target: str, *, silent_s: float) -> None:
        """End what is in flight to `target` and has had no byte from it for
        `silent_s` (each gets a 502, see _forward): a wedged backend keeps its
        connections open and would pin those requests, and their in-flight
        slots, forever. A dropped target's requests all go (silent_s=0)."""
        flights = self._requests.get(target, set())
        now = self._clock()
        stalled = {f for f in flights if now - f.last_byte >= silent_s}
        if not stalled:
            return
        flights -= stalled   # each is ended once
        logger.warning("target %s: ending %d request(s) in flight", target, len(stalled))
        when = asyncio.get_running_loop().time()
        for f in stalled:
            f.deadline.reschedule(when)

    async def health_loop(self) -> None:
        while True:
            try:
                await self.probe_once()
                self._finish_drains()   # a drain whose time ran out
            except Exception:   # never let the prober die
                logger.exception("health probe failed")
            await asyncio.sleep(self.health_interval_s)

    def app(self) -> web.Application:
        app = web.Application(client_max_size=64 * 1024 * 1024)
        app.add_routes([
            web.get("/health", self.handle_public_health),
            web.get("/gateway/health", self.handle_health),
            web.post("/gateway/targets", self.handle_retarget),
            web.put("/gateway/keys", self.handle_keys),
            web.get("/gateway/usage", self.handle_usage),
            web.get("/metrics", self.handle_metrics),
            web.route("*", "/{path:.*}", self.handle),
        ])

        async def _start_prober(app_):
            app_["prober"] = asyncio.create_task(self.health_loop())

        async def _stop_prober(app_):
            app_["prober"].cancel()
            await self.close()

        async def _stamp_request_id(request: web.Request,
                                    response: web.StreamResponse) -> None:
            # Every /v1/* answer, proxied or refused, carries the id: set here, just
            # before its headers go out, it overrides whatever the backend sent.
            if "request_id" in request:
                response.headers[REQUEST_ID_HEADER] = request["request_id"]

        app.on_startup.append(_start_prober)
        app.on_cleanup.append(_stop_prober)
        app.on_response_prepare.append(_stamp_request_id)
        return app


async def bind(host: str, port: int, gw: Gateway) -> web.AppRunner:
    runner = web.AppRunner(gw.app())
    await runner.setup()
    await web.TCPSite(runner, host, port).start()
    print(f"GATEWAY_ADDR=http://{host}:{port}", flush=True)
    logger.info("gateway on %s:%d -> %s", host, port, ", ".join(gw.targets))
    return runner
