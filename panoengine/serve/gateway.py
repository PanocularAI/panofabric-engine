# Copyright (c) Panocular AI.
#
# Distributed-inference gateway: an OpenAI-compatible reverse proxy in
# front of a set of vLLM replica islands. One public port; requests
# are routed to the healthy target with the fewest in-flight requests
# (least-loaded — decode time varies wildly with sequence length, so
# round-robin skews badly). Streaming responses pass through chunk-by-chunk.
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
# With `--upstream-key` the backends are dialed with THAT bearer instead of the
# client's (the control plane starts them with VLLM_API_KEY set to it), so a
# replica whose port is publicly reachable — as it is on any cloud launch —
# cannot be used to skip the check above. Health: each target's /health is
# polled in the background; unhealthy targets are skipped (and everything is
# eligible again if every target looks down, so a cold-starting deployment
# still converges instead of 503ing forever). GET /health is the public liveness
# probe (healthy-target count only); GET /gateway/health has the per-target
# detail, including backend addresses, so it takes the admin token.
#
# Usage: every forwarded request is metered per (key, served model) — see
# metering.py — and the control plane pulls the counters from GET /gateway/usage.
# The admin token (the control plane's own credential) may also call /v1/*: its
# GETs (the dashboard's model/metrics panels) are not metered.
#
# Launched by the control plane as a CoordinatorPlan (same pattern as the RL
# relay); runs standalone too:
#   python -m panoengine.serve.gateway --port 8800 \
#       --targets http://127.0.0.1:8801,http://127.0.0.1:8802
#
# Co-located mode: everything after the FIRST `--` is a backend command the
# gateway runs as its child, on the same node (a single-replica endpoint needs no
# gateway machine, and a Slurm compute node can't be dialed from outside anyway):
#   python -m panoengine.serve.gateway --port 8000 \
#       --targets http://127.0.0.1:8001 --served-name my-model \
#       -- python -m vllm.entrypoints.openai.api_server --port 8001 ...
# The gateway binds its port only once the first target's /health answers 2xx,
# since the control plane reads a TCP connect to that port as "ready", and it
# lives exactly as long as the backend: it exits with the child's code (1 when
# the child exited 0), and on SIGTERM/SIGINT stops the child and exits 128+signal
# (never 0: a serving process never finishes on its own). The child gets the
# gateway's environment minus the gateway's own secrets.

from __future__ import annotations

import argparse
import asyncio
import hashlib
import hmac
import json
import logging
import os
import signal
import sys
import time
from dataclasses import dataclass

import aiohttp
from aiohttp import web

from panoengine.serve.metering import (
    SseUsageFilter,
    UsageMeter,
    ask_for_stream_usage,
    usage_from_json,
)

logger = logging.getLogger(__name__)

_HOP_HEADERS = {"host", "content-length", "transfer-encoding", "connection",
                "keep-alive", "te", "upgrade", "proxy-authorization"}

# Max silence from a backend mid-response before the proxy gives up. Generous:
# a spliced pipeline's inter-token gap is seconds at WAN latency, and the first
# token can trail a long prefill.
_SOCK_READ_S = 300.0

# Bumped when the control plane can rely on a new admin route. 2 = digest keys
# (PUT /gateway/keys), usage counters (GET /gateway/usage), admin-only health.
GATEWAY_VERSION = 2

# The key id requests made with the admin token are metered under.
ADMIN_KEY_ID = "_admin"
# Requests to an endpoint that serves open (no keys, auth not required).
OPEN_KEY_ID = ""

# How much of a non-streaming response is kept to read its usage record: a
# completion's JSON is far smaller; a bigger body (a huge embeddings batch) is
# passed through unmetered rather than held in memory.
_TEE_LIMIT = 8 * 1024 * 1024

# Co-located mode (see the module comment): the gateway's secrets a backend child
# never inherits, how often its /health is polled before the gateway binds, and
# how long it gets between SIGTERM and SIGKILL.
_GATEWAY_SECRETS = ("PANOFABRIC_GATEWAY_ADMIN_TOKEN", "PANOFABRIC_GATEWAY_KEY_SET")
_BACKEND_POLL_S = 0.5
_BACKEND_STOP_S = 10.0


def key_digest(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode()).hexdigest()


@dataclass(frozen=True)
class KeyEntry:
    key_id: str
    expires_at: float | None = None  # Unix seconds; None never expires


def parse_key_set(body: object) -> tuple[str, dict[str, KeyEntry]]:
    """(set_hash, digest -> entry) from the control plane's key-set document:
    {"set_hash": str, "keys": [{"key_id", "sha256", "expires_at"?}]}. Raises
    ValueError on anything else, so a malformed push never clears the keys."""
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
        keys[digest.lower()] = KeyEntry(key_id, expires)
    return str(body.get("set_hash") or ""), keys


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


class Gateway:
    """Routing/health/auth/metering state for one deployment. Counters are mutated
    only from the single aiohttp event loop (no awaits between read and write), so
    no locks."""

    def __init__(self, targets: list[str], *, api_keys: list[str] | None = None,
                 key_set: dict | None = None, auth_required: bool = False,
                 admin_token: str = "", upstream_key: str = "",
                 served_name: str = "", health_interval_s: float = 5.0):
        if not targets:
            raise ValueError("gateway needs at least one target")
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
        self.upstream_key = upstream_key
        self.served_name = served_name or "default"
        self.health_interval_s = health_interval_s
        self.meter = UsageMeter()
        self.num_requests = 0
        self.num_rejected = 0
        self._session: aiohttp.ClientSession | None = None
        self.targets: list[str] = []
        self.inflight: dict[str, int] = {}
        self.healthy: dict[str, bool] = {}
        self.retarget(targets)

    def retarget(self, targets: list[str]) -> None:
        """Atomically replace the backend set — the control plane pushes the
        REAL island addresses here once they're provisioned (plan-time
        targets are loopback placeholders on cloud launches) and re-points
        after a recovery moves an island to a new node. State for kept
        targets survives; new ones start unproven (health loop promotes)."""
        clean = [t.rstrip("/") for t in targets]
        if not clean:
            raise ValueError("gateway needs at least one target")
        self.inflight = {t: self.inflight.get(t, 0) for t in clean}
        self.healthy = {t: self.healthy.get(t, False) for t in clean}
        self.targets = clean

    def _http(self) -> aiohttp.ClientSession:
        """One long-lived session (connection pool / keep-alive to the
        backends); a per-request session costs a TCP handshake per request."""
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
        return self._session

    # ---------------------------- routing ---------------------------- #

    def pick(self) -> str:
        """Least-in-flight among healthy targets; if none are healthy (cold
        start, or every target flapped) fall back to all targets so we
        forward and let the real error surface instead of synthesizing 503s."""
        pool = [t for t in self.targets if self.healthy[t]] or self.targets
        return min(pool, key=lambda t: self.inflight[t])

    # ------------------------------ auth ----------------------------- #

    def _is_admin(self, request: web.Request) -> bool:
        auth = request.headers.get("Authorization", "")
        return bool(self.admin_token) and hmac.compare_digest(
            auth.encode(), f"Bearer {self.admin_token}".encode())

    def key_id_for(self, request: web.Request) -> str | None:
        """The key id a request is served (and metered) under, or None to reject it."""
        if self._is_admin(request):
            return ADMIN_KEY_ID
        if not self.auth_required:
            return OPEN_KEY_ID
        auth = request.headers.get("Authorization", "")
        if not auth.startswith("Bearer ") or len(auth) == len("Bearer "):
            return None
        digest = key_digest(auth[len("Bearer "):])
        entry = self.keys.get(digest) or self.legacy_keys.get(digest)
        if entry is None:
            return None
        if entry.expires_at is not None and entry.expires_at <= time.time():
            return None
        return entry.key_id

    # ---------------------------- proxying ---------------------------- #

    async def handle(self, request: web.Request) -> web.StreamResponse:
        key_id = self.key_id_for(request)
        if key_id is None:
            self.num_rejected += 1
            return web.json_response({"error": "invalid or missing API key"},
                                     status=401)
        metered = not (key_id == ADMIN_KEY_ID and request.method == "GET")
        counts = self.meter.counts(key_id, self.served_name) if metered else None
        target = self.pick()
        url = f"{target}{request.path_qs}"
        # The client's own bearer stops HERE (it was just checked above); with
        # an upstream key the backend gets the internal one it was launched
        # with instead — that key is what makes a replica reachable only
        # THROUGH this gateway, since on a cloud launch its own port is public.
        # Drop every casing of the inbound header, or aiohttp would forward the
        # client's alongside ours.
        drop = _HOP_HEADERS | ({"authorization"} if self.upstream_key else set())
        headers = {k: v for k, v in request.headers.items()
                   if k.lower() not in drop}
        if self.upstream_key:
            headers["Authorization"] = f"Bearer {self.upstream_key}"
        body = await request.read()
        strip_usage = False
        if counts is not None and request.method == "POST":
            body, strip_usage = ask_for_stream_usage(request.path, body)
        self.inflight[target] = self.inflight.get(target, 0) + 1
        self.num_requests += 1
        if counts is not None:
            counts.requests += 1
        resp: web.StreamResponse | None = None
        try:
            async with self._http().request(
                request.method, url, headers=headers, data=body,
                # sock_read bounds a backend that accepts and then goes
                # silent (a wedged engine — the splice's own failure mode):
                # without it the request and its inflight slot pin forever.
                timeout=aiohttp.ClientTimeout(total=None, connect=10,
                                              sock_read=_SOCK_READ_S),
            ) as upstream:
                out_headers = {k: v for k, v in upstream.headers.items()
                               if k.lower() not in _HOP_HEADERS
                               and k.lower() != "content-encoding"}
                resp = web.StreamResponse(status=upstream.status,
                                          headers=out_headers)
                await resp.prepare(request)
                if counts is not None and upstream.status >= 400:
                    counts.errors += 1
                await self._relay(upstream, resp, counts, strip_usage=strip_usage)
                await resp.write_eof()
                return resp
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            if resp is not None and (request.transport is None
                                     or request.transport.is_closing()):
                # The CLIENT hung up mid-response (aiohttp raises a failed
                # write to it as a ClientError too): the backend is fine.
                return resp
            self.healthy[target] = False   # re-probed by the health loop
            logger.warning("target %s failed mid-request: %s", target, exc)
            if counts is not None and (resp is None or resp.status < 400):
                counts.errors += 1   # a >= 400 status was counted already
            if resp is not None:
                # response already started (streaming): a 502 body can no
                # longer be sent — close the stream and let the client see a
                # truncated response rather than raising inside aiohttp.
                return resp
            return web.json_response(
                {"error": f"upstream {target} unavailable"}, status=502)
        finally:
            # A retarget mid-request drops this target from the counters
            # (the scheduler re-points the fleet after every recovery, which
            # is exactly when requests to a dead island are in flight), so
            # decrement defensively and never resurrect a removed key.
            if target in self.inflight:
                self.inflight[target] = max(0, self.inflight[target] - 1)

    async def _relay(self, upstream: aiohttp.ClientResponse,
                     resp: web.StreamResponse, counts, *, strip_usage: bool) -> None:
        """Copy the backend's body to the client, picking up its usage record."""
        if counts is None:
            async for chunk in upstream.content.iter_any():
                await resp.write(chunk)
            return
        if upstream.content_type == "text/event-stream":
            sse = SseUsageFilter(strip=strip_usage)
            ended = False
            try:
                async for chunk in upstream.content.iter_any():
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
        async for chunk in upstream.content.iter_any():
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
        """Per-target detail (backend addresses) — the control plane's view."""
        if denied := self._require_admin(request):
            return denied
        return web.json_response({
            "version": GATEWAY_VERSION,
            "instance": self.meter.instance,
            "key_set_hash": self.key_set_hash,
            "targets": {t: {"healthy": self.healthy[t],
                            "inflight": self.inflight[t]}
                        for t in self.targets},
            "requests": self.num_requests,
            "rejected": self.num_rejected,
        })

    async def handle_public_health(self, request: web.Request) -> web.Response:
        """Liveness for monitors and load balancers: no backend detail."""
        del request
        up = sum(self.healthy.values())
        return web.json_response({"healthy_targets": up}, status=200 if up else 503)

    async def handle_retarget(self, request: web.Request) -> web.Response:
        """Control-plane push of the live backend set (requires the launch's
        admin token — the plan-time targets are placeholders on cloud
        launches, where island addresses exist only after provisioning)."""
        if denied := self._require_admin(request):
            return denied
        body = await request.json()
        try:
            self.retarget(list(body["targets"]))
        except (KeyError, TypeError, ValueError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
        logger.info("retargeted -> %s", ", ".join(self.targets))
        return web.json_response({"targets": self.targets})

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
        for t in list(self.targets):
            try:
                async with self._http().get(
                    f"{t}/health", timeout=aiohttp.ClientTimeout(total=4)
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

    async def health_loop(self) -> None:
        while True:
            try:
                await self.probe_once()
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
            web.route("*", "/{path:.*}", self.handle),
        ])

        async def _start_prober(app_):
            app_["prober"] = asyncio.create_task(self.health_loop())

        async def _stop_prober(app_):
            app_["prober"].cancel()
            if self._session is not None and not self._session.closed:
                await self._session.close()

        app.on_startup.append(_start_prober)
        app.on_cleanup.append(_stop_prober)
        return app


async def _bind(host: str, port: int, gw: Gateway) -> web.AppRunner:
    runner = web.AppRunner(gw.app())
    await runner.setup()
    await web.TCPSite(runner, host, port).start()
    print(f"GATEWAY_ADDR=http://{host}:{port}", flush=True)
    logger.info("gateway on %s:%d -> %s", host, port, ", ".join(gw.targets))
    return runner


async def _serve(host: str, port: int, gw: Gateway) -> None:
    await _bind(host, port, gw)
    await asyncio.Event().wait()


def split_backend_argv(argv: list[str]) -> tuple[list[str], list[str] | None]:
    """(gateway args, backend command or None): everything after the FIRST `--`
    is the backend's, any later `--` included (the backend may be a wrapper that
    passes args on to vLLM the same way)."""
    if "--" not in argv:
        return argv, None
    i = argv.index("--")
    return argv[:i], argv[i + 1 :]


async def _until_healthy(gw: Gateway, target: str, poll_s: float) -> None:
    """Return once `target`/health answers 2xx. No deadline: a model download
    can take long, and the control plane's own launch deadline covers it."""
    while True:
        try:
            async with gw._http().get(
                f"{target}/health", timeout=aiohttp.ClientTimeout(total=4)
            ) as resp:
                if 200 <= resp.status < 300:
                    return
        except (aiohttp.ClientError, TimeoutError):
            pass
        await asyncio.sleep(poll_s)


async def _serve_with_backend(host: str, port: int, gw: Gateway, backend: list[str],
                              *, poll_s: float = _BACKEND_POLL_S) -> int:
    """Co-located mode (see the module comment). Returns the exit code."""
    loop = asyncio.get_running_loop()
    stopped: asyncio.Future[int] = loop.create_future()  # -> the signal number

    def on_signal(sig: int) -> None:
        if not stopped.done():
            stopped.set_result(sig)

    # Before the child exists, so a teardown during the model download can't
    # kill the gateway and orphan the backend.
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, on_signal, sig)
    env = {k: v for k, v in os.environ.items() if k not in _GATEWAY_SECRETS}
    child = await asyncio.create_subprocess_exec(*backend, env=env)
    exited = asyncio.ensure_future(child.wait())
    ready = asyncio.ensure_future(_until_healthy(gw, gw.targets[0], poll_s))
    runner: web.AppRunner | None = None
    try:
        await asyncio.wait({exited, stopped, ready},
                           return_when=asyncio.FIRST_COMPLETED)
        if not (exited.done() or stopped.done()):
            ready.result()  # re-raise if the poll itself broke: never bind blind
            # proven healthy just now: don't make the first requests wait for
            # the health loop to find that out again
            gw.healthy[gw.targets[0]] = True
            runner = await _bind(host, port, gw)
            await asyncio.wait({exited, stopped},
                               return_when=asyncio.FIRST_COMPLETED)
        if not exited.done():
            logger.info("signalled: stopping the backend")
            return 128 + stopped.result()
        code = child.returncode
        logger.error("backend exited with %s; the gateway goes with it", code)
        # a serving backend never finishes on its own, so exit 0 is a failure
        # too; a signal death (negative code) exits as a shell would report it
        return (128 - code) if code < 0 else (code or 1)
    finally:
        ready.cancel()
        stopped.cancel()
        if child.returncode is None:
            child.terminate()
            if not (await asyncio.wait({exited}, timeout=_BACKEND_STOP_S))[0]:
                child.kill()
                await exited
        if runner is not None:
            await runner.cleanup()
        if gw._session is not None and not gw._session.closed:
            await gw._session.close()


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description="distributed-inference gateway")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8800)
    p.add_argument("--targets", required=True,
                   help="comma-separated backend base URLs")
    p.add_argument("--api-keys", default="",
                   help="comma-separated plaintext bearer keys (legacy; the "
                        "control plane pushes digests instead)")
    p.add_argument("--auth-required", action="store_true",
                   help="reject every request when no key is known, instead of "
                        "serving open (env PANOFABRIC_GATEWAY_AUTH_REQUIRED=1)")
    p.add_argument("--served-name", default="",
                   help="the model name usage is metered under")
    p.add_argument("--admin-token", default="",
                   help="bearer for the /gateway/* admin routes (control-plane "
                        "retargeting, keys, usage); empty disables them")
    p.add_argument("--upstream-key", default="",
                   help="bearer sent to the BACKENDS in place of the client's "
                        "(they are launched with VLLM_API_KEY set to it), so a "
                        "publicly-reachable replica port cannot bypass this "
                        "gateway's api-key check")
    gateway_argv, backend = split_backend_argv(sys.argv[1:])
    args = p.parse_args(gateway_argv)
    if backend == []:
        p.error("nothing after `--`: give the backend command to run")
    # Secrets come from the environment (argv is visible in `ps` and lands in
    # cloud job scripts/logs); the flags stay for standalone use.
    api_keys = os.environ.get("PANOFABRIC_GATEWAY_API_KEYS", args.api_keys)
    admin_token = os.environ.get("PANOFABRIC_GATEWAY_ADMIN_TOKEN",
                                 args.admin_token)
    key_set_env = os.environ.get("PANOFABRIC_GATEWAY_KEY_SET", "")
    gw = Gateway(
        [t for t in args.targets.split(",") if t.strip()],
        api_keys=[k for k in api_keys.split(",") if k.strip()],
        key_set=json.loads(key_set_env) if key_set_env else None,
        auth_required=(args.auth_required
                       or os.environ.get("PANOFABRIC_GATEWAY_AUTH_REQUIRED") == "1"),
        admin_token=admin_token,
        upstream_key=os.environ.get("PANOFABRIC_GATEWAY_UPSTREAM_KEY",
                                    args.upstream_key),
        served_name=args.served_name,
    )
    if backend:
        sys.exit(asyncio.run(_serve_with_backend(args.host, args.port, gw, backend)))
    started = time.monotonic()
    try:
        asyncio.run(_serve(args.host, args.port, gw))
    except KeyboardInterrupt:
        logger.info("gateway shutting down after %.0fs",
                    time.monotonic() - started)


if __name__ == "__main__":
    main()
