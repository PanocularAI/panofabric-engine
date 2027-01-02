# Copyright (c) Panocular AI.
#
# The gateway's command line. Launched by the control plane as a CoordinatorPlan
# (same pattern as the RL relay); runs standalone too:
#   python -m panoengine.serve.gateway --port 8800 \
#       --targets http://127.0.0.1:8801,http://127.0.0.1:8802
# With a backend command after `--` it runs co-located (see colocated.py).
# A prefill/decode split (disagg.py): --prefill-targets, and co-located
# --prefill-backend "<command>" with --gpu-split P,D.
# With PANOFABRIC_TETHER_HOST, _NAME and _TOKEN set it runs in tether mode: it binds
# 127.0.0.1 only and a tether agent (panoengine/serve/tether) holds connections out to the
# tether edge, which hands it the endpoint's clients (see launch_from). With
# PANOFABRIC_GATEWAY_TETHER_SUFFIX and _DIAL set it reaches the replicas under that suffix
# through the tether (tls.py); both modes may be on at once.
# With PANOFABRIC_GATEWAY_CAPTURE_DIR set, trace capture can be turned on (capture.py): a
# directory, absolute or relative to the working directory.
# PANOFABRIC_GATEWAY_UPSTREAM_KEYS_PREVIOUS: the upstream keys of the gateways this one
# replaces, a JSON list of at most 3, newest first; the replicas are switched to this
# gateway's own key before it routes to them (app.py). An empty list is as unset.

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import resource
import shlex
import ssl
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace

from panoengine.serve.gateway.app import MIN_CONNECTIONS, READ_TIMEOUT_S, Gateway, bind
from panoengine.serve.gateway.bodies import BODY_MEMORY, MAX_BODY
from panoengine.serve.gateway.capture import CAPTURE_DIR_ENV
from panoengine.serve.gateway.colocated import (
    serve_with_backend,
    split_backend_argv,
    start_tether,
)
from panoengine.serve.gateway.continuation import CONTINUE_ENV
from panoengine.serve.gateway.cost import PRICES_ENV, Prices, parse_prices
from panoengine.serve.gateway.fleet import LoadBy
from panoengine.serve.gateway.latency import Slo
from panoengine.serve.gateway.prefix import PREFIX_CHARS
from panoengine.serve.gateway.rewrite import Rewrites, read_sampling, rewrites_from
from panoengine.serve.gateway.sessions import AGENT_HEADERS
from panoengine.serve.gateway.sleep import SLEEP_ENV
from panoengine.serve.gateway.tls import (
    TETHER_SUFFIX_ENV,
    TLS_CHAIN_ENV,
    TLS_KEY_ENV,
    UPSTREAM_CA_ENV,
    TetherTargets,
    ServedCert,
    tether_targets_from,
    served_from,
    upstream_from,
)
from panoengine.serve.tether.agent import Config as TetherConfig
from panoengine.serve.tether.agent import config_from as tether_config_from
from panoengine.serve.upstream_guard import usable_key

logger = logging.getLogger(__name__)


_MODE_ENV = "PANOFABRIC_GATEWAY_PREFIX_ROUTING"
_CHARS_ENV = "PANOFABRIC_GATEWAY_PREFIX_ROUTING_CHARS"
_AGENTS_ENV = "PANOFABRIC_GATEWAY_AGENT_SESSIONS"
_LOAD_ENV = "PANOFABRIC_GATEWAY_LOAD_BY"
# Model routing (model_routing.py): the largest chat completion body, in bytes, the
# small model takes.
_SMALL_BYTES_ENV = "PANOFABRIC_GATEWAY_SMALL_MAX_BYTES"
_SMALL_BYTES = 16384
_FIRST_TOKEN_ENV = "PANOFABRIC_GATEWAY_GOODPUT_FIRST_TOKEN_MS"
_TOKEN_ENV = "PANOFABRIC_GATEWAY_GOODPUT_TOKEN_MS"
_PREVIOUS_KEYS_ENV = "PANOFABRIC_GATEWAY_UPSTREAM_KEYS_PREVIOUS"
_CONNECTIONS_ENV = "PANOFABRIC_GATEWAY_MAX_CONNECTIONS"
_BODY_MEMORY_ENV = "PANOFABRIC_GATEWAY_BODY_MEMORY_MB"


def _setting(env: Mapping[str, str], name: str, flag_value: str, flag: str) -> tuple[str, str]:
    """(a setting's value, where it came from): the environment's when set, else the
    flag's."""
    return (env[name], name) if env.get(name) else (flag_value, flag)


def _at_least(p: argparse.ArgumentParser, env: Mapping[str, str], name: str,
              flag_value: int, flag: str, least: int) -> int:
    """A whole-number setting of `least` or more; exits naming where a bad one came
    from."""
    raw, where = _setting(env, name, str(flag_value), flag)
    try:
        value = int(raw)
    except ValueError:
        value = least - 1
    if value < least:
        p.error(f"{where} must be a whole number, {least} or more, not {raw!r}")
    return value


def _agent_headers(p: argparse.ArgumentParser, args: argparse.Namespace,
                   env: Mapping[str, str]) -> tuple[tuple[str, str | None], ...]:
    """The coding agents' session headers the gateway reads (sessions.py): all of
    them when agent sessions are on, none when off."""
    mode, where = _setting(env, _AGENTS_ENV, args.agent_sessions, "--agent-sessions")
    if mode not in ("on", "off"):
        p.error(f"{where} must be on or off, not {mode!r}")
    return AGENT_HEADERS if mode == "on" else ()


def _load_by(p: argparse.ArgumentParser, args: argparse.Namespace,
             env: Mapping[str, str]) -> LoadBy:
    """What a replica's load counts (fleet.py): requests or size."""
    mode, where = _setting(env, _LOAD_ENV, args.load_by, "--load-by")
    if mode == "requests":
        return "requests"
    if mode == "size":
        return "size"
    p.error(f"{where} must be requests or size, not {mode!r}")


def _previous_keys(p: argparse.ArgumentParser, env: Mapping[str, str],
                   upstream_key: str) -> tuple[str, ...]:
    """The earlier gateways' upstream keys (empty: none). Exits on a value that is not
    a JSON list of at most 3 keys the replicas' guard takes, or, with keys, when this
    gateway's own key is not one (the replicas switch to it). Never says what a key
    is."""
    raw = env.get(_PREVIOUS_KEYS_ENV, "")
    if not raw:
        return ()
    try:
        keys = json.loads(raw)
    except (ValueError, RecursionError):
        keys = None
    if not (isinstance(keys, list) and len(keys) <= 3 and all(map(usable_key, keys))):
        p.error(f"{_PREVIOUS_KEYS_ENV} must be a JSON list of at most 3 upstream keys, "
                "each 32 to 512 visible ASCII characters")
    if keys and not usable_key(upstream_key):
        p.error(f"{_PREVIOUS_KEYS_ENV} needs an upstream key of 32 to 512 visible ASCII "
                "characters (PANOFABRIC_GATEWAY_UPSTREAM_KEY): the replicas switch to it")
    return tuple(keys)


def _slo(p: argparse.ArgumentParser, args: argparse.Namespace,
         env: Mapping[str, str]) -> Slo:
    """The goodput targets (latency.py): positive milliseconds, the environment's
    over the flags'."""
    ms = []
    for name, value, flag in ((_FIRST_TOKEN_ENV, args.goodput_first_token_ms,
                               "--goodput-first-token-ms"),
                              (_TOKEN_ENV, args.goodput_token_ms, "--goodput-token-ms")):
        text, where = _setting(env, name, str(value), flag)
        try:
            ms.append(float(text))
        except ValueError:
            ms.append(math.nan)
        if not ms[-1] > 0 or math.isinf(ms[-1]):
            p.error(f"{where} must be a positive number of milliseconds, not {text!r}")
    return Slo(first_token_s=ms[0] / 1000.0, token_s=ms[1] / 1000.0)


def _prefix_chars(p: argparse.ArgumentParser, args: argparse.Namespace,
                  env: Mapping[str, str]) -> int:
    """The gateway's prefix_chars: the length when prefix routing is on, 0 when off
    (the length is not read then). The environment wins over the flags; a bad value
    exits naming where it came from, so a typo fails the launch instead of routing
    differently."""
    mode, where = ((env[_MODE_ENV], _MODE_ENV) if env.get(_MODE_ENV)
                   else (args.prefix_routing, "--prefix-routing"))
    if mode not in ("on", "off"):
        p.error(f"{where} must be on or off, not {mode!r}")
    if mode == "off":
        return 0
    raw, where = ((env[_CHARS_ENV], _CHARS_ENV) if env.get(_CHARS_ENV)
                  else (str(args.prefix_routing_chars), "--prefix-routing-chars"))
    try:
        chars = int(raw)
    except ValueError:
        chars = 0
    if chars < 1:
        p.error(f"{where} must be a number of characters, 1 or more, not {raw!r}")
    return chars


def _prices(p: argparse.ArgumentParser, env: Mapping[str, str]) -> Prices | None:
    """The per-token prices PRICES_ENV sets (see cost.py), None when it is unset or
    empty. A value that does not read exits naming it: a gateway never serves with a
    price it could not read."""
    raw = env.get(PRICES_ENV)
    if not raw:
        return None
    try:
        return parse_prices(raw)
    except ValueError as err:
        p.error(f"{PRICES_ENV}: {err}")


def _rewrites(p: argparse.ArgumentParser, env: Mapping[str, str]) -> Rewrites:
    """What the environment asks the gateway to change in requests (see rewrite.py).
    A value that does not read exits naming it."""
    try:
        rewrites = rewrites_from(env)
    except ValueError as err:
        p.error(str(err))
    return replace(rewrites, sampling=read_sampling(env))


async def _serve(host: str, port: int, gw: Gateway, tether: TetherConfig | None = None) -> None:
    agent, runner = start_tether(tether, port), None
    try:
        runner = await bind(host, port, gw)
        await asyncio.Event().wait()
    finally:
        if agent is not None:
            agent.cancel()
        if runner is not None:  # stops the prober and closes the gateway's sessions
            await runner.cleanup()


@dataclass(frozen=True)
class Launch:
    """What a command line asks for: where to listen, the gateway, the backend
    command to run co-located (None when there is none), and the tether agent's settings
    (None: not tethered)."""

    host: str
    port: int
    gateway: Gateway
    backend: list[str] | None
    small_backend: list[str] | None = None   # the small model's, co-located
    tether: TetherConfig | None = None
    prefill: list[str] | None = None   # the co-located prefill server (disagg.py)
    gpu_split: tuple[int, int] | None = None   # its GPUs, then the decode server's
    # the companions' servers, by the name each answers to, co-located
    companions: Mapping[str, list[str]] = field(default_factory=dict)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m panoengine.serve.gateway",
                                description="distributed-inference gateway")
    p.add_argument("--host", default="0.0.0.0",
                   help="where to listen; 127.0.0.1 whatever is given in tether mode")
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
    p.add_argument("--max-inflight-per-target", type=int, default=0,
                   help="answer 429 + Retry-After when every replica already has "
                        "this many requests in flight (0 = no cap; env "
                        "PANOFABRIC_GATEWAY_MAX_INFLIGHT)")
    p.add_argument("--max-connections", type=int, default=0,
                   help="client connections open at once: one more closes the one that "
                        "is idle the longest, or gets 503 when none is (0 = room for "
                        "every request --max-inflight-per-target lets in, at least "
                        f"{MIN_CONNECTIONS}; env {_CONNECTIONS_ENV})")
    p.add_argument("--body-memory-mb", type=int, default=BODY_MEMORY // 1024**2,
                   help="request bodies held in memory at once, in MB: a large request "
                        "past it waits briefly, then gets 503 + Retry-After (env "
                        f"{_BODY_MEMORY_ENV})")
    p.add_argument("--read-timeout-s", type=float, default=READ_TIMEOUT_S,
                   help="give up on a backend that sends nothing for this long, "
                        "answering 504 (env PANOFABRIC_GATEWAY_READ_TIMEOUT_S); a "
                        "non-streaming answer comes only once the whole generation "
                        "is done, so keep it generous")
    p.add_argument("--upstream-key", default="",
                   help="bearer sent to the BACKENDS in place of the client's "
                        "(they are launched with VLLM_API_KEY set to it), so a "
                        "publicly-reachable replica port cannot bypass this "
                        "gateway's api-key check")
    p.add_argument("--prefix-routing", default="on",
                   help="on: send requests that share a prompt prefix to the same "
                        "replica while its load allows, so its prefix cache hits; off: "
                        "least-loaded only (env PANOFABRIC_GATEWAY_PREFIX_ROUTING)")
    p.add_argument("--prefix-routing-chars", type=int, default=PREFIX_CHARS,
                   help="characters from each end of a leading message (from the "
                        "start of a completions prompt) that make a request's prefix "
                        "(env PANOFABRIC_GATEWAY_PREFIX_ROUTING_CHARS)")
    p.add_argument("--agent-sessions", default="off",
                   help="on: a coding agent's session headers (Claude Code, Codex, "
                        "OpenCode) keep its requests on one replica, as X-Session-ID "
                        "does (env PANOFABRIC_GATEWAY_AGENT_SESSIONS)")
    p.add_argument("--small-targets", default="",
                   help="comma-separated base URLs of a small model's servers: chat "
                        "completions of at most PANOFABRIC_GATEWAY_SMALL_MAX_BYTES "
                        "(default 16384) go there, escalated to --targets when a "
                        "request offering tools gets no tool call (model routing)")
    p.add_argument("--small-backend", default="",
                   help="co-located: the arguments of the small model's server to "
                        "this gateway's own Python (`-m vllm.entrypoints.openai."
                        "api_server --model ...`), one shell-quoted string, run as a "
                        "second child for the first --small-targets")
    p.add_argument("--companion", action="append", default=[], metavar="NAME=URL",
                   help="another model on the endpoint's GPUs: a request whose `model` is "
                        "NAME goes to the server at URL (repeat for more)")
    p.add_argument("--companion-backend", action="append", default=[], metavar="ARGS",
                   help="co-located: the arguments of a companion's server to this gateway's "
                        "own Python, one shell-quoted string; one for each --companion, in "
                        "their order")
    p.add_argument("--prefill-targets", default="",
                   help="comma-separated base URLs of the servers that PREFILL for a "
                        "prefill/decode split; --targets then decode (both started "
                        "with vLLM's NixlConnector)")
    p.add_argument("--prefill-backend", default="",
                   help="co-located: the prefill server's command, one shell-quoted "
                        "string (it serves the first --prefill-targets)")
    p.add_argument("--gpu-split", default="",
                   help="co-located with --prefill-backend: P,D: the prefill server "
                        "takes the first P GPUs this process sees, the decode server "
                        "the next D")
    p.add_argument("--load-by", default="requests",
                   help="what a replica's load counts when routing: requests in flight, "
                        "or their size (body bytes) (env PANOFABRIC_GATEWAY_LOAD_BY)")
    p.add_argument("--goodput-first-token-ms", type=float, default=Slo().first_token_s * 1000,
                   help="goodput: an answer's first token within this many ms (env "
                        f"{_FIRST_TOKEN_ENV})")
    p.add_argument("--goodput-token-ms", type=float, default=Slo().token_s * 1000,
                   help="goodput: each later token within this many ms on average (env "
                        f"{_TOKEN_ENV})")
    return p


def launch_from(argv: list[str], env: Mapping[str, str]) -> Launch:
    """The launch `argv` (without the program name) and the environment `env` ask
    for; exits 2 with a message on a bad setting, as argparse does."""
    p = _parser()
    gateway_argv, backend = split_backend_argv(argv)
    args = p.parse_args(gateway_argv)
    if backend == []:
        p.error("nothing after `--`: give the backend command to run")
    prefill, gpu_split = _prefill(p, args, backend)
    small_targets = [t for t in args.small_targets.split(",") if t.strip()]
    # The gateway's own interpreter: a launcher rewrites the path of the backend's
    # command for the node, never one inside a flag's value.
    small_backend = ([sys.executable, *shlex.split(args.small_backend)]
                     if args.small_backend else None)
    if small_backend and (not small_targets or backend is None):
        p.error("--small-backend needs --small-targets and a backend after `--`")
    companions, companion_backends = _companions(p, args, backend)
    raw = env.get(_SMALL_BYTES_ENV) or str(_SMALL_BYTES)
    if not raw.isdigit() or int(raw) < 1:
        p.error(f"{_SMALL_BYTES_ENV} must be a number of bytes, 1 or more, not {raw!r}")
    prefix_chars = _prefix_chars(p, args, env)
    prices = _prices(p, env)
    rewrites = _rewrites(p, env)
    # Secrets come from the environment (argv is visible in `ps` and lands in
    # cloud job scripts/logs); the flags stay for standalone use.
    api_keys = env.get("PANOFABRIC_GATEWAY_API_KEYS", args.api_keys)
    admin_token = env.get("PANOFABRIC_GATEWAY_ADMIN_TOKEN",
                                 args.admin_token)
    key_set_env = env.get("PANOFABRIC_GATEWAY_KEY_SET", "")
    upstream_key = env.get("PANOFABRIC_GATEWAY_UPSTREAM_KEY", args.upstream_key)
    previous_keys = _previous_keys(p, env, upstream_key)
    if previous_keys and (small_targets or companions or args.prefill_targets.strip()):
        p.error(f"{_PREVIOUS_KEYS_ENV} cannot go with --small-targets, --companion or "
                "--prefill-targets: only --targets are switched to this gateway's key, "
                "so an earlier key would still work on those servers")
    gw = Gateway(
        [t for t in args.targets.split(",") if t.strip()],
        api_keys=[k for k in api_keys.split(",") if k.strip()],
        key_set=json.loads(key_set_env) if key_set_env else None,
        auth_required=(args.auth_required
                       or env.get("PANOFABRIC_GATEWAY_AUTH_REQUIRED") == "1"),
        admin_token=admin_token,
        upstream_key=upstream_key,
        previous_upstream_keys=previous_keys,
        served_name=args.served_name,
        max_inflight=int(env.get("PANOFABRIC_GATEWAY_MAX_INFLIGHT")
                         or args.max_inflight_per_target),
        read_timeout_s=float(env.get("PANOFABRIC_GATEWAY_READ_TIMEOUT_S")
                             or args.read_timeout_s),
        prefix_chars=prefix_chars,
        prices=prices,
        rewrites=rewrites,
        tls=_served(p, env),
        upstream_tls=upstream_from(env),
        agent_headers=_agent_headers(p, args, env),
        load_by=_load_by(p, args, env),
        small_targets=small_targets,
        small_max_bytes=int(raw),
        companions=companions,
        slo=_slo(p, args, env),
        tether_targets=_tether_targets(p, env),
        prefill_targets=[t for t in args.prefill_targets.split(",") if t.strip()],
        capture_dir=env.get(CAPTURE_DIR_ENV) or None,
        may_sleep=_on(p, env, SLEEP_ENV),
        continue_answers=_on(p, env, CONTINUE_ENV),
        max_connections=_at_least(p, env, _CONNECTIONS_ENV, args.max_connections,
                                  "--max-connections", 0),
        body_memory=_at_least(p, env, _BODY_MEMORY_ENV, args.body_memory_mb,
                              "--body-memory-mb", MAX_BODY // 1024**2) * 1024**2,
    )
    tether = _tether(p, env, gw)
    return Launch("127.0.0.1" if tether else args.host, args.port, gw, backend,
                  small_backend, tether, prefill=prefill, gpu_split=gpu_split,
                  companions=companion_backends)


def _companions(p: argparse.ArgumentParser, args: argparse.Namespace,
                backend: list[str] | None) -> tuple[dict[str, str], dict[str, list[str]]]:
    """(name -> its server's address, name -> its server's command) of the companions."""
    targets: dict[str, str] = {}
    for given in args.companion:
        name, _, url = given.partition("=")
        if not name or not url.startswith("http") or name == args.served_name \
                or name in targets:
            p.error(f"--companion {given!r}: give NAME=URL, with a name no other model of "
                    "this endpoint has")
        targets[name] = url
    if args.companion_backend and (backend is None
                                   or len(args.companion_backend) != len(targets)):
        p.error("--companion-backend: give one for each --companion, and a backend after `--`")
    return targets, {name: [sys.executable, *shlex.split(argv)]
                     for name, argv in zip(targets, args.companion_backend, strict=False)}


def _tether(p: argparse.ArgumentParser, env: Mapping[str, str],
           gw: Gateway) -> TetherConfig | None:
    """Tether mode's settings (None: off), and the `tether` capability when on. Exits
    naming what is missing when only some are set, and when the gateway serves no TLS:
    the tether routes clients by the server name in their TLS handshake."""
    try:
        tether = tether_config_from(env)
    except ValueError as err:
        p.error(str(err))
    if tether is None:
        return None
    if gw.tls is None:
        p.error(f"tether mode needs the gateway's TLS ({TLS_KEY_ENV} and {TLS_CHAIN_ENV})")
    gw.capabilities = (*gw.capabilities, "tether")
    return tether


def _on(p: argparse.ArgumentParser, env: Mapping[str, str], name: str) -> bool:
    """The on/off setting `name`; off when it is unset."""
    value = env.get(name) or "off"
    if value not in ("on", "off"):
        p.error(f"{name} must be on or off, not {value!r}")
    return value == "on"


def _tether_targets(p: argparse.ArgumentParser, env: Mapping[str, str]) -> TetherTargets | None:
    """Where replicas reached through the tether are dialed (tls.py), None when not set.
    Exits naming what is wrong: only one of the two variables set, a dial list that does
    not read, or no replica CA (the tether routes by the name in a TLS handshake, so a
    tethered replica is reached over TLS, and checked by that CA)."""
    try:
        tether = tether_targets_from(env)
    except ValueError as err:
        p.error(str(err))
    if tether and not env.get(UPSTREAM_CA_ENV):
        p.error(f"{TETHER_SUFFIX_ENV} needs {UPSTREAM_CA_ENV}: tethered replicas are "
                "reached over TLS")
    return tether


def _prefill(p: argparse.ArgumentParser, args: argparse.Namespace,
             backend: list[str] | None) -> tuple[list[str] | None, tuple[int, int] | None]:
    """The co-located prefill server's command and the GPU split (disagg.py)."""
    if args.gpu_split and not args.prefill_backend:
        p.error("--gpu-split needs --prefill-backend")
    if not args.prefill_backend:
        return None, None
    if backend is None:
        p.error("--prefill-backend runs co-located: give the decode server after `--`")
    if not args.prefill_targets.strip():
        p.error("--prefill-backend needs --prefill-targets (where it listens)")
    gpu_split = None
    if args.gpu_split:
        try:
            pre, dec = (int(n) for n in args.gpu_split.split(","))
        except ValueError:
            p.error(f"--gpu-split must be P,D (two GPU counts), not {args.gpu_split!r}")
        if pre < 1 or dec < 1:
            p.error(f"--gpu-split needs at least one GPU on each side, not {args.gpu_split!r}")
        gpu_split = (pre, dec)
    return shlex.split(args.prefill_backend), gpu_split


def _served(p: argparse.ArgumentParser, env: Mapping[str, str]) -> ServedCert | None:
    """The TLS the environment asks the gateway to serve; exits 2 when its key and
    chain do not go together, or only one is set (a gateway must never fall back to
    plain HTTP)."""
    try:
        return served_from(env)
    except ValueError as e:
        p.error(str(e))
    except ssl.SSLError as e:
        p.error(f"{TLS_CHAIN_ENV} is not a certificate chain for {TLS_KEY_ENV}: {e}")


def raise_open_files_limit(
        *, getrlimit: Callable[[int], tuple[int, int]] = resource.getrlimit,
        setrlimit: Callable[[int, tuple[int, int]], None] = resource.setrlimit) -> None:
    """Raise this process's open-file limit to its hard limit, as vLLM does for itself,
    so the gateway can hold as many requests in flight as its admission cap allows: each
    holds two sockets, its client's and its backend's. A host that refuses (macOS takes
    no unlimited soft limit, a sandbox may take no change) leaves the limit as it is,
    with a warning."""
    soft, hard = getrlimit(resource.RLIMIT_NOFILE)
    if soft == hard:
        return
    try:
        setrlimit(resource.RLIMIT_NOFILE, (hard, hard))
    except (ValueError, OSError) as err:
        logger.warning("open-file limit stays at %d (raising it to %d failed: %s); "
                       "requests in flight past about half of it will fail", soft, hard, err)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    raise_open_files_limit()
    launch = launch_from(sys.argv[1:], os.environ)
    if launch.backend:
        sys.exit(asyncio.run(serve_with_backend(launch.host, launch.port, launch.gateway,
                                                launch.backend,
                                                small_backend=launch.small_backend,
                                                companions=launch.companions,
                                                prefill=launch.prefill,
                                                gpu_split=launch.gpu_split,
                                                tether=launch.tether)))
    started = time.monotonic()
    try:
        asyncio.run(_serve(launch.host, launch.port, launch.gateway, launch.tether))
    except KeyboardInterrupt:
        logger.info("gateway shutting down after %.0fs",
                    time.monotonic() - started)
