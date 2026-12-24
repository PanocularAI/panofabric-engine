# Copyright (c) Panocular AI.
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
#
# More children, each until the gateway goes:
# - Model routing (model_routing.py): `--small-backend` names the small model's
#   server. It starts first and alone (two vLLM servers sharing a GPU size their
#   caches from what is free when they start, so one at a time).
# - Companions (app.py): each `--companion NAME=URL` with a `--companion-backend` starts
#   that model's server, one after the other and before the endpoint's own, for the same
#   reason.
# - A prefill/decode split on one machine (disagg.py): the decode server (after `--`)
#   and the prefill server (`--prefill-backend`) start together on their own GPUs
#   (`--gpu-split P,D`: the first P GPUs this process sees prefill, the next D decode).
# The gateway binds once every child is healthy and goes when any exits. In tether
# mode the tether agent starts first, so the route registers while the model loads
# (see start_tether).

from __future__ import annotations

import asyncio
import logging
import os
import signal
from collections.abc import Mapping
from types import MappingProxyType

import aiohttp
from aiohttp import web

from panoengine.serve.gateway.app import Gateway, bind
from panoengine.serve.gateway.disagg import split_devices
from panoengine.serve.gateway.fleet import PROBE_TIMEOUT_S
from panoengine.serve.gateway.tls import TLS_KEY_ENV
from panoengine.serve.tether.agent import TOKEN_ENV as TETHER_TOKEN_ENV
from panoengine.serve.tether.agent import Agent
from panoengine.serve.tether.agent import Config as TetherConfig

logger = logging.getLogger(__name__)

# The gateway's secrets a backend child never inherits, how often its /health is
# polled before the gateway binds, and how long it gets between SIGTERM and SIGKILL.
_GATEWAY_SECRETS = (
    "PANOFABRIC_GATEWAY_ADMIN_TOKEN", "PANOFABRIC_GATEWAY_KEY_SET", TLS_KEY_ENV,
    TETHER_TOKEN_ENV, "PANOFABRIC_GATEWAY_UPSTREAM_KEYS_PREVIOUS",
)
_BACKEND_POLL_S = 0.5
_BACKEND_STOP_S = 10.0


def split_backend_argv(argv: list[str]) -> tuple[list[str], list[str] | None]:
    """(gateway args, backend command or None): everything after the FIRST `--`
    is the backend's, any later `--` included (the backend may be a wrapper that
    passes args on to vLLM the same way)."""
    if "--" not in argv:
        return argv, None
    i = argv.index("--")
    return argv[:i], argv[i + 1 :]


def start_tether(tether: TetherConfig | None, port: int) -> asyncio.Task | None:
    """In tether mode, the tether agent serving the gateway's own port, as a task. It
    starts with the process, before the gateway binds: a client the tether hands it
    before then is refused (`fail`), and reaches nothing."""
    return asyncio.create_task(Agent(tether, ("127.0.0.1", port)).run()) if tether else None


async def _until_healthy(gw: Gateway, target: str, poll_s: float) -> None:
    """Return once `target`/health answers 2xx. No deadline: a model download
    can take long, and the control plane's own launch deadline covers it."""
    while True:
        try:
            async with gw.probe_http().get(
                f"{target}/health", timeout=aiohttp.ClientTimeout(total=PROBE_TIMEOUT_S)
            ) as resp:
                if 200 <= resp.status < 300:
                    return
        except (aiohttp.ClientError, TimeoutError):
            pass
        await asyncio.sleep(poll_s)


async def serve_with_backend(host: str, port: int, gw: Gateway, backend: list[str],
                              *, small_backend: list[str] | None = None,
                              companions: Mapping[str, list[str]] = MappingProxyType({}),
                              prefill: list[str] | None = None,
                              gpu_split: tuple[int, int] | None = None,
                              poll_s: float = _BACKEND_POLL_S,
                              tether: TetherConfig | None = None) -> int:
    """Co-located mode (see the module comment): `backend` serves gw's first target;
    `small_backend`, when given, the small fleet's first target (model routing);
    `companions`, the servers of gw's companions, by name;
    `prefill`, when given, the first prefill target, with `gpu_split` (prefill GPUs,
    decode GPUs) dividing this process's GPUs between the two. Returns the exit
    code."""
    loop = asyncio.get_running_loop()
    agent = start_tether(tether, port)
    stopped: asyncio.Future[int] = loop.create_future()  # -> the signal number

    def on_signal(sig: int) -> None:
        if not stopped.done():
            stopped.set_result(sig)

    # Before the children exist, so a teardown during the model download can't
    # kill the gateway and orphan a backend.
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, on_signal, sig)
    env = {k: v for k, v in os.environ.items() if k not in _GATEWAY_SECRETS}
    # Waves of (command, its environment, the target whose /health says it is
    # ready): a wave's children start together, the next wave once they are healthy.
    serving = [(backend, env, gw.targets[0])]
    if prefill is not None:
        if gw.prefill is None:
            raise ValueError("a prefill backend needs prefill targets")
        serving.append((prefill, env, gw.prefill.fleet.targets[0]))
        if gpu_split is not None:
            pre, dec = split_devices(os.environ.get("CUDA_VISIBLE_DEVICES"), *gpu_split)
            serving = [(serving[0][0], {**env, "CUDA_VISIBLE_DEVICES": dec}, serving[0][2]),
                       (serving[1][0], {**env, "CUDA_VISIBLE_DEVICES": pre}, serving[1][2])]
    waves = [serving]
    if small_backend is not None and gw.small is not None:
        waves.insert(0, [(small_backend, env, gw.small.targets[0])])
    waves[:0] = [[(argv, env, gw.companions[name].targets[0])]
                 for name, argv in companions.items()]
    fleets = [f for f in (gw.fleet, gw.small, gw.prefill and gw.prefill.fleet,
                          *gw.companions.values()) if f]
    children: list[asyncio.subprocess.Process] = []
    exits: list[asyncio.Future[int]] = []
    ready: asyncio.Future | None = None
    runner: web.AppRunner | None = None
    try:
        for wave in waves:
            # one at a time inside the try: a child that fails to start (its binary
            # missing) must not leave the others running
            for argv, e, _ in wave:
                children.append(await asyncio.create_subprocess_exec(*argv, env=e))
                exits.append(asyncio.ensure_future(children[-1].wait()))
            ready = asyncio.ensure_future(asyncio.gather(
                *(_until_healthy(gw, target, poll_s) for _, _, target in wave)))
            # cancelled when a child exits first: retrieve its outcome, or asyncio
            # logs "exception was never retrieved" for the gather
            ready.add_done_callback(lambda f: f.cancelled() or f.exception())
            await asyncio.wait({*exits, stopped, ready}, return_when=asyncio.FIRST_COMPLETED)
            if any(e.done() for e in exits) or stopped.done():
                break
            ready.result()  # re-raise if the poll itself broke: never bind blind
            # proven healthy just now: don't make the first requests wait for
            # the health loop to find that out again
            for _, _, target in wave:
                for fleet in fleets:
                    if target in fleet.healthy:
                        fleet.healthy[target] = True
        else:
            runner = await bind(host, port, gw)
            await asyncio.wait({*exits, stopped}, return_when=asyncio.FIRST_COMPLETED)
        child = next((c for c, e in zip(children, exits, strict=True) if e.done()), None)
        if child is None:
            logger.info("signalled: stopping the backend")
            return 128 + stopped.result()
        code = child.returncode
        logger.error("backend exited with %s; the gateway goes with it", code)
        # a serving backend never finishes on its own, so exit 0 is a failure
        # too; a signal death (negative code) exits as a shell would report it
        return (128 - code) if code < 0 else (code or 1)
    finally:
        if ready is not None:
            ready.cancel()
        stopped.cancel()
        if agent is not None:
            agent.cancel()
        for child, exited in zip(children, exits, strict=True):
            if child.returncode is None:
                child.terminate()
                if not (await asyncio.wait({exited}, timeout=_BACKEND_STOP_S))[0]:
                    child.kill()
                    await exited
        if runner is not None:
            await runner.cleanup()
        await gw.close()
