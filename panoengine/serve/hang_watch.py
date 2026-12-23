# Copyright (c) Panocular AI.
#
# A model server that hangs, ended so that it is started again. ASGI middleware for the
# replica's vLLM server:
#
#   python -m vllm.entrypoints.openai.api_server ... \
#       --middleware panoengine.serve.hang_watch.HangWatch
#
# A server that crashes exits, and whoever runs it starts it again. One that hangs (a GPU
# kernel that never returns, a deadlock) keeps its process, its port and a /health that
# answers 200, and every request waits for ever. So this looks for progress: while
# requests are in flight, the numbers vLLM's engine reports about its own steps
# (_ENGINE_METRICS) must move. When none did for HANG_S, the process and its children
# (the engine runs in one, and would keep the GPU) are ended.
#
# HANG_S is far above any step of a working engine: a long prompt is computed in chunks,
# and each one moves the numbers. Nothing is counted while no request is in flight.
#
# The check runs in a thread, so it also sees an event loop that hangs.

from __future__ import annotations

import os
import signal
import sys
import threading
import time
from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any

HANG_S = 300.0
POLL_S = 10.0
EXIT_CODE = 70
# What the process says last; the control plane reads the cause from it.
HUNG = "panofabric: the model server hangs: no progress for {s:.0f} s with {n} request(s) waiting"
# The engine's own reports, one per step it takes. Not the counters a client moves (a
# request that is given up counts as finished whether the engine lives or not).
_ENGINE_METRICS = ("vllm:prompt_tokens", "vllm:generation_tokens", "vllm:iteration_tokens",
                   "vllm:num_requests_running", "vllm:num_requests_waiting",
                   "vllm:kv_cache_usage")

Scope = MutableMapping[str, Any]
ASGIApp = Callable[[Scope, Callable[[], Awaitable[Any]], Callable[[Any], Awaitable[None]]],
                   Awaitable[None]]
Marks = tuple[float, ...]


class Watch:
    """Whether the engine moves while requests wait: `hung` is asked every POLL_S."""

    def __init__(self, now: float) -> None:
        self._since = now
        self._marks: Marks = ()

    def hung(self, waiting: int, marks: Marks, now: float) -> bool:
        """Whether, at `now` with `waiting` requests in flight, the engine's numbers
        (`marks`) have stood still for HANG_S."""
        if not waiting or marks != self._marks:
            self._since, self._marks = now, marks
        return now - self._since >= HANG_S


class HangWatch:
    """The middleware (see the module comment)."""

    def __init__(self, app: ASGIApp) -> None:
        self._app = app
        self._waiting = 0
        threading.Thread(target=self._run, name="hang-watch", daemon=True).start()

    async def __call__(self, scope: Scope, receive: Callable, send: Callable) -> None:
        if scope["type"] != "http" or scope.get("method") != "POST":
            return await self._app(scope, receive, send)

        async def sending(message: Any) -> None:
            # A client that does not read holds its answer up, not the engine.
            self._waiting -= 1
            try:
                await send(message)
            finally:
                self._waiting += 1

        self._waiting += 1
        try:
            await self._app(scope, receive, sending)
        finally:
            self._waiting -= 1

    def _run(self) -> None:
        watch = Watch(time.monotonic())
        while True:
            time.sleep(POLL_S)
            if watch.hung(waiting := self._waiting, engine_marks(), time.monotonic()):
                print(HUNG.format(s=HANG_S, n=waiting), file=sys.stderr, flush=True)
                end_process()


def engine_marks() -> Marks:
    """The engine's numbers now (_ENGINE_METRICS), as this process's registry has them."""
    from prometheus_client import REGISTRY

    return tuple(sample.value for family in REGISTRY.collect()
                 if family.name.startswith(_ENGINE_METRICS)
                 for sample in family.samples if not sample.name.endswith("_created"))


def end_process() -> None:
    """End this process and every process it started, at once: a hung one does not react
    to being asked."""
    import psutil

    for child in psutil.Process().children(recursive=True):
        try:
            child.send_signal(signal.SIGKILL)
        except psutil.NoSuchProcess:
            pass   # gone meanwhile
    os._exit(EXIT_CODE)
