# Copyright (c) Panocular AI.
#
# A model server that hangs is ended (serve/hang_watch.py): what counts as hanging, what
# the middleware counts as waiting, and that the process goes with its children.

from __future__ import annotations

import asyncio
import subprocess
import sys

import pytest
from prometheus_client import REGISTRY, Counter, Gauge

from panoengine.serve import hang_watch
from panoengine.serve.hang_watch import EXIT_CODE, HANG_S, HangWatch, Watch, engine_marks


def test_requests_waiting_with_no_progress_for_long_enough_is_a_hang():
    watch = Watch(0.0)
    assert not watch.hung(1, (5.0,), 10.0)
    assert not watch.hung(1, (5.0,), 10.0 + HANG_S - 1)
    assert watch.hung(1, (5.0,), 10.0 + HANG_S)


@pytest.mark.parametrize(("waiting", "marks"), [
    (0, (5.0,)),   # nobody waits: an idle engine stands still
    (3, (6.0,)),   # it moved
])
def test_an_idle_or_a_moving_engine_starts_the_count_again(waiting, marks):
    watch = Watch(0.0)
    watch.hung(1, (5.0,), 10.0)
    assert not watch.hung(waiting, marks, 10.0 + HANG_S)
    assert not watch.hung(1, marks, 9.0 + 2 * HANG_S)
    assert watch.hung(1, marks, 10.0 + 2 * HANG_S)


def test_only_the_engines_own_numbers_count_as_progress():
    gauge = Gauge("vllm:num_requests_running", "")
    given_up = Counter("vllm:request_success", "")
    try:
        gauge.set(3)
        before = engine_marks()
        given_up.inc()
        assert engine_marks() == before
        gauge.set(4)
        assert engine_marks() != before
    finally:
        REGISTRY.unregister(gauge)
        REGISTRY.unregister(given_up)


def test_the_middleware_counts_the_posts_in_flight(monkeypatch):
    monkeypatch.setattr(hang_watch.HangWatch, "_run", lambda self: None)
    seen: list[int] = []

    async def app(scope, receive, send):
        seen.append(watch._waiting)
        if scope.get("fails"):
            raise RuntimeError

    watch = HangWatch(app)

    async def main() -> None:
        await watch({"type": "http", "method": "POST"}, None, None)
        await watch({"type": "http", "method": "GET"}, None, None)
        await watch({"type": "lifespan"}, None, None)
        with pytest.raises(RuntimeError):
            await watch({"type": "http", "method": "POST", "fails": True}, None, None)

    asyncio.run(main())
    assert seen == [1, 0, 0, 1]
    assert watch._waiting == 0


def test_a_client_that_does_not_read_is_not_waited_for(monkeypatch):
    """The engine is done; only the client holds the answer up."""
    monkeypatch.setattr(hang_watch.HangWatch, "_run", lambda self: None)
    during: list[int] = []

    async def app(scope, receive, send):
        await send({"type": "http.response.body"})
        during.append(watch._waiting)

    async def send(message):
        during.append(watch._waiting)

    watch = HangWatch(app)
    asyncio.run(watch({"type": "http", "method": "POST"}, None, send))
    assert (during, watch._waiting) == ([0, 1], 0)


def test_a_hung_server_says_so_and_goes_with_its_children():
    code = (
        "import subprocess, sys, time\n"
        "from panoengine.serve import hang_watch as h\n"
        "h.HANG_S, h.POLL_S = 0.05, 0.01\n"
        "h.engine_marks = lambda: (1.0,)\n"
        "child = subprocess.Popen(['sleep', '60'])\n"
        "print(child.pid, flush=True)\n"
        "h.HangWatch(None)._waiting = 2\n"
        "time.sleep(30)\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          timeout=20, check=False)
    assert done.returncode == EXIT_CODE
    assert "the model server hangs" in done.stderr and "2 request(s) waiting" in done.stderr
    state = subprocess.run(["ps", "-o", "stat=", "-p", done.stdout.strip()],
                           capture_output=True, text=True, check=False).stdout.strip()
    assert state in ("", "Z", "ZN")   # ended (perhaps not reaped yet by whoever took it)
