# Copyright (c) Panocular AI.
#
# The gateway's co-located mode: a backend command run as the gateway's child, in
# process and through `python -m panoengine.serve.gateway`, against a stand-in
# backend. Needs only aiohttp (no torch).

from __future__ import annotations

import asyncio
import json
import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Awaitable, Callable
from pathlib import Path

import pytest

from panoengine.serve.gateway import Gateway, split_backend_argv
from panoengine.serve.gateway.colocated import serve_with_backend

# ------------------------------------------------- co-located backend -- #

# A stand-in backend: serves /health on argv[1], 200 only once <dir>/healthy
# exists, records which gateway env it inherited (never the values) and its pid,
# and exits with the code written to <dir>/exit (a negative one: killed by that
# signal).
_STUB = """
import http.server, json, os, sys, threading, time
port, d = int(sys.argv[1]), sys.argv[2]
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if os.path.exists(os.path.join(d, "healthy")) else 503)
        self.end_headers()
    def log_message(self, *a):
        pass
srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
names = ("PANOFABRIC_GATEWAY_ADMIN_TOKEN", "PANOFABRIC_GATEWAY_KEY_SET",
         "PANOFABRIC_GATEWAY_TLS_KEY", "PANOFABRIC_TETHER_TOKEN", "VLLM_API_KEY")
with open(os.path.join(d, "env.tmp"), "w") as f:
    json.dump({"pid": os.getpid(), "has": {n: n in os.environ for n in names}}, f)
os.rename(os.path.join(d, "env.tmp"), os.path.join(d, "env.json"))
while not os.path.exists(os.path.join(d, "exit")):
    time.sleep(0.02)
code = int(open(os.path.join(d, "exit")).read())
if code < 0:
    os.kill(os.getpid(), -code)
sys.exit(code)
"""
_SECRET_ENV = {"PANOFABRIC_GATEWAY_ADMIN_TOKEN": "adm",
               "PANOFABRIC_GATEWAY_KEY_SET": '{"set_hash": "", "keys": []}',
               "PANOFABRIC_GATEWAY_TLS_KEY": "not-a-real-key",
               "VLLM_API_KEY": "up"}


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _listening(port: int) -> bool:
    try:
        socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
    except OSError:
        return False
    return True


async def _until(cond: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 10
    while not cond():
        assert time.monotonic() < deadline, "timed out"
        await asyncio.sleep(0.02)


def _stub(tmp_path: Path, backend_port: int) -> list[str]:
    return [sys.executable, "-c", _STUB, str(backend_port), str(tmp_path)]


def _colocated(tmp_path: Path, scenario: Callable[[int], Awaitable[None]]) -> None:
    """Run the co-located gateway in-process around `scenario(port)`."""
    async def main() -> None:
        port, backend_port = _free_port(), _free_port()
        gw = Gateway([f"http://127.0.0.1:{backend_port}"])
        task = asyncio.create_task(serve_with_backend(
            "127.0.0.1", port, gw, _stub(tmp_path, backend_port), poll_s=0.05))
        try:
            await _until(lambda: (tmp_path / "env.json").exists())
            await scenario(port)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(main())


def test_colocated_gateway_binds_only_once_the_backend_is_healthy(tmp_path):
    """The control plane reads a TCP connect to the port as "endpoint ready"."""
    async def scenario(port):
        await asyncio.sleep(0.3)  # several polls answered 503
        assert not _listening(port)
        (tmp_path / "healthy").touch()
        await _until(lambda: _listening(port))

    _colocated(tmp_path, scenario)


def test_colocated_backend_does_not_inherit_the_gateway_secrets(tmp_path, monkeypatch):
    for name, value in _SECRET_ENV.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("PANOFABRIC_TETHER_TOKEN", "tether-token")

    async def scenario(port):
        has = json.loads((tmp_path / "env.json").read_text())["has"]
        assert has == {"PANOFABRIC_GATEWAY_ADMIN_TOKEN": False,
                       "PANOFABRIC_GATEWAY_KEY_SET": False,
                       "PANOFABRIC_GATEWAY_TLS_KEY": False,
                       "PANOFABRIC_TETHER_TOKEN": False, "VLLM_API_KEY": True}

    _colocated(tmp_path, scenario)


def _gateway_cli(tmp_path: Path) -> tuple[subprocess.Popen, int]:
    port, backend_port = _free_port(), _free_port()
    repo = Path(__file__).resolve().parents[3]
    proc = subprocess.Popen(
        [sys.executable, "-m", "panoengine.serve.gateway", "--host", "127.0.0.1",
         "--port", str(port), "--targets", f"http://127.0.0.1:{backend_port}",
         "--served-name", "x", "--", *_stub(tmp_path, backend_port)],
        # The TLS key alone would stop the launch (it needs its chain): this one is plain.
        env={**os.environ, **{k: v for k, v in _SECRET_ENV.items() if "TLS" not in k},
             "PYTHONPATH": str(repo)},
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return proc, port


def _stop(proc: subprocess.Popen, tmp_path: Path) -> None:
    """After a failed test too: kill the gateway, tell any orphaned stub to exit."""
    proc.kill()
    proc.wait()
    if not (tmp_path / "exit").exists():
        (tmp_path / "exit").write_text("0")


@pytest.mark.parametrize(
    ("bind_first", "child_code", "gateway_code"),
    [(False, 3, 3), (True, 0, 1), (False, -signal.SIGKILL, 128 + signal.SIGKILL)],
)
def test_colocated_gateway_exits_when_its_backend_does(
        tmp_path, bind_first, child_code, gateway_code):
    """Exit 0 is a failure too: a serving backend never finishes on its own."""
    proc, port = _gateway_cli(tmp_path)
    try:
        asyncio.run(_until(lambda: (tmp_path / "env.json").exists()))
        if bind_first:
            (tmp_path / "healthy").touch()
            asyncio.run(_until(lambda: _listening(port)))
        (tmp_path / "exit").write_text(str(child_code))
        assert proc.wait(timeout=10) == gateway_code
    finally:
        _stop(proc, tmp_path)


def test_colocated_gateway_stops_its_backend_on_sigterm(tmp_path):
    proc, _port = _gateway_cli(tmp_path)
    try:
        asyncio.run(_until(lambda: (tmp_path / "env.json").exists()))
        child = json.loads((tmp_path / "env.json").read_text())["pid"]
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=15) == 128 + signal.SIGTERM
        with pytest.raises(ProcessLookupError):
            os.kill(child, 0)
    finally:
        _stop(proc, tmp_path)


def test_backend_command_keeps_its_own_double_dash():
    argv = ["--port", "8000", "--", "python", "-m", "panoengine.serve.weights",
            "--dest", "/w", "--", "--port", "8001"]
    assert split_backend_argv(argv) == (
        ["--port", "8000"],
        ["python", "-m", "panoengine.serve.weights", "--dest", "/w", "--",
         "--port", "8001"])


# ------------------------------------------------ with a small model -- #


def test_with_a_small_model_it_starts_first_and_both_must_be_healthy(tmp_path):
    """Model routing: the small model's server starts first, the model's own once the
    small one is healthy, and the gateway binds once both are; it goes when either
    backend exits, stopping the other."""
    small, large = tmp_path / "small", tmp_path / "large"
    small.mkdir()
    large.mkdir()

    async def main() -> None:
        port, small_port, large_port = _free_port(), _free_port(), _free_port()
        gw = Gateway([f"http://127.0.0.1:{large_port}"],
                     small_targets=[f"http://127.0.0.1:{small_port}"])
        task = asyncio.create_task(serve_with_backend(
            "127.0.0.1", port, gw, _stub(large, large_port),
            small_backend=_stub(small, small_port), poll_s=0.05))
        try:
            await _until(lambda: (small / "env.json").exists())
            await asyncio.sleep(0.3)
            assert not (large / "env.json").exists()
            (small / "healthy").touch()
            await _until(lambda: (large / "env.json").exists())
            await asyncio.sleep(0.3)
            assert not _listening(port)
            (large / "healthy").touch()
            await _until(lambda: _listening(port))
            large_pid = json.loads((large / "env.json").read_text())["pid"]
            (small / "exit").write_text("3")
            assert await asyncio.wait_for(task, 15) == 3
            with pytest.raises(ProcessLookupError):
                os.kill(large_pid, 0)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            for d in (small, large):
                if not (d / "exit").exists():
                    (d / "exit").write_text("0")

    asyncio.run(main())
