# Copyright (c) Panocular AI.
"""Run a replica's vLLM with the TLS its fleet's gateway checks.

    python -m panoengine.serve.replica_tls -- python -m vllm.entrypoints.openai.api_server ...

The control plane seals a fleet replica's key and certificate (signed by the fleet's
own CA) into its environment, PANOFABRIC_REPLICA_TLS_KEY and _CERT, as PEM. vLLM reads
TLS only from files: this writes both into a fresh private directory (mode 0700, the
files 0600), takes them out of the environment so neither vLLM nor model code inherits
them, and runs the command after `--` with --ssl-keyfile and --ssl-certfile added, as
its child: it forwards SIGTERM, SIGINT and SIGHUP to it, exits with its code, and
removes the directory once it has exited (best effort: not after a SIGKILL).

A replica on a machine that takes no inbound connections is reached through the tether
(panoengine/serve/tether): with the agent's PANOFABRIC_TETHER_* settings in its
environment, this also runs a tether agent in a thread, serving 127.0.0.1:<the command's
--port> to the tether's clients. The command never inherits those settings (the token
among them); vLLM keeps the address it binds.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable, MutableMapping
from contextlib import suppress
from pathlib import Path

from panoengine.serve.tether import agent as tether
from panoengine.serve.tether.protocol import run

REPLICA_KEY_ENV = "PANOFABRIC_REPLICA_TLS_KEY"
REPLICA_CERT_ENV = "PANOFABRIC_REPLICA_TLS_CERT"
_FORWARDED = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
_TETHER_PREFIX = "PANOFABRIC_TETHER_"


def _write_private(path: Path, text: str) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(text)


def tls_command(argv: list[str], env: MutableMapping[str, str]) -> list[str]:
    """The command to run: `argv`'s part after `--`, serving the key and certificate
    `env` holds, which are written to a private directory and removed from `env`.
    Raises SystemExit with a message when either is missing or no command is given."""
    if "--" not in argv or argv.index("--") == len(argv) - 1:
        raise SystemExit("usage: python -m panoengine.serve.replica_tls -- <vllm command>")
    command = argv[argv.index("--") + 1:]
    key, cert = env.pop(REPLICA_KEY_ENV, ""), env.pop(REPLICA_CERT_ENV, "")
    if not key or not cert:
        raise SystemExit(f"{REPLICA_KEY_ENV} and {REPLICA_CERT_ENV} must both be set")
    where = Path(tempfile.mkdtemp(prefix="pf-replica-tls-"))  # mode 0700
    _write_private(where / "key.pem", key)
    _write_private(where / "cert.pem", cert)
    return [*command, "--ssl-keyfile", str(where / "key.pem"),
            "--ssl-certfile", str(where / "cert.pem")]


def _port(command: list[str]) -> int | None:
    """The command's `--port N` or `--port=N` (the last one, as argparse reads it)."""
    port = None
    for i, arg in enumerate(command):
        if arg == "--port" and i + 1 < len(command):
            port = command[i + 1]
        elif arg.startswith("--port="):
            port = arg.removeprefix("--port=")
    return int(port) if port and port.isdigit() else None


def tether_agent(argv: list[str], env: MutableMapping[str, str]) -> tether.Agent | None:
    """The tether agent `env`'s PANOFABRIC_TETHER_* settings ask for, serving the
    command's --port on 127.0.0.1 (None: not tethered). Every PANOFABRIC_TETHER_* is
    taken out of `env` either way. Raises SystemExit with a message when the settings
    do not read or the command has no --port."""
    try:
        cfg = tether.config_from(env)
    except ValueError as err:
        raise SystemExit(str(err)) from None
    for name in [n for n in env if n.startswith(_TETHER_PREFIX)]:
        del env[name]
    if cfg is None:
        return None
    port = _port(argv[argv.index("--") + 1:] if "--" in argv else [])
    if port is None:
        raise SystemExit("tether mode needs the command's --port: the tether agent serves it")
    return tether.Agent(cfg, ("127.0.0.1", port))


def _start(agent: tether.Agent) -> Callable[[], None]:
    """Run `agent` in a daemon thread (on uvloop when installed); returns what stops it.
    It is stopped before this process exits: a daemon thread caught writing to stderr
    at interpreter shutdown can abort the process, and its exit code with it."""
    held: list = []
    ready = threading.Event()

    async def body() -> None:
        task = asyncio.create_task(agent.run())
        held.append((asyncio.get_running_loop(), task))
        ready.set()
        with suppress(asyncio.CancelledError):
            await task

    thread = threading.Thread(target=run, args=(body(),), name="tether-agent", daemon=True)
    thread.start()

    def stop() -> None:
        if ready.wait(5):
            loop, task = held[0]
            with suppress(RuntimeError):  # its loop has closed: the agent ended already
                loop.call_soon_threadsafe(task.cancel)
        thread.join(5)

    return stop


def main(argv: list[str] | None = None, *,
         popen: Callable[[list[str]], subprocess.Popen] = subprocess.Popen) -> int:
    """Run the replica (see the module docstring); its exit code, as a shell reports a
    signal death (128 + the signal). The signals are caught before the child starts:
    one that arrives meanwhile is passed on as soon as it exists, never lost with the
    child left running."""
    argv = sys.argv[1:] if argv is None else argv
    agent = tether_agent(argv, os.environ)  # before any file is written
    command = tls_command(argv, os.environ)
    files = Path(command[command.index("--ssl-keyfile") + 1]).parent
    child: subprocess.Popen | None = None
    early: list[int] = []

    def forward(signum: int, _frame: object) -> None:
        if child is None:
            early.append(signum)
        else:
            child.send_signal(signum)

    for sig in _FORWARDED:
        signal.signal(sig, forward)
    stop = _start(agent) if agent else None  # registers while the model loads
    try:
        child = popen(command)  # os.environ, without the secrets
        for signum in early:
            child.send_signal(signum)
        code = child.wait()
    finally:
        if stop:
            stop()
        shutil.rmtree(files, ignore_errors=True)
    return 128 - code if code < 0 else code


if __name__ == "__main__":
    sys.exit(main())
