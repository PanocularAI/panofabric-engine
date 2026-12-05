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
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import tempfile
from collections.abc import Callable, MutableMapping
from pathlib import Path

REPLICA_KEY_ENV = "PANOFABRIC_REPLICA_TLS_KEY"
REPLICA_CERT_ENV = "PANOFABRIC_REPLICA_TLS_CERT"
_FORWARDED = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)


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


def main(argv: list[str] | None = None, *,
         popen: Callable[[list[str]], subprocess.Popen] = subprocess.Popen) -> int:
    """Run the replica (see the module docstring); its exit code, as a shell reports a
    signal death (128 + the signal). The signals are caught before the child starts:
    one that arrives meanwhile is passed on as soon as it exists, never lost with the
    child left running."""
    command = tls_command(sys.argv[1:] if argv is None else argv, os.environ)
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
    try:
        child = popen(command)  # os.environ, without the two secrets
        for signum in early:
            child.send_signal(signum)
        code = child.wait()
    finally:
        shutil.rmtree(files, ignore_errors=True)
    return 128 - code if code < 0 else code


if __name__ == "__main__":
    sys.exit(main())
