"""The run's bucket, as the trainer and a HeLoCo parameter server reach it: settings
from the environment the control plane sets, the rclone calls, and the PFSAVE line each
kept save is reported on (``panoengine.train.save_upload`` has the details)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

DRAIN_S = 1800.0
MANIFEST = "manifest.json"
# The env names that hold a bucket's keys, as rclone reads them for any remote name.
_KEY_ENV = re.compile(r"RCLONE_CONFIG_[A-Z0-9_]+_(ACCESS_KEY_ID|SECRET_ACCESS_KEY)")

Report = Callable[..., None]


def report_save(**fields: object) -> None:
    """Print the PFSAVE line the control plane records the save from, in ONE write: other
    threads log to stdout too, and must not land inside it."""
    sys.stdout.write("PFSAVE " + json.dumps(fields) + "\n")
    sys.stdout.flush()


class UploadError(Exception):
    """An rclone call failed; the message is shown to the user."""


@dataclass(frozen=True)
class SaveSettings:
    dest: Literal["s3", "file"]
    remote: str | None = None
    drain_s: float = DRAIN_S

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> SaveSettings | None:
        dest = env.get("PF_CKPT_DEST", "")
        if not dest:
            return None
        if dest not in ("s3", "file"):
            raise ValueError(f"PF_CKPT_DEST must be s3 or file, not {dest!r}")
        remote = env.get("PF_CKPT_REMOTE") or None
        if dest == "s3" and remote is None:
            raise ValueError("PF_CKPT_DEST=s3 needs PF_CKPT_REMOTE")
        try:
            drain_s = float(env.get("PF_CKPT_DRAIN_S") or DRAIN_S)
        except ValueError:
            raise ValueError("PF_CKPT_DRAIN_S must be a number of seconds") from None
        if not drain_s > 0:
            raise ValueError("PF_CKPT_DRAIN_S must be more than 0")
        return cls(dest, remote, drain_s)


def _rclone_binary() -> str:
    """The venv's rclone (the engine env installs it next to python), else PATH's."""
    beside = Path(sys.executable).with_name("rclone")
    return str(beside) if beside.exists() else "rclone"


class Rclone:
    """The rclone calls a save makes, under ``remote`` (the run's root). Calls may come
    from several threads; ``kill`` stops every one running and refuses later ones, so
    an upload cut off at shutdown does not outlive the process."""

    def __init__(self, remote: str, *, binary: str | None = None, env=os.environ) -> None:
        self.remote = remote.rstrip("/")
        self.binary = binary or _rclone_binary()
        self._secrets = [v for k, v in env.items() if _KEY_ENV.fullmatch(k) and v]
        self._procs: set[subprocess.Popen] = set()
        self._lock = threading.Lock()
        self._killed = False

    def path(self, rel: str) -> str:
        return f"{self.remote}/{rel}" if rel else self.remote

    def put(self, local: Path, rel: str) -> None:
        self._run(["copyto", str(local), self.path(rel)])

    def put_bytes(self, data: bytes, rel: str) -> None:
        self._run(["rcat", self.path(rel)], data=data)

    def read_json(self, rel: str) -> dict:
        """The JSON object in the file ``rel`` (a manifest)."""
        return json.loads(self._run(["cat", self.path(rel)]))

    def get(self, rel: str, local: Path) -> None:
        """Download the folder ``rel`` into ``local``."""
        self._run(["copy", self.path(rel), str(local), "--transfers", "8"])

    def sizes(self, rel: str) -> dict[str, int]:
        """The files directly under ``rel`` with their sizes ({} when there is none)."""
        out = self._run(["lsjson", self.path(rel), "--files-only"], missing_ok=True)
        return {e["Path"]: e["Size"] for e in json.loads(out or "[]")}

    def complete(self, sub: str, kind: str, needs: set[str]) -> list[int]:
        """The ``<kind>-N`` dirs under ``sub`` holding every file in ``needs``, by N."""
        includes = [a for n in sorted(needs) for a in ("--include", f"/{kind}-*/{n}")]
        out = self._run(
            ["lsjson", self.path(sub), "-R", "--files-only", "--max-depth", "2", *includes],
            missing_ok=True,
        )
        found: dict[int, set[str]] = {}
        for e in json.loads(out or "[]"):
            top, _, name = e["Path"].partition("/")
            if m := re.fullmatch(rf"{kind}-(\d+)", top):
                found.setdefault(int(m.group(1)), set()).add(name)
        return sorted(n for n, names in found.items() if needs <= names)

    def dirs(self, sub: str, kind: str) -> list[int]:
        """Every ``<kind>-N`` dir under ``sub``, complete or not, by N."""
        out = self._run(["lsf", self.path(sub), "--dirs-only"], missing_ok=True)
        return sorted(
            int(m.group(1)) for d in out.split() if (m := re.fullmatch(rf"{kind}-(\d+)/?", d))
        )

    def delete_dir(self, rel: str) -> None:
        """Remove ``rel``: its manifest first, so it stops counting as complete."""
        self._run(["deletefile", self.path(f"{rel}/{MANIFEST}")], missing_ok=True)
        self._run(["purge", self.path(rel)], missing_ok=True)

    def prune(self, sub: str, kind: str, needs: set[str], keep: int) -> None:
        """Keep the newest ``keep`` complete ``<kind>-N`` dirs under ``sub``, and drop
        every dir older than the oldest of them (an upload that never finished)."""
        complete = self.complete(sub, kind, needs)
        if len(complete) <= keep:
            return
        for n in self.dirs(sub, kind):
            if n < complete[-keep]:
                self.delete_dir(f"{sub}/{kind}-{n}".lstrip("/"))

    def kill(self) -> None:
        with self._lock:
            self._killed = True
            for proc in self._procs:
                proc.kill()

    def _run(self, args: list[str], *, data: bytes | None = None, missing_ok=False) -> str:
        cmd = [self.binary, *args, "--config", "", "--s3-no-check-bucket", "--log-level", "ERROR"]
        with self._lock:
            if self._killed:
                raise UploadError("the upload was stopped at shutdown")
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE if data is not None else subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            self._procs.add(proc)
        try:
            out, err = proc.communicate(data)
        finally:
            with self._lock:
                self._procs.discard(proc)
        code = proc.returncode
        if code == 0:
            return out.decode()
        # rclone exits 3 for a directory that is not there; a bucket just lists nothing.
        if missing_ok and code in (3, 4):
            return ""
        if self._killed:
            raise UploadError("the upload was stopped at shutdown")
        raise UploadError(self._redact(err.decode(errors="replace")))

    def _redact(self, text: str) -> str:
        """rclone's last error line, without the bucket's keys in it."""
        lines = [ln for ln in text.strip().splitlines() if ln.strip()]
        msg = lines[-1] if lines else "rclone failed without saying why"
        msg = re.sub(r"^\S+ \S+ (ERROR|NOTICE|CRITICAL) ?: ", "", msg)
        for s in self._secrets:
            msg = msg.replace(s, "…")
        return msg[:500]
