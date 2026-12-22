"""The run's bucket, as the trainer and a HeLoCo parameter server reach it: settings
from the environment the control plane sets, the rclone calls, and the PFSAVE line each
kept save is reported on (``panoengine.train.save_upload`` has the details).

The bucket's keys are either in the environment (``RCLONE_CONFIG_<REMOTE>_*``) or, with
an AWS role, short-lived ones the control plane hands out::

    PF_CKPT_CREDENTIALS_URL=<control plane>/v1/runs/<run>/storage-credentials
    PF_CKPT_CREDENTIALS_TOKEN=<the run's token, sent as a bearer token>

answered with ``{"access_key_id", "secret_access_key", "session_token", "expires_at"}``
(unix seconds). They are fetched before the first rclone call and again once less than
``REFRESH_S`` is left, once per process for every remote that uses them."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

DRAIN_S = 1800.0
# Short-lived keys are fetched again once less than this is left (they last an hour). If
# that fails, the current ones are used while more than KEEP_S is left, and the fetch is
# tried again RETRY_S later: a control plane restarting mid-run must not cost a save.
REFRESH_S = 1800.0
KEEP_S = 300.0
RETRY_S = 60.0
MANIFEST = "manifest.json"
# The env names that hold a bucket's keys, as rclone reads them for any remote name.
_KEY_ENV = re.compile(r"RCLONE_CONFIG_[A-Z0-9_]+_(ACCESS_KEY_ID|SECRET_ACCESS_KEY)")

Report = Callable[..., None]
logger = logging.getLogger(__name__)


def report_save(**fields: object) -> None:
    """Print the PFSAVE line the control plane records the save from, in ONE write: other
    threads log to stdout too, and must not land inside it."""
    sys.stdout.write("PFSAVE " + json.dumps(fields) + "\n")
    sys.stdout.flush()


class UploadError(Exception):
    """An rclone call failed; the message is shown to the user."""


class _Keys:
    """Short-lived bucket keys from the control plane (see the module docstring)."""

    def __init__(self, url: str, token: str) -> None:
        self.url = url
        self._token = token
        self._lock = threading.Lock()
        self._keys: dict[str, str] = {}
        self._expires = 0.0
        self._retry_at = 0.0

    def get(self) -> dict[str, str]:
        """``{access_key_id, secret_access_key, session_token}``, fresh enough.

        ponytail: keys are fixed for one rclone process, which gets at least 30 minutes
        of them (5 after a failed refresh). A single call longer than that (a huge shard
        on a slow link, a large resume copy) fails on expired keys, and its retries reuse
        them. Give rclone a credentials helper if calls get that long (3.4)."""
        with self._lock:
            now = time.time()
            left = self._expires - now
            if left < REFRESH_S and (left < KEEP_S or now >= self._retry_at):
                try:
                    self._keys, self._expires = self._fetch()
                except UploadError as e:
                    if left < KEEP_S:
                        raise
                    self._retry_at = now + RETRY_S
                    logger.warning(
                        "%s; the current bucket keys last %d more minutes", e, left // 60
                    )
            return dict(self._keys)

    def renew(self) -> float:
        """Fetch new keys for a call that may take long, whatever is left of the current
        ones; returns how many seconds it may (KEEP_S less than they last). Refused, the
        current ones do while they last."""
        with self._lock:
            try:
                self._keys, self._expires = self._fetch()
            except UploadError as e:
                if self._expires - time.time() < KEEP_S:
                    raise
                logger.warning("%s; going on with the current bucket keys", e)
            return self._expires - time.time() - KEEP_S

    def _fetch(self) -> tuple[dict[str, str], float]:
        req = urllib.request.Request(self.url, headers={"Authorization": f"Bearer {self._token}"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                body = json.loads(resp.read())
            keys = {k: str(body[k]) for k in ("access_key_id", "secret_access_key", "session_token")}
            return keys, float(body["expires_at"])
        except urllib.error.HTTPError as e:
            raise UploadError(
                f"the control plane refused fresh bucket keys (HTTP {e.code}): {_detail(e)}"
            ) from None
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise UploadError(f"could not get fresh bucket keys from the control plane: {e}") from None


def _detail(e: urllib.error.HTTPError) -> str:
    try:
        return str(json.loads(e.read())["detail"])[:300]
    except (OSError, ValueError, KeyError, TypeError):
        return str(e.reason or "no reason given")


_SHARED_KEYS: dict[tuple[str, str], _Keys] = {}
_SHARED_LOCK = threading.Lock()


def _keys_from(env: Mapping[str, str]) -> _Keys | None:
    url, token = env.get("PF_CKPT_CREDENTIALS_URL"), env.get("PF_CKPT_CREDENTIALS_TOKEN")
    if not url or not token:
        return None
    with _SHARED_LOCK:
        return _SHARED_KEYS.setdefault((url, token), _Keys(url, token))


@dataclass(frozen=True)
class SaveSettings:
    dest: Literal["s3", "file"]
    remote: str | None = None
    drain_s: float = DRAIN_S
    optional: bool = False
    """The run can do without its saves: no failure of one may end it. For trainers only; a
    parameter server's saves never end its run, and one it starts from is never optional."""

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
        return cls(dest, remote, drain_s, env.get("PF_CKPT_OPTIONAL") == "1")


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
        self._keys = _keys_from(env)
        # rclone reads a remote's settings from RCLONE_CONFIG_<NAME>_*.
        self._config = f"RCLONE_CONFIG_{self.remote.split(':', 1)[0].upper()}_"
        self._procs: set[subprocess.Popen] = set()
        self._lock = threading.Lock()
        self._killed = False
        self._local = threading.local()

    @contextmanager
    def deadline(self, seconds: float) -> Iterator[None]:
        """Calls made in this block, on this thread, end within ``seconds`` of its start:
        one still running then is killed and raises UploadError. Calls on other threads
        (the uploads) keep rclone's own, much longer, timeouts."""
        self._local.until = time.monotonic() + seconds
        try:
            yield
        finally:
            self._local.until = None

    def renew_keys(self) -> float:
        """Before a long call: new keys if they are short-lived. How many seconds the call
        may take with them (keys that last: any)."""
        return math.inf if self._keys is None else self._keys.renew()

    def path(self, rel: str) -> str:
        return f"{self.remote}/{rel}" if rel else self.remote

    def folder(self, rel: str) -> str:
        """``rel`` as a folder. The trailing ``/`` stops rclone asking first whether the
        path is a file, which S3 answers 403 (not 404) to keys that may list only a
        folder, and rclone then takes for a file."""
        return self.path(rel).rstrip("/") + "/"

    # Never ask for an object that may not be there: S3 answers 403, not 404, to a caller
    # that may list only a folder (a run's session policy, or the customer's role).
    def put(self, local: Path, rel: str) -> None:
        self._run(["copyto", str(local), self.path(rel), "--no-check-dest"])

    def put_bytes(self, data: bytes, rel: str) -> None:
        self._run(["rcat", self.path(rel)], data=data)

    def read_json(self, rel: str) -> dict:
        """The JSON object in the file ``rel`` (a manifest)."""
        return json.loads(self._run(["cat", self.path(rel)]))

    def get(self, rel: str, local: Path) -> None:
        """Download the folder ``rel`` into ``local``."""
        self._run(["copy", self.folder(rel), str(local), "--transfers", "8"])

    def get_files(self, rel: str, names: list[str], local: Path) -> None:
        """Download exactly ``names`` (paths under the folder ``rel``) into ``local``,
        asking for no listing (rclone looks each one up)."""
        with tempfile.NamedTemporaryFile("w", suffix=".files") as listing:
            listing.write("".join(f"{n}\n" for n in names))
            listing.flush()
            self._run(["copy", self.folder(rel), str(local), "--files-from-raw", listing.name,
                       "--no-traverse", "--transfers", "8"])  # fmt: skip

    def sizes(self, rel: str) -> dict[str, int]:
        """The files directly under ``rel`` with their sizes ({} when there is none)."""
        out = self._run(["lsjson", self.folder(rel), "--files-only"], missing_ok=True)
        return {e["Path"]: e["Size"] for e in json.loads(out or "[]")}

    def complete(self, sub: str, kind: str, needs: set[str]) -> list[int]:
        """The ``<kind>-N`` dirs under ``sub`` holding every file in ``needs``, by N."""
        includes = [a for n in sorted(needs) for a in ("--include", f"/{kind}-*/{n}")]
        out = self._run(
            ["lsjson", self.folder(sub), "-R", "--files-only", "--max-depth", "2", *includes],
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
        out = self._run(["lsf", self.folder(sub), "--dirs-only"], missing_ok=True)
        return sorted(
            int(m.group(1)) for d in out.split() if (m := re.fullmatch(rf"{kind}-(\d+)/?", d))
        )

    def delete_dir(self, rel: str) -> None:
        """Remove ``rel``: its manifest first, so it stops counting as complete."""
        self._run(["delete", self.folder(rel), "--include", f"/{MANIFEST}"], missing_ok=True)
        self._run(["purge", self.folder(rel)], missing_ok=True)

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
        env = self._env()
        with self._lock:
            if self._killed:
                raise UploadError("the upload was stopped at shutdown")
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE if data is not None else subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
            )
            self._procs.add(proc)
        until = getattr(self._local, "until", None)
        try:
            try:
                out, err = proc.communicate(
                    data, timeout=None if until is None else max(0.0, until - time.monotonic())
                )
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()  # not its pipes: a child of a wrapper may still hold them
                raise UploadError(f"the bucket did not answer in time ({args[0]})") from None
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

    def _env(self) -> dict[str, str] | None:
        """The env for one rclone call: this process's, with fresh keys when they are
        short-lived (None: rclone inherits it as it is)."""
        if self._keys is None:
            return None
        keys = self._keys.get()
        self._secrets.extend(v for v in keys.values() if v not in self._secrets)
        return {**os.environ, **{self._config + k.upper(): v for k, v in keys.items()}}

    def _redact(self, text: str) -> str:
        """rclone's last error line, without the bucket's keys in it."""
        lines = [ln for ln in text.strip().splitlines() if ln.strip()]
        msg = lines[-1] if lines else "rclone failed without saying why"
        msg = re.sub(r"^\S+ \S+ (ERROR|NOTICE|CRITICAL) ?: ", "", msg)
        for s in self._secrets:
            msg = msg.replace(s, "…")
        return msg[:500]
