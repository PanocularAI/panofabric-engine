"""Training saves kept where the run's storage destination says, by the trainer itself.

The control plane turns this on per run through the environment (``install_from_env``)::

    PF_CKPT_DEST=s3     PF_CKPT_REMOTE=<rclone remote>:<bucket>/<prefix>/<workspace>/<run>
                        RCLONE_CONFIG_<REMOTE>_* (the bucket's endpoint and keys)
    PF_CKPT_DEST=file   the checkpoint folder is already on the destination's shared disk
    [PF_CKPT_DRAIN_S=<seconds the trainer waits for its uploads at its end, default 1800>]

**s3.** After each save, every rank uploads the shards it wrote itself
(``__<rank>_*.distcp``) with rclone, on a background thread, so training goes on. Global
rank 0 then waits until every shard the save's ``.metadata`` lists is in the bucket,
uploads ``.metadata`` and writes ``manifest.json`` last: a step is complete once its
manifest is there. Every replica uploads into the same ``<run>/step-N``: only the replica
that owns the checkpoint saves a step. The bucket keeps the run's newest ``KEEP_REMOTE``
complete steps. A step not uploaded yet stays on local disk past ``keep_latest_k``
(torchtitan's ``purge_exempt``), at most ``MAX_WAITING`` of them queued; past that the
oldest queued one is dropped and reported failed, so a slow bucket never fills the disk.

**file.** Rank 0 writes ``manifest.json`` into the step's folder; nothing is copied.

At its end the trainer waits up to ``PF_CKPT_DRAIN_S`` for the uploads (``drain``), so
the job ending means they are done. Each save's outcome is ONE stdout line from rank 0::

    PFSAVE {"replica": 0, "step": 100, "status": "ready", "size_bytes": 123, "resumable": true}
    PFSAVE {"replica": 0, "step": 100, "status": "failed", "error": "..."}
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

from panoengine.train.export import _cause, export_group

logger = logging.getLogger(__name__)

KEEP_REMOTE = 3
DRAIN_S = 1800.0
# How often rank 0 lists the bucket while it waits for the other ranks' shards.
POLL_S = 10.0
# Uploads queued behind the running one on rank 0. Past it the oldest queued is dropped.
MAX_WAITING = 2
MANIFEST = "manifest.json"
SHARD = re.compile(r"__(\d+)_\d+\.distcp")
STEP_DIR = re.compile(r"step-(\d+)/?")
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
    """The rclone calls a save makes, under ``remote`` (the run's root). One call runs at
    a time; ``kill`` stops it, so an upload cut off at the trainer's end does not outlive
    the trainer."""

    def __init__(self, remote: str, *, binary: str | None = None, env=os.environ) -> None:
        self.remote = remote.rstrip("/")
        self.binary = binary or _rclone_binary()
        self._secrets = [v for k, v in env.items() if _KEY_ENV.fullmatch(k) and v]
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._killed = False

    def path(self, rel: str) -> str:
        return f"{self.remote}/{rel}"

    def put(self, local: Path, rel: str) -> None:
        self._run(["copyto", str(local), self.path(rel)])

    def put_bytes(self, data: bytes, rel: str) -> None:
        self._run(["rcat", self.path(rel)], data=data)

    def sizes(self, rel: str) -> dict[str, int]:
        """The files directly under ``rel`` with their sizes ({} when there is none)."""
        out = self._run(["lsjson", self.path(rel), "--files-only"], missing_ok=True)
        return {e["Path"]: e["Size"] for e in json.loads(out or "[]")}

    def complete_steps(self) -> list[int]:
        """The run's steps with both a manifest and a ``.metadata``, in order."""
        out = self._run(
            ["lsjson", self.remote, "-R", "--files-only", "--max-depth", "2",
             "--include", f"/step-*/{MANIFEST}", "--include", "/step-*/.metadata"],
            missing_ok=True,
        )  # fmt: skip
        found: dict[int, set[str]] = {}
        for e in json.loads(out or "[]"):
            top, _, name = e["Path"].partition("/")
            if m := STEP_DIR.fullmatch(top):
                found.setdefault(int(m.group(1)), set()).add(name)
        return sorted(s for s, names in found.items() if {MANIFEST, ".metadata"} <= names)

    def all_steps(self) -> list[int]:
        out = self._run(["lsf", self.remote, "--dirs-only"], missing_ok=True)
        return sorted(int(m.group(1)) for d in out.split() if (m := STEP_DIR.fullmatch(d)))

    def delete_step(self, step: int) -> None:
        """Remove ``step``: its manifest first, so it stops counting as complete."""
        self._run(["deletefile", self.path(f"step-{step}/{MANIFEST}")], missing_ok=True)
        self._run(["purge", self.path(f"step-{step}")], missing_ok=True)

    def kill(self) -> None:
        with self._lock:
            self._killed = True
            if self._proc is not None:
                self._proc.kill()

    def _run(self, args: list[str], *, data: bytes | None = None, missing_ok=False) -> str:
        cmd = [self.binary, *args, "--config", "", "--s3-no-check-bucket", "--log-level", "ERROR"]
        with self._lock:
            if self._killed:
                raise UploadError("the upload was stopped at the trainer's end")
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE if data is not None else subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        try:
            out, err = self._proc.communicate(data)
        finally:
            with self._lock:
                code, self._proc = self._proc.returncode, None
        if code == 0:
            return out.decode()
        # rclone exits 3 for a directory that is not there; a bucket just lists nothing.
        if missing_ok and code in (3, 4):
            return ""
        if self._killed:
            raise UploadError("the upload was stopped at the trainer's end")
        raise UploadError(self._redact(err.decode(errors="replace")))

    def _redact(self, text: str) -> str:
        """rclone's last error line, without the bucket's keys in it."""
        lines = [ln for ln in text.strip().splitlines() if ln.strip()]
        msg = lines[-1] if lines else "rclone failed without saying why"
        msg = re.sub(r"^\S+ \S+ (ERROR|NOTICE|CRITICAL) ?: ", "", msg)
        for s in self._secrets:
            msg = msg.replace(s, "…")
        return msg[:500]


@dataclass
class _Job:
    step: int
    folder: Path
    future: object | None = None
    started: bool = False


def _expected(step_dir: Path) -> tuple[dict[str, int], bool]:
    """Every file the save in ``step_dir`` wrote with its size (the end of its last
    tensor), and whether it holds the training state (DCP flattens keys)."""
    from torch.distributed.checkpoint import FileSystemReader

    md = FileSystemReader(str(step_dir)).read_metadata()
    sizes: dict[str, int] = {}
    for info in md.storage_data.values():
        end = info.offset + info.length
        sizes[info.relative_path] = max(sizes.get(info.relative_path, 0), end)
    return sizes, "train_state.step" in md.state_dict_metadata


def _rank() -> int:
    import torch.distributed as dist

    return dist.get_rank() if dist.is_initialized() else 0


class SaveUpload:
    """Keeps a trainer's saves per ``settings`` (see the module docstring). Nothing here
    stops training: a failed upload is reported on its step and the next save tries
    again."""

    def __init__(
        self,
        settings: SaveSettings,
        *,
        replica: int,
        dp_world_size: int,
        group_size: int,
        keep: int,
        rclone: Rclone | None = None,
        rank: int | None = None,
        report: Report = report_save,
        poll_s: float = POLL_S,
    ) -> None:
        self.settings = settings
        self.replica = replica
        self.dp_world_size = dp_world_size
        self.group_size = group_size
        self.keep = keep
        self.rank = _rank() if rank is None else rank
        self.report = report
        self.poll_s = poll_s
        if settings.dest == "s3" and rclone is None:
            assert settings.remote is not None
            rclone = Rclone(settings.remote)
        self.rclone = rclone
        self._jobs: deque[_Job] = deque()
        self._held: set[int] = set()  # rank 0: steps whose local copy must stay
        self._done: list[_Job] = []  # saves this rank finished, oldest first
        self._cv = threading.Condition()
        self._closing = False
        self._deadline: float | None = None
        self._thread = threading.Thread(target=self._work, daemon=True, name="pf-save-upload")
        self._thread.start()

    @property
    def uploads(self) -> bool:
        return self.settings.dest == "s3"

    def install(self, engine) -> None:
        """Wrap ``engine.save_checkpoint`` so each save is kept right after it is written,
        and, on rank 0, hold a step on local disk until it is in the bucket."""
        save = engine.save_checkpoint
        checkpointer = engine.checkpointer

        def save_then_keep(*, last_step: bool = False) -> bool:
            saved = save(last_step=last_step)
            if saved:
                step = engine.num_completed_steps
                folder = Path(checkpointer.folder) / f"step-{step}"
                # Taken now: the next save would replace it.
                self.saved(step, folder, getattr(checkpointer, "save_future", None))
            return saved

        engine.save_checkpoint = save_then_keep
        if self.uploads and self.rank == 0:
            prior = checkpointer.purge_exempt
            checkpointer.purge_exempt = lambda s: self.held(s) or bool(prior and prior(s))

    def held(self, step: int) -> bool:
        with self._cv:
            return step in self._held

    def saved(self, step: int, folder: Path, future=None) -> None:
        """Queue the save of ``step`` in ``folder`` (a pending async write's ``future``)."""
        if not self.uploads and self.rank != 0:
            return  # a folder destination: only rank 0 has anything to write
        dropped: list[int] = []
        with self._cv:
            self._jobs.append(_Job(step, folder, future))
            if self.uploads and self.rank == 0:
                self._held.add(step)
                waiting = [j for j in self._jobs if not j.started]
                for job in waiting[: max(0, len(waiting) - MAX_WAITING)]:
                    self._jobs.remove(job)
                    self._held.discard(job.step)
                    dropped.append(job.step)
            self._cv.notify_all()
        for gone in dropped:
            self._fail(gone, "a newer save replaced it before its upload started")

    def drain(self, *, barrier: bool) -> None:
        """At the trainer's end: wait up to ``drain_s`` for the queued saves, then stop
        the rest and report them failed. ``barrier`` (training ended normally) then
        waits for every rank, so no node's exit takes the job down while rank 0 still
        writes a manifest. Never raises."""
        group = None
        try:
            if barrier:
                # Every rank makes it here together; the timeout outlasts rank 0's wait.
                group = export_group(timeout=timedelta(seconds=self.settings.drain_s + 120))
            with self._cv:
                self._deadline = time.monotonic() + self.settings.drain_s
                self._closing = True
                self._cv.notify_all()
            self._thread.join(self.settings.drain_s)
            if self._thread.is_alive():
                if self.rclone is not None:
                    self.rclone.kill()
                self._thread.join(30)
                with self._cv:
                    left = [j.step for j in self._jobs]
                    self._jobs.clear()
                for step in left:
                    self._fail(
                        step,
                        f"the upload did not finish within {self.settings.drain_s:.0f}s "
                        "of training's end",
                    )
            if group is not None:
                import torch.distributed as dist

                dist.barrier(group=group)
        except Exception:  # boundary: the trainer's exit must not fail on this
            logger.exception("waiting for the save uploads at the trainer's end failed")
        finally:
            if group is not None:
                from panoengine.train.export import _destroy

                _destroy(group)

    # ------------------------------------------------------------ the upload thread

    def _work(self) -> None:
        while True:
            with self._cv:
                while not self._jobs and not self._closing:
                    self._cv.wait()
                if not self._jobs:
                    return
                job = self._jobs[0]
                job.started = True
            try:
                self._keep(job)
            except Exception as e:  # thread boundary: reported on the step
                logger.exception("keeping the step %d save failed", job.step)
                self._fail(job.step, _cause(e))
            finally:
                with self._cv:
                    if self._jobs and self._jobs[0] is job:
                        self._jobs.popleft()
                    self._held.discard(job.step)
                    self._done.append(job)
            if self.uploads and self.rank != 0:
                self._drop_local_shards()

    def _keep(self, job: _Job) -> None:
        if job.future is not None:
            job.future.result()  # an async save: its files are written when it is done
        name = f"step-{job.step}"
        if self.uploads:
            assert self.rclone is not None
            for f in sorted(job.folder.glob(f"__{self.rank}_*.distcp")):
                self.rclone.put(f, f"{name}/{f.name}")
        if self.rank != 0:
            return
        files, resumable = _expected(job.folder)
        manifest = {
            "format": 1,
            "replica": self.replica,
            "step": job.step,
            "files": {n: {"size": s} for n, s in sorted(files.items())},
            "total_bytes": sum(files.values()),
            "resumable": resumable,
            "dp_world_size": self.dp_world_size,
            "group_size": self.group_size,
            "written_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        data = json.dumps(manifest, indent=1).encode()
        if self.uploads:
            assert self.rclone is not None
            self._await_shards(name, files)
            self.rclone.put(job.folder / ".metadata", f"{name}/.metadata")
            self.rclone.put_bytes(data, f"{name}/{MANIFEST}")
        else:
            tmp = job.folder / f".{MANIFEST}.tmp"
            tmp.write_bytes(data)
            os.replace(tmp, job.folder / MANIFEST)
        self.report(
            replica=self.replica,
            step=job.step,
            status="ready",
            size_bytes=manifest["total_bytes"],
            resumable=resumable,
        )
        if self.uploads:
            self._prune_remote()

    def _await_shards(self, name: str, files: dict[str, int]) -> None:
        """Wait until each of ``files`` is in the bucket at its full size: the other
        ranks upload theirs on their own. Bounded by ``drain_s`` (and by the trainer's
        end); past it, the error names the ranks whose shards are missing."""
        assert self.rclone is not None
        limit = time.monotonic() + self.settings.drain_s
        while True:
            there = self.rclone.sizes(name)
            missing = sorted(n for n, size in files.items() if there.get(n, -1) < size)
            if not missing:
                return
            with self._cv:
                end = min(limit, self._deadline or limit)
            if time.monotonic() >= end:
                ranks = sorted({int(m.group(1)) for n in missing if (m := SHARD.fullmatch(n))})
                raise UploadError(
                    f"the shards of rank(s) {', '.join(map(str, ranks)) or '?'} did not reach "
                    f"the bucket within {self.settings.drain_s:.0f}s ({len(missing)} missing, "
                    f"e.g. {missing[0]})"
                )
            time.sleep(self.poll_s)

    def _prune_remote(self) -> None:
        """Keep the run's newest ``KEEP_REMOTE`` complete steps, and drop any step dir
        older than the oldest of them (an upload that never finished)."""
        assert self.rclone is not None
        try:
            complete = self.rclone.complete_steps()
            if len(complete) <= KEEP_REMOTE:
                return
            oldest_kept = complete[-KEEP_REMOTE]
            for step in self.rclone.all_steps():
                if step < oldest_kept:
                    self.rclone.delete_step(step)
        except Exception:  # boundary: the save itself is kept; the next one prunes again
            logger.exception("removing old saves from the bucket failed")

    def _drop_local_shards(self) -> None:
        """On a node of its own (no ``.metadata`` beside its shards: rank 0's purge never
        reaches it), remove this rank's shards of the steps older than the newest
        ``keep`` it has finished. On rank 0's disk torchtitan's purge does it."""
        if self.keep <= 0:
            return
        with self._cv:
            old = self._done[: -self.keep]
            del self._done[: -self.keep]
        for job in old:
            folder = job.folder
            if (folder / ".metadata").exists():
                continue
            for f in folder.glob(f"__{self.rank}_*.distcp"):
                f.unlink(missing_ok=True)
            try:
                folder.rmdir()  # the last of this node's ranks removes the folder
            except OSError:
                pass

    def _fail(self, step: int, error: str) -> None:
        if self.rank == 0:
            self.report(replica=self.replica, step=step, status="failed", error=error)


def _dp_shape(engine) -> tuple[int, int, int]:
    """This replica's id, the data-parallel world over every replica, and the replica
    group size, as the dataloader counts them (``ft_manager.get_dp_info``)."""
    context = engine.parallelism_context
    dp = context.get_mesh("dp").size() if context.dp_enabled else 1
    ft = getattr(engine, "ft_manager", None)
    if ft is None or not ft.enabled:
        return 0, dp, 1
    return ft.replica_id, dp * ft.group_size, ft.group_size


def install_from_env(engine, env: Mapping[str, str] = os.environ) -> SaveUpload | None:
    """Keep the saves where the control plane asked, if it did. Returns the keeper."""
    settings = SaveSettings.from_env(env)
    if settings is None:
        return None
    checkpointer = getattr(engine, "checkpointer", None)
    if checkpointer is None:
        raise ValueError("PF_CKPT_DEST needs checkpointing on (--enable_checkpoint)")
    if checkpointer.last_save_model_only:
        raise ValueError(
            "PF_CKPT_DEST needs --checkpointer.last_save_model_only=false: "
            "a model-only last save cannot be resumed"
        )
    replica, dp_world_size, group_size = _dp_shape(engine)
    keeper = SaveUpload(
        settings,
        replica=replica,
        dp_world_size=dp_world_size,
        group_size=group_size,
        keep=checkpointer.keep_latest_k,
    )
    keeper.install(engine)
    return keeper
