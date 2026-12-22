"""Training saves kept where the run's storage destination says, by the trainer itself.

The control plane turns this on per run through the environment (``install_from_env``)::

    PF_CKPT_DEST=s3     PF_CKPT_REMOTE=<rclone remote>:<bucket>/<prefix>/<workspace>/<run>
                        RCLONE_CONFIG_<REMOTE>_* (the bucket's endpoint and keys)
    PF_CKPT_DEST=file   the checkpoint folder is already on the destination's shared disk
    [PF_CKPT_DRAIN_S=<seconds the trainer waits for its uploads at its end, default 1800>]
    [PF_CKPT_OPTIONAL=1]  the run can do without its saves (see below)

**s3.** After each save, every rank uploads the shards it wrote itself
(``__<rank>_*.distcp``) with rclone, on a background thread, so training goes on. Global
rank 0 then waits until every shard the save's ``.metadata`` lists is in the bucket,
uploads ``.metadata`` and writes ``manifest.json`` last: a step is complete once its
manifest is there. Every replica uploads into the same ``<run>/step-N``, so a step has one
writer: rank 0 of the replica that owns the save claims ``step-N`` (``.claim``) as it saves,
only when the bucket holds no step that high yet, and tells its other ranks. A step a
peer or an earlier attempt already wrote, or one older than the newest there, stays on
local disk only: a replica that lags its peers (relaunched, it resumed an older step)
uploads again once it passes them. The bucket keeps the run's newest ``KEEP_REMOTE``
complete steps. A step not uploaded yet stays on local disk past ``keep_latest_k``
(torchtitan's ``purge_exempt``), at most ``MAX_WAITING`` of them queued; past that the
oldest queued one is dropped and reported failed, so a slow bucket never fills the disk.

**file.** Rank 0 writes ``manifest.json`` into the step's folder; nothing is copied.

At its end the trainer waits for the uploads (``drain``) within ``PF_CKPT_DRAIN_S`` of
training's end, a deadline it shares with an export's upload, so the job ending means
they are done. Each save's outcome is ONE stdout line from rank 0::

    PFSAVE {"replica": 0, "step": 100, "status": "ready", "size_bytes": 123, "resumable": true}
    PFSAVE {"replica": 0, "step": 100, "status": "failed", "error": "..."}

**Optional saves** (``PF_CKPT_OPTIONAL=1``, for trainers only) never end the run they are
for. A save that can't be written (a full disk, a quota) is reported failed, its files are
removed, and training goes on. After ``MAX_FAILURES`` in a row that could not be written the
trainer saves no more. After as many that the bucket refused it saves on local disk only, so
an export goes on, reports each such save failed, and asks the bucket again every
``ASK_EVERY``-th save. Saves are written while training stops (``async_mode`` is switched
off): a failed background write would only be found by the next save, or the trainer's end.
Without the variable a save that can't be written ends the run, as torchtitan has it.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import threading
import time
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from panoengine.bucket import (
    DRAIN_S,
    MANIFEST,
    Rclone,
    Report,
    SaveSettings,
    UploadError,
    report_save,
)
from panoengine.train.export import _cause

logger = logging.getLogger(__name__)

KEEP_REMOTE = 3
# How often rank 0 lists the bucket while it waits for the other ranks' shards.
POLL_S = 10.0
# Uploads queued behind the running one. Past it rank 0 drops the oldest queued, on
# every rank.
MAX_WAITING = 2
# Rank 0's mark on a step it is about to save, so no other replica writes into it.
CLAIM = ".claim"
# The claim's time limit. Well under torchtitan's comm.train_timeout_seconds (100 s by
# default), the timeout of the collective the replica's other ranks wait in meanwhile.
CLAIM_S = 40.0
SHARD = re.compile(r"__(\d+)_\d+\.distcp")
# Optional saves in a row that could not be written, or claimed, before the trainer stops
# trying: each stops training for as long as it takes to fail.
MAX_FAILURES = 3
ASK_EVERY = 10

# Rank 0's answer about a step: this replica's to upload, one that is or will be another's
# (or this one's from before), or unknown, as the bucket did not say.
Claim = Literal["ours", "taken", "failed"]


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
        self._unclaim: list[int] = []  # rank 0: dropped steps whose claim to remove
        self._done: list[_Job] = []  # saves this rank finished, oldest first
        self._cv = threading.Condition()
        self._closing = False
        self._deadline: float | None = None
        # Optional saves in a row not written, and not claimed; the same on every rank.
        self._unwritten = 0
        self._unclaimed = 0
        self._unasked = 0  # saves since the bucket that refused was last asked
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
            step = engine.num_completed_steps
            folder = Path(checkpointer.folder) / f"step-{step}"
            if self._unwritten >= MAX_FAILURES:
                return False
            claim: Claim = "ours"
            if (
                self.uploads
                and _owns_saves(checkpointer)
                and checkpointer._should_save(step, last_step)
            ):
                claim = self._claim_on_all_ranks(step, last_step=last_step)
            try:
                saved = save(last_step=last_step)
            except _save_errors() as e:
                if not self.settings.optional:
                    raise
                self._drop_unwritten(step, folder, e, claimed=claim == "ours")
                return False
            if saved:
                self._unwritten = 0
            if saved and claim == "ours":
                # Taken now: the next save would replace it.
                self.saved(step, folder, getattr(checkpointer, "save_future", None))
            return saved

        engine.save_checkpoint = save_then_keep
        if self.uploads and self.rank == 0:
            prior = checkpointer.purge_exempt
            checkpointer.purge_exempt = lambda s: self.held(s) or bool(prior and prior(s))

    def _claim_on_all_ranks(self, step: int, *, last_step: bool) -> Claim:
        """Rank 0's ``_claim`` of ``step``, known to every rank. For optional saves a bucket
        that refused the last ``MAX_FAILURES`` is asked only now and then, and for the last."""
        given_up = self._unclaimed >= MAX_FAILURES and self._unasked < ASK_EVERY - 1
        if given_up and not last_step:
            self._unasked += 1
            self._fail(step, "kept on local disk only: the bucket refused the saves before it")
            return "failed"
        claim: Claim = _from_rank0(self._claim(step) if self.rank == 0 else "ours")
        if self.settings.optional:
            self._unclaimed, self._unasked = self._unclaimed + 1 if claim == "failed" else 0, 0
            self._say_once(self._unclaimed, "claimed in the bucket", "saves locally for now")
        return claim

    def _say_once(self, failures: int, what: str, then: str) -> None:
        if failures == MAX_FAILURES and self.rank == 0:
            logger.error("%d saves in a row could not be %s: this run %s", failures, what, then)

    def _drop_unwritten(self, step: int, folder: Path, error: BaseException, *, claimed: bool):
        """An optional save of ``step`` that could not be written: report it, remove what
        there is of it, and give up its claim. Every rank gets here together: DCP tells
        all of them when one could not write."""
        logger.error("saving step %d failed; training goes on: %s", step, error)
        if self.rank == 0 or os.environ.get("LOCAL_RANK", "0") == "0":  # once per node
            shutil.rmtree(folder, ignore_errors=True)
        self._fail(step, f"the save could not be written: {_cause(error)}")
        if claimed and self.uploads and self.rank == 0:
            with self._cv:
                self._unclaim.append(step)
        self._unwritten += 1
        self._say_once(self._unwritten, "written", "saves no more, and trains on")

    def _claim(self, step: int) -> Claim:
        """Rank 0: whether this replica's save of ``step`` goes to the bucket. Only into a
        step no one has written, newer than every step there; claimed at once, so a
        replica that later reaches the same step (it lags, and owns the saves now that
        this one left) never writes into it while this one's upload is still queued.

        It runs on the training thread while the replica's other ranks wait for its answer
        in a collective, so it gets CLAIM_S: a bucket that hangs keeps the save local, and
        never outlasts that collective's timeout (which would end the job)."""
        assert self.rclone is not None
        try:
            with self.rclone.deadline(CLAIM_S):
                there = self._drop_stale(step, self.rclone.dirs("", "step"))
                if there and there[-1] >= step:
                    logger.info(
                        "step %d stays on local disk: the bucket already has step %d, from "
                        "another replica or an earlier attempt",
                        step,
                        there[-1],
                    )
                    return "taken"
                claim = json.dumps({"replica": self.replica}).encode()
                self.rclone.put_bytes(claim, f"step-{step}/{CLAIM}")
                return "ours"
        except Exception as e:  # boundary: training goes on; this save stays local only
            logger.exception("claiming step %d in the bucket failed", step)
            self._fail(step, _cause(e))
            return "failed"

    def _drop_stale(self, step: int, there: list[int]) -> list[int]:
        """``there`` without the steps from ``step`` up that an earlier attempt of this
        replica claimed and never completed, removed from the bucket: this attempt
        resumed below them, and would otherwise upload none of its saves until it
        passed them. Steps go only forward within an attempt, so a claim of this
        replica's that high is a dead attempt's. Another replica's unfinished step may
        still be uploading, and a folder with no claim is no one's to remove: kept."""
        assert self.rclone is not None
        above = [n for n in there if n >= step]
        if not above:
            return there
        complete = set(self.rclone.complete("", "step", {MANIFEST}))
        stale = [n for n in above if n not in complete and self._claimant(n) == self.replica]
        for n in stale:
            logger.info(
                "removing step %d from the bucket: an earlier attempt left it unfinished", n
            )
            self.rclone.delete_dir(f"step-{n}")
        return [n for n in there if n not in stale]

    def _claimant(self, step: int) -> int | None:
        assert self.rclone is not None
        try:
            return self.rclone.read_json(f"step-{step}/{CLAIM}").get("replica")
        except UploadError:  # no claim there
            return None

    def held(self, step: int) -> bool:
        with self._cv:
            return step in self._held

    def saved(self, step: int, folder: Path, future=None) -> None:
        """Queue the save of ``step`` in ``folder`` (a pending async write's ``future``).
        Every rank calls it for the same save. Rank 0 drops the saves queued past
        ``MAX_WAITING`` and the other ranks drop the same ones, so no rank keeps
        uploading (or keeping on its disk) saves rank 0 no longer waits for."""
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
                self._unclaim.extend(dropped)
            self._cv.notify_all()
        if self.uploads:
            dropped = _from_rank0(dropped)
        if self.rank != 0:
            with self._cv:
                for job in [j for j in self._jobs if j.step in dropped and not j.started]:
                    self._jobs.remove(job)
                    self._done.append(job)  # its shards go as an uploaded save's do
        for gone in dropped:
            self._fail(gone, "a newer save replaced it before its upload started")

    def drain(self, timeout: float | None = None) -> None:
        """At the trainer's end: wait up to ``timeout`` (default ``drain_s``) for the
        queued saves, then stop the rest and report them failed. Never raises."""
        wait_s = self.settings.drain_s if timeout is None else timeout
        start = time.monotonic()
        try:
            with self._cv:
                self._deadline = start + wait_s
                self._closing = True
                self._cv.notify_all()
            self._thread.join(wait_s)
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
            if (waited := time.monotonic() - start) >= 1:
                logger.info("waited %.0fs for the save uploads at the trainer's end", waited)
        except Exception:  # boundary: the trainer's exit must not fail on this
            logger.exception("waiting for the save uploads at the trainer's end failed")

    # ------------------------------------------------------------ the upload thread

    def _work(self) -> None:
        while True:
            with self._cv:
                while not self._jobs and not self._closing:
                    self._cv.wait()
                job = self._jobs[0] if self._jobs else None
                if job is not None:
                    job.started = True
            if job is None:
                self._release_dropped()
                return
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
        self._release_dropped()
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

    def _release_dropped(self) -> None:
        """Rank 0: remove the claimed steps it dropped (a newer save came first), with
        any shards the other ranks uploaded for them, so no folder of a claim alone
        stays behind. No one else writes there: newer steps are claimed."""
        with self._cv:
            steps, self._unclaim = self._unclaim, []
        for step in steps:
            try:
                assert self.rclone is not None
                self.rclone.delete_dir(f"step-{step}")
            except Exception:  # boundary: pruning removes it later
                logger.exception("removing the dropped step %d from the bucket failed", step)

    def _await_shards(self, name: str, files: dict[str, int]) -> None:
        """Wait until each of ``files`` is in the bucket at its full size: the other
        ranks upload theirs on their own. Bounded by ``drain_s`` (and by the trainer's
        end); past it, the error names the ranks whose shards are missing. The short
        ``drain_s`` of optional saves is for the end alone: training waits for none of this."""
        assert self.rclone is not None
        wait_s = self.settings.drain_s
        if self.settings.optional:
            wait_s = max(wait_s, DRAIN_S)
        limit = time.monotonic() + wait_s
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
                    f"the bucket within {wait_s:.0f}s ({len(missing)} missing, "
                    f"e.g. {missing[0]})"
                )
            time.sleep(self.poll_s)

    def _prune_remote(self) -> None:
        assert self.rclone is not None
        try:
            self.rclone.prune("", "step", {MANIFEST, ".metadata"}, KEEP_REMOTE)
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


def _from_rank0(value):
    """Rank 0's ``value`` on every rank of this replica (its own process group)."""
    import torch.distributed as dist

    if not dist.is_initialized() or dist.get_world_size() == 1:
        return value
    box = [value]
    dist.broadcast_object_list(box, src=0)
    return box[0]


def _save_errors() -> tuple[type[BaseException], ...]:
    """What a save that can't be written raises on every rank: DCP's own error, which is no
    Exception. Any other one came up on this rank alone when there are more: they are still
    in the save, and would wait for this one if it trained on."""
    import torch.distributed as dist
    from torch.distributed.checkpoint.api import CheckpointException

    alone = not dist.is_initialized() or dist.get_world_size() == 1
    return (Exception, CheckpointException) if alone else (CheckpointException,)


def _owns_saves(checkpointer) -> bool:
    """Whether this replica writes the full saves now: with fault tolerance only the one
    whose participating rank is 0 does (TorchFTCheckpointManager); without it, always."""
    owner = getattr(checkpointer, "_is_checkpoint_owner", None)
    return owner is None or bool(owner())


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
    if settings.optional and (checkpointer is None or checkpointer.last_save_model_only):
        logger.warning("this trainer's checkpointer can't keep the run's optional saves")
        return None
    if checkpointer is None:
        raise ValueError("PF_CKPT_DEST needs checkpointing on (--enable_checkpoint)")
    if checkpointer.last_save_model_only:
        raise ValueError(
            "PF_CKPT_DEST needs --checkpointer.last_save_model_only=false: "
            "a model-only last save cannot be resumed"
        )
    mode = getattr(checkpointer, "async_mode", None)
    if settings.optional and mode is not None and mode != type(mode).DISABLED:
        logger.info("optional saves are written while training stops, not %s", mode.value)
        checkpointer.async_mode = type(mode).DISABLED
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

