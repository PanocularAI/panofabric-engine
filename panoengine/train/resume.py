"""A trainer with no save of its own on local disk starts from one in a bucket.

The control plane turns this on per trainer through the environment::

    PF_CKPT_RESUME=1              look in this run's bucket (PF_CKPT_REMOTE) first
    [PF_CKPT_RESUME_FROM=<rclone remote of a step-N dir>]
                                  else this save (``resume_from``: another run's)

The newest complete step of the run's own saves wins: an island relaunched after a crash
picks up where the run's saves left off, and a resumed run that has saved since never
goes back to its source. A step counts when its ``manifest.json`` says it is resumable.
The step is downloaded into the checkpoint folder as ``step-N``, checked against the
manifest, and torchtitan's own load then resumes from it: weights, optimizer, LR
schedule and step count. An island that rejoins live peers heals from them as usual.

Downloading: global rank 0 downloads; then each node whose disk does not show the step
yet (no shared disk) downloads its own copy, since any rank may read any shard.

The data position in a save holds the ranks that wrote it. With fault tolerance a save
is written by whichever replica owned saves then; another replica, or one with another
data-parallel layout, loads it without the data position, which starts over (as it does
when healing from a peer). Without fault tolerance the layout must match.
"""

from __future__ import annotations

import logging
import os
import shutil
import socket
from collections.abc import Mapping
from datetime import timedelta
from pathlib import Path

from panoengine.bucket import MANIFEST, Rclone, SaveSettings
from panoengine.train.export import _all, _destroy, export_group

logger = logging.getLogger(__name__)

# How long ranks wait for another rank's download.
FETCH_TIMEOUT = timedelta(hours=2)


class ResumeError(Exception):
    """The save to resume from could not be found or fetched; the message says why."""


def _newest_resumable(rclone: Rclone) -> tuple[int, dict] | None:
    """The newest complete step under ``rclone``'s root whose manifest says resumable."""
    for step in reversed(rclone.complete("", "step", {MANIFEST, ".metadata"})):
        manifest = rclone.read_json(f"step-{step}/{MANIFEST}")
        if manifest.get("resumable"):
            return step, manifest
    return None


def choose(settings: SaveSettings, env: Mapping[str, str]) -> tuple[str, str, int, dict] | None:
    """The save to start from, as (rclone root, the step dir under it, step, manifest),
    or None for a fresh start."""
    assert settings.remote is not None
    if found := _newest_resumable(Rclone(settings.remote, env=env)):
        step, manifest = found
        return settings.remote, f"step-{step}", step, manifest
    source = env.get("PF_CKPT_RESUME_FROM")
    if not source:
        return None
    root, _, leaf = source.rstrip("/").rpartition("/")
    try:
        manifest = Rclone(root, env=env).read_json(f"{leaf}/{MANIFEST}")
    except Exception as e:  # noqa: BLE001  any failure to read it means no such save
        raise ResumeError(f"the save to resume from has no manifest at {source}: {e}") from None
    if not manifest.get("resumable"):
        raise ResumeError(f"the save at {source} holds the weights only and cannot be resumed")
    return root, leaf, int(manifest["step"]), manifest


def _complete(folder: Path, manifest: dict) -> bool:
    """Whether ``folder`` holds every file of the manifest at its size, and .metadata."""
    if not (folder / ".metadata").is_file():
        return False
    for name, info in manifest.get("files", {}).items():
        f = folder / name
        if not f.is_file() or f.stat().st_size < int(info["size"]):
            return False
    return True


def fetch(rclone: Rclone, rel: str, step: int, manifest: dict, folder: Path) -> None:
    """Download ``rel`` into ``folder/step-<step>`` unless it is already there. Through
    a temporary folder renamed at the end, so another node on the same disk never sees
    half a step, and the loser of a race keeps the winner's copy."""
    final = folder / f"step-{step}"
    if _complete(final, manifest):
        return
    if final.exists():
        shutil.rmtree(final)  # half a save a crashed attempt wrote: it has no .metadata
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / f".fetch-step-{step}-{socket.gethostname()}-{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        rclone.get(rel, tmp)
        if not _complete(tmp, manifest):
            raise ResumeError(f"the download of step {step} is missing files its manifest lists")
        try:
            tmp.rename(final)
        except OSError:
            if not _complete(final, manifest):
                raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _fit_data_position(engine, manifest: dict) -> None:
    """A save's data position (``dataloader``) holds the ranks that wrote it: it loads only
    on the same replica with the same data-parallel layout. Otherwise, with fault
    tolerance this replica's data position starts over, as when it heals from a peer;
    without it the layout is refused in words, before torchtitan fails on it."""
    from panoengine.train.save_upload import _dp_shape

    checkpointer = engine.checkpointer
    if "dataloader" in checkpointer.exclude_from_loading:
        return
    replica, dp, group = _dp_shape(engine)
    saved = (manifest["replica"], manifest["dp_world_size"], manifest["group_size"])
    if saved == (replica, dp, group):
        return
    ft = getattr(engine, "ft_manager", None)
    if ft is not None and ft.enabled:
        if "dataloader" in checkpointer.states:
            logger.info(
                "the save was written by replica %d with %d data-parallel ranks in groups "
                "of %d: replica %d starts its data position over",
                *saved,
                replica,
            )
            checkpointer.exclude_from_loading.append("dataloader")
        return
    raise ResumeError(
        f"the save was written by {saved[1]} data-parallel ranks in groups of {saved[2]}, "
        f"and this run has {dp} in groups of {group}: its data position cannot be "
        "loaded. Resume on the same GPUs per island, or restart the data position "
        "with checkpoint.exclude_from_loading: [dataloader]"
    )


def seed_from_env(engine, env: Mapping[str, str] = os.environ) -> int | None:
    """Fetch the save this trainer starts from, if the control plane asked for one and
    rank 0's checkpoint folder holds none. Returns the step fetched, or None."""
    settings = SaveSettings.from_env(env)
    if settings is None or settings.dest != "s3" or env.get("PF_CKPT_RESUME") != "1":
        return None
    import torch.distributed as dist

    rank = dist.get_rank() if dist.is_initialized() else 0
    local_rank = int(env.get("LOCAL_RANK", "0"))
    folder = Path(engine.checkpointer.folder)
    group = export_group(timeout=FETCH_TIMEOUT)
    try:
        # Rank 0 decides for every rank (each rank's own disk may differ), picks the
        # save and downloads it; every rank learns the outcome.
        plan: dict = {}
        if rank == 0:
            try:
                if engine.checkpointer._find_load_step() != -1:
                    plan = {"local": True}  # its own save on disk wins (torchtitan loads it)
                elif chosen := choose(settings, env):
                    fetch(Rclone(chosen[0], env=env), *chosen[1:], folder)
                    plan = {"fetch": chosen}
            except Exception as e:  # noqa: BLE001  every rank raises it below
                plan = {"error": str(e) or type(e).__name__}
        plan = _all(plan, group)[0]
        if "error" in plan:
            raise ResumeError(plan["error"])
        if "fetch" not in plan:
            if not plan:
                logger.info("no save to resume from: a fresh start")
            return None
        root, rel, step, manifest = plan["fetch"]
        _fit_data_position(engine, manifest)
        # Then each other node, unless it shares rank 0's disk and so sees the step.
        error = None
        if rank != 0 and local_rank == 0:
            try:
                fetch(Rclone(root, env=env), rel, step, manifest, folder)
            except Exception as e:  # noqa: BLE001  every rank raises it below
                error = str(e) or type(e).__name__
        errors = [e for e in _all(error, group) if e]
        if errors:
            raise ResumeError(errors[0])
        logger.info("resuming from step %d (%s/%s)", step, root.split(":", 1)[-1], rel)
        return step
    finally:
        _destroy(group)
