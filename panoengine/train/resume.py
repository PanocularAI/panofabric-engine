"""A trainer with no save of its own on local disk starts from one in a bucket.

The control plane turns this on per trainer through the environment::

    PF_CKPT_RESUME=1              look in this run's bucket (PF_CKPT_REMOTE) first
    [PF_CKPT_RESUME_FROM=<rclone remote of a step-N dir>]
                                  else this save (``resume_from``: another run's)
    [PF_CKPT_PEER=1]              but download nothing: a live peer heals this island

The newest complete step of the run's own saves wins: an island relaunched after a crash
picks up where the run's saves left off, and a resumed run that has saved since never
goes back to its source. A step counts when its ``manifest.json`` says it is resumable.
The step is downloaded into the checkpoint folder as ``step-N``, checked against the
manifest, and torchtitan's own load then resumes from it: weights, optimizer, LR
schedule and step count. An island that rejoins live peers heals from them as usual.

When the control plane relaunches an island while another one trains (PF_CKPT_PEER), the
download would be wasted: at its first quorum the island heals the full state (weights,
optimizer, DiLoCo's outer state, step) from that peer. It skips it, and the trainer stops
if its first quorum healed nothing (``EngineTrainer.train_step``), so its next relaunch,
with no live peer, downloads the save instead of training from scratch.

Downloading: global rank 0 downloads; then each node whose disk does not show the step
yet (no shared disk) downloads its own copy, since any rank may read any shard.

The data position in a save holds the ranks that wrote it. With fault tolerance a save
is written by whichever replica owned saves then; another replica, or one with another
data-parallel layout, loads it without the data position, which starts over (as it does
when healing from a peer). Without fault tolerance the layout must match. Token files
(``--token_dataset``) save no position, as they read where the step says: their saves
load on any layout. This is checked
against the manifest of whatever save torchtitan loads: a fetched step (it keeps its
manifest, so a later start on the same disk is checked again) or a save in a folder
destination (``initial_load_path``).
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import socket
import time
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
    _sweep(folder)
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


# A download older than this was cut off, wherever it ran.
STALE_S = 2 * 86400.0


def _sweep(folder: Path) -> None:
    """Remove downloads a killed attempt left (each a whole save): this host's whose
    process is gone, any host's past STALE_S. One under way on another node is kept."""
    host = socket.gethostname()
    for old in folder.glob(".fetch-step-*"):
        rest, _, pid = old.name.rpartition("-")
        try:
            dead = rest.endswith(f"-{host}") and pid.isdigit() and not _alive(int(pid))
            if dead or time.time() - old.stat().st_mtime > STALE_S:
                shutil.rmtree(old, ignore_errors=True)
        except OSError:
            pass  # another node removed it first


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _skips_data_position(engine, manifest: dict) -> bool:
    """Whether the save ``manifest`` describes loads without its data position
    (``dataloader``), which holds only the ranks that wrote it: yes with fault tolerance
    when another replica or another data-parallel layout wrote it (this replica's data
    starts over, as when it heals from a peer). Without fault tolerance another layout is
    refused in words, before torchtitan fails on it."""
    from torchtitan.components.data.token_files import TokenFileDataLoader

    from panoengine.train.save_upload import _dp_shape

    checkpointer = engine.checkpointer
    if "dataloader" in checkpointer.exclude_from_loading or "dataloader" not in checkpointer.states:
        return False
    if isinstance(checkpointer.states["dataloader"], TokenFileDataLoader):
        return False  # token files read where the step says: there is no position to load
    replica, dp, group = _dp_shape(engine)
    saved = (manifest["replica"], manifest["dp_world_size"], manifest["group_size"])
    if saved == (replica, dp, group):
        return False
    ft = getattr(engine, "ft_manager", None)
    if ft is not None and ft.enabled:
        logger.info(
            "the save was written by replica %d with %d data-parallel ranks in groups of "
            "%d: replica %d starts its data position over",
            *saved,
            replica,
        )
        return True
    raise ResumeError(
        f"the save was written by {saved[1]} data-parallel ranks in groups of {saved[2]}, "
        f"and this run has {dp} in groups of {group}: its data position cannot be "
        "loaded. Resume on the same GPUs per island, or restart the data position "
        "with checkpoint.exclude_from_loading: [dataloader]"
    )


def _loaded_manifest(engine) -> dict | None:
    """The manifest of the save torchtitan will load in full, if it has one: the
    checkpoint folder's newest step (a fetched one keeps its manifest; a save this
    trainer wrote to a bucket has none on disk), else ``initial_load_path`` (a save in a
    folder destination)."""
    checkpointer = engine.checkpointer
    step = checkpointer._find_load_step()
    if step != -1:
        path = Path(checkpointer.folder) / f"step-{step}" / MANIFEST
    elif checkpointer.initial_load_path and not (
        checkpointer.initial_load_model_only or checkpointer.initial_load_in_hf
    ):
        path = Path(checkpointer.initial_load_path) / MANIFEST
    else:
        return None
    return json.loads(path.read_text()) if path.is_file() else None


def _plan(engine, settings: SaveSettings, env: Mapping[str, str]) -> dict:
    """Rank 0's decision for every rank: the save to fetch (``fetch``), if the control
    plane asked for one (PF_CKPT_RESUME) and the checkpoint folder has none, and whether
    the save torchtitan then loads goes without its data position (``skip_data``)."""
    resume = settings.dest == "s3" and env.get("PF_CKPT_RESUME") == "1"
    if resume and env.get("PF_CKPT_PEER") == "1":
        logger.info("a live peer heals this island: no save is downloaded")
        resume = False
    chosen = None
    if resume and engine.checkpointer._find_load_step() == -1:
        chosen = choose(settings, env)
        if chosen is None:
            logger.info("no save to resume from in the bucket")
    if chosen is None:
        manifest = _loaded_manifest(engine)
        return {"skip_data": manifest is not None and _skips_data_position(engine, manifest)}
    skip = _skips_data_position(engine, chosen[3])  # refused before the download
    fetch(Rclone(chosen[0], env=env), *chosen[1:], Path(engine.checkpointer.folder))
    return {"fetch": chosen, "skip_data": skip}


def seed_from_env(engine, env: Mapping[str, str] = os.environ) -> int | None:
    """Before torchtitan loads its checkpoint folder: fetch the save this trainer starts
    from (``_plan``), and load the save it starts from without its data position when
    that holds other ranks. Returns the step fetched, or None."""
    settings = SaveSettings.from_env(env)
    if settings is None:
        return None
    import torch.distributed as dist

    rank = dist.get_rank() if dist.is_initialized() else 0
    local_rank = int(env.get("LOCAL_RANK", "0"))
    checkpointer = engine.checkpointer
    group = export_group(timeout=FETCH_TIMEOUT)
    try:
        # Rank 0 decides for every rank (each rank's own disk may differ) and downloads
        # first; every rank learns the outcome.
        plan: dict = {}
        if rank == 0:
            try:
                plan = _plan(engine, settings, env)
            except Exception as e:  # noqa: BLE001  every rank raises it below
                plan = {"error": str(e) or type(e).__name__}
        plan = _all(plan, group)[0]
        if "error" in plan:
            raise ResumeError(plan["error"])
        if plan["skip_data"]:
            checkpointer.exclude_from_loading.append("dataloader")
        if "fetch" not in plan:
            return None
        root, rel, step, manifest = plan["fetch"]
        # Then each other node, unless it shares rank 0's disk and so sees the step.
        error = None
        if rank != 0 and local_rank == 0:
            try:
                fetch(Rclone(root, env=env), rel, step, manifest, Path(checkpointer.folder))
            except Exception as e:  # noqa: BLE001  every rank raises it below
                error = str(e) or type(e).__name__
        errors = [e for e in _all(error, group) if e]
        if errors:
            raise ResumeError(errors[0])
        logger.info("resuming from step %d (%s/%s)", step, root.split(":", 1)[-1], rel)
        return step
    finally:
        _destroy(group)
