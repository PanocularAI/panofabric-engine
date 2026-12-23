"""A trainer with no save of its own on local disk starts from one in a bucket.

The control plane turns this on per trainer through the environment::

    PF_CKPT_RESUME=1              look in this run's bucket (PF_CKPT_REMOTE) first
    [PF_CKPT_RESUME_FROM=<rclone remote of a step-N dir>]
                                  else this save (``resume_from``: another run's)
    [PF_CKPT_PEER=1]              but download nothing: a live peer heals this island
    [PF_CKPT_OPTIONAL=1]          the run can do without its own saves (see below)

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

**Optional saves** (``PF_CKPT_OPTIONAL=1``) never keep the run from starting, and are not
given up lightly: every step lost is training lost (``_seed_optional``). Every rank starts
from the newest step that all of them have on disk, or from a newer one in the bucket. A
bucket that refuses is asked again for ``LOOK_S``, but only for ``PEERS_S`` while other
replicas wait for this one. A download may take as long as its size needs at ``SLOW_RATE``;
one that breaks off keeps its finished files, and starts the others over. A save that can't
be read, or misses files, gives way to the next older one, and one written on another layout
loads without its data position. When nothing better can be had, the ranks start from the
step they have, or from step 0, and an error line says so. Newer steps that some rank lacks
are renamed ``unused-step-*``, and removed once the trainer trains on from the same step or a
later one; in a shared folder every rank is told the step to load instead.
A save the run was told to start from (``PF_CKPT_RESUME_FROM``) is never optional.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil
import socket
import time
from collections.abc import Callable, Mapping
from datetime import timedelta
from pathlib import Path

from panoengine.bucket import MANIFEST, Rclone, SaveSettings, UploadError
from panoengine.train.export import _all, _destroy, export_group

logger = logging.getLogger(__name__)

# How long ranks wait for another rank's download.
FETCH_TIMEOUT = timedelta(hours=2)
# For optional saves only. Rank 0 is done, whatever happens, well before the others give up.
DONE_S = 0.8 * FETCH_TIMEOUT.total_seconds()
# How long a bucket that refuses is asked again, and how long when other replicas wait for
# this one: they stop once they have gone 60 s without a quorum.
LOOK_S = 300.0
PEERS_S = 30.0
RETRY_S = 5.0
# How long a download may take: its size at SLOW_RATE (bytes a second), and at least GET_S.
GET_S = 1500.0
SLOW_RATE = 10e6
# How long ranks that see different steps look again: a shared folder's listing can be stale.
SETTLE_S = 60.0


class ResumeError(Exception):
    """The save to resume from could not be found or fetched; the message says why."""


def _newest_resumable(
    rclone: Rclone, *, above: float = -1, below: float = math.inf, skip_unreadable: bool = False
) -> tuple[int, dict] | None:
    """The newest complete step under ``rclone``'s root whose manifest says resumable, of
    those between ``above`` and ``below``. ``skip_unreadable``: of those whose manifest can
    be read, if any can."""
    unread = None
    for step in reversed(rclone.complete("", "step", {MANIFEST, ".metadata"})):
        if not above < step < below:
            continue
        try:
            manifest = rclone.read_json(f"step-{step}/{MANIFEST}")
        except Exception as e:
            if not skip_unreadable:
                raise
            logger.warning("skipping step %d, whose manifest can't be read: %s", step, e)
            unread = e
            continue
        if manifest.get("resumable"):
            return step, manifest
    if unread is not None:
        raise unread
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


def fetch(
    rclone: Rclone,
    rel: str,
    step: int,
    manifest: dict,
    folder: Path,
    get: Callable[[str, Path], None] | None = None,
) -> bool:
    """Download ``rel`` into ``folder/step-<step>`` (with ``get``, by default the client's
    own) unless it is already there; returns whether it had to. Through a temporary folder
    renamed at the end, so another node on the same disk never sees half a step, and the
    loser of a race keeps the winner's copy."""
    final = folder / f"step-{step}"
    if _complete(final, manifest):
        return False
    if final.exists():
        shutil.rmtree(final)  # half a save a crashed attempt wrote: it has no .metadata
    folder.mkdir(parents=True, exist_ok=True)
    _sweep(folder)
    tmp = folder / f".fetch-step-{step}-{socket.gethostname()}-{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        (get or rclone.get)(rel, tmp)
        if not _complete(tmp, manifest):
            raise ResumeError(f"the download of step {step} is missing files its manifest lists")
        try:
            tmp.rename(final)
        except OSError:
            if not _complete(final, manifest):
                raise
        return True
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


def _skips_data_position(engine, manifest: dict, *, optional: bool = False) -> bool:
    """Whether the save ``manifest`` describes loads without its data position
    (``dataloader``), which holds only the ranks that wrote it: yes with fault tolerance,
    or for an ``optional`` save, when another replica or another data-parallel layout wrote
    it (this replica's data starts over, as when it heals from a peer). Else another layout
    is refused in words, before torchtitan fails on it."""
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
    if optional or (ft is not None and ft.enabled):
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


def _loaded_manifest(engine, step: int | None = None) -> dict | None:
    """The manifest of the save torchtitan will load in full, if it has one: ``step`` of the
    checkpoint folder, by default its newest (a fetched one keeps its manifest; a save this
    trainer wrote to a bucket has none on disk), else ``initial_load_path`` (a save in a
    folder destination)."""
    checkpointer = engine.checkpointer
    if step is None:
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
        if settings.optional and not env.get("PF_CKPT_RESUME_FROM"):
            return _seed_optional(engine, settings, env, group, rank)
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


# ------------------------------------------------------------ saves the run can do without


def _seed_optional(engine, settings: SaveSettings, env: Mapping[str, str], group, rank: int):
    """``seed_from_env`` for a run that can do without its saves: starts it from the newest
    step it can have, on every rank the same, and never fails over the bucket."""
    checkpointer, folder = engine.checkpointer, Path(engine.checkpointer.folder)
    first_on_node = rank == 0 or env.get("LOCAL_RANK", "0") == "0"
    patience = PEERS_S if _has_peers(engine) else LOOK_S
    shared = settings.dest == "file"
    # A bucket is still to be asked after it, in the time other replicas wait.
    settle = min(SETTLE_S, patience if shared else patience / 2)
    local, agreed = _common_step(checkpointer, group, wait_s=settle)
    if shared and not agreed:
        _load_exactly(engine, local)

    asked = env.get("PF_CKPT_RESUME") == "1" and env.get("PF_CKPT_PEER") != "1" and not shared
    found, fetched, why = None, False, None
    if asked and rank == 0:
        try:
            found, fetched = _newer_save(settings, env, folder, local, patience)
        except Exception as e:  # noqa: BLE001  the run starts from what it has
            why = str(e) or type(e).__name__
    found, why = _all((found, why), group)[0]
    if found is not None and rank != 0 and first_on_node:
        assert settings.remote is not None
        try:  # its own copy, unless it shares rank 0's disk and so sees the step
            until = time.monotonic() + DONE_S
            fetched = _download(Rclone(settings.remote, env=env), *found, folder, patience, until)
        except Exception as e:  # noqa: BLE001  every rank then does without the step
            why = str(e) or type(e).__name__
    why = next((w for w in _all(why, group) if w), None)
    start = local if found is None or why else found[0]
    if why and rank == 0:
        logger.error(
            "starting from step %d, although newer saves may exist: %s", max(start, 0), why
        )
    if first_on_node and not shared:
        if fetched and start == local:  # the bucket still has it
            shutil.rmtree(folder / f"step-{found[0]}", ignore_errors=True)
        _move_aside(checkpointer, folder, start)
    _all(None, group)

    if _all(_skips_loaded(engine, start) if rank == 0 else None, group)[0]:
        checkpointer.exclude_from_loading.append("dataloader")
    if start == local:
        return None
    logger.info("resuming from step %d (%s)", start, settings.remote)
    return start


def _has_peers(engine) -> bool:
    """Whether other replicas wait for this one at its first quorum."""
    ft = getattr(engine, "ft_manager", None)
    return ft is not None and ft.enabled and ft.group_size > 1


def _steps(checkpointer) -> list[int]:
    """The steps in the checkpoint folder that torchtitan can load, newest first."""
    steps, step = [], checkpointer._find_load_step()
    while step != -1:
        steps.append(step)
        step = checkpointer._find_load_step(max_step=step - 1)
    return steps


def _common_step(checkpointer, group, *, wait_s: float) -> tuple[int, bool]:
    """The newest step every rank has in its checkpoint folder, or -1, and whether they all
    see the same steps. ``wait_s``: how long ranks that don't look again."""
    until = time.monotonic() + wait_s
    while True:
        # Rank 0's clock decides for every rank.
        seen = _all((_steps(checkpointer), time.monotonic() >= until), group)
        agreed = all(steps == seen[0][0] for steps, _ in seen)
        if agreed or seen[0][1]:
            return max(set.intersection(*(set(steps) for steps, _ in seen)), default=-1), agreed
        time.sleep(RETRY_S)


def _load_exactly(engine, step: int) -> None:
    """Have torchtitan load ``step``, not the newest one each rank sees: in a shared folder
    whose listing stays out of date on some node, where nothing may be renamed, they are
    different ones. There is no way to tell it to load none."""
    if engine.config.checkpointer.load_step != -1:
        return  # the run was told a step of its own
    if step == -1:
        raise ResumeError(
            f"the machines see different saves in {engine.checkpointer.folder}, and none that "
            "all of them see: its listing is out of date on some of them. Start the run again"
        )
    logger.warning("the machines see different saves: every rank loads step %d", step)
    engine.config.checkpointer.load_step = step


def _newer_save(
    settings: SaveSettings, env: Mapping[str, str], folder: Path, local: int, patience: float
) -> tuple[tuple[int, dict] | None, bool]:
    """Rank 0: the newest save in the bucket after step ``local`` that can be had, on this
    disk (None: there is none), and whether it was downloaded."""
    assert settings.remote is not None
    own, until = Rclone(settings.remote, env=env), time.monotonic() + DONE_S
    found = _look(own, patience, until, above=local)
    while found is not None:
        try:
            return found, _download(own, *found, folder, patience, until)
        except ResumeError as e:
            step, newest = found[0], _look(own, patience, until, above=local)
            # Newer saves may have replaced it meanwhile: the bucket keeps a few.
            if newest is None or newest[0] <= step:
                newest = _look(own, patience, until, above=local, below=step)
            if newest is None:
                raise
            logger.warning("%s: trying step %d", e, newest[0])
            found = newest
    return None, False


def _look(own: Rclone, patience: float, until: float, **between: float) -> tuple[int, dict] | None:
    """The newest save ``between`` two steps, asked for until ``patience`` is used up (its
    last fifth for older ones, if the newest one's manifest can't be read)."""
    until = min(until, time.monotonic() + patience)
    while True:
        try:
            with own.deadline(max(0.0, until - 0.2 * patience - time.monotonic())):
                return _newest_resumable(own, **between)
        except Exception as e:  # noqa: BLE001  asked again, then once more for any other save
            if time.monotonic() + RETRY_S >= until - 0.2 * patience:
                break
            logger.warning("looking for saves again in %.0fs: %s", RETRY_S, e)
            time.sleep(RETRY_S)
    with own.deadline(max(0.0, until - time.monotonic())):
        return _newest_resumable(own, skip_unreadable=True, **between)


def _time_for(size: float) -> float:
    """How long a download of ``size`` bytes may take."""
    return min(DONE_S, max(GET_S, size / SLOW_RATE))


def _download(
    own: Rclone, step: int, manifest: dict, folder: Path, patience: float, until: float
) -> bool:
    """``fetch`` a step of the run's own, for as long as its size may take. A call that
    breaks off is made again and skips the files that are there; a file that was cut off
    starts over, so a call lasts as long as its keys do. A bucket that refuses is asked
    again for ``patience`` if other replicas wait, else until the time is up. Raises
    ResumeError when the step itself is at fault: an older or newer one may do."""
    until = min(until, time.monotonic() + _time_for(manifest.get("total_bytes", 0)))
    if patience >= LOOK_S:
        patience = math.inf

    def get(rel: str, tmp: Path) -> None:
        refused_since = None
        while True:
            began = time.monotonic()
            try:
                may_take = min(until - began, own.renew_keys())
                with own.deadline(max(0.0, may_take)):
                    return own.get(rel, tmp)
            except UploadError as e:
                now = time.monotonic()
                if now + RETRY_S >= until or "no space left" in str(e).lower():
                    raise
                if refused_since is None or now - began > patience:  # it ran for a while
                    refused_since = now
                if now + RETRY_S > refused_since + patience:
                    raise
                if _is_gone(own, step):
                    raise ResumeError(f"step {step} is no longer in the bucket") from None
                logger.warning("downloading step %d again in %.0fs: %s", step, RETRY_S, e)
            for cut_off in tmp.rglob("*.partial"):
                cut_off.unlink()
            time.sleep(RETRY_S)

    return fetch(own, f"step-{step}", step, manifest, folder, get)


def _is_gone(own: Rclone, step: int) -> bool:
    try:
        with own.deadline(RETRY_S):
            return step not in own.complete("", "step", {MANIFEST, ".metadata"})
    except UploadError:
        return False  # the bucket doesn't say


def _skips_loaded(engine, step: int) -> bool:
    """Rank 0: whether ``step``, which torchtitan loads, goes without its data position (-1:
    ``initial_load_path``, if there is one). Yes when its manifest can't be read: who wrote
    it is not known then."""
    try:
        manifest = _loaded_manifest(engine, step)
        return manifest is not None and _skips_data_position(engine, manifest, optional=True)
    except Exception as e:  # noqa: BLE001  the save still has everything else
        logger.warning("loading without the data position: %s", e)
        return "dataloader" in engine.checkpointer.states


UNUSED = re.compile(r"unused-step-(\d+)-\d+")


def _move_aside(checkpointer, folder: Path, start: int) -> None:
    """Rename this node's steps after ``start``, which other ranks lack, so that
    torchtitan loads ``start`` here too."""
    for step in _steps(checkpointer):
        if step > start:
            aside = folder / f"unused-step-{step}-{time.time_ns()}"
            logger.warning("not every rank has step %d: moved to %s", step, aside)
            try:
                (folder / f"step-{step}").rename(aside)
            except FileNotFoundError:
                pass  # another node on the same disk moved it


def remove_unused(engine, env: Mapping[str, str] = os.environ) -> None:
    """Once the trainer has trained a step: remove the steps ``_move_aside`` renamed that it
    has now gone past, and no others."""
    if env.get("PF_CKPT_OPTIONAL") != "1" or env.get("LOCAL_RANK", "0") != "0":
        return
    if engine.checkpointer is None:
        return
    for old in Path(engine.checkpointer.folder).glob("unused-step-*"):
        named = UNUSED.fullmatch(old.name)
        if named and int(named.group(1)) < engine.num_completed_steps:
            shutil.rmtree(old, ignore_errors=True)
