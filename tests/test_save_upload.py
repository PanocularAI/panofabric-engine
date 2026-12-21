"""Saves kept on the run's storage destination by the trainer (panoengine.train.save_upload).

The uploads run real rclone against a local folder standing in for the bucket (rclone
treats a path as a remote), and real DCP saves on CPU.
"""

import contextlib
import json
import multiprocessing
import os
import shutil
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp

from panoengine import bucket
from panoengine.train import save_upload as su


def _rclone() -> str | None:
    found = os.environ.get("PF_TEST_RCLONE") or shutil.which("rclone")
    beside = Path(sys.executable).with_name("rclone")
    return found or (str(beside) if beside.exists() else None)


RCLONE = _rclone()
needs_rclone = pytest.mark.skipif(RCLONE is None, reason="rclone is not installed")


class Lines:
    """Collects the PFSAVE reports, as the control plane would parse them."""

    def __init__(self):
        self.rows = []

    def __call__(self, **fields):
        self.rows.append(fields)

    @property
    def statuses(self):
        return [(r["step"], r["status"]) for r in self.rows]


def _save(folder: Path, step: int, *, resumable=True) -> Path:
    """A real single-process DCP save of ``step`` (rank 0's shard plus .metadata)."""
    state = {"model.w": torch.arange(64.0) + step}
    if resumable:
        state["train_state"] = {"step": step}
    out = folder / f"step-{step}"
    dcp.save(state, checkpoint_id=str(out))
    return out


class FakeCheckpointer:
    def __init__(self, folder: Path):
        self.folder = str(folder)
        self.save_future = None
        self.purge_exempt = None
        self.keep_latest_k = 2
        self.last_save_model_only = False
        self.states = {"model": None, "dataloader": None}

    def _should_save(self, step, last_step=False):
        return True  # interval 1

    owner = True
    initial_load_path = None
    initial_load_model_only = False
    initial_load_in_hf = False

    def _is_checkpoint_owner(self):
        return self.owner


class FakeEngine:
    """Saves every step (interval 1), for real, into its checkpointer's folder."""

    def __init__(self, folder: Path):
        self.checkpointer = FakeCheckpointer(folder)
        self.num_completed_steps = 0

    def save_checkpoint(self, *, last_step=False):
        _save(Path(self.checkpointer.folder), self.num_completed_steps)
        return True

    def step(self, n=1):
        for _ in range(n):
            self.num_completed_steps += 1
            self.save_checkpoint()


class FakeRclone:
    """Records the uploads; ``gate`` holds each put until set; ``fail`` fails them."""

    def __init__(self, gate: threading.Event | None = None, fail: str | None = None):
        self.puts: list[tuple[str, str]] = []
        self.gate = gate
        self.fail = fail
        self.killed = False
        self.there: dict[str, dict[str, int]] = {}

    def put(self, local, rel):
        if self.gate is not None:
            self.gate.wait()
        if self.killed:
            raise bucket.UploadError("the upload was stopped at shutdown")
        if self.fail:
            raise bucket.UploadError(self.fail)
        self.puts.append((Path(local).name, rel))
        d, _, n = rel.partition("/")
        self.there.setdefault(d, {})[n] = Path(local).stat().st_size

    def put_bytes(self, data, rel):
        self.puts.append(("<bytes>", rel))
        d, _, n = rel.partition("/")
        self.there.setdefault(d, {})[n] = len(data)

    def delete_dir(self, rel):
        self.there.pop(rel, None)

    def dirs(self, sub, kind):
        return sorted(int(d.split("-")[1]) for d in self.there if d.startswith(f"{kind}-"))

    def sizes(self, rel):
        return dict(self.there.get(rel, {}))

    def prune(self, *args):
        pass

    def kill(self):
        self.killed = True
        if self.gate is not None:
            self.gate.set()

    def deadline(self, seconds):
        return contextlib.nullcontext()


def _keeper(
    dest="s3", *, remote=None, rclone=None, rank=0, drain_s=60.0, keep=2, lines=None, replica=1
):
    settings = bucket.SaveSettings(dest, remote, drain_s)
    if rclone is None and dest == "s3":
        rclone = bucket.Rclone(remote, binary=RCLONE)
    return su.SaveUpload(
        settings,
        replica=replica,
        dp_world_size=8,
        group_size=2,
        keep=keep,
        rclone=rclone,
        rank=rank,
        report=lines if lines is not None else Lines(),
        poll_s=0.02,
    )


def _uploaded(keeper, timeout=30.0):
    """Wait until ``keeper`` has no save queued."""
    end = time.monotonic() + timeout
    while keeper._jobs:
        assert time.monotonic() < end, "the uploads did not finish"
        time.sleep(0.01)


def _remote_tree(root: Path) -> dict[str, list[str]]:
    return {
        d.name: sorted(f.name for f in d.iterdir())
        for d in sorted(root.iterdir(), key=lambda p: int(p.name.split("-")[1]))
    }


# --------------------------------------------------------------------- settings


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({}, None),
        ({"PF_CKPT_DEST": "file"}, bucket.SaveSettings("file")),
        (
            {"PF_CKPT_DEST": "s3", "PF_CKPT_REMOTE": "pfstore:b/p/w/r", "PF_CKPT_DRAIN_S": "90"},
            bucket.SaveSettings("s3", "pfstore:b/p/w/r", 90.0),
        ),
    ],
)
def test_settings_read_from_the_environment(env, expected):
    assert bucket.SaveSettings.from_env(env) == expected


@pytest.mark.parametrize(
    ("env", "match"),
    [
        ({"PF_CKPT_DEST": "gcs"}, "s3 or file"),
        ({"PF_CKPT_DEST": "s3"}, "PF_CKPT_REMOTE"),
        ({"PF_CKPT_DEST": "file", "PF_CKPT_DRAIN_S": "soon"}, "number of seconds"),
        ({"PF_CKPT_DEST": "file", "PF_CKPT_DRAIN_S": "0"}, "more than 0"),
    ],
)
def test_settings_refuse_bad_values(env, match):
    with pytest.raises(ValueError, match=match):
        bucket.SaveSettings.from_env(env)


def test_install_needs_checkpointing_and_a_resumable_last_save(tmp_path):
    env = {"PF_CKPT_DEST": "file"}
    with pytest.raises(ValueError, match="--enable_checkpoint"):
        su.install_from_env(SimpleNamespace(), env)
    engine = FakeEngine(tmp_path)
    engine.checkpointer.last_save_model_only = True
    with pytest.raises(ValueError, match="last_save_model_only=false"):
        su.install_from_env(engine, env)


def test_dp_shape_without_fault_tolerance_reads_no_replica_fields():
    # A disabled manager returns from __init__ before setting replica_id/group_size.
    context = SimpleNamespace(dp_enabled=True, get_mesh=lambda _: SimpleNamespace(size=lambda: 4))
    engine = SimpleNamespace(parallelism_context=context, ft_manager=SimpleNamespace(enabled=False))
    assert su._dp_shape(engine) == (0, 4, 1)
    engine.ft_manager = SimpleNamespace(enabled=True, replica_id=3, group_size=2)
    assert su._dp_shape(engine) == (3, 8, 2)


# ------------------------------------------------------------- uploads (rclone)


@needs_rclone
def test_a_save_lands_in_the_bucket_with_its_manifest_last(tmp_path):
    lines = Lines()
    bucket = tmp_path / "bucket"
    keeper = _keeper(remote=str(bucket), lines=lines)
    engine = FakeEngine(tmp_path / "ckpt")
    keeper.install(engine)
    engine.step()
    keeper.drain()
    tree = {"step-1": [".claim", ".metadata", "__0_0.distcp", "manifest.json"]}
    assert _remote_tree(bucket) == tree
    assert json.loads((bucket / "step-1" / ".claim").read_text()) == {"replica": 1}
    manifest = json.loads((bucket / "step-1" / "manifest.json").read_text())
    shard = (tmp_path / "ckpt" / "step-1" / "__0_0.distcp").stat().st_size
    assert manifest["files"] == {"__0_0.distcp": {"size": shard}}
    assert manifest | {"written_at": None, "files": None} == {
        "format": 1, "replica": 1, "step": 1, "files": None, "total_bytes": shard,
        "resumable": True, "dp_world_size": 8, "group_size": 2, "written_at": None,
    }  # fmt: skip
    assert lines.rows == [
        {"replica": 1, "step": 1, "status": "ready", "size_bytes": shard, "resumable": True}
    ]


@needs_rclone
def test_a_model_only_save_is_reported_not_resumable(tmp_path):
    lines = Lines()
    keeper = _keeper(remote=str(tmp_path / "bucket"), lines=lines)
    keeper.saved(3, _save(tmp_path / "ckpt", 3, resumable=False))
    keeper.drain()
    assert lines.rows[0]["resumable"] is False


@needs_rclone
def test_the_bucket_keeps_the_newest_three_complete_steps(tmp_path):
    bucket = tmp_path / "bucket"
    (bucket / "step-0").mkdir(parents=True)  # an upload that never finished
    (bucket / "step-0" / "__0_0.distcp").write_bytes(b"x")
    keeper = _keeper(remote=str(bucket))
    engine = FakeEngine(tmp_path / "ckpt")
    keeper.install(engine)
    for _ in range(5):
        engine.step()
        _uploaded(keeper)  # saves faster than uploads would be dropped
    keeper.drain()
    assert sorted(_remote_tree(bucket)) == ["step-3", "step-4", "step-5"]


@needs_rclone
def test_a_failed_upload_is_reported_and_the_next_save_tries_again(tmp_path):
    lines = Lines()
    blocker = tmp_path / "bucket"
    blocker.write_text("a file where the bucket should be")
    keeper = _keeper(remote=str(blocker), lines=lines)
    keeper.saved(1, _save(tmp_path / "ckpt", 1))
    keeper.drain()
    [row] = lines.rows
    assert row["status"] == "failed" and row["error"]

    lines = Lines()
    keeper = _keeper(remote=str(tmp_path / "bucket2"), lines=lines)
    keeper.saved(2, _save(tmp_path / "ckpt", 2))
    keeper.drain()
    assert lines.statuses == [(2, "ready")]


def test_rclone_errors_never_show_the_bucket_keys():
    env = {
        "RCLONE_CONFIG_PFSTORE_ACCESS_KEY_ID": "AKIDEXAMPLE1234",
        "RCLONE_CONFIG_PFSTORE_SECRET_ACCESS_KEY": "s3cr3t/value",
    }
    rclone = bucket.Rclone("pfstore:b", binary="rclone", env=env)
    err = (
        "2026/12/15 10:00:00 ERROR : step-1/x: Failed to copy: InvalidAccessKeyId: "
        "key AKIDEXAMPLE1234 / s3cr3t/value not found\n"
    )
    msg = rclone._redact(err)
    assert "AKIDEXAMPLE1234" not in msg and "s3cr3t" not in msg
    assert msg.startswith("step-1/x: Failed to copy: InvalidAccessKeyId")


# ---------------------------------------------------------- ranks and local disk


def test_each_rank_uploads_only_the_shards_it_wrote(tmp_path):
    # One disk for both ranks, as on a single node: rank 1 must not take rank 0's shard.
    step = tmp_path / "step-4"
    step.mkdir()
    for name in ("__0_0.distcp", "__1_0.distcp", "__10_0.distcp", ".metadata"):
        (step / name).write_bytes(b"data")
    rclone = FakeRclone()
    keeper = _keeper(rclone=rclone, rank=1)
    keeper.saved(4, step)
    keeper.drain()
    assert rclone.puts == [("__1_0.distcp", "step-4/__1_0.distcp")]


def test_rank_zero_waits_for_every_shard_and_names_the_missing_rank(tmp_path):
    lines = Lines()
    step = _save(tmp_path, 2)
    # The save's .metadata lists a shard of rank 1 that never reaches the bucket.
    (step / "__0_0.distcp").rename(step / "__1_0.distcp")
    from torch.distributed.checkpoint import FileSystemReader

    md = FileSystemReader(str(step)).read_metadata()
    for info in md.storage_data.values():
        info.relative_path = "__1_0.distcp"
    import pickle

    (step / ".metadata").write_bytes(pickle.dumps(md))
    rclone = FakeRclone()
    keeper = _keeper(rclone=rclone, drain_s=0.2, lines=lines)
    keeper.saved(2, step)
    keeper._thread.join(5)
    [row] = lines.rows
    assert row["status"] == "failed"
    assert "rank(s) 1 did not reach the bucket" in row["error"]
    assert ("<bytes>", "step-2/manifest.json") not in rclone.puts  # never complete
    keeper.drain()


def test_a_step_stays_on_local_disk_until_it_is_in_the_bucket(tmp_path):
    gate = threading.Event()
    keeper = _keeper(rclone=FakeRclone(gate))
    engine = FakeEngine(tmp_path)
    keeper.install(engine)
    engine.step()
    exempt = engine.checkpointer.purge_exempt
    assert exempt(1) and not exempt(2)
    gate.set()
    keeper.drain()
    assert not exempt(1)


def test_a_preset_s_own_purge_exemption_still_holds(tmp_path):
    engine = FakeEngine(tmp_path)
    engine.checkpointer.purge_exempt = lambda s: s == 7
    keeper = _keeper(rclone=FakeRclone())
    keeper.install(engine)
    assert engine.checkpointer.purge_exempt(7)
    keeper.drain()


def test_saves_queued_beyond_the_limit_are_dropped_oldest_first(tmp_path):
    lines = Lines()
    gate = threading.Event()
    keeper = _keeper(rclone=FakeRclone(gate), lines=lines)
    folder = tmp_path / "ckpt"
    keeper.saved(1, _save(folder, 1))
    while not keeper._jobs[0].started:
        time.sleep(0.01)
    for step in (2, 3, 4):
        keeper.saved(step, _save(folder, step))
    assert lines.statuses == [(2, "failed")]
    assert not keeper.held(2) and keeper.held(3)
    gate.set()
    keeper.drain()
    assert lines.statuses == [(2, "failed"), (1, "ready"), (3, "ready"), (4, "ready")]


def test_a_dropped_step_s_claim_is_removed_from_the_bucket(tmp_path):
    gate = threading.Event()
    rclone = FakeRclone(gate)
    keeper = _keeper(rclone=rclone)
    engine = FakeEngine(tmp_path / "ckpt")
    keeper.install(engine)
    engine.step()
    while not keeper._jobs[0].started:
        time.sleep(0.01)
    engine.step(3)  # step 2 is dropped: two saves wait at most
    assert sorted(rclone.there) == ["step-1", "step-2", "step-3", "step-4"]
    gate.set()
    keeper.drain()
    assert sorted(rclone.there) == ["step-1", "step-3", "step-4"]


def test_the_other_ranks_drop_the_saves_rank_zero_dropped(tmp_path, monkeypatch):
    """Not their own count: a rank that dropped a step rank 0 uploads would leave
    rank 0 waiting for its shard. Rank 0 told them it dropped step 2."""
    monkeypatch.setattr(su, "_from_rank0", lambda mine: [2])
    gate = threading.Event()
    rclone = FakeRclone(gate)
    keeper = _keeper(rclone=rclone, rank=3, keep=0)

    def shard(step):
        d = tmp_path / f"step-{step}"
        d.mkdir()
        (d / "__3_0.distcp").write_bytes(b"x")
        return d

    keeper.saved(1, shard(1))
    while not keeper._jobs[0].started:
        time.sleep(0.01)
    keeper.saved(2, shard(2))
    keeper.saved(3, shard(3))
    assert [j.step for j in keeper._jobs] == [1, 3]
    gate.set()
    keeper.drain()
    assert [rel for _, rel in rclone.puts] == ["step-1/__3_0.distcp", "step-3/__3_0.distcp"]


def test_the_trainer_s_end_waits_only_as_long_as_asked_and_stops_the_upload(tmp_path):
    lines = Lines()
    rclone = FakeRclone(threading.Event())  # never opens
    keeper = _keeper(rclone=rclone, drain_s=0.2, lines=lines)
    folder = tmp_path / "ckpt"
    keeper.saved(1, _save(folder, 1))
    keeper.saved(2, _save(folder, 2))
    begin = time.monotonic()
    keeper.drain()
    assert time.monotonic() - begin < 10
    assert rclone.killed
    # Step 1 fails on the stopped upload, step 2 at the end; each is reported once.
    assert sorted(lines.statuses) == [(1, "failed"), (2, "failed")]


def test_a_rank_on_its_own_node_removes_its_old_shards_after_upload(tmp_path):
    keeper = _keeper(rclone=FakeRclone(), rank=3, keep=1)
    for step in (1, 2):
        d = tmp_path / f"step-{step}"
        d.mkdir()
        (d / "__3_0.distcp").write_bytes(b"x")
        keeper.saved(step, d)
    keeper.drain()
    assert not (tmp_path / "step-1").exists()
    assert (tmp_path / "step-2" / "__3_0.distcp").exists()


def test_a_rank_beside_rank_zero_leaves_old_steps_to_torchtitan_s_purge(tmp_path):
    keeper = _keeper(rclone=FakeRclone(), rank=3, keep=1)
    for step in (1, 2):
        d = tmp_path / f"step-{step}"
        d.mkdir()
        (d / "__3_0.distcp").write_bytes(b"x")
        (d / ".metadata").write_bytes(b"x")  # rank 0's disk
        keeper.saved(step, d)
    keeper.drain()
    assert (tmp_path / "step-1" / "__3_0.distcp").exists()


# ------------------------------------------------------------------ folder kind


def test_a_folder_destination_gets_a_manifest_in_place(tmp_path):
    lines = Lines()
    keeper = _keeper("file", lines=lines)
    engine = FakeEngine(tmp_path)
    keeper.install(engine)
    engine.step()
    keeper.drain()
    manifest = json.loads((tmp_path / "step-1" / "manifest.json").read_text())
    assert manifest["step"] == 1 and manifest["resumable"] is True
    assert lines.statuses == [(1, "ready")]
    assert engine.checkpointer.purge_exempt is None  # torchtitan's own purge
    assert not list(tmp_path.glob("step-1/.manifest*"))


def test_a_folder_destination_reports_from_rank_zero_only(tmp_path):
    lines = Lines()
    keeper = _keeper("file", rank=1, lines=lines)
    keeper.saved(1, tmp_path)
    keeper.drain()
    assert lines.rows == [] and not (tmp_path / "manifest.json").exists()


# ----------------------------------------------------------- two ranks, for real


def _rank_main(rank: int, root: Path, rclone: str) -> None:
    """One rank of a two-rank gloo job (spawned) saving steps 1 and 2 for real, each
    rank with its own half of the state, then ending as the trainer does."""
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Shard

    dist.init_process_group("gloo", init_method=f"file://{root / 'store'}", rank=rank, world_size=2)
    try:
        mesh = init_device_mesh("cpu", (2,))
        lines = Lines()
        settings = bucket.SaveSettings("s3", str(root / "bucket"), 60.0)
        keeper = su.SaveUpload(
            settings, replica=0, dp_world_size=2, group_size=1, keep=1,
            rclone=bucket.Rclone(settings.remote, binary=rclone), report=lines, poll_s=0.05,
        )  # fmt: skip
        for step in (1, 2):
            w = DTensor.from_local(torch.full((4,), float(rank + step)), mesh, [Shard(0)])
            folder = root / "ckpt" / f"step-{step}"
            dcp.save({"model.w": w, "train_state": {"step": step}}, checkpoint_id=str(folder))
            keeper.saved(step, folder)
        keeper.drain()
        (root / f"rank{rank}.json").write_text(json.dumps(lines.rows))
    finally:
        dist.destroy_process_group()


@needs_rclone
def test_two_ranks_each_upload_their_shard_and_rank_zero_completes_the_step(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    procs = [ctx.Process(target=_rank_main, args=(r, tmp_path, RCLONE)) for r in (0, 1)]
    for p in procs:
        p.start()
    try:
        for p in procs:
            p.join(120)
        assert [p.exitcode for p in procs] == [0, 0]  # None: a rank hung
    finally:
        for p in procs:
            p.kill()
    rows0, rows1 = (json.loads((tmp_path / f"rank{r}.json").read_text()) for r in (0, 1))
    assert rows1 == []
    assert [(r["step"], r["status"]) for r in rows0] == [(1, "ready"), (2, "ready")]
    tree = _remote_tree(tmp_path / "bucket")
    assert tree["step-2"] == [".metadata", "__0_0.distcp", "__1_0.distcp", "manifest.json"]
    loaded = {"model.w": torch.zeros(8), "train_state": {"step": 0}}
    dcp.load(loaded, checkpoint_id=str(tmp_path / "bucket" / "step-2"))
    assert loaded["model.w"].tolist() == [2.0] * 4 + [3.0] * 4


def _agree_main(rank: int, root: Path, rclone: str) -> None:
    """One rank of a two-rank gloo job: rank 0 decides, from the bucket, which saves go
    there, and rank 1 follows (it never lists the bucket itself)."""
    dist.init_process_group("gloo", init_method=f"file://{root / 'store'}", rank=rank, world_size=2)
    try:
        settings = bucket.SaveSettings("s3", str(root / "bucket"), 60.0)
        keeper = su.SaveUpload(
            settings, replica=0, dp_world_size=2, group_size=1, keep=1,
            rclone=bucket.Rclone(settings.remote, binary=rclone), report=Lines(),
        )  # fmt: skip
        queued: list[int] = []
        keeper.saved = lambda step, folder, future=None: queued.append(step)
        engine = SimpleNamespace(
            checkpointer=FakeCheckpointer(root / f"ckpt{rank}"), num_completed_steps=0
        )
        engine.save_checkpoint = lambda *, last_step=False: True
        keeper.install(engine)
        for step in (4, 10):
            engine.num_completed_steps = step
            engine.save_checkpoint()
        (root / f"rank{rank}.json").write_text(json.dumps(queued))
    finally:
        dist.destroy_process_group()


@needs_rclone
def test_every_rank_follows_rank_zero_s_choice_of_what_goes_to_the_bucket(tmp_path):
    (tmp_path / "bucket" / "step-9").mkdir(parents=True)
    (tmp_path / "bucket" / "step-9" / "__0_0.distcp").write_bytes(b"a peer's")
    ctx = multiprocessing.get_context("spawn")
    procs = [ctx.Process(target=_agree_main, args=(r, tmp_path, RCLONE)) for r in (0, 1)]
    for p in procs:
        p.start()
    try:
        for p in procs:
            p.join(120)
        assert [p.exitcode for p in procs] == [0, 0]  # None: a rank hung
    finally:
        for p in procs:
            p.kill()
    assert [json.loads((tmp_path / f"rank{r}.json").read_text()) for r in (0, 1)] == [[10], [10]]
    assert (tmp_path / "bucket" / "step-10" / ".claim").is_file()


@needs_rclone
def test_a_step_a_crashed_attempt_left_in_the_bucket_is_left_alone(tmp_path):
    bucket = tmp_path / "bucket"
    stale = bucket / "step-1"
    stale.mkdir(parents=True)
    (stale / "__1_0.distcp").write_bytes(b"left by the attempt that crashed")
    lines = Lines()
    keeper = _keeper(remote=str(bucket), lines=lines)
    engine = FakeEngine(tmp_path / "ckpt")
    keeper.install(engine)
    engine.step(2)
    keeper.drain()
    assert _remote_tree(bucket) == {
        "step-1": ["__1_0.distcp"],  # resume skips it: it has no manifest
        "step-2": [".claim", ".metadata", "__0_0.distcp", "manifest.json"],
    }
    assert [(r["step"], r["status"]) for r in lines.rows] == [(2, "ready")]
    assert keeper.held(1) is False  # torchtitan's purge may drop it


@needs_rclone
@pytest.mark.parametrize(("claimant", "uploads"), [(1, True), (0, False)])
def test_only_this_replica_s_unfinished_steps_from_a_dead_attempt_are_cleared(
    tmp_path, claimant, uploads
):
    """The attempt resumed at step 1 below the step 3 its dead attempt (replica 1)
    claimed and never finished: that step goes, and step 2 is uploaded. Replica 0's
    step 3 may still be uploading: it stays, and step 2 stays on local disk."""
    bucket = tmp_path / "bucket"
    cut = bucket / "step-3"
    cut.mkdir(parents=True)
    (cut / ".claim").write_text(json.dumps({"replica": claimant}))
    (cut / "__0_0.distcp").write_bytes(b"cut short")
    lines = Lines()
    keeper = _keeper(remote=str(bucket), lines=lines, replica=1)
    engine = FakeEngine(tmp_path / "ckpt")
    keeper.install(engine)
    engine.num_completed_steps = 1
    engine.step()
    keeper.drain()
    tree = _remote_tree(bucket)
    assert ("step-2" in tree, "step-3" in tree) == (uploads, not uploads)
    assert [(r["step"], r["status"]) for r in lines.rows] == ([(2, "ready")] if uploads else [])


class GatedRclone(bucket.Rclone):
    """A real rclone whose uploads of files wait for ``gate``."""

    def __init__(self, remote, gate):
        super().__init__(remote, binary=RCLONE)
        self.gate = gate

    def put(self, local, rel):
        self.gate.wait(30)
        super().put(local, rel)


@needs_rclone
def test_a_lagging_replica_never_writes_into_a_step_its_peer_is_still_uploading(tmp_path):
    bucket = tmp_path / "bucket"
    gate = threading.Event()
    first = _keeper(rclone=GatedRclone(str(bucket), gate), replica=0)
    leader = FakeEngine(tmp_path / "a")
    first.install(leader)
    leader.num_completed_steps = 4
    leader.step()  # step 5 claimed, its upload queued behind the gate
    lines = Lines()
    second = _keeper(remote=str(bucket), lines=lines, replica=1)
    laggard = FakeEngine(tmp_path / "b")
    second.install(laggard)
    laggard.num_completed_steps = 2
    laggard.step(4)  # steps 3 to 6: owns the saves now that the leader left
    _uploaded(second)
    gate.set()
    first.drain()
    second.drain()
    tree = _remote_tree(bucket)
    assert tree["step-5"] == [".claim", ".metadata", "__0_0.distcp", "manifest.json"]
    assert json.loads((bucket / "step-5" / "manifest.json").read_text())["replica"] == 0
    loaded = {"model.w": torch.zeros(64), "train_state": {"step": 0}}
    dcp.load(loaded, checkpoint_id=str(bucket / "step-5"))
    assert loaded["model.w"].tolist() == (torch.arange(64.0) + 5).tolist()
    assert [(r["step"], r["status"]) for r in lines.rows] == [(6, "ready")]


@needs_rclone
def test_a_replica_that_does_not_own_a_step_never_touches_it_in_the_bucket(tmp_path):
    bucket = tmp_path / "bucket"
    owner = _keeper(remote=str(bucket))
    first = FakeEngine(tmp_path / "a")
    owner.install(first)
    first.step()
    owner.drain()
    uploaded = _remote_tree(bucket)
    other = _keeper(remote=str(bucket))
    second = FakeEngine(tmp_path / "b")
    second.checkpointer.owner = False
    second.save_checkpoint = lambda *, last_step=False: False  # FT: a non-owner writes nothing
    other.install(second)
    second.num_completed_steps = 1
    second.save_checkpoint()
    other.drain()
    assert _remote_tree(bucket) == uploaded == {
        "step-1": [".claim", ".metadata", "__0_0.distcp", "manifest.json"]
    }


def _dropping_rank_main(rank: int, root: Path) -> None:
    """One rank of a two-rank gloo job whose first upload waits while steps 2 to 4
    are saved: rank 0 drops step 2, and rank 1 with it."""
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Shard

    dist.init_process_group("gloo", init_method=f"file://{root / 'store'}", rank=rank, world_size=2)
    try:
        mesh = init_device_mesh("cpu", (2,))
        lines, gate = Lines(), threading.Event()
        settings = bucket.SaveSettings("s3", str(root / "bucket"), 60.0)
        keeper = su.SaveUpload(
            settings, replica=0, dp_world_size=2, group_size=1, keep=1,
            rclone=GatedRclone(settings.remote, gate), report=lines, poll_s=0.05,
        )  # fmt: skip
        for step in (1, 2, 3, 4):
            w = DTensor.from_local(torch.full((4,), float(rank + step)), mesh, [Shard(0)])
            folder = root / "ckpt" / f"step-{step}"
            dcp.save({"model.w": w, "train_state": {"step": step}}, checkpoint_id=str(folder))
            keeper.saved(step, folder)
            while not keeper._jobs[0].started:
                time.sleep(0.01)
        gate.set()
        keeper.drain()
        (root / f"rank{rank}.json").write_text(json.dumps(lines.rows))
    finally:
        dist.destroy_process_group()


@needs_rclone
def test_two_ranks_drop_the_same_queued_save(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    procs = [ctx.Process(target=_dropping_rank_main, args=(r, tmp_path)) for r in (0, 1)]
    for p in procs:
        p.start()
    try:
        for p in procs:
            p.join(120)
        assert [p.exitcode for p in procs] == [0, 0]  # None: a rank hung
    finally:
        for p in procs:
            p.kill()
    rows0 = json.loads((tmp_path / "rank0.json").read_text())
    assert [(r["step"], r["status"]) for r in rows0] == [
        (2, "failed"), (1, "ready"), (3, "ready"), (4, "ready"),
    ]  # fmt: skip
    assert sorted(_remote_tree(tmp_path / "bucket")) == ["step-1", "step-3", "step-4"]


def _hanging_rclone(tmp_path, seconds=30):
    """A stand-in rclone that answers nothing for ``seconds`` (a bucket that hangs)."""
    fake = tmp_path / "rclone"
    fake.write_text(f"#!/bin/sh\nsleep {seconds}\n")
    fake.chmod(0o755)
    return str(fake)


def test_a_call_inside_a_deadline_is_stopped_and_one_on_another_thread_is_not(tmp_path):
    rclone = bucket.Rclone("pfstore:b/w/r", binary=_hanging_rclone(tmp_path, 1), env={})
    other: list[object] = []
    with rclone.deadline(0.2):
        t = threading.Thread(target=lambda: other.append(rclone.dirs("", "step")))
        t.start()
        start = time.monotonic()
        with pytest.raises(bucket.UploadError, match="did not answer in time"):
            rclone.dirs("", "step")
        assert time.monotonic() - start < 0.9
    t.join(10)
    assert other == [[]]  # the other thread's call ran to its end


def test_a_bucket_that_hangs_keeps_the_save_local_within_the_claim_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(su, "CLAIM_S", 0.3)
    lines = Lines()
    rclone = bucket.Rclone("pfstore:b/w/r", binary=_hanging_rclone(tmp_path), env={})
    keeper = _keeper(remote="pfstore:b/w/r", rclone=rclone, lines=lines)
    start = time.monotonic()
    assert keeper._claim(10) is False
    assert time.monotonic() - start < 5
    (row,) = lines.rows
    assert row["step"] == 10 and row["status"] == "failed"
    assert "did not answer in time" in row["error"]
