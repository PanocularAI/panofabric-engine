"""A trainer, or a HeLoCo parameter server, starting from a save in the run's bucket
(panoengine.train.resume, panoengine.decentralized.parameter_server.fetch_ps_from_env).

Real rclone against a local folder standing in for the bucket, and real DCP saves on CPU:
a save the uploader put there is fetched into an empty checkpoint folder and loaded back.
"""

import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed.checkpoint as dcp
from test_bucket_keys import plane  # noqa: F401  a fixture
from test_save_upload import RCLONE, FakeEngine, _keeper, _save, needs_rclone

from panoengine import bucket
from panoengine.decentralized.parameter_server import fetch_ps_from_env
from panoengine.train import resume

pytestmark = needs_rclone


@pytest.fixture(autouse=True)
def _rclone_binary(monkeypatch):
    monkeypatch.setattr(bucket, "_rclone_binary", lambda: RCLONE)


def _upload(bucket_dir: Path, ckpt: Path, steps: int, *, model_only_last=False) -> None:
    """``steps`` saves of a run, uploaded the way a trainer does it."""
    keeper = _keeper(remote=str(bucket_dir))
    for step in range(1, steps + 1):
        resumable = not (model_only_last and step == steps)
        keeper.saved(step, _save(ckpt, step, resumable=resumable))
    keeper.drain()


class Checkpointer:
    def __init__(self, folder: Path, exclude=()):
        self.folder = str(folder)
        self.exclude_from_loading = list(exclude)
        self.states = {"model": None, "dataloader": None}
        self.initial_load_path = None
        self.initial_load_model_only = False
        self.initial_load_in_hf = False

    def _find_load_step(self, max_step=None):
        steps = [int(p.name[5:]) for p in Path(self.folder).glob("step-*") if (p / ".metadata").is_file()]
        return max((s for s in steps if max_step is None or s <= max_step), default=-1)


def _engine(folder: Path, *, dp=8, group=2, ft=True, exclude=()):
    mesh = SimpleNamespace(size=lambda: dp // group if ft else dp)
    context = SimpleNamespace(dp_enabled=True, get_mesh=lambda _: mesh)
    return SimpleNamespace(
        config=SimpleNamespace(checkpointer=SimpleNamespace(load_step=-1)),
        checkpointer=Checkpointer(folder, exclude),
        parallelism_context=context,
        ft_manager=SimpleNamespace(enabled=ft, replica_id=1, group_size=group),
    )


def _env(remote: Path, **more) -> dict:
    return {"PF_CKPT_DEST": "s3", "PF_CKPT_REMOTE": str(remote), "PF_CKPT_RESUME": "1", **more}


def test_a_relaunched_trainer_fetches_the_run_s_newest_resumable_save(tmp_path):
    run = tmp_path / "bucket" / "run"
    _upload(run, tmp_path / "old", 3, model_only_last=True)  # step 3: weights only
    engine = _engine(tmp_path / "ckpt")
    assert resume.seed_from_env(engine, _env(run)) == 2
    state = {"model.w": torch.zeros(64), "train_state": {"step": 0}}
    dcp.load(state, checkpoint_id=str(tmp_path / "ckpt" / "step-2"))
    assert state["train_state"]["step"] == 2
    assert torch.equal(state["model.w"], torch.arange(64.0) + 2)
    assert not list((tmp_path / "ckpt").glob(".fetch-*"))


def test_its_own_saves_win_over_the_run_it_was_resumed_from(tmp_path):
    source, run = tmp_path / "bucket" / "source", tmp_path / "bucket" / "run"
    _upload(source, tmp_path / "a", 4)
    env = _env(run, PF_CKPT_RESUME_FROM=f"{source}/step-4")
    assert resume.seed_from_env(_engine(tmp_path / "first"), env) == 4
    _upload(run, tmp_path / "b", 2)  # the resumed run has saved since
    assert resume.seed_from_env(_engine(tmp_path / "second"), env) == 2


def test_nothing_to_resume_is_a_fresh_start_and_a_save_on_disk_is_left_to_torchtitan(tmp_path):
    run = tmp_path / "bucket" / "run"
    assert resume.seed_from_env(_engine(tmp_path / "ckpt"), _env(run)) is None
    _upload(run, tmp_path / "old", 1)
    (tmp_path / "ckpt" / "step-7").mkdir(parents=True)
    (tmp_path / "ckpt" / "step-7" / ".metadata").touch()
    assert resume.seed_from_env(_engine(tmp_path / "ckpt"), _env(run)) is None
    assert resume.seed_from_env(_engine(tmp_path / "x"), _env(run, PF_CKPT_RESUME="")) is None


@pytest.mark.parametrize(
    ("leaf", "match"), [("step-9", "no manifest"), ("step-2", "weights only")]
)
def test_a_source_that_cannot_be_resumed_says_why(tmp_path, leaf, match):
    source = tmp_path / "bucket" / "source"
    _upload(source, tmp_path / "a", 2, model_only_last=True)
    env = _env(tmp_path / "bucket" / "run", PF_CKPT_RESUME_FROM=f"{source}/{leaf}")
    with pytest.raises(resume.ResumeError, match=match):
        resume.seed_from_env(_engine(tmp_path / "ckpt"), env)


def test_an_island_a_live_peer_heals_downloads_nothing(tmp_path):
    run = tmp_path / "bucket" / "run"
    _upload(run, tmp_path / "old", 2)
    engine = _engine(tmp_path / "ckpt")
    assert resume.seed_from_env(engine, _env(run, PF_CKPT_PEER="1")) is None
    assert not (tmp_path / "ckpt").exists()


def test_a_download_missing_a_listed_file_never_becomes_a_step(tmp_path):
    run = tmp_path / "bucket" / "run"
    _upload(run, tmp_path / "old", 1)
    manifest = json.loads((run / "step-1" / "manifest.json").read_text())
    manifest["files"]["__1_0.distcp"] = {"size": 5}  # a shard the bucket lost
    (run / "step-1" / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(resume.ResumeError, match="missing files"):
        resume.seed_from_env(_engine(tmp_path / "ckpt"), _env(run))
    assert list((tmp_path / "ckpt").iterdir()) == []


def test_without_fault_tolerance_the_data_position_needs_the_same_layout(tmp_path):
    run = tmp_path / "bucket" / "run"
    _upload(run, tmp_path / "old", 1)  # 8 data-parallel ranks, groups of 2
    with pytest.raises(resume.ResumeError, match="8 data-parallel ranks in groups of 2, and this run has 4 in groups of 1"):
        resume.seed_from_env(_engine(tmp_path / "a", dp=4, group=1, ft=False), _env(run))
    assert not (tmp_path / "a").exists()  # refused before the download
    excluded = _engine(tmp_path / "b", dp=4, group=1, ft=False, exclude=["dataloader"])
    assert resume.seed_from_env(excluded, _env(run)) == 1
    assert excluded.checkpointer.exclude_from_loading == ["dataloader"]


def test_token_files_resume_on_another_layout_as_they_save_no_data_position(tmp_path):
    from torchtitan.components.data.token_files import TokenFileDataLoader

    run = tmp_path / "bucket" / "run"
    _upload(run, tmp_path / "old", 1)  # written by replica 1: 8 ranks in groups of 2
    alone = _engine(tmp_path / "a", dp=4, group=1, ft=False)
    other_replica = _engine(tmp_path / "b")
    other_replica.ft_manager.replica_id = 0
    for engine in (alone, other_replica):
        engine.checkpointer.states["dataloader"] = object.__new__(TokenFileDataLoader)
        assert resume.seed_from_env(engine, _env(run)) == 1
        assert engine.checkpointer.exclude_from_loading == []


def test_with_fault_tolerance_another_replica_s_save_loads_without_its_data_position(tmp_path):
    # Its data position holds only the writer's ranks; healing from a peer restarts it too.
    run = tmp_path / "bucket" / "run"
    _upload(run, tmp_path / "old", 1)  # written by replica 1: 8 ranks in groups of 2
    same = _engine(tmp_path / "a")
    assert resume.seed_from_env(same, _env(run)) == 1
    assert same.checkpointer.exclude_from_loading == []
    other = _engine(tmp_path / "b")
    other.ft_manager.replica_id = 0
    smaller = _engine(tmp_path / "c", dp=4)
    for engine in (other, smaller):
        assert resume.seed_from_env(engine, _env(run)) == 1
        assert engine.checkpointer.exclude_from_loading == ["dataloader"]
    # It never saves a newer step of its own: its next start loads the fetched one again.
    again = _engine(tmp_path / "b")
    again.ft_manager.replica_id = 0
    assert resume.seed_from_env(again, _env(run)) is None
    assert again.checkpointer.exclude_from_loading == ["dataloader"]


def test_a_save_in_a_folder_destination_is_checked_the_same_way(tmp_path):
    source = tmp_path / "shared" / "replica-1"
    keeper = _keeper("file")  # writes the manifest next to the save
    keeper.saved(1, _save(source, 1))
    keeper.drain()
    env = {"PF_CKPT_DEST": "file"}
    engine = _engine(tmp_path / "ckpt")
    engine.ft_manager.replica_id = 0
    engine.checkpointer.initial_load_path = str(source / "step-1")
    assert resume.seed_from_env(engine, env) is None
    assert engine.checkpointer.exclude_from_loading == ["dataloader"]
    weights_only = _engine(tmp_path / "ckpt")
    weights_only.ft_manager.replica_id = 0
    weights_only.checkpointer.initial_load_path = str(source / "step-1")
    weights_only.checkpointer.initial_load_model_only = True
    assert resume.seed_from_env(weights_only, env) is None
    assert weights_only.checkpointer.exclude_from_loading == []


def test_a_trainer_s_wrapped_save_still_saves_after_the_fetch(tmp_path):
    # The fetched step is torchtitan's to load; the uploader then keeps the next saves.
    run = tmp_path / "bucket" / "run"
    _upload(run, tmp_path / "old", 2)
    engine = FakeEngine(tmp_path / "ckpt")
    engine.checkpointer.exclude_from_loading = []
    engine.checkpointer._find_load_step = lambda: -1
    engine.parallelism_context = _engine(tmp_path).parallelism_context
    engine.ft_manager = SimpleNamespace(enabled=True, replica_id=1, group_size=2)
    assert resume.seed_from_env(engine, _env(run)) == 2
    assert (tmp_path / "ckpt" / "step-2" / ".metadata").is_file()


# ------------------------------------------------------------------ the server


def _ps_revision(root: Path, rev: int, body: bytes) -> None:
    d = root / "ps" / f"rev-{rev}"
    d.mkdir(parents=True)
    (d / "server.pt").write_bytes(body)
    manifest = {"format": 1, "revision": rev, "files": {"server.pt": {"size": len(body)}}}
    (d / "manifest.json").write_text(json.dumps(manifest))


def test_a_new_hub_resumes_its_server_from_the_newest_revision(tmp_path):
    run, source = tmp_path / "bucket" / "run", tmp_path / "bucket" / "source"
    _ps_revision(source, 4, b"source")
    path = str(tmp_path / "hub" / "server.pt")
    env = _env(run, PF_CKPT_RESUME_FROM=f"{source}/ps/rev-4")
    assert fetch_ps_from_env(path, env) == 4
    assert Path(path).read_bytes() == b"source"
    _ps_revision(run, 6, b"six")
    _ps_revision(run, 8, b"eight")
    Path(path).unlink()
    assert fetch_ps_from_env(path, env) == 8
    assert Path(path).read_bytes() == b"eight"
    assert fetch_ps_from_env(path, env) is None  # its own save is there now
    assert fetch_ps_from_env(str(tmp_path / "x.pt"), _env(tmp_path / "empty")) is None


# ------------------------------------------------------------- two ranks, two nodes


def _seed_rank(rank: int, root: Path, rclone: str, shared: bool, **more: str) -> None:
    """One rank of a two-rank gloo job: each its own node (``shared``: one disk)."""
    import torch.distributed as dist

    bucket._rclone_binary = lambda: rclone
    dist.init_process_group("gloo", init_method=f"file://{root / 'store'}", rank=rank, world_size=2)
    try:
        folder = root / ("ckpt" if shared else f"node{rank}")
        env = _env(root / "bucket" / "run", LOCAL_RANK="0", **more)
        step = resume.seed_from_env(_engine(folder), env)
        (root / f"rank{rank}.json").write_text(json.dumps(step))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("shared", [False, True])
def test_every_node_ends_up_with_the_step_its_ranks_load(tmp_path, shared):
    import multiprocessing

    _upload(tmp_path / "bucket" / "run", tmp_path / "old", 2)
    ctx = multiprocessing.get_context("spawn")
    procs = [ctx.Process(target=_seed_rank, args=(r, tmp_path, RCLONE, shared)) for r in (0, 1)]
    for p in procs:
        p.start()
    try:
        for p in procs:
            p.join(120)
        assert [p.exitcode for p in procs] == [0, 0]  # None: a rank hung
    finally:
        for p in procs:
            p.kill()
    assert [json.loads((tmp_path / f"rank{r}.json").read_text()) for r in (0, 1)] == [2, 2]
    for node in ["ckpt"] if shared else ["node0", "node1"]:
        assert sorted(p.name for p in (tmp_path / node).iterdir()) == ["step-2"]


def test_half_a_step_a_crashed_attempt_left_on_disk_is_replaced(tmp_path):
    run = tmp_path / "bucket" / "run"
    _upload(run, tmp_path / "old", 1)
    half = tmp_path / "ckpt" / "step-1"
    half.mkdir(parents=True)
    (half / "__0_0.distcp").write_bytes(b"cut off")  # no .metadata: torchtitan skips it
    assert resume.seed_from_env(_engine(tmp_path / "ckpt"), _env(run)) == 1
    assert (half / ".metadata").is_file()


def test_downloads_a_killed_attempt_left_are_removed_and_live_ones_kept(tmp_path, monkeypatch):
    import os
    import socket
    import time

    host = socket.gethostname()
    dead = tmp_path / f".fetch-step-5-{host}-999999999"  # no such process
    live = tmp_path / f".fetch-step-5-{host}-{os.getpid()}"
    other = tmp_path / ".fetch-step-5-othernode-123"  # another node's, under way
    stale = tmp_path / ".fetch-step-3-othernode-456"
    for d in (dead, live, other, stale):
        d.mkdir()
    old = time.time() - resume.STALE_S - 60
    os.utime(stale, (old, old))
    resume._sweep(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([live.name, other.name])


# -------------------------------------------------- saves the run can do without


def _stand_in(tmp_path: Path, script: str) -> str:
    """A stand-in for rclone; ``$@`` is what it was asked."""
    fake = tmp_path / "rclone"
    fake.write_text(f"#!/bin/sh\n{script}\n")
    fake.chmod(0o755)
    return str(fake)


REFUSES = "echo 'AccessDenied: no access to this bucket' >&2; exit 1"
HANGS = "exec sleep 60"
OPTIONAL = {"PF_CKPT_OPTIONAL": "1"}


@pytest.fixture
def impatient(monkeypatch):
    """Optional saves are waited for a moment, not for minutes."""
    for name, seconds in _MOMENTS.items():
        monkeypatch.setattr(resume, name, seconds)


_MOMENTS = {"LOOK_S": 1.0, "PEERS_S": 1.0, "GET_S": 1.0, "RETRY_S": 0.1}


def _use(monkeypatch, tmp_path: Path, script: str) -> None:
    monkeypatch.setattr(bucket, "_rclone_binary", lambda: _stand_in(tmp_path, script))


def _local_steps(node: Path, *steps: int) -> None:
    for step in steps:
        (node / f"step-{step}").mkdir(parents=True)
        (node / f"step-{step}" / ".metadata").touch()


def _errors(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]


def test_optional_saves_that_are_there_are_resumed_from(tmp_path):
    run = tmp_path / "bucket" / "run"
    _upload(run, tmp_path / "old", 2)
    assert resume.seed_from_env(_engine(tmp_path / "ckpt"), _env(run, **OPTIONAL)) == 2


def test_the_newer_of_the_disk_and_the_bucket_wins(tmp_path):
    """A disk can hold an older save: one fetched earlier, or written by an attempt that
    started over while the bucket was away."""
    run = tmp_path / "bucket" / "run"
    _upload(run, tmp_path / "old", 2)
    _local_steps(tmp_path / "behind", 1)
    assert resume.seed_from_env(_engine(tmp_path / "behind"), _env(run, **OPTIONAL)) == 2
    _local_steps(tmp_path / "ahead", 3)
    assert resume.seed_from_env(_engine(tmp_path / "ahead"), _env(run, **OPTIONAL)) is None
    assert [p.name for p in (tmp_path / "ahead").iterdir()] == ["step-3"]


@pytest.mark.parametrize("command", ["lsjson", "cat", "copy"])
def test_a_short_refusal_costs_no_training(tmp_path, monkeypatch, command):
    """A control plane that restarts just then is enough for one."""
    run = tmp_path / "bucket" / "run"
    _upload(run, tmp_path / "old", 2)
    refused = tmp_path / "refused"
    script = f"""if [ "$1" = {command} ] && [ "$(cat {refused} 2>/dev/null | wc -l)" -lt 3 ]; then
    echo x >> {refused}; {REFUSES}
fi
exec {RCLONE} "$@\""""
    _use(monkeypatch, tmp_path, script)
    monkeypatch.setattr(resume, "RETRY_S", 0.2)
    assert resume.seed_from_env(_engine(tmp_path / "ckpt"), _env(run, **OPTIONAL)) == 2
    assert refused.read_text().count("x") == 3


@pytest.mark.parametrize("local", [0, 1])
@pytest.mark.parametrize("script", [REFUSES, HANGS])
def test_without_an_answer_the_run_starts_from_what_it_has_and_says_so(
    tmp_path, monkeypatch, caplog, impatient, script, local
):
    _use(monkeypatch, tmp_path, script)
    if local:
        _local_steps(tmp_path / "ckpt", local)
    env = _env("pfstore:b/w/r", **OPTIONAL)
    assert resume.seed_from_env(_engine(tmp_path / "ckpt"), env) is None
    [error] = _errors(caplog)
    assert error.startswith(f"starting from step {local}, although newer saves may exist: ")
    assert ("AccessDenied" if script == REFUSES else "did not answer in time") in error


@pytest.mark.parametrize("peers", [True, False])
def test_a_refusing_bucket_is_asked_for_less_long_while_other_replicas_wait(
    tmp_path, monkeypatch, peers
):
    """They stop once they have gone 60 s without a quorum."""
    _use(monkeypatch, tmp_path, REFUSES)
    monkeypatch.setattr(resume, "RETRY_S", 0.05)
    monkeypatch.setattr(resume, "PEERS_S" if peers else "LOOK_S", 0.5)
    engine = _engine(tmp_path / "ckpt", group=2 if peers else 1)
    began = time.monotonic()
    assert resume.seed_from_env(engine, _env("pfstore:b/w/r", **OPTIONAL)) is None
    assert time.monotonic() - began < 10


def test_every_wait_ends_before_others_give_up():
    """The ranks that wait for rank 0, and the replicas that wait for this one."""
    assert resume.SETTLE_S + resume.DONE_S < 0.9 * resume.FETCH_TIMEOUT.total_seconds()
    assert resume.PEERS_S * 1.5 < 60


def test_a_download_that_hangs_leaves_nothing_behind(tmp_path, monkeypatch, impatient):
    run = tmp_path / "bucket" / "run"
    _upload(run, tmp_path / "old", 2)
    _use(monkeypatch, tmp_path, f'[ "$1" = copy ] && {HANGS}\nexec {RCLONE} "$@"')
    assert resume.seed_from_env(_engine(tmp_path / "ckpt"), _env(run, **OPTIONAL)) is None
    assert list((tmp_path / "ckpt").iterdir()) == []


def test_a_download_gets_the_time_its_size_needs():
    assert resume._time_for(35e9) > 35e9 / 20e6  # a slow link, at 20 MB/s
    assert resume._time_for(1e6) == resume.GET_S
    assert resume._time_for(1e15) == resume.DONE_S


def test_a_slow_download_is_not_cut_off(tmp_path, monkeypatch, impatient):
    run = tmp_path / "bucket" / "run"
    _upload(run, tmp_path / "old", 1)
    monkeypatch.setattr(resume, "SLOW_RATE", 10.0)  # some hundred bytes: half a minute
    _use(monkeypatch, tmp_path, f'[ "$1" = copy ] && sleep 2\nexec {RCLONE} "$@"')
    assert resume.seed_from_env(_engine(tmp_path / "ckpt"), _env(run, **OPTIONAL)) == 1


def test_a_download_that_breaks_off_goes_on_with_the_files_it_lacks(
    tmp_path, monkeypatch, impatient
):
    run, calls = tmp_path / "bucket" / "run", tmp_path / "calls"
    _upload(run, tmp_path / "old", 1)
    script = f"""[ "$1" = copy ] || exec {RCLONE} "$@"
ls "$3" 2>/dev/null | tr '\\n' ' ' >> {calls}; echo >> {calls}
[ "$(wc -l < {calls})" -ge 2 ] && exec {RCLONE} "$@"
{RCLONE} "$@" --include '*.distcp'; echo cut > "$3/.metadata.abc.partial"; {REFUSES}"""
    _use(monkeypatch, tmp_path, script)
    assert resume.seed_from_env(_engine(tmp_path / "ckpt"), _env(run, **OPTIONAL)) == 1
    assert calls.read_text().splitlines() == ["", "__0_0.distcp "]
    left = {p.name for p in (tmp_path / "ckpt" / "step-1").iterdir()}
    assert not any(name.endswith(".partial") for name in left)


def test_a_large_file_gets_as_long_as_short_lived_keys_last(tmp_path, monkeypatch, impatient, plane):
    """One that is cut off starts over, so a shorter limit would never let it finish."""
    run, asked = tmp_path / "bucket" / "run", tmp_path / "asked"
    _upload(run, tmp_path / "old", 1)
    monkeypatch.setattr(resume, "GET_S", 9.0)
    monkeypatch.setattr(resume, "CALL_S", 1.0, raising=False)  # what it was: 25 minutes
    script = f"""[ "$1" = copy ] && echo x >> {asked} && sleep 3
exec {RCLONE} "$@\""""
    _use(monkeypatch, tmp_path, script)
    env = _env(run, **OPTIONAL, **plane().env())
    assert resume.seed_from_env(_engine(tmp_path / "ckpt"), env) == 1
    assert asked.read_text() == "x\n"


def test_a_call_ends_before_its_keys_do_and_the_next_one_has_new_keys(
    tmp_path, monkeypatch, impatient, plane
):
    run, hung = tmp_path / "bucket" / "run", tmp_path / "hung"
    _upload(run, tmp_path / "old", 1)
    monkeypatch.setattr(resume, "GET_S", 30.0)
    monkeypatch.setattr(bucket, "REFRESH_S", 0.0)
    monkeypatch.setattr(bucket, "KEEP_S", 3.0)
    keys = plane(life_s=5.0)
    script = f"""[ "$1" = copy ] || exec {RCLONE} "$@"
[ -e {hung} ] || {{ touch {hung}; {HANGS}; }}
exec {RCLONE} "$@\""""
    _use(monkeypatch, tmp_path, script)
    began = time.monotonic()
    env = _env(run, **OPTIONAL, **keys.env())
    assert resume.seed_from_env(_engine(tmp_path / "ckpt"), env) == 1
    assert 2 <= time.monotonic() - began < 15
    assert keys.calls >= 3  # to look, and before each of the two calls


@pytest.mark.parametrize("broken", ["manifest", "shard"])
def test_a_broken_save_gives_way_to_the_one_before_it(tmp_path, impatient, broken):
    run = tmp_path / "bucket" / "run"
    _upload(run, tmp_path / "old", 2)
    if broken == "manifest":
        (run / "step-2" / "manifest.json").write_text("{cut off")
    else:
        next((run / "step-2").glob("*.distcp")).unlink()
    assert resume.seed_from_env(_engine(tmp_path / "ckpt"), _env(run, **OPTIONAL)) == 1
    assert [p.name for p in (tmp_path / "ckpt").iterdir()] == ["step-1"]


def test_a_save_that_newer_ones_replace_meanwhile_gives_way_to_the_newest(
    tmp_path, monkeypatch, impatient
):
    """The bucket keeps the newest few, and another replica goes on saving."""
    run = tmp_path / "bucket" / "run"
    _upload(run, tmp_path / "old", 3)
    (run / "step-3").rename(tmp_path / "later")
    script = f"""if [ "$1" = copy ] && [ -e {tmp_path / "later"} ]; then
    rm -r {run}/step-1 {run}/step-2; mv {tmp_path / "later"} {run}/step-3
fi
exec {RCLONE} "$@\""""
    _use(monkeypatch, tmp_path, script)
    assert resume.seed_from_env(_engine(tmp_path / "ckpt"), _env(run, **OPTIONAL)) == 3


def test_a_full_disk_is_not_asked_again(tmp_path, monkeypatch, impatient):
    run = tmp_path / "bucket" / "run"
    _upload(run, tmp_path / "old", 1)
    asked = tmp_path / "asked"
    script = f"""[ "$1" = copy ] || exec {RCLONE} "$@"
echo x >> {asked}; echo 'write: no space left on device' >&2; exit 1"""
    _use(monkeypatch, tmp_path, script)
    assert resume.seed_from_env(_engine(tmp_path / "ckpt"), _env(run, **OPTIONAL)) is None
    assert asked.read_text() == "x\n"


def test_an_optional_save_of_another_layout_loads_without_its_data_position(tmp_path):
    """Where one the run asked for is refused, as the data starts over."""
    run = tmp_path / "bucket" / "run"
    _upload(run, tmp_path / "old", 1)  # 8 data-parallel ranks, groups of 2
    engine = _engine(tmp_path / "ckpt", dp=4, group=1, ft=False)
    assert resume.seed_from_env(engine, _env(run, **OPTIONAL)) == 1
    assert engine.checkpointer.exclude_from_loading == ["dataloader"]


@pytest.mark.parametrize("more", [{}, {**OPTIONAL, "PF_CKPT_RESUME_FROM": "pfstore:b/w/src/step-4"}])
def test_a_save_the_run_was_told_to_start_from_is_never_skipped(tmp_path, monkeypatch, more):
    _use(monkeypatch, tmp_path, REFUSES)
    with pytest.raises(resume.ResumeError, match="AccessDenied"):
        resume.seed_from_env(_engine(tmp_path / "ckpt"), _env("pfstore:b/w/r", **more))


def _see_different_steps(monkeypatch, *others: list[int]) -> list:
    """The other rank lists ``others`` in turn, the last one for good. Returns its answers."""
    seen: list = []

    def two_ranks(mine, _group):
        if not (isinstance(mine, tuple) and isinstance(mine[0], list)):
            return [mine, mine]
        seen.append(others[min(len(seen), len(others) - 1)])
        return [mine, (seen[-1], False)]

    monkeypatch.setattr(resume, "_all", two_ranks)
    return seen


def test_a_stale_listing_of_a_shared_folder_is_read_again(tmp_path, monkeypatch, impatient):
    _local_steps(tmp_path, 1, 2)
    seen = _see_different_steps(monkeypatch, [1], [1], [2, 1])
    engine = _engine(tmp_path)
    assert resume.seed_from_env(engine, {"PF_CKPT_DEST": "file", **OPTIONAL}) is None
    assert len(seen) == 3
    assert engine.config.checkpointer.load_step == -1  # the newest, as every rank sees it


def test_ranks_that_go_on_seeing_different_steps_load_the_same_one(
    tmp_path, monkeypatch, impatient
):
    """Each would load the newest it sees. Nothing is renamed in a shared folder."""
    from torchtitan.training_engine import TrainingEngine

    _local_steps(tmp_path, 1, 2)
    _see_different_steps(monkeypatch, [1])
    engine, loaded = _engine(tmp_path), []
    assert resume.seed_from_env(engine, {"PF_CKPT_DEST": "file", **OPTIONAL}) is None
    engine.checkpointer.load = lambda step: loaded.append(step)
    TrainingEngine.load_checkpoint(engine)
    assert loaded == [1]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["step-1", "step-2"]


def test_ranks_that_see_no_step_in_common_stop(tmp_path, monkeypatch, impatient):
    """One would start over and the other go on from step 2."""
    _local_steps(tmp_path, 2)
    _see_different_steps(monkeypatch, [])
    with pytest.raises(resume.ResumeError, match="Start the run again"):
        resume.seed_from_env(_engine(tmp_path), {"PF_CKPT_DEST": "file", **OPTIONAL})


def test_only_steps_this_code_set_aside_and_training_passed_are_removed(tmp_path):
    kept = ["step-3", "unused-step-4-17", "unused-step-3", "unused-step-3-17-mine", "exports"]
    for name in (*kept, "unused-step-3-17"):
        (tmp_path / name).mkdir()
    engine = _engine(tmp_path)
    engine.num_completed_steps = 4  # it loaded step 3 and trained one more
    resume.remove_unused(engine, {})
    assert len(list(tmp_path.iterdir())) == 6
    resume.remove_unused(engine, OPTIONAL)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(kept)


def _seed_two_nodes(tmp_path: Path, clients=(RCLONE, RCLONE)) -> list:
    """What each of two ranks on nodes of their own starts from: (the step it fetched, the
    step torchtitan then finds on its disk)."""
    import multiprocessing

    ctx = multiprocessing.get_context("spawn")
    procs = [
        ctx.Process(target=_seed_optional_rank, args=(r, tmp_path, clients[r])) for r in (0, 1)
    ]
    for p in procs:
        p.start()
    try:
        for p in procs:
            p.join(120)
        assert [p.exitcode for p in procs] == [0, 0]  # None: a rank hung
    finally:
        for p in procs:
            p.kill()
    return [json.loads((tmp_path / f"rank{r}.json").read_text()) for r in (0, 1)]


def _seed_optional_rank(rank: int, root: Path, rclone: str) -> None:
    for name, seconds in _MOMENTS.items():
        setattr(resume, name, seconds)
    _seed_rank(rank, root, rclone, False, **OPTIONAL)
    out = root / f"rank{rank}.json"
    left = Checkpointer(root / f"node{rank}")._find_load_step()
    out.write_text(json.dumps([json.loads(out.read_text()), left]))


@pytest.mark.parametrize("local", [0, 1])
@pytest.mark.parametrize("script", [REFUSES, HANGS])
def test_every_node_does_without_a_save_that_one_can_t_fetch(tmp_path, script, local):
    _upload(tmp_path / "bucket" / "run", tmp_path / "old", 2)
    if local:
        for node in ("node0", "node1"):
            _local_steps(tmp_path / node, local)
    clients = (RCLONE, _stand_in(tmp_path, script))
    assert _seed_two_nodes(tmp_path, clients) == [[None, local or -1]] * 2


def test_nodes_with_different_steps_on_disk_start_from_the_bucket_s(tmp_path):
    """One node was replaced: the other's newer step is set aside, not removed."""
    _upload(tmp_path / "bucket" / "run", tmp_path / "old", 2)
    _local_steps(tmp_path / "node1", 1, 7)
    assert _seed_two_nodes(tmp_path) == [[2, 2], [2, 2]]
    [aside] = (tmp_path / "node1").glob("unused-step-*")
    assert aside.name.startswith("unused-step-7-")
    assert (aside / ".metadata").exists()


def test_a_step_one_node_lacks_comes_from_the_bucket(tmp_path):
    _upload(tmp_path / "bucket" / "run", tmp_path / "old", 2)
    _local_steps(tmp_path / "node0", 1, 2)
    _local_steps(tmp_path / "node1", 1)
    assert _seed_two_nodes(tmp_path) == [[2, 2], [2, 2]]


def test_without_a_bucket_nodes_start_from_the_newest_step_all_of_them_have(tmp_path):
    _local_steps(tmp_path / "node0", 3, 5)
    _local_steps(tmp_path / "node1", 3, 4)
    assert _seed_two_nodes(tmp_path) == [[None, 3], [None, 3]]


# ------------------------------------------------------------ an RL trainer


class RLEngine(FakeEngine):
    """An RL trainer's engine as its actor sees it: no fault tolerance, and no data
    loader state (the controller's prompt stream rides each save as ``resume``)."""

    def __init__(self, folder: Path):
        super().__init__(folder)
        self.checkpointer.states = {"model": None, "resume": None}
        self.checkpointer.exclude_from_loading = []
        self.checkpointer._find_load_step = Checkpointer(folder)._find_load_step
        self.parallelism_context = SimpleNamespace(dp_enabled=False)
        self.config = SimpleNamespace(checkpointer=SimpleNamespace(load_step=-1))
        self.loads = 0

    def load_checkpoint(self):
        self.loads += 1
        if torch.distributed.is_initialized():
            torch.distributed.barrier()  # dcp.load is a collective of every rank


def _rl_trainer(folder: Path):
    """The RL trainer actor right after torchtitan's own load, with its saves kept."""
    from panoengine.train.rl.actors import ServingExportTrainer

    actor = object.__new__(ServingExportTrainer)
    actor.engine = RLEngine(folder)
    actor._push_model_state_dict_stream = None  # a CPU trainer
    return actor, actor._keep_saves()


def test_a_restarted_rl_trainer_goes_on_from_the_run_s_newest_save(tmp_path, monkeypatch):
    for name, value in _env(tmp_path / "bucket" / "run").items():
        monkeypatch.setenv(name, value)
    first, keeper = _rl_trainer(tmp_path / "first")
    assert first.engine.loads == 0  # nothing to go on from: it trains from its weights
    first.engine.step(2)
    keeper.drain()

    again, _ = _rl_trainer(tmp_path / "again")  # a new machine: its disk is empty
    assert again.engine.loads == 1  # the save it fetched, loaded over the first load
    assert (tmp_path / "again" / "step-2" / ".metadata").is_file()
    on_its_disk, _ = _rl_trainer(tmp_path / "again")  # torchtitan's own load found it there
    assert on_its_disk.engine.loads == 0


@pytest.mark.parametrize("dest", ["s3", "file"])
def test_an_rl_trainer_rank_loads_again_when_the_ranks_settle_on_another_step(
    tmp_path, monkeypatch, impatient, dest
):
    """Optional saves on two machines: this rank loaded its step 2, which the other one
    lacks. On its own disk the step is set aside; in a shared folder every rank is told
    step 1. Either way it loads again, so both train on from step 1."""
    env = {**_env(tmp_path / "bucket" / "run"), **OPTIONAL, "PF_CKPT_DEST": dest}
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    _local_steps(tmp_path / "ckpt", 1, 2)
    _see_different_steps(monkeypatch, [1])
    actor, _ = _rl_trainer(tmp_path / "ckpt")
    assert actor.engine.loads == 1
    from panoengine.train.rl.actors import _step_to_load

    assert _step_to_load(actor.engine) == 1


def _rl_rank(rank: int, root: Path) -> None:
    """One rank of a two-rank RL trainer, each on its own node, with optional saves: rank 0
    loaded its step 2, which rank 1 lacks. Writes how often it loaded again, and the step
    it then loads."""
    import os

    import torch.distributed as dist

    from panoengine.train import save_upload
    from panoengine.train.rl.actors import _step_to_load

    for name, seconds in _MOMENTS.items():
        setattr(resume, name, seconds)
    os.environ.update(PF_CKPT_DEST="s3", PF_CKPT_REMOTE=str(root / "bucket"), **OPTIONAL)
    save_upload.install_from_env = lambda engine: None  # no uploads here
    dist.init_process_group("gloo", init_method=f"file://{root / 'store'}", rank=rank, world_size=2)
    try:
        folder = root / f"node{rank}"
        _local_steps(folder, *([1, 2] if rank == 0 else [1]))
        actor, _ = _rl_trainer(folder)
        out = [actor.engine.loads, _step_to_load(actor.engine)]
        (root / f"rank{rank}.json").write_text(json.dumps(out))
    finally:
        dist.destroy_process_group()


def test_every_rank_of_an_rl_trainer_loads_again_or_none_does(tmp_path):
    """The load is a collective: rank 1, whose step stayed, loads again with rank 0, whose
    step 2 was set aside. A rank that loaded alone would wait for the other for good."""
    import multiprocessing

    ctx = multiprocessing.get_context("spawn")
    procs = [ctx.Process(target=_rl_rank, args=(r, tmp_path)) for r in (0, 1)]
    for p in procs:
        p.start()
    try:
        for p in procs:
            p.join(120)
        assert [p.exitcode for p in procs] == [0, 0]  # None: a rank hung
    finally:
        for p in procs:
            p.kill()
    assert [json.loads((tmp_path / f"rank{r}.json").read_text()) for r in (0, 1)] == [[1, 1]] * 2


def test_an_rl_trainer_keeps_saves_only_when_its_controller_says_so(tmp_path, monkeypatch):
    """The environment alone does nothing: an engine that knows the controller's switch
    is one that keeps the saves the environment asks for."""
    from torchtitan.rl.actors.monarch.trainer import TrainerActor

    from panoengine.train.rl.actors import ServingExportTrainer

    for name, value in _env(tmp_path / "bucket" / "run").items():
        monkeypatch.setenv(name, value)

    def bare(self, *args, **kwargs):
        self.engine = RLEngine(tmp_path / "ckpt")
        self._push_model_state_dict_stream = None

    monkeypatch.setattr(TrainerActor, "__init__", bare)
    kept = []
    for storage_saves in (False, True):
        actor = object.__new__(ServingExportTrainer)
        ServingExportTrainer.__init__(actor, storage_saves=storage_saves)
        kept.append(actor._save_upload is not None)
    assert kept == [False, True]
