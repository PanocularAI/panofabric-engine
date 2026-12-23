"""The trainer's end (EngineTrainer._wait_for_uploads): one deadline for the export and
save uploads, the fault-tolerance manager stopped first, and every rank held until rank
0's uploads are done."""

import json
import multiprocessing
import time
from types import SimpleNamespace

import torch.distributed as dist

from panoengine.train import config
from panoengine.train.config import EngineTrainer


class Publisher:
    def __init__(self, takes: float = 0.0):
        self.takes = takes
        self.waits: list[float] = []

    def wait(self, timeout):
        self.waits.append(timeout)
        time.sleep(self.takes)


class Saves:
    def __init__(self, drain_s: float):
        self.settings = SimpleNamespace(drain_s=drain_s)
        self.drains: list[float] = []

    def drain(self, timeout=None):
        self.drains.append(timeout)


class Manager:
    def __init__(self):
        self.shutdowns: list[bool] = []

    def shutdown(self, wait=True):
        self.shutdowns.append(wait)


def _trainer(*, saves=None, publisher=None, ft=True):
    manager = Manager()
    return SimpleNamespace(
        _save_upload=saves,
        _serving_export=None if publisher is None else SimpleNamespace(publisher=publisher),
        engine=SimpleNamespace(ft_manager=SimpleNamespace(enabled=ft, manager=manager)),
    ), manager


def test_the_export_and_the_save_uploads_share_one_deadline():
    saves, publisher = Saves(drain_s=2.0), Publisher(takes=0.5)
    trainer, manager = _trainer(saves=saves, publisher=publisher)
    EngineTrainer._wait_for_uploads(trainer, True)
    assert publisher.waits == [2.0]
    assert 1.3 < saves.drains[0] < 1.55  # what the export's wait left
    assert manager.shutdowns == [False]  # before any wait, and not waiting itself


def test_a_failed_run_still_waits_and_a_run_without_uploads_does_nothing():
    saves = Saves(drain_s=5.0)
    trainer, manager = _trainer(saves=saves, ft=False)
    EngineTrainer._wait_for_uploads(trainer, False)
    assert len(saves.drains) == 1 and manager.shutdowns == []
    bare, manager = _trainer()
    EngineTrainer._wait_for_uploads(bare, True)
    assert manager.shutdowns == []  # nothing to wait on: the process ends at once


def _rank(rank: int, root, takes: float) -> None:
    dist.init_process_group("gloo", init_method=f"file://{root / 'store'}", rank=rank, world_size=2)
    try:
        # Only rank 0 has uploads in flight; the other rank's waits return at once.
        trainer, _ = _trainer(saves=Saves(drain_s=60.0), publisher=Publisher(takes if rank == 0 else 0))
        EngineTrainer._wait_for_uploads(trainer, True)
        (root / f"rank{rank}.json").write_text(json.dumps(time.monotonic()))
    finally:
        dist.destroy_process_group()


def test_every_rank_leaves_only_once_rank_zero_s_uploads_are_done(tmp_path):
    # The group for that wait is made before rank 0 starts waiting, so a long upload
    # cannot time out the other ranks' joining it.
    ctx = multiprocessing.get_context("spawn")
    procs = [ctx.Process(target=_rank, args=(r, tmp_path, 3.0)) for r in (0, 1)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(120)
        assert p.exitcode == 0
    done = [json.loads((tmp_path / f"rank{r}.json").read_text()) for r in (0, 1)]
    # Without the barrier rank 1 leaves the 3s of rank 0's upload before it.
    assert done[1] >= done[0] - 1.0


def _agreeing_rank(rank: int, root) -> None:
    from panoengine.train import config, resume

    dist.init_process_group("gloo", init_method=f"file://{root / 'store'}", rank=rank, world_size=2)
    try:
        seen = []
        for steps in ((290, 290), (290, 1)):  # healed alike, then from two replicas
            try:
                config._check_ranks_agree(SimpleNamespace(num_completed_steps=steps[rank]))
                seen.append("ok")
            except resume.ResumeError as e:
                seen.append(str(e))
        (root / f"rank{rank}.json").write_text(json.dumps(seen))
    finally:
        dist.destroy_process_group()


def test_an_island_whose_ranks_hold_different_steps_stops_on_every_rank(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    procs = [ctx.Process(target=_agreeing_rank, args=(r, tmp_path)) for r in (0, 1)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(120)
        assert p.exitcode == 0
    for r in (0, 1):
        ok, mixed = json.loads((tmp_path / f"rank{r}.json").read_text())
        assert ok == "ok"
        assert "hold different steps after its first sync (1, 290)" in mixed


def test_steps_set_aside_at_the_start_are_removed_after_the_first_step_trained(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("PF_CKPT_OPTIONAL", "1")
    monkeypatch.setattr(config, "_place_token_data", lambda _trainer: None)
    aside = tmp_path / "unused-step-3-17"
    aside.mkdir()

    def one_step(self, _data):
        assert aside.exists()  # not before the trainer has trained
        self.engine.num_completed_steps += 1

    monkeypatch.setattr(config.FaultTolerantTrainer, "train_step", one_step)
    trainer = object.__new__(EngineTrainer)
    trainer.engine = SimpleNamespace(
        num_completed_steps=3, checkpointer=SimpleNamespace(folder=str(tmp_path))
    )
    trainer._first_sync = None
    trainer.train_step(iter(()))
    assert not aside.exists()
