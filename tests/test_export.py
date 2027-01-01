"""Serving-format checkpoint export (panoengine.train.export), on CPU."""

import io
import json
import multiprocessing
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from safetensors import safe_open
from torchtitan.components.checkpointer import ModelWrapper
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.qwen3 import build_model_config

from panoengine.train import export as ex


class Lines:
    """Collects what the exporter reports, as the control plane would parse it."""

    def __init__(self):
        self.rows = []

    def __call__(self, step, status, **fields):
        self.rows.append({"step": step, "status": status, **fields})

    @property
    def statuses(self):
        return [(r["step"], r["status"]) for r in self.rows]


def _base_repo(tmp_path: Path) -> Path:
    base = tmp_path / "base"
    base.mkdir(exist_ok=True)
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json"):
        (base / name).write_text("{}")
    (base / "README.md").write_text("not copied")
    return base


class FakeAdapter:
    """The checkpointer's Hugging Face state-dict adapter; HF names are the model's own."""

    def __init__(self, *, fail: BaseException | None = None, fqn_to_index_mapping=None):
        self.fail = fail
        self.fqn_to_index_mapping = fqn_to_index_mapping

    def to_hf(self, state):
        if self.fail is not None:
            raise self.fail
        return dict(state)


class FakeCheckpointer:
    """What the exporter uses: the live model's state and the HF adapter."""

    def __init__(self, model=None, *, adapter=None):
        self.states = {"model": ModelWrapper(model if model is not None else torch.nn.Linear(2, 2))}
        self.sd_adapter = adapter if adapter is not None else FakeAdapter()


class ShardedState:
    """A model state sharded over the ranks (FSDP-style), as ``states[MODEL]``."""

    def __init__(self, state):
        self.state = state

    def state_dict(self):
        return self.state


class FakeEngine:
    def __init__(self, checkpointer):
        self.checkpointer = checkpointer
        self.num_completed_steps = 0

    def save_checkpoint(self, *, last_step=False):
        return last_step or self.num_completed_steps % 2 == 0  # interval 2


class FakeHub:
    def __init__(self, *, fail: bool = False):
        self.fail = fail
        self.uploads = []

    def upload(self, folder, repo, *, message):
        if self.fail:
            raise PermissionError("token is read-only")
        self.uploads.append((folder.name, repo, message))
        return f"me/{repo}@{len(self.uploads):040d}"


class StuckHub(FakeHub):
    """A Hub whose uploads hang until ``release`` is set."""

    def __init__(self):
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()

    def upload(self, folder, repo, *, message):
        self.entered.set()
        self.release.wait(10)
        return super().upload(folder, repo, message=message)


def _train(engine, steps):
    for step in range(1, steps + 1):
        engine.num_completed_steps = step
        engine.save_checkpoint(last_step=step == steps)


def _run(exporter, engine, steps):
    """What EngineTrainer.train does: train, then export the end state and wait."""
    _train(engine, steps)
    exporter.finish(engine)
    exporter.publisher.wait()


def _exporter(tmp_path, policy, *, hub=None, hub_repo=None, keep=2, base_model=None):
    lines = Lines()
    settings = ex.ExportSettings(policy, tmp_path / "exports", hub_repo, keep, base_model)
    publisher = ex.Publisher(settings, hf_assets=_base_repo(tmp_path), hub=hub, report=lines)
    return ex.ServingExport(settings, publisher), lines


def _on_disk(tmp_path):
    root = tmp_path / "exports"
    return sorted(p.name for p in root.iterdir()) if root.exists() else []


def _upload_threads(exporter):
    return [u[-1] for u in exporter.publisher._uploads]


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({}, None),
        ({"PF_EXPORT_POLICY": "none"}, None),
        (
            {"PF_EXPORT_POLICY": "every_save", "PF_EXPORT_DIR": "out", "PF_EXPORT_HUB_REPO": "r"},
            ex.ExportSettings("every_save", Path("out"), "r"),
        ),
        (
            {"PF_EXPORT_POLICY": "final", "PF_EXPORT_DIR": "out", "PF_EXPORT_KEEP": "5"},
            ex.ExportSettings("final", Path("out"), None, 5),
        ),
        (
            {"PF_EXPORT_POLICY": "final", "PF_EXPORT_DIR": "out", "PF_EXPORT_BASE_MODEL": "o/m"},
            ex.ExportSettings("final", Path("out"), base_model="o/m"),
        ),
    ],
)
def test_settings_read_from_the_environment(env, expected):
    assert ex.ExportSettings.from_env(env) == expected


@pytest.mark.parametrize(
    ("env", "match"),
    [({"PF_EXPORT_POLICY": "sometimes"}, "PF_EXPORT_POLICY"), ({"PF_EXPORT_KEEP": "0"}, "keep")],
)
def test_settings_refuse_bad_values(env, match):
    with pytest.raises(ValueError, match=match):
        ex.ExportSettings.from_env({"PF_EXPORT_POLICY": "final", "PF_EXPORT_DIR": "x", **env})


def test_final_policy_exports_only_the_last_step(tmp_path):
    exporter, lines = _exporter(tmp_path, "final")
    engine = FakeEngine(FakeCheckpointer())
    exporter.install(engine)
    _train(engine, 5)
    assert lines.statuses == [(5, "exporting"), (5, "ready")]
    with safe_open(next(Path(lines.rows[-1]["path"]).glob("*.safetensors")), "pt") as f:
        assert f.get_tensor("weight").dtype == torch.bfloat16


def test_every_save_policy_exports_each_save(tmp_path):
    exporter, lines = _exporter(tmp_path, "every_save", keep=5)
    engine = FakeEngine(FakeCheckpointer())
    exporter.install(engine)
    _train(engine, 5)
    assert [s for s, status in lines.statuses if status == "ready"] == [2, 4, 5]


def test_exports_kept_on_disk_are_bounded(tmp_path):
    exporter, lines = _exporter(tmp_path, "every_save", keep=2)
    exporter.install(engine := FakeEngine(FakeCheckpointer()))
    _train(engine, 7)  # saves at 2, 4, 6, 7
    assert [s for s, status in lines.statuses if status == "removed"] == [2, 4]
    assert _on_disk(tmp_path) == ["step-6", "step-7"]


def test_failed_export_does_not_push_out_a_kept_one(tmp_path):
    exporter, lines = _exporter(tmp_path, "every_save", keep=2)
    exporter.install(engine := FakeEngine(FakeCheckpointer()))
    _train(engine, 4)  # steps 2 and 4 kept
    config = tmp_path / "base" / "config.json"
    config.unlink()  # step 6 fails after its weights are written
    engine.num_completed_steps = 6
    engine.save_checkpoint()
    config.write_text("{}")
    engine.num_completed_steps = 8
    engine.save_checkpoint()
    assert lines.statuses[-4:] == [(6, "failed"), (8, "exporting"), (8, "ready"), (2, "removed")]
    assert _on_disk(tmp_path) == ["step-4", "step-8"]


def test_final_exports_the_state_training_ended_on_when_data_ran_out(tmp_path):
    exporter, lines = _exporter(tmp_path, "final")
    exporter.install(engine := FakeEngine(FakeCheckpointer()))
    for step in (1, 2, 3):  # the data ran out after step 3 of 10: no last-step save
        engine.num_completed_steps = step
        engine.save_checkpoint(last_step=False)
    exporter.finish(engine)
    assert lines.statuses == [(3, "exporting"), (3, "ready")]


def test_finish_does_not_export_twice(tmp_path):
    exporter, lines = _exporter(tmp_path, "final")
    exporter.install(engine := FakeEngine(FakeCheckpointer()))
    _run(exporter, engine, 2)
    assert lines.statuses == [(2, "exporting"), (2, "ready")]


def test_finish_waits_for_uploads_only_as_long_as_asked(tmp_path):
    hub = StuckHub()
    exporter, lines = _exporter(tmp_path, "final", hub=hub, hub_repo="ws-r1")
    exporter.install(engine := FakeEngine(FakeCheckpointer()))
    engine.num_completed_steps = 3
    exporter.finish(engine)
    [thread] = _upload_threads(exporter)
    exporter.publisher.wait(timeout=0)
    hub.release.set()
    thread.join(10)
    assert lines.statuses == [(3, "exporting"), (3, "failed")]
    assert lines.rows[-1]["error"] == "the upload did not finish within 0s"


def test_stopping_early_reports_why_the_last_state_is_not_exported(tmp_path):
    exporter, lines = _exporter(tmp_path, "every_save")
    exporter.install(engine := FakeEngine(FakeCheckpointer()))
    _train(engine, 2)  # step 2's save exported
    engine.num_completed_steps = 3  # then the loss diverged
    exporter.stop_early(engine, "the loss diverged")
    assert lines.rows[-1] == {"step": 3, "status": "failed", "error": "the loss diverged"}
    assert (2, "ready") in lines.statuses
    assert not (tmp_path / "exports" / "step-3").exists()


def test_stopping_early_on_an_exported_step_adds_nothing(tmp_path):
    exporter, lines = _exporter(tmp_path, "every_save")
    exporter.install(engine := FakeEngine(FakeCheckpointer()))
    _train(engine, 2)  # step 2 exported, then its loss turns out to have diverged
    exporter.stop_early(engine, "the loss diverged")
    assert lines.statuses == [(2, "exporting"), (2, "ready")]


def test_stopping_early_on_a_step_whose_export_failed_reports_it_once(tmp_path):
    model = torch.nn.Linear(2, 2)
    exporter, lines = _exporter(tmp_path, "every_save")
    exporter.install(engine := FakeEngine(FakeCheckpointer(model)))
    with torch.no_grad():
        model.weight.fill_(float("nan"))  # the step that diverged was a save step
    _train(engine, 2)
    exporter.stop_early(engine, "the loss diverged")
    assert lines.statuses == [(2, "exporting"), (2, "failed")]
    assert "NaN/Inf" in lines.rows[-1]["error"]


def test_ready_directory_is_servable(tmp_path):
    exporter, lines = _exporter(tmp_path, "final")
    exporter.install(engine := FakeEngine(FakeCheckpointer()))
    _train(engine, 1)
    out = Path(lines.rows[-1]["path"])
    assert out == (tmp_path / "exports" / "step-1").resolve()
    assert sorted(p.name for p in out.iterdir()) == [
        "config.json", "model-00001-of-00001.safetensors", "model.safetensors.index.json",
        "tokenizer.json", "tokenizer_config.json", "vocab.json",
    ]
    assert lines.rows[-1]["size_bytes"] == sum(p.stat().st_size for p in out.iterdir())


class TiedRepoModel(torch.nn.Module):
    """A model under the HF backend's names (it holds the Hugging Face one as
    ``model``), its head trained ``moved`` away from its input embeddings."""

    from torchtitan.experiments.transformers_modeling_backend.state_dict_adapter import (
        HFTransformerStateDictAdapter as state_dict_adapter_cls,
    )

    def __init__(self, moved: float = 0.0):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.model = torch.nn.Module()
        self.model.model.embed_tokens = torch.nn.Embedding(4, 2)
        self.model.lm_head = torch.nn.Linear(2, 4, bias=False)
        with torch.no_grad():
            self.model.lm_head.weight.copy_(self.model.model.embed_tokens.weight + moved)


def _tied_repo(tmp_path: Path, *, index: bool) -> Path:
    """A base repo that ties the head to the embeddings, its weights in one file listed
    in an index, or in one file the writer names itself."""
    base = _base_repo(tmp_path)
    (base / "config.json").write_text(json.dumps({"tie_word_embeddings": True}))
    if index:
        weight_map = {"model.embed_tokens.weight": "model-00001-of-00001.safetensors"}
        (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    return base


def _exported(out: Path) -> tuple[dict, dict]:
    """An export's config and its weights by name."""
    [weights] = out.glob("*.safetensors")
    with safe_open(weights, "pt") as f:
        tensors = {k: f.get_tensor(k) for k in f.keys()}
    return json.loads((out / "config.json").read_text()), tensors


@pytest.mark.parametrize("index", [False, True])
@pytest.mark.parametrize("moved", [0.0, 1.0])
def test_a_tied_repo_s_head_is_exported_untied_once_training_moved_it(tmp_path, moved, index):
    exporter, lines = _exporter(tmp_path, "final")
    base = _tied_repo(tmp_path, index=index)
    model = TiedRepoModel(moved)
    adapter = TiedRepoModel.state_dict_adapter_cls(None, str(base))
    exporter.install(engine := FakeEngine(FakeCheckpointer(model, adapter=adapter)))
    _train(engine, 1)
    config, tensors = _exported(Path(lines.rows[-1]["path"]))
    assert config["tie_word_embeddings"] is not bool(moved)
    if moved:
        assert torch.equal(tensors["lm_head.weight"], model.model.lm_head.weight.bfloat16())
    else:  # still the embeddings: left to the tied config
        assert set(tensors) == {"model.embed_tokens.weight"}


@pytest.mark.parametrize("source", ["trainer", "parameter server"])
def test_an_export_from_a_save_keeps_a_moved_head(tmp_path, source):
    model = TiedRepoModel(1.0)
    base, out = _tied_repo(tmp_path, index=True), tmp_path / "out"
    model_config = SimpleNamespace(build=TiedRepoModel)
    if source == "trainer":
        step = tmp_path / "ckpt" / "step-2"
        dcp.save(ModelWrapper(model)._get_state_dict(), checkpoint_id=str(step))
        ex.export_from_dcp(step, out, model_config, base)
    else:
        ex.export_from_ps(model.state_dict(), out, model_config, base)
    ex.finish_dir(out, base)
    config, tensors = _exported(out)
    assert config["tie_word_embeddings"] is False
    assert torch.equal(tensors["lm_head.weight"], model.model.lm_head.weight.bfloat16())


def test_failed_export_is_reported_and_training_goes_on(tmp_path):
    exporter, lines = _exporter(tmp_path, "every_save")
    adapter = FakeAdapter(fail=OSError("disk full"))
    exporter.install(engine := FakeEngine(FakeCheckpointer(adapter=adapter)))
    _train(engine, 4)
    assert lines.rows[-1] == {"step": 4, "status": "failed", "error": "disk full"}


def test_failed_write_is_reported_with_its_cause(tmp_path):
    # dcp.save raises CheckpointException, a BaseException, carrying each rank's error.
    adapter = FakeAdapter(fqn_to_index_mapping={"weight": 1})  # no file for "bias"
    exporter, lines = _exporter(tmp_path, "final")
    exporter.install(engine := FakeEngine(FakeCheckpointer(adapter=adapter)))
    _train(engine, 2)
    assert lines.rows[-1] == {"step": 2, "status": "failed", "error": "'bias'"}
    assert _on_disk(tmp_path) == []


def test_failed_export_leaves_no_partial_directory(tmp_path):
    exporter, lines = _exporter(tmp_path, "final")
    (tmp_path / "base" / "config.json").unlink()  # fails after the weights are written
    exporter.install(engine := FakeEngine(FakeCheckpointer()))
    _train(engine, 2)
    assert lines.statuses == [(2, "exporting"), (2, "failed")]
    assert _on_disk(tmp_path) == []


def test_weights_with_nan_are_not_exported(tmp_path):
    model = torch.nn.Linear(2, 2)
    with torch.no_grad():
        model.weight[0, 0] = float("nan")
    exporter, lines = _exporter(tmp_path, "final")
    exporter.install(engine := FakeEngine(FakeCheckpointer(model)))
    _train(engine, 2)
    assert lines.statuses == [(2, "exporting"), (2, "failed")]
    assert "NaN/Inf" in lines.rows[-1]["error"]
    assert _on_disk(tmp_path) == []


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_cast_refuses_non_finite_weights(bad):
    t = torch.ones(3)
    t[1] = bad
    with pytest.raises(ValueError, match="NaN/Inf"):
        ex._cast({"ok": torch.ones(2), "bad": t})


def test_export_needs_room_on_disk(tmp_path):
    huge = torch.nn.Linear(10**8, 10**7, device="meta")  # 2 PB in bf16, never allocated
    exporter, lines = _exporter(tmp_path, "final")
    exporter.install(engine := FakeEngine(FakeCheckpointer(huge)))
    _train(engine, 2)
    assert lines.statuses == [(2, "exporting"), (2, "failed")]
    assert "not enough disk space" in lines.rows[-1]["error"]
    assert _on_disk(tmp_path) == []


def test_export_group_that_cannot_be_made_fails_the_export_not_training(tmp_path):
    def make_group():
        raise RuntimeError("the export's process group could not be made")

    lines = Lines()
    settings = ex.ExportSettings("final", tmp_path / "exports", None, 2)
    publisher = ex.Publisher(settings, hf_assets=_base_repo(tmp_path), report=lines)
    exporter = ex.ServingExport(settings, publisher, make_group=make_group)
    exporter.install(engine := FakeEngine(FakeCheckpointer()))
    _train(engine, 2)
    # The group comes first, so a failed one fails the step before it ever began.
    assert lines.rows == [
        {"step": 2, "status": "failed", "error": "the export's process group could not be made"},
    ]
    assert _on_disk(tmp_path) == []


def test_each_export_gets_a_new_process_group(tmp_path):
    made = []
    settings = ex.ExportSettings("every_save", tmp_path / "exports", None, 2)
    publisher = ex.Publisher(settings, hf_assets=_base_repo(tmp_path), report=Lines())
    exporter = ex.ServingExport(settings, publisher, make_group=lambda: made.append(1))
    exporter.install(engine := FakeEngine(FakeCheckpointer()))
    _train(engine, 4)  # saves at 2 and 4
    assert len(made) == 2  # a group broken by one export is never reused


def test_a_failure_after_the_export_is_in_place_does_not_stop_training(tmp_path):
    class ClosedStdout(Lines):
        def __call__(self, step, status, **fields):
            super().__call__(step, status, **fields)
            if status == "removed":
                raise BrokenPipeError("stdout is closed")

    lines = ClosedStdout()
    settings = ex.ExportSettings("every_save", tmp_path / "exports", None, 1)
    publisher = ex.Publisher(settings, hf_assets=_base_repo(tmp_path), report=lines)
    exporter = ex.ServingExport(settings, publisher)
    exporter.install(engine := FakeEngine(FakeCheckpointer()))
    _train(engine, 6)  # step 4's export removes step 2's, and reporting that fails
    assert [s for s, status in lines.statuses if status == "ready"] == [2, 4, 6]


def test_hub_export_commits_each_step_to_the_run_s_one_repo(tmp_path):
    hub = FakeHub()
    exporter, lines = _exporter(tmp_path, "every_save", hub=hub, hub_repo="ws-r1", keep=5)
    exporter.install(engine := FakeEngine(FakeCheckpointer()))
    _run(exporter, engine, 4)
    assert [msg for _, _, msg in hub.uploads] == ["step 2", "step 4"]
    assert {repo for _, repo, _ in hub.uploads} == {"ws-r1"}
    assert lines.rows[-1]["hub"] == f"me/ws-r1@{2:040d}"
    assert "path" not in lines.rows[-1]  # the local copy is gone


def test_published_export_leaves_no_local_copy(tmp_path):
    exporter, _ = _exporter(tmp_path, "final", hub=FakeHub(), hub_repo="ws-r1")
    exporter.install(engine := FakeEngine(FakeCheckpointer()))
    _run(exporter, engine, 2)
    assert _on_disk(tmp_path) == []


def test_hub_failure_fails_the_checkpoint_and_removes_its_copy(tmp_path):
    exporter, lines = _exporter(tmp_path, "final", hub=FakeHub(fail=True), hub_repo="ws-r1")
    exporter.install(engine := FakeEngine(FakeCheckpointer()))
    _run(exporter, engine, 2)
    assert lines.rows[-1] == {"step": 2, "status": "failed", "error": "token is read-only"}
    assert _on_disk(tmp_path) == []


def test_last_step_save_does_not_wait_for_uploads(tmp_path):
    hub = StuckHub()
    exporter, lines = _exporter(tmp_path, "final", hub=hub, hub_repo="ws-r1")
    exporter.install(engine := FakeEngine(FakeCheckpointer()))
    _train(engine, 2)  # returns with the upload still running
    assert lines.statuses == [(2, "exporting")]
    hub.release.set()
    exporter.publisher.wait()
    assert lines.statuses == [(2, "exporting"), (2, "ready")]


def test_waiting_for_uploads_is_bounded_and_reports_once(tmp_path):
    hub = StuckHub()
    exporter, lines = _exporter(tmp_path, "final", hub=hub, hub_repo="ws-r1")
    exporter.install(engine := FakeEngine(FakeCheckpointer()))
    engine.num_completed_steps = 1
    exporter.export(engine.checkpointer, 1)
    [thread] = _upload_threads(exporter)
    exporter.publisher.wait(timeout=0)
    hub.release.set()  # the upload finishes after it was reported failed
    thread.join(10)
    assert lines.rows == [
        {"step": 1, "status": "exporting"},
        {"step": 1, "status": "failed", "error": "the upload did not finish within 0s"},
    ]
    assert _on_disk(tmp_path) == []


def test_uploads_waiting_beyond_keep_are_dropped_oldest_first(tmp_path):
    hub = StuckHub()
    exporter, lines = _exporter(tmp_path, "every_save", hub=hub, hub_repo="ws-r1", keep=1)
    exporter.install(engine := FakeEngine(FakeCheckpointer()))
    engine.num_completed_steps = 2
    engine.save_checkpoint()
    hub.entered.wait(10)  # step 2 uploading; 4 then 6 queue behind it
    for step in (4, 6):
        engine.num_completed_steps = step
        engine.save_checkpoint()
    assert lines.rows[-1] == {
        "step": 4, "status": "failed",
        "error": "a newer export replaced it before its upload started",
    }
    assert len(_on_disk(tmp_path)) == 2  # step 2's and step 6's
    hub.release.set()
    exporter.publisher.wait()
    assert [s for s, status in lines.statuses if status == "ready"] == [2, 6]
    assert _on_disk(tmp_path) == []


def test_missing_token_fails_the_hub_export_and_training_goes_on(tmp_path):
    exporter, lines = _exporter(tmp_path, "final", hub=ex.HfHub(None), hub_repo="ws-r1")
    exporter.install(engine := FakeEngine(FakeCheckpointer()))
    _run(exporter, engine, 2)
    assert lines.rows[-1]["status"] == "failed"
    assert "no Hugging Face token" in lines.rows[-1]["error"]


def test_finish_dir_refuses_a_base_without_config(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(FileNotFoundError, match="config.json"):
        ex.finish_dir(out, tmp_path)


def test_hf_hub_without_a_token_fails_the_upload_not_the_trainer(tmp_path):
    hub = ex.HfHub(None)  # building it at trainer start must not raise
    with pytest.raises(PermissionError, match="Hugging Face token"):
        hub.upload(tmp_path, "r", message="step 1")


def test_emit_prints_one_parseable_line(capsys):
    ex.emit(3, "ready", path="/x", size_bytes=1)
    out = capsys.readouterr().out
    assert out.startswith("PFCHECKPOINT ")
    assert json.loads(out.removeprefix("PFCHECKPOINT ")) == {
        "step": 3, "status": "ready", "path": "/x", "size_bytes": 1,
    }


def test_emit_writes_the_line_and_its_newline_at_once(monkeypatch):
    # Separate writes let another thread's log line land in the middle of it.
    writes = []

    class Stdout(io.StringIO):
        def write(self, s):
            writes.append(s)
            return len(s)

    monkeypatch.setattr("sys.stdout", Stdout())
    ex.emit(3, "exporting")
    assert len(writes) == 1 and writes[0].endswith("}\n")


# ----------------------------------------------------------- several ranks


_FULL = torch.arange(12, dtype=torch.float32).reshape(6, 2)


class ReplicatingAdapter(FakeAdapter):
    """An adapter whose ``to_hf`` runs a collective on the training group, as a real
    one does when it reshapes a sharded weight (gathers it whole first)."""

    def to_hf(self, state):
        from torch.distributed.tensor import Replicate

        weight = state["weight"]
        return {**state, "weight": weight.redistribute(weight.device_mesh, [Replicate()])}


def _sharded_checkpointer(mesh, adapter, *, nan: bool = False) -> FakeCheckpointer:
    from torch.distributed.tensor import Shard, distribute_tensor

    weight = distribute_tensor(_FULL, mesh, [Shard(0)])
    if nan:
        weight.to_local()[0, 0] = float("nan")  # in this rank's half only
    checkpointer = FakeCheckpointer(adapter=adapter)
    checkpointer.states["model"] = ShardedState({"weight": weight, "bias": torch.ones(2)})
    return checkpointer


def _rank_export(rank: int, root: Path, case: str) -> None:
    """One trainer rank of a two-rank gloo job (spawned): each rank holds half of
    ``weight``. It exports step 4 per ``case`` (``ok``; ``failN``: rank N fails in a
    to_hf with no collective; ``nanN``: rank N's half holds a NaN), then step 6
    cleanly."""
    from torch.distributed.device_mesh import init_device_mesh

    dist.init_process_group(
        "gloo", init_method=f"file://{root / 'store'}", rank=rank, world_size=2
    )
    try:
        lines = Lines()
        settings = ex.ExportSettings("final", root / "exports", None, 2)
        publisher = ex.Publisher(settings, hf_assets=root / "base", report=lines)
        exporter = ex.ServingExport(settings, publisher)
        mesh = init_device_mesh("cpu", (2,))
        if case.startswith("fail"):
            fail = OSError(f"disk full on rank {rank}") if case == f"fail{rank}" else None
            adapter = FakeAdapter(fail=fail)
        else:
            adapter = ReplicatingAdapter()
        exporter.export(_sharded_checkpointer(mesh, adapter, nan=case == f"nan{rank}"), 4)
        exporter.export(_sharded_checkpointer(mesh, ReplicatingAdapter()), 6)
        in_step = torch.ones(1)
        dist.all_reduce(in_step)  # training goes on: every rank is back in step
        (root / f"rank{rank}.json").write_text(json.dumps([lines.rows, in_step.item()]))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    ("case", "error"),
    [
        ("ok", None),
        ("fail1", "disk full on rank 1"),
        ("fail0", "disk full on rank 0"),
        ("nan1", ex.NON_FINITE),
    ],
)
def test_ranks_agree_on_each_phase_of_an_export(tmp_path, case, error):
    _base_repo(tmp_path)
    ctx = multiprocessing.get_context("spawn")
    procs = [ctx.Process(target=_rank_export, args=(r, tmp_path, case)) for r in (0, 1)]
    for p in procs:
        p.start()
    try:
        for p in procs:
            p.join(120)
        assert [p.exitcode for p in procs] == [0, 0]  # None: a rank hung
    finally:
        for p in procs:
            p.kill()
    (rows0, sum0), (rows1, sum1) = (
        json.loads((tmp_path / f"rank{r}.json").read_text()) for r in (0, 1)
    )
    assert rows1 == []  # rank 0 alone reports
    assert sum0 == sum1 == 2.0
    step4 = "ready" if error is None else "failed"
    assert [(r["step"], r["status"]) for r in rows0] == [
        (4, "exporting"), (4, step4), (6, "exporting"), (6, "ready"),
    ]
    if error is not None:
        assert rows0[1]["error"] == error
    assert _on_disk(tmp_path) == (["step-6"] if error else ["step-4", "step-6"])
    [merged] = (tmp_path / "exports" / "step-6").glob("*.safetensors")
    with safe_open(merged, "pt") as f:
        assert torch.equal(f.get_tensor("weight"), _FULL.to(torch.bfloat16))


# ----------------------------------------------------------- from a save on disk


def _save_dcp(model_config, step_dir: Path) -> dict:
    with torch.device("cpu"):
        model = model_config.build()
    model.init_weights()
    state = ModelWrapper(model)._get_state_dict()
    dcp.save(state, checkpoint_id=str(step_dir))
    return state


def test_export_from_dcp_writes_hf_weights(tmp_path):
    cfg = build_model_config("debugmodel", seq_len=64, parallelism=ParallelismConfig())
    state = _save_dcp(cfg, tmp_path / "ckpt" / "step-2")
    out = tmp_path / "out"
    ex.export_from_dcp(tmp_path / "ckpt" / "step-2", out, cfg, _base_repo(tmp_path))
    with safe_open(next(out.glob("*.safetensors")), "pt") as f:
        embed = f.get_tensor("model.embed_tokens.weight")
    assert embed.dtype == torch.bfloat16
    assert torch.equal(embed, state["tok_embeddings.weight"].to(torch.bfloat16))


def test_saved_steps_skips_incomplete_saves(tmp_path):
    for step, complete in ((3, True), (6, True), (9, False)):
        (tmp_path / f"step-{step}").mkdir()
        if complete:
            (tmp_path / f"step-{step}" / ".metadata").write_text("")
    (tmp_path / "step-x").mkdir()
    # the final model-only save lands in exports/
    (tmp_path / "exports" / "step-12").mkdir(parents=True)
    (tmp_path / "exports" / "step-12" / ".metadata").write_text("")
    assert ex.saved_steps(tmp_path) == {
        3: tmp_path / "step-3", 6: tmp_path / "step-6", 12: tmp_path / "exports" / "step-12",
    }


def test_prune_keeps_the_newest_and_the_export_just_written(tmp_path):
    for step in (2, 4, 6, 8):
        (tmp_path / f"step-{step}").mkdir()
    (tmp_path / ".step-9-x").mkdir()  # an export still being written
    assert ex.prune(tmp_path, 2, latest=4) == [2]  # 6 and 8 are newer than 4
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        ".step-9-x", "step-4", "step-6", "step-8",
    ]


_TRAINER = [
    "--module", "models.qwen3", "--config", "qwen3_0_6b",
    "--enable_checkpoint", "--checkpointer.folder=checkpoint/r1/replica-0",
]
_CLI = ["--out_root", "exports", "--", *_TRAINER]


def test_cli_rebuilds_the_run_s_own_config():
    cfg = ex.trainer_config([*_TRAINER, "--hf_assets_path=/base", "--seq_len=128"])
    assert (cfg.checkpointer.folder, cfg.hf_assets_path) == ("checkpoint/r1/replica-0", "/base")
    assert cfg.model.max_context_length == 128


def test_cli_needs_the_trainer_args():
    with pytest.raises(SystemExit):
        ex.main(["--out_root", "x"])


def test_cli_refuses_a_negative_step():
    with pytest.raises(SystemExit):
        ex.main(["--step", "-1", *_CLI])


def test_cli_without_saves_fails_on_stderr(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    lines = Lines()
    assert ex.main(_CLI, report=lines) == 1
    assert lines.rows == []  # no step to report the failure on
    assert "no completed checkpoint save" in capsys.readouterr().err


def _saved(tmp_path: Path, *steps: int) -> Path:
    folder = tmp_path / "outputs/checkpoint/r1/replica-0"
    for step in steps:
        (folder / f"step-{step}").mkdir(parents=True)
        (folder / f"step-{step}" / ".metadata").write_text("")
    return folder


@pytest.mark.parametrize(("env", "keep"), [({}, 2), ({"PF_EXPORT_KEEP": "5"}, 5)])
def test_cli_keeps_as_many_as_the_trainer_by_default(monkeypatch, env, keep):
    monkeypatch.delenv("PF_EXPORT_KEEP", raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    args, _ = ex._parse(_CLI)
    assert args.keep == keep


def test_cli_reports_a_step_that_was_not_saved(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _saved(tmp_path, 3)
    lines = Lines()
    assert ex.main(["--step", "5", *_CLI], report=lines) == 1
    assert lines.rows == [
        {"step": 5, "status": "failed", "error": "step 5 was not saved (saved steps: [3])"}
    ]


def test_cli_reports_trainer_args_that_do_not_parse(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    lines = Lines()
    assert ex.main(["--step", "3", *_CLI, "--no_such_flag=1"], report=lines) == 1
    assert [(r["step"], r["status"]) for r in lines.rows] == [(3, "failed")]
    assert "trainer arguments" in lines.rows[0]["error"]


def test_cli_skips_a_step_already_exported(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _saved(tmp_path, 3)
    done = tmp_path / "exports" / "step-3"
    done.mkdir(parents=True)
    (done / "model.safetensors").write_bytes(b"x" * 7)
    lines = Lines()
    assert ex.main(["--step", "3", *_CLI], report=lines) == 0
    assert lines.rows == [
        {"step": 3, "status": "ready", "path": str(done.resolve()), "size_bytes": 7}
    ]
    assert (done / "model.safetensors").read_bytes() == b"x" * 7


_TINY_REGISTRY = """
import dataclasses
from torchtitan.config.parallelism import ParallelismConfig
from models.qwen3 import build_model_config
from models.qwen3.config_registry import qwen3_moe_debug

def tiny():
    return dataclasses.replace(
        qwen3_moe_debug(),
        model=build_model_config("debugmodel", seq_len=64, parallelism=ParallelismConfig()),
    )
"""


@pytest.fixture
def tiny_run(tmp_path, monkeypatch):
    """A run with a tiny model and its saves at steps 2, 4 and 6; returns the CLI
    arguments that export one of them."""
    (tmp_path / "tiny_export_registry.py").write_text(_TINY_REGISTRY)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.chdir(tmp_path)
    trainer = [
        "--module", "tiny_export_registry", "--config", "tiny",
        f"--hf_assets_path={_base_repo(tmp_path)}",
        "--enable_checkpoint", "--checkpointer.folder=checkpoint/r1/replica-0",
    ]
    folder = tmp_path / "outputs/checkpoint/r1/replica-0"
    _save_dcp(ex.trainer_config(trainer).model, folder / "step-2")
    for step in (4, 6):
        (folder / f"step-{step}").symlink_to(folder / "step-2")
    return ["--out_root", "exports", "--keep", "2", "--", *trainer]


def test_cli_keeps_the_latest_exports_on_disk(tmp_path, tiny_run):
    lines = Lines()
    for step in (2, 4, 6):
        assert ex.main(["--step", str(step), *tiny_run], report=lines) == 0
    assert [(s, st) for s, st in lines.statuses if st != "exporting"] == [
        (2, "ready"), (4, "ready"), (6, "ready"), (2, "removed"),
    ]
    assert _on_disk(tmp_path) == ["step-4", "step-6"]


def test_cli_export_of_an_older_step_removes_no_newer_export(tmp_path, tiny_run):
    folder = tmp_path / "outputs/checkpoint/r1/replica-0"
    for step in (3, 9):
        (folder / f"step-{step}").symlink_to(folder / "step-2")
    lines = Lines()
    for step in (6, 9, 3):  # 6 and 9 ready (keep 2), then step 3 on demand
        assert ex.main(["--step", str(step), *tiny_run], report=lines) == 0
    assert [(s, st) for s, st in lines.statuses if st != "exporting"] == [
        (6, "ready"), (9, "ready"), (3, "ready"),
    ]
    assert _on_disk(tmp_path) == ["step-3", "step-6", "step-9"]


def test_cli_hub_failure_leaves_nothing_on_disk(tmp_path, tiny_run, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    lines = Lines()
    assert ex.main(["--step", "4", "--hub_repo", "r", *tiny_run], report=lines) == 1
    assert lines.statuses == [(4, "exporting"), (4, "failed")]
    assert "no Hugging Face token" in lines.rows[-1]["error"]
    assert _on_disk(tmp_path) == []


def test_cli_export_lands_in_place_whole(tmp_path, tiny_run):
    lines = Lines()
    assert ex.main(tiny_run, report=lines) == 0  # the latest save
    out = tmp_path / "exports" / "step-6"
    assert lines.rows[-1] == {
        "step": 6, "status": "ready", "path": str(out.resolve()),
        "size_bytes": sum(p.stat().st_size for p in out.iterdir()),
    }
    assert (out / "config.json").exists() and not (out / "sharded").exists()
    assert _on_disk(tmp_path) == ["step-6"]


# ------------------------------------------------- from a parameter server's save


@pytest.fixture
def ps_run(tmp_path, monkeypatch):
    """A HeLoCo run's parameter server (a tiny model) that merged one push and saved,
    as the real server does; returns its arguments and its save."""
    pytest.importorskip("torchft")  # the server is built on it; the CPU job has none
    from panoengine.decentralized import parameter_server as ps
    from panoengine.decentralized.tests.async_diloco_test import push_pull

    (tmp_path / "tiny_export_registry.py").write_text(_TINY_REGISTRY)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.chdir(tmp_path)
    server_args = [
        "--module", "tiny_export_registry", "--config", "tiny",
        f"--hf_assets_path={_base_repo(tmp_path)}",
        "--port=0", "--checkpoint_path=checkpoint/r1/ps/server.pt", "--checkpoint_every=1",
    ]  # fmt: skip
    args = ps.build_parser().parse_args(server_args)
    cfg = ps.replica_config(args)
    model = ps.build_global_model(ps.global_model_config(cfg), cfg.hf_assets_path)
    server = ps.build_server(
        model, checkpoint_path=args.checkpoint_path, checkpoint_every=args.checkpoint_every
    )
    try:
        push_pull(server.address(), model, grad_value=0.01)
        server.wait_for_checkpoint()
    finally:
        server.shutdown()
    return server_args, torch.load(args.checkpoint_path, weights_only=True)


def test_cli_exports_a_parameter_server_s_save_weight_for_weight(tmp_path, ps_run):
    from panoengine.decentralized import parameter_server as ps

    server_args, saved = ps_run
    assert saved["revision"] == 1
    lines = Lines()
    assert ex.main(["--out_root", "exports", "--from_ps", "--", *server_args], report=lines) == 0
    out = (tmp_path / "exports" / "step-1").resolve()
    assert lines.statuses == [(1, "exporting"), (1, "ready")]
    assert lines.rows[-1]["path"] == str(out)
    assert (out / "config.json").exists()
    exported = {}
    for f in out.glob("*.safetensors"):
        with safe_open(f, "pt") as st:
            exported |= {k: st.get_tensor(k) for k in st.keys()}
    cfg = ps.replica_config(ps.build_parser().parse_args(server_args))
    model_config = ps.global_model_config(cfg)
    with torch.device("meta"):
        model = model_config.build()
    adapter = type(model).state_dict_adapter_cls(model_config, cfg.hf_assets_path)
    reloaded = adapter.from_hf(exported)
    assert reloaded.keys() == saved["model"].keys()
    for name, weight in saved["model"].items():
        assert torch.equal(reloaded[name], weight.to(torch.bfloat16)), name


def test_cli_refuses_a_parameter_server_save_of_another_model(tmp_path, ps_run):
    server_args, saved = ps_run
    saved["model"].pop("tok_embeddings.weight")
    torch.save(saved, "checkpoint/r1/ps/server.pt")
    lines = Lines()
    assert ex.main(["--out_root", "exports", "--from_ps", "--", *server_args], report=lines) == 1
    assert lines.statuses == [(1, "exporting"), (1, "failed")]
    assert "tok_embeddings.weight" in lines.rows[-1]["error"]
    assert _on_disk(tmp_path) == []


def test_cli_from_a_server_without_a_save_fails_on_stderr(tmp_path, monkeypatch, capsys):
    pytest.importorskip("torchft")  # the export reads the server's command line from its module
    monkeypatch.chdir(tmp_path)
    lines = Lines()
    server_args = ["--config", "tiny", "--checkpoint_path=checkpoint/r1/ps/server.pt"]
    assert ex.main(["--out_root", "x", "--from_ps", "--", *server_args], report=lines) == 1
    assert lines.rows == []
    assert "no save at checkpoint/r1/ps/server.pt" in capsys.readouterr().err


def test_cli_from_a_server_takes_no_step():
    with pytest.raises(SystemExit):
        ex.main(["--out_root", "x", "--from_ps", "--step", "3", "--", "--config", "c"])


# ---------------------------------------------------------------- LoRA adapters

_TARGETS = ["down_proj", "gate_proj", "k_proj", "o_proj", "q_proj", "up_proj", "v_proj"]


def _lora_model(rank: int = 4, alpha: float = 8.0):
    """A tiny Qwen3 (grouped-query attention) with LoRA on every per-layer projection, its
    adapters moved off their zero start as training would; and the plain model's config."""
    from torchtitan.config.transform import LoRATransform

    def base():
        return build_model_config("debugmodel", seq_len=64, parallelism=ParallelismConfig())

    transform = LoRATransform(rank=rank, alpha=alpha, target_modules=["wqkv", "wo", "w13", "w2"])
    cfg = transform.transform(base())
    torch.manual_seed(0)
    with torch.device("cpu"):
        model = cfg.build()
    model.init_weights()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith(ex.LORA_B):
                p.normal_(std=0.05)
    return model, cfg, base()


def _sd_adapter(model, cfg):
    return type(model).state_dict_adapter_cls(cfg, None)


def test_lora_adapter_on_the_base_model_is_the_lora_model():
    model, cfg, plain_cfg = _lora_model()
    state = model.state_dict()
    lora = ex.adapter_state(state)
    peft = ex.peft_adapter(lora, _sd_adapter(model, cfg))
    base_hf = _sd_adapter(model, plain_cfg).to_hf({k: v for k, v in state.items() if k not in lora})
    # What PEFT does with the adapter, written out: W += lora_alpha / r * B @ A.
    scale = peft.config["lora_alpha"] / peft.config["r"]
    merged = dict(base_hf)
    for key, a in peft.tensors.items():
        if key.endswith(".lora_A.weight"):
            name = key.removesuffix(".lora_A.weight")
            b = peft.tensors[f"{name}.lora_B.weight"]
            hf_key = name.removeprefix(ex.PEFT_PREFIX) + ".weight"
            merged[hf_key] = merged[hf_key] + scale * b @ a

    def plain(hf):
        with torch.device("cpu"):
            m = plain_cfg.build()
        m.load_state_dict(_sd_adapter(m, plain_cfg).from_hf(dict(hf)))
        return dict(m.named_modules())

    # Every adapted projection, fused ones included, against the plain model's.
    adapted, base = plain(merged), plain(base_hf)
    with torch.no_grad():
        for name, lora_proj in model.named_modules():
            if not hasattr(lora_proj, "lora_a"):
                continue
            x = torch.randn(2, 8, lora_proj.lora_a.weight.shape[1])
            want = lora_proj(x)
            assert torch.allclose(adapted[name](x), want, atol=1e-5, rtol=1e-5), name
            assert not torch.allclose(base[name](x), want, atol=1e-4), name  # it adapts


def test_lora_adapter_has_peft_names_and_config():
    model, cfg, _ = _lora_model(rank=4, alpha=8.0)
    peft = ex.peft_adapter(ex.adapter_state(model.state_dict()), _sd_adapter(model, cfg))
    assert peft.config == {
        "peft_type": "LORA", "task_type": "CAUSAL_LM", "r": 4, "lora_alpha": 8.0,
        "target_modules": _TARGETS, "bias": "none",
    }
    layer0 = sorted(k for k in peft.tensors if ".layers.0." in k)
    assert layer0 == sorted(
        f"base_model.model.model.layers.0.{part}.{proj}.lora_{ab}.weight"
        for part, proj in [("self_attn", p) for p in ("q_proj", "k_proj", "v_proj", "o_proj")]
        + [("mlp", p) for p in ("gate_proj", "up_proj", "down_proj")]
        for ab in "AB"
    )


def test_lora_model_is_exported_as_a_peft_adapter(tmp_path):
    model, cfg, _ = _lora_model()
    exporter, lines = _exporter(tmp_path, "final")
    checkpointer = FakeCheckpointer(model, adapter=_sd_adapter(model, cfg))
    exporter.install(engine := FakeEngine(checkpointer))
    _train(engine, 2)
    ready = lines.rows[-1]
    assert (ready["status"], ready["kind"]) == ("ready", "adapter")
    out = Path(ready["path"])
    assert sorted(p.name for p in out.iterdir()) == [ex.ADAPTER_CONFIG, ex.ADAPTER_WEIGHTS]
    config = json.loads((out / ex.ADAPTER_CONFIG).read_text())
    assert config["r"] == 4
    assert "base_model_name_or_path" not in config  # none was given
    with safe_open(out / ex.ADAPTER_WEIGHTS, "pt") as f:
        a = f.get_tensor("base_model.model.model.layers.1.self_attn.v_proj.lora_A.weight")
    want = model.state_dict()["layers.1.attention.qkv_linear.wqkv.lora_a.weight"]
    assert torch.equal(a, want.to(torch.bfloat16))


def test_lora_adapter_names_its_base_model(tmp_path):
    """So peft's AutoPeftModelForCausalLM loads it from its repo alone."""
    model, cfg, _ = _lora_model()
    exporter, lines = _exporter(tmp_path, "final", base_model="org/base")
    exporter.install(engine := FakeEngine(FakeCheckpointer(model, adapter=_sd_adapter(model, cfg))))
    _train(engine, 2)
    config = json.loads((Path(lines.rows[-1]["path"]) / ex.ADAPTER_CONFIG).read_text())
    assert (config["base_model_name_or_path"], config["r"]) == ("org/base", 4)


def test_lora_adapter_with_nan_is_not_exported(tmp_path):
    model, cfg, _ = _lora_model()
    with torch.no_grad():
        model.layers["0"].attention.wo.lora_b.weight[0, 0] = float("nan")
    exporter, lines = _exporter(tmp_path, "final")
    exporter.install(engine := FakeEngine(FakeCheckpointer(model, adapter=_sd_adapter(model, cfg))))
    _train(engine, 2)
    assert lines.statuses == [(2, "exporting"), (2, "failed")]
    assert _on_disk(tmp_path) == []


def test_published_adapter_is_reported_as_one(tmp_path):
    model, cfg, _ = _lora_model()
    exporter, lines = _exporter(tmp_path, "final", hub=FakeHub(), hub_repo="ws-r1")
    exporter.install(engine := FakeEngine(FakeCheckpointer(model, adapter=_sd_adapter(model, cfg))))
    _run(exporter, engine, 2)
    assert (lines.rows[-1]["status"], lines.rows[-1]["kind"]) == ("ready", "adapter")


def test_export_from_dcp_writes_a_lora_model_s_adapter(tmp_path):
    model, cfg, _ = _lora_model()
    state = ModelWrapper(model)._get_state_dict()
    dcp.save(state, checkpoint_id=str(tmp_path / "ckpt" / "step-2"))
    out = tmp_path / "out"
    out.mkdir()
    ex.export_from_dcp(tmp_path / "ckpt" / "step-2", out, cfg, _base_repo(tmp_path))
    with safe_open(out / ex.ADAPTER_WEIGHTS, "pt") as f:
        b = f.get_tensor("base_model.model.model.layers.0.mlp.up_proj.lora_B.weight")
    want = state["layers.0.feed_forward.w13.lora_b.weight"][1]  # w13 = [gate, up]
    assert torch.equal(b, want.to(torch.bfloat16))


def test_cli_adapts_a_lora_preset_s_model():
    cfg = ex.trainer_config(["--module", "models.lora", "--config", "lora_qwen3_0_6b"])
    assert ex._lora_settings(cfg.model)["layers.0.attention.wo"] == (16, 32.0)
