"""Serving-format checkpoint export (panoengine.train.export), on CPU."""

import json
from pathlib import Path

import pytest
import torch
import torch.distributed.checkpoint as dcp
from safetensors import safe_open
from torchtitan.components.checkpointer import ModelWrapper
from torchtitan.models.qwen3 import model_registry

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
    base.mkdir()
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json"):
        (base / name).write_text("{}")
    (base / "README.md").write_text("not copied")
    return base


class FakeCheckpointer:
    """The two things the exporter uses: the model's state and an HF-format dcp_save."""

    def __init__(self, *, fail: bool = False):
        self.states = {"model": ModelWrapper(torch.nn.Linear(2, 2))}
        self.fail = fail
        self.saved: list[tuple[str, bool, torch.dtype]] = []

    def dcp_save(self, state, *, checkpoint_id, async_mode, to_hf):
        if self.fail:
            raise OSError("disk full")
        out = Path(checkpoint_id)
        (out / "sharded").mkdir(parents=True)
        (out / "model.safetensors").write_bytes(b"x" * 10)
        self.saved.append((checkpoint_id, to_hf, next(iter(state.values())).dtype))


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

    def upload(self, folder, name):
        if self.fail:
            raise PermissionError("token is read-only")
        self.uploads.append((folder.name, name))
        return f"me/{name}@abc123"


def _train(engine, steps):
    for step in range(1, steps + 1):
        engine.num_completed_steps = step
        engine.save_checkpoint(last_step=step == steps)


def _exporter(tmp_path, policy, **kw):
    lines = Lines()
    settings = ex.ExportSettings(policy, tmp_path / "exports", kw.pop("hub_repo", None))
    return ex.ServingExport(settings, hf_assets=_base_repo(tmp_path), report=lines, **kw), lines


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({}, None),
        ({"PF_EXPORT_POLICY": "none"}, None),
        (
            {"PF_EXPORT_POLICY": "every_save", "PF_EXPORT_DIR": "out", "PF_EXPORT_HUB_REPO": "r"},
            ex.ExportSettings("every_save", Path("out"), "r"),
        ),
        ({"PF_EXPORT_POLICY": "final", "PF_EXPORT_DIR": "out"}, ex.ExportSettings("final", Path("out"))),
    ],
)
def test_settings_read_from_the_environment(env, expected):
    assert ex.ExportSettings.from_env(env) == expected


def test_settings_refuse_an_unknown_policy():
    with pytest.raises(ValueError, match="PF_EXPORT_POLICY"):
        ex.ExportSettings.from_env({"PF_EXPORT_POLICY": "sometimes", "PF_EXPORT_DIR": "x"})


def test_final_policy_exports_only_the_last_step(tmp_path):
    exporter, lines = _exporter(tmp_path, "final")
    engine = FakeEngine(FakeCheckpointer())
    exporter.install(engine)
    _train(engine, 5)
    assert lines.statuses == [(5, "exporting"), (5, "ready")]
    assert engine.checkpointer.saved[0][1:] == (True, torch.bfloat16)


def test_every_save_policy_exports_each_save(tmp_path):
    exporter, lines = _exporter(tmp_path, "every_save")
    engine = FakeEngine(FakeCheckpointer())
    exporter.install(engine)
    _train(engine, 5)
    assert [s for s, status in lines.statuses if status == "ready"] == [2, 4, 5]


def test_ready_directory_is_servable(tmp_path):
    exporter, lines = _exporter(tmp_path, "final")
    exporter.install(engine := FakeEngine(FakeCheckpointer()))
    _train(engine, 1)
    out = Path(lines.rows[-1]["path"])
    assert sorted(p.name for p in out.iterdir()) == [
        "config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "vocab.json",
    ]
    assert lines.rows[-1]["size_bytes"] == sum(p.stat().st_size for p in out.iterdir())


def test_failed_export_is_reported_and_training_goes_on(tmp_path):
    exporter, lines = _exporter(tmp_path, "every_save")
    exporter.install(engine := FakeEngine(FakeCheckpointer(fail=True)))
    _train(engine, 4)
    assert lines.rows[-1] == {"step": 4, "status": "failed", "error": "disk full"}


def test_hub_export_reports_the_published_revision(tmp_path):
    hub = FakeHub()
    exporter, lines = _exporter(tmp_path, "final", hub=hub, hub_repo="ws-r1")
    exporter.install(engine := FakeEngine(FakeCheckpointer()))
    _train(engine, 3)  # the last step waits for the upload
    assert hub.uploads == [("step-3", "ws-r1-step3")]
    assert lines.rows[-1]["hub"] == "me/ws-r1-step3@abc123"


def test_hub_failure_fails_the_checkpoint(tmp_path):
    exporter, lines = _exporter(tmp_path, "final", hub=FakeHub(fail=True), hub_repo="ws-r1")
    exporter.install(engine := FakeEngine(FakeCheckpointer()))
    _train(engine, 2)
    assert lines.rows[-1] == {
        "step": 2, "status": "failed", "error": "token is read-only",
    }


def test_finish_dir_refuses_a_base_without_config(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(FileNotFoundError, match="config.json"):
        ex.finish_dir(out, tmp_path)


def test_hf_hub_without_a_token_fails_the_upload_not_the_trainer(tmp_path):
    hub = ex.HfHub(None)  # building it at trainer start must not raise
    with pytest.raises(PermissionError, match="Hugging Face token"):
        hub.upload(tmp_path, "r-step1")


def test_missing_token_fails_the_hub_export_and_training_goes_on(tmp_path):
    exporter, lines = _exporter(tmp_path, "final", hub=ex.HfHub(None), hub_repo="ws-r1")
    exporter.install(engine := FakeEngine(FakeCheckpointer()))
    _train(engine, 2)
    assert lines.rows[-1]["status"] == "failed"
    assert "no Hugging Face token" in lines.rows[-1]["error"]


def test_emit_prints_one_parseable_line(capsys):
    ex.emit(3, "ready", path="/x", size_bytes=1)
    out = capsys.readouterr().out
    assert out.startswith("PFCHECKPOINT ")
    assert json.loads(out.removeprefix("PFCHECKPOINT ")) == {
        "step": 3, "status": "ready", "path": "/x", "size_bytes": 1,
    }


# ----------------------------------------------------------- from a save on disk


def _save_dcp(model_config, step_dir: Path) -> dict:
    with torch.device("cpu"):
        model = model_config.build()
    model.init_weights()
    state = ModelWrapper(model)._get_state_dict()
    dcp.save(state, checkpoint_id=str(step_dir))
    return state


def test_export_from_dcp_writes_hf_weights(tmp_path):
    cfg = model_registry("debugmodel", seq_len=64)
    state = _save_dcp(cfg, tmp_path / "ckpt" / "step-2")
    out = tmp_path / "out"
    ex.export_from_dcp(tmp_path / "ckpt" / "step-2", out, cfg, _base_repo(tmp_path))
    with safe_open(next(out.glob("*.safetensors")), "pt") as f:
        embed = f.get_tensor("model.embed_tokens.weight")
    assert embed.dtype == torch.bfloat16
    assert torch.equal(embed, state["tok_embeddings.weight"].to(torch.bfloat16))
    assert not (out / "sharded").exists()


def test_saved_steps_skips_incomplete_saves(tmp_path):
    for step, complete in ((3, True), (6, True), (9, False)):
        (tmp_path / f"step-{step}").mkdir()
        if complete:
            (tmp_path / f"step-{step}" / ".metadata").write_text("")
    (tmp_path / "step-x").mkdir()
    assert ex.saved_steps(tmp_path) == [3, 6]


_CLI = [
    "--module", "models.qwen3", "--config", "qwen3_0_6b",
    "--checkpoint_folder", "checkpoint/r1/replica-0", "--out_root", "exports",
]


def test_cli_without_saves_fails_on_stderr(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    lines = Lines()
    assert ex.main(_CLI, report=lines) == 1
    assert lines.rows == []  # no step to report the failure on
    assert "no completed checkpoint save" in capsys.readouterr().err


def test_cli_reports_a_step_that_was_not_saved(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "outputs/checkpoint/r1/replica-0/step-3").mkdir(parents=True)
    (tmp_path / "outputs/checkpoint/r1/replica-0/step-3/.metadata").write_text("")
    lines = Lines()
    assert ex.main([*_CLI, "--step", "5"], report=lines) == 1
    assert lines.rows == [
        {"step": 5, "status": "failed", "error": "step 5 was not saved (saved steps: [3])"}
    ]
