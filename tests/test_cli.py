"""The engine's loader (panoengine.train.cli): the control plane's flag format on
upstream's recipe configs."""
import logging
import sys
import types

import pytest
from torchtitan.observability.metrics import MLFlowLogger, WandBLogger

from panoengine.train.cli import EngineConfigLoader, parse_flags, preset_flags, presets
from panoengine.train.metrics import StdoutJsonLogger

BASE = ["--module", "models.llama3", "--config", "llama3_debugmodel"]


def _load(*flags):
    return EngineConfigLoader().load([*BASE, *flags])


def test_parse_flags_reads_every_spelling():
    assert parse_flags(["--a.b=1", "--a.c", "2", "--a.d", "--a-e=x"]) == [
        ("a.b", "1"), ("a.c", "2"), ("a.d", None), ("a_e", "x"),
    ]
    with pytest.raises(ValueError, match="unexpected argument"):
        parse_flags(["stray"])


def test_control_plane_flags_land_on_the_config():
    cfg = _load(
        "--training.steps=3", "--optim.max_norm=0.5", "--debug.seed=7",
        "--metrics.log_freq", "2", "--fault_tolerance.no_enable",
        "--optim.lr_scheduler.warmup_steps=5",
    )
    assert cfg.training.steps == 3 and cfg.optim.max_norm == 0.5
    assert cfg.debug.seed == 7 and cfg.metrics.log_freq == 2
    assert cfg.fault_tolerance.enable is False
    assert cfg.optim.lr_scheduler.warmup_steps == 5


def test_the_activation_checkpoint_mode_picks_the_remat_policy():
    """The control plane's planner spells the policy as torchtitan did before
    activation remat."""
    from torchtitan.distributed.activation_remat import (
        DefaultActivationRematConfig,
        FullActivationRematConfig,
    )

    assert isinstance(
        _load("--activation_checkpoint.mode=full").activation_remat,
        FullActivationRematConfig,
    )
    assert isinstance(
        _load("--activation_checkpoint.mode=selective").activation_remat,
        DefaultActivationRematConfig,
    )
    assert _load("--activation_checkpoint.mode=none").activation_remat is None
    with pytest.raises(ValueError, match="one of"):
        _load("--activation_checkpoint.mode=memory_budget")


def test_seq_len_reaches_the_recipe_so_the_model_follows():
    cfg = _load("--seq_len=1024")
    assert cfg.model.max_context_length == 1024
    assert cfg.training.num_tokens_per_microbatch_per_dp_rank == 8 * 1024


def test_parallelism_reaches_the_recipe_so_the_model_follows():
    """The model copies sequence parallelism while the recipe builds it, so
    setting the flag on the finished config alone would leave it stale."""
    on = _load("--parallelism.tensor_parallel_degree=2",
               "--parallelism.enable_sequence_parallel=true")
    off = _load("--parallelism.tensor_parallel_degree=2",
                "--parallelism.enable_sequence_parallel=false")
    assert on.parallelism.tensor_parallel_degree == 2
    assert on.parallelism.enable_sequence_parallel is True
    assert off.parallelism.enable_sequence_parallel is False
    assert on.model != off.model


def test_context_parallel_swaps_in_cp_attention():
    from torchtitan.models.common.attention import InnerAttention
    from torchtitan.models.common.attention.cp_attention import CPInnerAttention

    config = _load("--parallelism.context_parallel_degree=2")
    inner = {type(c)._owner for _, c, _, _ in config.model.layers[0].traverse(InnerAttention.Config)}
    assert inner and all(issubclass(t, CPInnerAttention) for t in inner)


def test_unknown_or_unset_paths_are_refused():
    with pytest.raises(ValueError, match="has no field 'stepz'"):
        _load("--training.stepz=3")
    with pytest.raises(ValueError, match="not a int"):
        _load("--training.steps=three")


def test_every_run_prints_pfmetrics_lines(caplog):
    cfg = _load()
    assert sum(isinstance(c, StdoutJsonLogger.Config) for c in cfg.metrics.loggers) == 1
    with caplog.at_level(logging.INFO):
        StdoutJsonLogger(StdoutJsonLogger.Config()).log({"loss": 1.5}, step=4)
    assert 'PFMETRICS {"loss": 1.5, "step": 4}' in caplog.text


@pytest.mark.parametrize("preset", [
    BASE, ["--module", "panoengine.train.rl.config_registry", "--config", "rl_heloco_qwen3_0_6b"],
])
def test_trackers_env_turns_their_loggers_on(monkeypatch, preset):
    """Pretraining and RL runs alike: the trackers the control plane names for a
    run that asks get their loggers, once."""
    monkeypatch.setitem(sys.modules, "mlflow", types.ModuleType("mlflow"))  # not in every env
    monkeypatch.setenv("PF_METRICS_TRACKERS", "wandb, mlflow")
    tracked = EngineConfigLoader().load(preset).metrics.loggers
    assert [type(c) for c in tracked] == [
        StdoutJsonLogger.Config, WandBLogger.Config, MLFlowLogger.Config,
    ]


def test_tracker_settings_alone_turn_nothing_on(monkeypatch):
    """A WANDB_* or MLFLOW_* variable a user's env or a node's profile already
    exports must not start a tracker run the control plane did not ask for."""
    monkeypatch.delenv("PF_METRICS_TRACKERS", raising=False)
    monkeypatch.setenv("WANDB_PROJECT", "demo")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    plain = EngineConfigLoader().load(BASE).metrics.loggers
    assert [type(c) for c in plain] == [StdoutJsonLogger.Config]


def test_an_unknown_tracker_is_refused(monkeypatch):
    monkeypatch.setenv("PF_METRICS_TRACKERS", "neptune")
    with pytest.raises(ValueError, match="unknown trackers"):
        EngineConfigLoader().load(BASE)


def test_preset_flags_lists_what_the_loader_takes():
    assert presets("models.llama3") == ["llama3_8b", "llama3_debugmodel"]
    flags = preset_flags("models.llama3", "llama3_debugmodel")
    for flag in (
        "training.steps", "optim.max_norm", "optim.lr_scheduler.warmup_steps",
        "parallelism", "activation_remat",  # a section takes none
        "seq_len",  # a recipe parameter
        "activation_checkpoint.mode", "activation_remat.*",
        "output-dir", "resume-step",  # launch options
    ):
        assert flag in flags, flag
    assert "training.max_norm" not in flags  # optim.max_norm upstream
    _load("--seq_len=64", "--optim.max_norm=0.5", "--activation_remat=none")

