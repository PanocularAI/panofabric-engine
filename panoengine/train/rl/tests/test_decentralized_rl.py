# Copyright (c) Panocular AI.
#
# Tests for the shared RL coordination infrastructure: config_registry.py (model/
# flavor/task/GPU-count resolution and Config validation), controller.py
# (the window runner, the template train() loop, the trainer-actor seam), and
# the package's CPU-light import guarantee.
# Per-strategy tests live next to their package (heloco/test_heloco.py etc).

import asyncio
import dataclasses
import inspect
import json
import logging
import math
import os
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.observability.metrics import BaseLogger
from torchtitan.rl.actors.monarch import system as _monarch_system
from torchtitan.rl.actors.monarch.system import MonarchActorSystem
from torchtitan.rl.generator.parallelism import InferenceParallelismConfig
from torchtitan.rl.observability.metrics import MetricsProcessor
from torchtitan.rl.rollout.types import Rollout, RolloutGroup, RolloutStatus

from panoengine.train.metrics import StdoutJsonLogger
from panoengine.train.rl.actors import (
    FINAL_UPLOAD_WAIT_S,
    DiLoCoManagerTrainer,
    HeLoCoPolicyTrainer,
    ServingExportTrainer,
    SnapshotPolicyTrainer,
)

# Straight from the canonical module, not through the top-level
# `torchtitan.experiments.decentralized_rl.config_registry` shim of old: it was an
# `import *`
# re-export, and a star-import does not carry the leading-underscore names this
# file asserts on.
from panoengine.train.rl.config_registry import (
    _DEFAULT_HF_ASSETS_PATH,
    _MODEL_BUILDERS,
    _RENDERER_BY_MODEL,
    _alphabet_sort_rollouter,
    base_rl_config,
    rl_diloco_llama3_8b,
    rl_heloco_llama3_8b,
    rl_heloco_qwen3_1_7b,
    wrap_replica,
)
from panoengine.train.rl.controller import EngineActorSystem, RLControllerMixin, RLTrainer
from panoengine.train.rl.replicas import (
    AsyncInferenceReplica,
    DiLoCoRLReplica,
    HeLoCoRLReplica,
)

#: The CPU-light guard runs a child interpreter. It used to rely on cwd=<torchtitan
#: repo root> to make the packages importable; from here that path no longer exists,
#: and handing the child our own sys.path works whether we are installed or on a
#: PYTHONPATH from two sibling checkouts.
CHILD_PYTHONPATH = os.pathsep.join(p for p in sys.path if p)


# === config_registry.py ====================================================


def test_model_and_flavor_resolution():
    """flavor selects the model spec and the default checkpoint (an explicit
    hf_assets_path still wins); llama3 resolves as a second model family
    through the SAME builder functions; unknown models fail clearly."""
    cfg_default = base_rl_config()
    cfg_large = base_rl_config(flavor="1.7B")
    # A model config carries no flavor name; its width identifies it.
    assert cfg_default.trainer.model.dim == 1024  # Qwen3-0.6B
    assert cfg_large.trainer.model.dim == 2048  # Qwen3-1.7B
    assert cfg_large.hf_assets_path == _DEFAULT_HF_ASSETS_PATH[("qwen3", "1.7B")]
    assert cfg_large.hf_assets_path != cfg_default.hf_assets_path
    cfg_override = base_rl_config(hf_assets_path="/tmp/custom", flavor="1.7B")
    assert cfg_override.hf_assets_path == "/tmp/custom"
    # The named 1.7B preset routes through the same flavor resolution.
    assert rl_heloco_qwen3_1_7b().hf_assets_path == cfg_large.hf_assets_path

    # A second model family: no coordinator code is model-specific.
    for fn, cls in (
        (rl_heloco_llama3_8b, HeLoCoRLReplica),
        (rl_diloco_llama3_8b, DiLoCoRLReplica),
    ):
        cfg = fn()
        assert isinstance(cfg, cls.Config)
        assert cfg.trainer.model.dim == 4096 and len(cfg.trainer.model.layers) == 32
        # llama3 keeps the generic "default" chat template.
        assert type(cfg.renderer.renderers_config).__name__ == "DefaultRendererConfig"
        assert cfg.hf_assets_path.endswith("Llama-3.1-8B")

    with pytest.raises(ValueError, match="unknown RL model 'bogus_model'"):
        base_rl_config(model="bogus_model")


def test_new_model_needs_only_registry_dict_entries():
    """The extension contract in practice: register a fake model purely at
    runtime (no filesystem changes) by adding entries to the three module-
    level dicts, and confirm base_rl_config resolves it with no other
    RL coordination code touched. Without the hf_assets_path entry, resolution
    fails with a clear error rather than a silent bogus default."""
    from renderers import AutoRendererConfig
    from torchtitan.models.qwen3 import build_model_config

    _MODEL_BUILDERS["_fake_for_test"] = lambda flavor, **kwargs: build_model_config(
        "0.6B", **kwargs
    )
    _RENDERER_BY_MODEL["_fake_for_test"] = AutoRendererConfig
    try:
        with pytest.raises(ValueError, match="no default hf_assets_path"):
            base_rl_config(model="_fake_for_test", flavor="tiny")

        _DEFAULT_HF_ASSETS_PATH[("_fake_for_test", "tiny")] = "/fake/checkpoints/tiny"
        try:
            cfg = base_rl_config(model="_fake_for_test", flavor="tiny")
            assert cfg.hf_assets_path == "/fake/checkpoints/tiny"
            assert isinstance(cfg.renderer.renderers_config, AutoRendererConfig)
        finally:
            del _DEFAULT_HF_ASSETS_PATH[("_fake_for_test", "tiny")]
    finally:
        del _MODEL_BUILDERS["_fake_for_test"]
        del _RENDERER_BY_MODEL["_fake_for_test"]


def test_tensor_parallel_degree_is_a_real_gpu_count_knob():
    """trainer/generator tensor_parallel_degree must not be hardcoded -- the
    number of GPUs a role needs is a function of these, so a model too big
    for one GPU per role must be expressible without editing the RL package: as a
    Python argument AND as a flag on a named --config preset (the loader the
    node runs). The model configs are built for the degrees, so both must
    reach the preset, not just a field afterwards."""
    from panoengine.train.cli import EngineConfigLoader

    default_cfg = base_rl_config()
    assert default_cfg.trainer.parallelism.tensor_parallel_degree == 1
    assert default_cfg.generator.parallelism.tensor_parallel_degree == 1

    scaled_cfg = base_rl_config(
        trainer_parallelism=ParallelismConfig(
            data_parallel_shard_degree=1, tensor_parallel_degree=4
        ),
        generator_parallelism=InferenceParallelismConfig(tensor_parallel_degree=2),
    )
    assert scaled_cfg.trainer.parallelism.tensor_parallel_degree == 4
    assert scaled_cfg.generator.parallelism.tensor_parallel_degree == 2

    cfg = EngineConfigLoader().load(
        [
            "--module",
            # the canonical path. `decentralized_rl` is a control-plane spec
            # value, translated to this by controld's engine_module(); the
            # engine ships no package under that name.
            "panoengine.train.rl",
            "--config",
            "rl_heloco_qwen3_0_6b",
            "--trainer.parallelism.tensor_parallel_degree",
            "2",
            "--generator.parallelism.tensor_parallel_degree",
            "8",
        ]
    )
    assert cfg.trainer.parallelism.tensor_parallel_degree == 2
    assert cfg.generator.parallelism.tensor_parallel_degree == 8


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(sync_every=0, train_seconds=60.0), "sync_every"),
        (dict(train_seconds=0.0), "exactly one"),  # neither bound
        (dict(train_seconds=60.0, num_outer_steps=4), "exactly one"),  # both
    ],
)
def test_config_validation(kwargs, match):
    with pytest.raises(ValueError, match=match):
        wrap_replica(HeLoCoRLReplica, base_rl_config(), **kwargs)


def test_rollouter_is_a_swappable_task():
    """The task bundle (dataset + reward rubric + environment) must be
    injectable without touching any coordinator code: a different
    Rollouter.Config passed to base_rl_config flows through wrap_replica into
    every strategy's Config unchanged."""
    custom = _alphabet_sort_rollouter(1024)  # stands in for any other task's Config
    base = base_rl_config(rollouter=custom)
    assert base.rollouter is custom
    cfg = wrap_replica(HeLoCoRLReplica, base, train_seconds=60.0)
    assert cfg.rollouter is custom


def test_dapo_math_preset():
    """The DAPO-Math preset swaps the task bundle AND the reference recipe's
    training knobs onto the heloco stack: Math-Verify rollouter, DAPO
    clip-higher loss under the chunked wrapper, thinking on, temp/top-p 1.0,
    and math-sized token budgets (alphabet-sort's 700-token budget would
    truncate every solution). math_verify is an example-only dep, so skip
    where it isn't installed -- and its absence must not break the registry's
    OTHER presets (the lazy-import contract)."""
    base_rl_config()  # registry import + alphabet-sort preset work regardless

    pytest.importorskip("math_verify")
    from torchtitan.components.loss import ChunkedLossWrapper
    from torchtitan.rl.examples.dapo_math.env import DapoMathEnv
    from torchtitan.rl.trainer.losses import DAPOLoss

    from panoengine.train.rl.config_registry import (
        rl_heloco_dapo_math_qwen3_0_6b,
        rl_heloco_dapo_math_qwen3_4b,
    )

    cfg = rl_heloco_dapo_math_qwen3_0_6b()
    assert isinstance(cfg, HeLoCoRLReplica.Config)
    assert isinstance(cfg.rollouter.worker.message_env, DapoMathEnv.Config)
    assert cfg.rollouter.worker.token_env.max_rollout_tokens == 10240
    assert isinstance(cfg.trainer.loss, ChunkedLossWrapper.Config)
    assert isinstance(cfg.trainer.loss.loss_fn, DAPOLoss.Config)
    assert cfg.trainer.loss.loss_fn.ratio_clip_high == 0.28
    assert cfg.renderer.renderers_config.enable_thinking is True
    assert cfg.generator.sampling.temperature == 1.0
    assert cfg.generator.sampling.max_tokens == 8192
    assert cfg.trainer.model.max_context_length == 10240
    # One packed sequence per rank: 2 OOMs a 140 GiB H200 at this length.
    assert cfg.trainer.training.num_tokens_per_microbatch_per_dp_rank == 10240
    assert cfg.async_loop.validation.steps == 30

    # The reference LOOP, not just the reference task: without these the
    # preset ran alphabet-sort's 5x8 step at lr 2e-6 with warmup+decay, and
    # reproducing upstream needed an override pile at the call site.
    assert cfg.async_loop.num_prompts_per_train_step == 8
    assert cfg.async_loop.num_samples_per_prompt == 16
    # The reference's rollout lag: max_offpolicy_steps is a DERIVED bound, so
    # assert the knobs we set -- matching upstream's own dapo_math preset
    # (greedy consumption) -- not the derived value.
    assert cfg.async_loop.target_offpolicy_steps == 4
    assert cfg.async_loop.windowed_fifo_batches is None
    assert cfg.trainer.optim.optimizer.optimizers[0].lr == 1e-6
    assert cfg.trainer.optim.lr_scheduler.warmup_steps == 0
    assert cfg.trainer.optim.lr_scheduler.min_lr_factor == 1.0  # constant LR

    large = rl_heloco_dapo_math_qwen3_4b()
    assert large.trainer.model.dim == 2560  # Qwen3-4B
    assert large.hf_assets_path.endswith("Qwen3-4B-Base")
    # Default preserved when not passed.
    from torchtitan.rl.examples.alphabet_sort.env import AlphabetSortEnv

    assert isinstance(base_rl_config().rollouter.worker.message_env, AlphabetSortEnv.Config)


@pytest.mark.parametrize(
    "preset",
    [
        "rl_solo_qwen3_0_6b",
        "rl_async_inference_qwen3_0_6b",
        "rl_heloco_qwen3_0_6b",
        "rl_heloco_async_inference_qwen3_0_6b",
    ],
)
def test_loss_flag_picks_the_policy_loss_on_every_trainer_shape(preset):
    """--loss reaches co-located, decoupled and HeLoCo trainers through the
    loader, keeps the settings every policy loss shares, and the new loss's
    own settings take flags after it."""
    from torchtitan.rl.trainer.losses import GRPOLoss, IcePopLoss

    from panoengine.train.cli import EngineConfigLoader, preset_flags

    module = "panoengine.train.rl"
    assert "loss" in preset_flags(module, preset)
    cfg = EngineConfigLoader().load(
        ["--module", module, "--config", preset, "--loss=icepop",
         "--trainer.loss.ratio_mask_high=4"]
    )
    assert isinstance(cfg.trainer.loss, IcePopLoss.Config)
    assert cfg.trainer.loss.ratio_mask_high == 4.0
    assert cfg.trainer.loss.ratio_mask_low == 0.5  # the fork's default
    assert cfg.trainer.loss.global_vocab_size == 151936
    unset = EngineConfigLoader().load(["--module", module, "--config", preset])
    assert type(unset.trainer.loss) is GRPOLoss.Config  # the preset's own


def test_loss_keeps_a_chunked_presets_chunking_and_its_own_tuning():
    """Naming the preset's own loss keeps it as the preset tuned it; another
    loss replaces it inside the preset's loss chunking."""
    pytest.importorskip("math_verify")
    from torchtitan.components.loss import ChunkedLossWrapper
    from torchtitan.rl.trainer.losses import CISPOLoss

    from panoengine.train.rl.config_registry import rl_solo_dapo_math_qwen3_0_6b

    own = rl_solo_dapo_math_qwen3_0_6b(loss="dapo").trainer.loss
    assert own.loss_fn.ratio_clip_high == 0.28
    cispo = rl_solo_dapo_math_qwen3_0_6b(loss="cispo").trainer.loss
    assert isinstance(cispo, ChunkedLossWrapper.Config) and cispo.num_chunks == 8
    assert isinstance(cispo.loss_fn, CISPOLoss.Config)
    assert cispo.loss_fn.max_ratio == 2.0


def test_loss_refuses_an_unknown_name_and_a_worker_preset():
    from panoengine.train.rl.config_registry import (
        rl_async_inference_worker_qwen3_0_6b,
        rl_solo_qwen3_0_6b,
    )

    with pytest.raises(ValueError, match="one of"):
        rl_solo_qwen3_0_6b(loss="ppo")
    with pytest.raises(ValueError, match="worker preset trains nothing"):
        rl_async_inference_worker_qwen3_0_6b(loss="icepop")


def test_dapo_math_decoupled_presets():
    """The decoupled (pure-learner + worker-pool) DAPO-Math pair. The launcher
    derives the worker preset name from the trainer's by inserting the engine's
    _worker_ segment, so both names must exist -- and the worker's group_size
    must match the trainer's num_samples_per_prompt or its groups are unusable."""
    pytest.importorskip("math_verify")
    from torchtitan.rl.examples.dapo_math.env import DapoMathEnv

    from panoengine.train.rl.config_registry import (
        rl_heloco_async_inference_dapo_math_qwen3_0_6b,
        rl_heloco_async_inference_worker_dapo_math_qwen3_0_6b,
    )
    from panoengine.train.rl.replicas import (
        HeLoCoAsyncInferenceReplica,
    )

    trainer = rl_heloco_async_inference_dapo_math_qwen3_0_6b(num_outer_steps=2)
    assert isinstance(trainer, HeLoCoAsyncInferenceReplica.Config)
    assert trainer.num_generators == 0        # pure learner, still
    assert isinstance(trainer.rollouter.worker.message_env, DapoMathEnv.Config)
    assert trainer.async_loop.num_samples_per_prompt == 16
    assert trainer.trainer.optim.optimizer.optimizers[0].lr == 1e-6

    worker = rl_heloco_async_inference_worker_dapo_math_qwen3_0_6b()
    assert isinstance(worker.rollouter.worker.message_env, DapoMathEnv.Config)
    assert worker.group_size == trainer.async_loop.num_samples_per_prompt
    assert worker.renderer.renderers_config.enable_thinking is True
    # the worker's model must be the trainer's model
    assert worker.generator.model.dim == trainer.trainer.model.dim
    assert worker.generator.model.max_context_length == 10240
    assert worker.generator.sampling.max_tokens == 8192


def test_qwen3_5_presets():
    """Qwen3.5 rides every strategy with upstream's recipe for it (chunked
    loss, fp32 lm_head), through the engine's text-only model with the verifying
    adapter, and with ITS renderer: the qwen3 one reads Qwen3.5's XML tool calls
    as invalid JSON."""
    from renderers import Qwen35RendererConfig
    from torchtitan.components.loss import ChunkedLossWrapper

    from models.qwen3_5 import FaultTolerantQwen35Model
    from panoengine.train.rl import config_registry as reg

    small = reg.rl_heloco_qwen3_5_0_8b()
    for model in (small.trainer.model, small.generator.model):
        assert isinstance(model, FaultTolerantQwen35Model.Config)
        assert not hasattr(model, "vision_encoder")
    # upstream's RL transform: the lm_head computes its logits in fp32
    assert type(small.trainer.model.lm_head).__qualname__ == "HiMidLoLinear.Config"
    assert isinstance(small.renderer.renderers_config, Qwen35RendererConfig)
    assert isinstance(small.trainer.loss, ChunkedLossWrapper.Config)
    assert small.hf_assets_path == _DEFAULT_HF_ASSETS_PATH[("qwen3_5", "0.8B")]
    # ~108 GB per full checkpoint at 9B: keep two, not torchtitan's ten.
    assert small.trainer.checkpointer.keep_latest_k == 2

    # 9B colocated = one H100:8 island: trainer TP=4 (4 KV heads cap it) + 4 engines.
    nine = reg.rl_heloco_qwen3_5_9b()
    assert nine.trainer.parallelism.tensor_parallel_degree == 4
    assert nine.trainer.model.first_full_attention.n_kv_heads % 4 == 0
    assert nine.num_generators == 4
    assert reg.rl_diloco_qwen3_5_9b().num_generators == 4
    assert reg.rl_heloco_async_inference_qwen3_5_9b().num_generators == 0

    # The launcher derives every decoupled worker preset by name.
    for seg in ("rl_heloco_async_inference", "rl_async_inference"):
        for size in ("0_8b", "9b"):
            worker = getattr(reg, f"{seg}_worker_qwen3_5_{size}")()
            assert isinstance(worker.renderer.renderers_config, Qwen35RendererConfig)


def test_solo_presets_need_no_coordination():
    """rl_solo_* is what controld launches for `sync: {method: none}` without
    generator islands: one island, no lighthouse/parameter-server wiring at all,
    the same run-bound contract as the other strategies."""
    from panoengine.train.rl import config_registry as reg
    from panoengine.train.rl.replicas import SoloRLReplica

    for name in ("rl_solo_qwen3_0_6b", "rl_solo_llama3_8b", "rl_solo_qwen3_5_0_8b"):
        cfg = getattr(reg, name)()
        assert isinstance(cfg, SoloRLReplica.Config)
        assert not hasattr(cfg, "lighthouse_address")
        assert not hasattr(cfg, "server_address")
    nine = reg.rl_solo_qwen3_5_9b()
    assert nine.num_generators == 4
    assert nine.trainer.parallelism.tensor_parallel_degree == 4
    with pytest.raises(ValueError, match="exactly one"):
        reg.rl_solo_qwen3_0_6b(train_seconds=0.0)


# === controller.py =========================================================


class _WindowHost(RLControllerMixin):
    """Mixin host with the generator/trainer work replaced by event recorders."""

    def __init__(self, *, losses=None, collect_s=0.002, train_s=0.004):
        self.config = SimpleNamespace(replica_id=0)
        self._policy_version = 0
        self.events = []
        self._losses = iter(losses or [])
        self._collect_s = collect_s
        self._train_s = train_s

    async def _collect_and_build(self, step):
        self.events.append(("collect_start", step))
        await asyncio.sleep(self._collect_s)
        self.events.append(("collect_end", step))
        return [f"mb{step}"], []

    async def _train_on(self, packed, rollout_groups):
        step = int(packed[0][2:])
        self.events.append(("train_start", step))
        await asyncio.sleep(self._train_s)
        self.events.append(("train_end", step))
        loss = next(self._losses, 0.1)
        return {
            "loss": loss,
            "reward_mean": 0.5,
            "policy_version": step,
            "num_rollouts": 8,
            "staleness": 0,
        }


def test_run_window_pipelined_overlap_and_divergence_cancel():
    # _run_window is always pipelined (one-step-ahead generation/training
    # overlap); there is no sequential path.
    host = _WindowHost()
    rewards, last, global_step, diverged = asyncio.run(host._run_window(3, 0))
    assert not diverged
    assert global_step == 3 and len(rewards) == 3
    ev = host.events
    # Collection for step h+1 starts before training on step h finishes.
    assert ev.index(("collect_start", 2)) < ev.index(("train_end", 1))
    assert ev.index(("collect_start", 3)) < ev.index(("train_end", 2))
    # No collection for a step beyond the window (nothing straddles the boundary).
    assert ("collect_start", 4) not in ev

    # A non-finite loss stops the window early (divergence).
    host = _WindowHost(losses=[0.1, math.inf])
    rewards, last, global_step, diverged = asyncio.run(host._run_window(4, 0))
    assert diverged and len(rewards) == 2

    # Regression: divergence must CANCEL the already-launched collection for
    # the next step, not leak it to run during shutdown.
    host = _WindowHost(losses=[math.nan], collect_s=0.05)

    async def run():
        result = await host._run_window(3, 0)
        # Give a leaked task time to run if one existed.
        await asyncio.sleep(0.1)
        return result

    rewards, last, global_step, diverged = asyncio.run(run())
    assert diverged and len(rewards) == 1
    # Step 2's collection was launched but cancelled before completing.
    assert ("collect_start", 2) in host.events
    assert ("collect_end", 2) not in host.events


class _TrackerStub(BaseLogger):
    """Stands in for an experiment tracker's logger: keeps each (step, metrics)."""

    @dataclasses.dataclass(kw_only=True, slots=True)
    class Config(BaseLogger.Config):
        sent: list = dataclasses.field(default_factory=list)

    def __init__(self, config, **_):
        self.sent = config.sent

    def log(self, metrics, step):
        self.sent.append((step, metrics))


class _LoopHost(RLControllerMixin):
    def __init__(
        self,
        *,
        num_outer_steps=0,
        train_seconds=0.0,
        sync_every=2,
        window_s=0.0,
        diverge_after=None,
        sync_fails=(),
    ):
        self.config = SimpleNamespace(
            replica_id=3,
            sync_every=sync_every,
            num_outer_steps=num_outer_steps,
            train_seconds=train_seconds,
        )
        self._policy_version = 0
        self.calls = []
        self._window_s = window_s
        self._diverge_after = diverge_after
        # 1-based _window_sync attempt numbers that raise.
        self._sync_fails = set(sync_fails)
        self.sync_attempts = 0
        self.windows_run = 0
        self.trainer = SimpleNamespace(all_ranks=_ExportingTrainer(self.calls))
        # As the engine's loader leaves a run that turned a tracker on.
        self.tracker = _TrackerStub.Config()
        self.metrics_processor = MetricsProcessor.Config(
            loggers=[StdoutJsonLogger.Config(), self.tracker]
        ).build(log_dir="unused")

    async def _run_window(self, sync_every, start_step):
        self.calls.append(("window", sync_every, start_step))
        self.windows_run += 1
        if self._window_s:
            await asyncio.sleep(self._window_s)
        diverged = (
            self._diverge_after is not None and self.windows_run > self._diverge_after
        )
        last = {
            "loss": math.nan if diverged else 0.1234,
            "reward_mean": 0.6,
            "policy_version": 1,
            "num_rollouts": 8,
            "staleness": 1,
        }
        return [0.5, 0.7], last, start_step + sync_every, diverged

    async def _validate_fixed(self, step):
        self.calls.append(("validate", step))
        return None

    def _aggregate_validation(self, metrics):
        return {"validation_reward/_mean": 0.25}

    async def _train_setup(self):
        self.calls.append(("setup",))

    async def _window_sync(self, t0):
        self.calls.append(("sync",))
        self.sync_attempts += 1
        if self.sync_attempts in self._sync_fails:
            raise TimeoutError("timed out")
        return "detail line"

    async def _after_validation(self):
        self.calls.append(("resume",))

    async def _train_teardown(self):
        self.calls.append(("teardown",))

    async def _train_cleanup(self):
        self.calls.append(("cleanup",))


def test_train_step_bound_hook_order():
    host = _LoopHost(num_outer_steps=2, sync_every=2)
    asyncio.run(host.train())
    assert host.calls == [
        ("validate", 0),  # pre-training validation before setup
        ("setup",),
        ("window", 2, 0),
        ("sync",),
        ("validate", 2),
        ("resume",),
        ("window", 2, 2),
        ("sync",),
        ("validate", 4),
        ("resume",),
        ("teardown",),
        ("export",),  # the final state, before post-training validation
        ("validate", 4),  # post-training validation
        ("cleanup",),
    ]


class _ExportingTrainer:
    """The trainer actor mesh's export endpoints, as train() calls them
    (through the TrainerHandle's all_ranks)."""

    def __init__(self, calls):
        self._calls = calls
        self.finish_export = SimpleNamespace(call=self._finish)
        self.stop_export = SimpleNamespace(call=self._stop)

    async def _finish(self):
        self._calls.append(("export",))

    async def _stop(self, reason):
        self._calls.append(("export_stopped", reason))


def _train_until_it_diverges(host):
    """A diverged run raises out of train(), so its process exits non-zero."""
    with pytest.raises(RuntimeError, match="training diverged"):
        asyncio.run(host.train())


def test_train_that_diverges_logs_the_line_a_supervisor_greps_for(caplog):
    _train_until_it_diverges(_LoopHost(num_outer_steps=5, diverge_after=1))
    assert "[replica 3] loss diverged; stopping" in caplog.messages


def test_train_that_diverges_says_why_its_state_is_not_exported():
    host = _LoopHost(num_outer_steps=5, diverge_after=1)
    _train_until_it_diverges(host)
    assert ("export",) not in host.calls
    [(_, reason)] = [c for c in host.calls if c[0] == "export_stopped"]
    assert "diverged" in reason


class _ProducingLoopHost(_LoopHost):
    """A host whose rollout producers run during training."""

    async def _stop_producers_if_started(self):
        self.calls.append(("stop_producers",))


def test_train_that_diverges_stops_producers_before_its_export_ends():
    host = _ProducingLoopHost(num_outer_steps=5, diverge_after=1)
    _train_until_it_diverges(host)
    names = [c[0] for c in host.calls]
    assert names.index("stop_producers") < names.index("export_stopped")


def _endpoint(cls, name):
    """The plain method behind a Monarch endpoint, to call on an actor built bare."""
    return inspect.unwrap(cls.__dict__[name]._method)


class _Exporter:
    """ServingExport as the actor drives it; records which thread waited."""

    def __init__(self):
        self.calls = []
        self.waited_on = []  # the threads that waited
        self.publisher = SimpleNamespace(wait=self._wait)

    def finish(self, engine):
        self.calls.append(("finish", engine))

    def stop_early(self, engine, reason):
        self.calls.append(("stop_early", engine, reason))

    def _wait(self, timeout):
        self.calls.append(("wait", timeout))
        self.waited_on.append(threading.get_ident())


def test_trainer_actor_s_export_endpoints_drive_its_exporter():
    actor = object.__new__(ServingExportTrainer)
    actor.engine = object()
    actor._serving_export = exporter = _Exporter()
    actor._save_upload = None

    async def both():
        await _endpoint(ServingExportTrainer, "finish_export")(actor)
        await _endpoint(ServingExportTrainer, "stop_export")(actor, "why")
        return threading.get_ident()

    loop_thread = asyncio.run(both())
    assert exporter.calls == [
        ("finish", actor.engine),
        ("wait", FINAL_UPLOAD_WAIT_S),
        ("stop_early", actor.engine, "why"),
        ("wait", FINAL_UPLOAD_WAIT_S),
    ]
    # The upload wait runs off the actor's event loop, which stays free meanwhile.
    assert len(exporter.waited_on) == 2 and loop_thread not in exporter.waited_on


def test_trainer_actor_that_exports_nothing_has_no_exporter():
    actor = object.__new__(ServingExportTrainer)
    actor._serving_export = actor._save_upload = None
    asyncio.run(_endpoint(ServingExportTrainer, "finish_export")(actor))  # no-op


@pytest.mark.parametrize("endpoint", ["finish_export", "stop_export"])
def test_trainer_actor_waits_for_its_save_uploads_at_the_end(endpoint):
    """However training ends, its saves still go up, off the actor's event loop."""
    drained = []
    actor = object.__new__(ServingExportTrainer)
    actor._serving_export = None
    actor._save_upload = SimpleNamespace(drain=lambda: drained.append(threading.get_ident()))
    args = ("why",) if endpoint == "stop_export" else ()

    async def end():
        await _endpoint(ServingExportTrainer, endpoint)(actor, *args)
        return threading.get_ident()

    loop_thread = asyncio.run(end())
    assert len(drained) == 1 and loop_thread not in drained


def test_the_actor_system_spawns_the_strategy_s_trainer(monkeypatch):
    """Upstream spawns its module-global TrainerActor; EngineActorSystem swaps
    in the strategy's class for exactly that call, and tells it whether to keep
    its saves on the run's storage destination."""
    upstream = _monarch_system.TrainerActor
    spawned = []

    async def base_spawn(self, config, *, dp_degree, **kwargs):
        spawned.append((_monarch_system.TrainerActor, kwargs["storage_saves"]))

    monkeypatch.setattr(MonarchActorSystem, "spawn_trainer", base_spawn)
    system = object.__new__(EngineActorSystem)
    system._trainer_actor = HeLoCoPolicyTrainer
    system._storage_saves = True
    asyncio.run(system.spawn_trainer(None, dp_degree=1))
    assert spawned == [(HeLoCoPolicyTrainer, True)]
    assert _monarch_system.TrainerActor is upstream  # scoped swap


def test_every_strategy_names_its_trainer_actor():
    from panoengine.train.rl import replicas

    expected = {
        "SoloRLReplica": ServingExportTrainer,
        "DiLoCoRLReplica": DiLoCoManagerTrainer,
        "HeLoCoRLReplica": HeLoCoPolicyTrainer,
        "AsyncInferenceReplica": SnapshotPolicyTrainer,
        "HeLoCoAsyncInferenceReplica": HeLoCoPolicyTrainer,
    }
    for name, actor in expected.items():
        assert getattr(replicas, name).trainer_actor is actor, name


@pytest.mark.parametrize("cls", [SnapshotPolicyTrainer, HeLoCoPolicyTrainer, DiLoCoManagerTrainer])
def test_every_strategy_s_trainer_has_the_export_endpoints(cls):
    assert issubclass(cls, ServingExportTrainer)


_MONARCH_VERBS = frozenset(
    {"call", "call_one", "broadcast", "choose", "stream", "rref"}
)


def test_router_calls_name_public_endpoints_and_use_a_monarch_verb():
    """The generator router is upstream's monarch actor: every call must name
    an @endpoint and go through a monarch verb.

    Upstream actorized the router and privatized the implementations
    (fanout -> _fanout, pull_model_state_dict -> _pull_model_state_dict behind
    an endpoint of the same name). Our stack kept calling the old plain-object
    API, which a rebase cannot catch because it only sweeps upstream's files --
    an ActorEndpoint has no __call__, so A-4b died 12 GPU-minutes in with
    "ActorEndpoint object is not callable". Scanning the source is the cheap
    version of that discovery."""
    import re
    import types

    from torchtitan.rl.actors.monarch.router import (
        InterGeneratorRouterActor as InterGeneratorRouter,
    )

    here = os.path.dirname(os.path.dirname(__file__))  # the package, not tests/
    pattern = re.compile(r"generator_router\.(\w+)(?:\.(\w+))?\s*\(")
    checked = 0
    for fname in ("controller.py", "replicas.py", "worker.py"):
        src = open(os.path.join(here, fname)).read()
        for name, verb in pattern.findall(src):
            checked += 1
            attr = getattr(InterGeneratorRouter, name, None)
            assert attr is not None, f"{fname}: router has no attribute {name!r}"
            assert not isinstance(attr, types.FunctionType), (
                f"{fname}: {name!r} is a plain method, not an endpoint -- "
                "upstream privatized it or never exposed it"
            )
            assert verb in _MONARCH_VERBS, (
                f"{fname}: {name!r} is called as {verb or 'a direct call'}; "
                f"an ActorEndpoint needs one of {sorted(_MONARCH_VERBS)}"
            )
    assert checked, "regex matched nothing -- the scan silently covered zero calls"


def test_train_goes_on_from_the_step_of_the_save_its_trainer_loaded(caplog):
    """Resumed at step 5 of a 4 x 2-step run: the first window only finishes the one
    the save fell in, and the step count and policy version go on from 5."""
    host = _LoopHost(num_outer_steps=4, sync_every=2)
    host.start_step = 5
    with caplog.at_level(logging.INFO):
        asyncio.run(host.train())
    assert host.calls[0] == ("validate", 5)
    assert [c for c in host.calls if c[0] == "window"] == [("window", 1, 5), ("window", 2, 6)]
    steps = [json.loads(r.getMessage().removeprefix("PFMETRICS "))["step"]
             for r in caplog.records if r.getMessage().startswith("PFMETRICS ")]
    assert steps == [6, 8]
    assert host._policy_version == 5  # train() reads it from the trainer's save


def test_a_pure_learner_reads_the_step_its_trainer_loaded_before_it_publishes():
    class Trainer:
        rank0 = SimpleNamespace(get_policy_version=SimpleNamespace(call_one=_returns(7)))

    class System:
        async def provision(self, **kwargs):
            pass

        async def spawn_trainer(self, config, **kwargs):
            return Trainer()

        async def spawn_training_batch_builder(self, config, **kwargs):
            return "builder"

    host = object.__new__(AsyncInferenceReplica)
    parallelism = ParallelismConfig(data_parallel_shard_degree=1)
    host.config = SimpleNamespace(
        trainer=SimpleNamespace(parallelism=parallelism),
        generator=SimpleNamespace(parallelism=None),
        precision=None,
        hf_assets_path="",
        dump_folder="",
        async_loop=SimpleNamespace(
            training_batch_builder=SimpleNamespace(max_num_documents=None)
        ),
    )
    host._build_actor_system = _returns(System())
    host._training_batch_builder_kwargs = dict
    host._version_base = 0
    asyncio.run(host._spawn_trainer_only())
    assert (host.start_step, host._policy_version) == (7, 7)
    assert host._weights_version() == 8  # the resumed weights, not step 0's


def _returns(value):
    async def call(*args, **kwargs):
        return value

    return call


def test_train_emits_one_pfmetrics_line_per_window(caplog):
    """The platform's metrics sink parses `PFMETRICS {json}` lines (same
    grammar as components/metrics.py::StdoutJsonLogger). One line per window,
    keyed by global step; no yield keys on hosts that don't track them."""
    host = _LoopHost(num_outer_steps=2, sync_every=2)
    with caplog.at_level(logging.INFO):
        asyncio.run(host.train())
    lines = [r.getMessage() for r in caplog.records
             if r.getMessage().startswith("PFMETRICS ")]
    assert len(lines) == 2
    first = json.loads(lines[0].removeprefix("PFMETRICS "))
    assert first["step"] == 2 and first["rollouts"] == 8
    assert first["loss"] == pytest.approx(0.1234)
    assert first["reward_mean"] == pytest.approx(0.6)
    assert first["val_reward"] == pytest.approx(0.25)
    assert first["sync_every"] == 2 and first["staleness"] == 1
    assert first["window_s"] >= 0
    # _LoopHost inherits the mixin default (no yield tracking) -> keys absent.
    assert "groups_consumed" not in first
    second = json.loads(lines[1].removeprefix("PFMETRICS "))
    assert second["step"] == 4


def test_train_sends_each_window_to_the_run_s_trackers():
    """train() replaces upstream's trainer loop, the metrics processor's only
    caller, so it hands each window over itself: a tracker the run turned on
    gets the window's loss and reward, keyed by global step."""
    host = _LoopHost(num_outer_steps=2, sync_every=2)
    asyncio.run(host.train())
    assert [step for step, _ in host.tracker.sent] == [2, 4]
    first = host.tracker.sent[0][1]
    assert first["loss"] == pytest.approx(0.1234)
    assert first["reward_mean"] == pytest.approx(0.6)
    assert first["val_reward"] == pytest.approx(0.25)


def test_train_counts_the_rollouts_without_a_reward_of_each_window(caplog):
    host = _LoopHost(num_outer_steps=2, sync_every=2)
    host._without_reward = 3  # as the first window's groups left it
    with caplog.at_level(logging.INFO):
        asyncio.run(host.train())
    lines = [r.getMessage() for r in caplog.records]
    metrics = [json.loads(line.removeprefix("PFMETRICS "))
               for line in lines if line.startswith("PFMETRICS ")]
    assert [window["rollouts_without_reward"] for window in metrics] == [3, 0]
    first, second = [line for line in lines if "| rollouts " in line]
    assert first.endswith("| 3 without a reward") and "without" not in second


def test_a_window_with_prompts_too_long_to_answer_says_so_once(caplog):
    """A prompt that alone fills the context is never answered, so it trains nothing. A
    dataset of such prompts trained nothing and logged nothing before."""
    def group(status):
        rollouts = [Rollout(group_id=1, rollout_id=i, turns=[], status=status) for i in range(2)]
        return RolloutGroup(group_id=1, rollouts=rollouts)

    host = _LoopHost(num_outer_steps=2, sync_every=2)
    host._too_long = 0
    too_long, answered = RolloutStatus.FIRST_PROMPT_TOO_LONG, RolloutStatus.COMPLETED
    for status in (too_long, answered, too_long):
        RLTrainer._check_prompt_length(host, group(status))
    with caplog.at_level(logging.INFO):
        asyncio.run(host.train())
    lines = [r.getMessage() for r in caplog.records]
    metrics = [json.loads(line.removeprefix("PFMETRICS "))
               for line in lines if line.startswith("PFMETRICS ")]
    assert [window["groups_prompt_too_long"] for window in metrics] == [2, 0]
    [warning] = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert "window 0: 2 prompt(s) skipped" in warning
    first, second = [line for line in lines if "| rollouts " in line]
    assert first.endswith("| 2 prompts too long") and "too long" not in second
def test_train_on_keeps_the_reward_and_answer_length_of_each_scored_rollout():
    host = _WindowHost()

    async def apply(packed):
        return None, 0.1  # no optimizer step: nothing to refresh

    host._apply_training_batch = apply
    host._window_metrics = []  # as _run_window starts each window

    def rollout(reward, *turn_lengths):
        turns = [SimpleNamespace(completion_token_ids=[0] * n, metrics=[]) for n in turn_lengths]
        return SimpleNamespace(reward=reward, turns=turns, logs={})

    group = SimpleNamespace(rollouts=[rollout(1.0, 3, 2), rollout(None, 9), rollout(0.0, 4)])
    packed = SimpleNamespace(min_policy_versions=[])
    asyncio.run(RLControllerMixin._train_on(host, packed, [group]))
    assert host._window_answers == ((1.0, 5), (0.0, 4))


def test_train_emits_the_spread_of_rewards_and_answer_length_of_each_window(caplog):
    host = _LoopHost(num_outer_steps=2, sync_every=2)
    host._window_answers = ((1.0, 10), (0.0, 30))  # as the first window's steps left it
    with caplog.at_level(logging.INFO):
        asyncio.run(host.train())
    first, second = [json.loads(r.getMessage().removeprefix("PFMETRICS "))
                     for r in caplog.records if r.getMessage().startswith("PFMETRICS ")]
    assert first["reward_std"] == pytest.approx(0.5)
    assert first["answer_tokens"] == pytest.approx(20.0)
    # A window that trained on no scored rollout has neither.
    assert "reward_std" not in second and "answer_tokens" not in second


def test_train_survives_transient_outer_sync_failures():
    """A dropped push must not end the run -- the hub still holds good weights
    and the next window boundary retries. Regression for run 947642665102,
    killed four steps in when one 60 s socket stall on the parameter server let
    a TimeoutError out of client.push. Runs of failures shorter than
    _MAX_SYNC_FAILURES must also RESET the counter, so a run that loses one
    push every few windows never accumulates its way to fatal."""
    host = _LoopHost(num_outer_steps=6, sync_every=2, sync_fails={1, 2, 4, 5})
    asyncio.run(host.train())
    assert host.windows_run == 6
    assert host.sync_attempts == 6
    assert ("teardown",) in host.calls


def test_train_gives_up_after_consecutive_outer_sync_failures():
    """A replica that keeps training but never merges looks healthy and
    produces nothing, so a permanently unreachable hub still has to be fatal.
    num_outer_steps bounds the loop so a broken guard fails instead of hanging."""
    host = _LoopHost(num_outer_steps=10, sync_every=2, sync_fails=range(1, 100))
    with pytest.raises(TimeoutError):
        asyncio.run(host.train())
    assert host.sync_attempts == RLControllerMixin._MAX_SYNC_FAILURES
    assert ("cleanup",) in host.calls  # the finally: block still ran


def test_train_divergence_skips_teardown_but_cleans_up():
    host = _LoopHost(num_outer_steps=5, diverge_after=1)
    _train_until_it_diverges(host)
    assert host.windows_run == 2
    assert ("teardown",) not in host.calls
    assert host.calls[-1] == ("cleanup",)
    # Only the first (healthy) window was synced and validated.
    assert host.calls.count(("sync",)) == 1
    assert [c for c in host.calls if c[0] == "validate"] == [
        ("validate", 0),
        ("validate", 2),
    ]


def test_train_time_bound_and_sync_retarget():
    # Time bound: the loop stops at the deadline, still tears down + cleans up.
    host = _LoopHost(train_seconds=0.08, window_s=0.05)
    asyncio.run(host.train())
    assert 1 <= host.windows_run <= 3
    assert host.calls[-1] == ("cleanup",)
    assert ("teardown",) in host.calls

    # _window_sync may retarget sync_every (a DyLU recommendation): the next
    # window adopts it.
    class _DyLUHost(_LoopHost):
        async def _window_sync(self, t0):
            self._sync_every = 5
            return None

    host = _DyLUHost(num_outer_steps=2, sync_every=2)
    asyncio.run(host.train())
    windows = [c for c in host.calls if c[0] == "window"]
    assert windows == [("window", 2, 0), ("window", 5, 2)]


# === __init__.py ============================================================


def test_package_import_stays_cpu_light():
    """The heloco parameter server and async_inference relay server are
    CPU-only processes that import their parent packages; a bare package
    import must not pull vLLM/monarch or the RL actor stack (which is why
    the __init__.py files re-export nothing)."""
    # The three modules the control plane launches on CPU nodes.
    # panoengine.train.rl itself is NOT in this list -- importing any coordinator
    # pulls torchtitan's RL stack and vLLM with it. No CPU-only process imports
    # it, and that is the point.
    code = (
        "import sys; "
        "import panoengine.decentralized.parameter_server, "
        "panoengine.decentralized.relay, "
        "panoengine.decentralized.rollout_queue; "
        "heavy = [m for m in sys.modules if m == 'vllm' or m == 'monarch' "
        "or m.startswith('torchtitan.rl.actors')]; "
        "assert not heavy, heavy; print('light')"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": CHILD_PYTHONPATH},
    )
    assert out.returncode == 0, out.stderr
    assert "light" in out.stdout


def test_gpu_memory_limit_is_not_pinned_by_the_presets():
    """The KV budget must stay at the engine's own default, and removing the
    old pin must not shift `hf_assets_path`.

    These presets used to force `gpu_memory_limit=0.35` for shared dev boxes.
    Every generator actor already owns a disjoint GPU slice, so on a
    provisioned island that just threw the card away (measured on a decoupled
    H100 generator: 9.4 GiB used of 79, vLLM capped at ~3.2 concurrent
    full-length requests, ~68 GiB idle) -- and because it was a preset KWARG,
    the command line could not reach it, so no spec could raise it.

    The removed pin was also `base_rl_config`'s FIRST POSITIONAL parameter and
    four presets forwarded it positionally, so dropping it in one place only
    would have silently bound the next argument to `hf_assets_path`. Both
    halves are asserted here.
    """
    from torchtitan.rl.generator.generator import Generator as VLLMGenerator

    from panoengine.train.rl.config_registry import (
        rl_heloco_async_inference_dapo_math_qwen3_0_6b,
        rl_heloco_async_inference_qwen3_0_6b,
        rl_heloco_async_inference_worker_dapo_math_qwen3_0_6b,
        rl_heloco_dapo_math_qwen3_0_6b,
        rl_heloco_qwen3_0_6b,
    )

    (engine_default,) = (
        f.default
        for f in dataclasses.fields(VLLMGenerator.Config)
        if f.name == "gpu_memory_limit"
    )
    for fn in (
        base_rl_config,
        rl_heloco_qwen3_0_6b,
        rl_heloco_async_inference_qwen3_0_6b,
        rl_heloco_dapo_math_qwen3_0_6b,
        rl_heloco_async_inference_dapo_math_qwen3_0_6b,
        rl_heloco_async_inference_worker_dapo_math_qwen3_0_6b,
    ):
        cfg = fn()
        assert cfg.generator.gpu_memory_limit == engine_default, (
            f"{fn.__name__} pins gpu_memory_limit to "
            f"{cfg.generator.gpu_memory_limit}; leave it at the engine default "
            "and override per run with --generator.gpu_memory_limit"
        )
        # the positional-shift guard
        sentinel = "/tmp/sentinel-assets"
        assert fn(hf_assets_path=sentinel).hf_assets_path == sentinel, fn.__name__

    # base_rl_config's first positional arg must be hf_assets_path now
    assert base_rl_config("/tmp/sentinel-assets").hf_assets_path == "/tmp/sentinel-assets"
