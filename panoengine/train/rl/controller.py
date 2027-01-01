# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Copyright (c) Panocular AI.
#
# The shared controller-side machinery of decentralized_rl, top-down (mirrors
# rl/controller.py: controllers orchestrate; the GPU actors they spawn live in
# actors.py). The four concrete strategy replicas built on these bases live in
# replicas.py.
#
#   RLTrainer            -- synchronous orchestration base. Subclasses the
#                           async rl/ Controller to reuse its actor setup,
#                           validation, and teardown, but replaces the 4-loop
#                           run() with single-step primitives
#                           (_collect_training_batch / _apply_training_batch)
#                           for the windowed outer loops below. The trainer
#                           actor class is ``trainer_actor``, which replicas
#                           override (EngineActorSystem spawns it).
#   RLControllerMixin    -- the shared windowed train loop: LlamaRL-style
#                           one-step-ahead generation/training overlap
#                           (arXiv:2505.24034; safe under the IS-corrected
#                           GRPO loss), divergence detection, fixed-set
#                           validation, and the per-window log line
#                           ___benchmark/analyze.py parses. Coordinators plug
#                           into its hooks (_window_sync and friends).
#   PureLearnerReplica   -- base for the decoupled-generation strategies:
#                           no local vLLM; all rollouts arrive from a remote
#                           generator pool via a queue, consumed under a staleness
#                           bound.

import asyncio
import dataclasses
import functools
import logging
import math
import os
import statistics
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from torchtitan.models.common.multimodal import MultimodalModel
from torchtitan.rl.actors.monarch import system as _monarch_system
from torchtitan.rl.actors.monarch.system import MonarchActorSystem
from torchtitan.rl.controller.controller import Controller
from torchtitan.rl.observability import metrics as m
from torchtitan.rl.observability.metrics import Metric, NoReduce
from torchtitan.rl.rollout.types import RolloutStatus

# Re-exported: presets and stored specs import the loss from here.
from torchtitan.rl.trainer.losses import GRPOLoss  # noqa: F401

from panoengine.train.rl.actors import ServingExportTrainer
from panoengine.train.rl.box import SandboxSettings
from panoengine.train.rl.reward_process import RewardLimits
from panoengine.train.rl.rewards import REWARD_FAILURE
from panoengine.train.rl.environment import Environment
from panoengine.train.rl.teacher import Teacher, check_teacher, teacher_metrics

logger = logging.getLogger(__name__)

#: The turn metrics each window's metrics line carries, by the start of their name: the
#: ones a task adds, such as self-play's per role. A new task adds its prefix here.
WINDOW_METRICS = ("selfplay/",)


#: Where Linux lists RDMA devices (InfiniBand, RoCE, EFA), which UCX uses when it has any.
_RDMA_DEVICES = Path("/sys/class/infiniband")


def hand_off_transport(
    config, *, rdma_devices: Path = _RDMA_DEVICES, env: Mapping[str, str] = os.environ
) -> str:
    """What carries a weight hand-off from the trainer to the generators, for its
    log line: the ``model_state_dict_transport`` backend (NIXL reads over UCX by
    default) and the RDMA devices on this host (the controller's, which on a
    multi-node island is not every node), or TorchStore.

    Only what is known is said: UCX does not report which of its transports a
    read took. It can take RDMA when the reading host has a device (and
    ``UCX_TLS`` allows it), and otherwise TCP, or shared memory between
    processes on one host. ``UCX_PROTO_INFO=y`` in the run's environment makes
    each process print its choice."""
    if config is None:
        return "TorchStore"
    names = sorted(p.name for p in rdma_devices.iterdir()) if rdma_devices.is_dir() else []
    tls = env.get("UCX_TLS")
    return (
        f"{config.backend} (RDMA devices present on this host: {', '.join(names) or 'none'}"
        + (f"; UCX_TLS={tls}" if tls else "")
        + "; the transport UCX picked is not reported)"
    )


#: So many rollouts in a row, over so many seconds, without a computed reward end the run.
_MAX_UNREWARDED = 10
_MAX_UNREWARDED_S = 600.0


def apply_lr(config) -> None:
    """Fold ``config.lr`` (if set) into every trainer optimizer, in place."""
    if getattr(config, "lr", None) is None:
        return
    container = config.trainer.optim.optimizer
    config.trainer.optim.optimizer = dataclasses.replace(
        container,
        optimizers=[dataclasses.replace(o, lr=config.lr) for o in container.optimizers],
    )


class EngineActorSystem(MonarchActorSystem):
    """Monarch's actor system, spawning ``trainer_actor`` as the trainer.

    ``MonarchActorSystem.spawn_trainer`` spawns its module's ``TrainerActor``;
    the strategies need their own subclass (export, DiLoCo and HeLoCo
    endpoints), so the name is swapped for that one spawn. The trainer is told
    ``storage_saves`` (see ``RLTrainer.Config``)."""

    def __init__(self, config, *, trainer_actor, storage_saves=False, host_meshes=None):
        super().__init__(config, host_meshes=host_meshes)
        self._trainer_actor = trainer_actor
        self._storage_saves = storage_saves

    async def spawn_trainer(self, config, *, dp_degree, **kwargs):
        upstream = _monarch_system.TrainerActor
        _monarch_system.TrainerActor = self._trainer_actor
        try:
            return await super().spawn_trainer(
                config, dp_degree=dp_degree, storage_saves=self._storage_saves, **kwargs
            )
        finally:
            _monarch_system.TrainerActor = upstream


class RLTrainer(Controller):
    """Synchronous RL orchestration base for the decentralized_rl coordinators.

    Reuses ``Controller.__init__`` (metrics/tokenizer/renderer/sampling/rollouter/recorder),
    ``Controller.setup_async`` (actor spawn + initial weight sync),
    ``Controller.validate``, and ``Controller.close``. Adds single-step
    primitives the windowed ``RLControllerMixin`` loop drives; the async
    ``Controller.run`` is intentionally unused by decentralized_rl.
    """

    #: The trainer actor this strategy spawns. Every strategy's trainer has the
    #: serving export, which train() calls at the end.
    trainer_actor = ServingExportTrainer

    @dataclass(kw_only=True, slots=True)
    class Config(Controller.Config):
        """decentralized_rl replicas subclass this."""

        lr: float | None = None
        """Learning rate for every trainer optimizer: the control plane's knob,
        since a preset's optimizer list is no flag-settable field."""
        environment: Environment = dataclasses.field(default_factory=Environment)
        """A public Verifiers environment to train on instead of the preset's task."""
        rewards: RewardLimits = dataclasses.field(default_factory=RewardLimits)
        """Time and memory limits, and the environment, of the run's own reward code."""
        teacher: Teacher = dataclasses.field(default_factory=Teacher)
        """A model to distill from (teacher.py); its URL left empty, none."""
        sandbox: SandboxSettings = dataclasses.field(default_factory=SandboxSettings)
        """The boxes the commands of an agent run's episodes run in."""
        storage_saves: bool = False
        """Keep the trainer's saves on the run's storage destination, and start
        from the newest one there, as the PF_CKPT_* environment says (see
        panoengine.train.save_upload). Without it the trainer ignores that
        environment. The control plane sets both, so an engine too old for this
        refuses the run at its start instead of keeping no saves."""

    def __init__(self, config: "RLTrainer.Config"):
        apply_lr(config)
        super().__init__(config)
        # Whether the rollout producers run, and the previous step's weight
        # pull into the generators (None before the first step).
        self._producers_started = False
        self._pull_task: asyncio.Task | None = None

    async def _build_actor_system(self):
        return EngineActorSystem(
            self.config.actor_system,
            trainer_actor=self.trainer_actor,
            storage_saves=self.config.storage_saves,
        )

    def _start_producers_if_local_generation(self) -> None:
        """Start the rollout producer pipeline (after pre-training validation,
        so validation runs on idle engines, matching Controller.run's order).
        Pure learners (num_generators == 0) consume a remote queue instead."""
        # getattr: pure-learner fakes in the tests carry a bare namespace config.
        if getattr(self.config, "num_generators", 0) > 0:
            self._start_rollout_producers()
            self._producers_started = True

    async def _stop_producers_if_started(self) -> None:
        if self._producers_started:
            self._producers_started = False
            # Land the last step's pull first: its slot release touches the
            # buffer this is about to close.
            await self._settle_weight_sync()
            await self._stop_rollout_producers()

    # Rollouts, the groups they came in and the time of the first one, since a reward was
    # last computed.
    _unrewarded = (0, 0, 0.0)
    # Rollouts whose reward was not computed, in this window's log line.
    _without_reward = 0
    # Training rollouts in a row without a teacher score (teacher.check_teacher).
    _unscored = (0, 0, 0.0)
    # Groups whose prompt alone filled the context, in this window's log line.
    _too_long = 0

    def _check_prompt_length(self, group) -> None:
        """Count a group whose prompt alone filled the context: the model never answered
        it, so it trains nothing. ``train`` says so once a window; a dataset of such
        prompts would otherwise train nothing without a word."""
        if any(r.status == RolloutStatus.FIRST_PROMPT_TOO_LONG for r in group.rollouts):
            self._too_long += 1

    def _check_rewards(self, group) -> None:
        """Count the rollouts without a computed reward, and end the run when its reward
        code never gives one. A reward that raises or breaks a limit costs one rollout its
        reward; one that always does trains on nothing.

        Two groups at least: all answers to one odd prompt can break the same limit. And
        some minutes: a service that rewards ask can be away for a while. The same
        for a teacher to distill from (teacher.check_teacher)."""
        self._unscored = check_teacher(group, self._unscored, time.monotonic())
        scored = [rollout for rollout in group.rollouts if rollout.reward is not None]
        if not scored:
            return  # generation failed: that says nothing about the reward
        failures = [r.logs[REWARD_FAILURE] for r in scored if REWARD_FAILURE in r.logs]
        self._without_reward += len(failures)
        if len(failures) < len(scored):
            self._unrewarded = (0, 0, 0.0)
            return
        now = time.monotonic()
        rollouts, groups, since = self._unrewarded
        rollouts, groups, since = rollouts + len(failures), groups + 1, since or now
        self._unrewarded = rollouts, groups, since
        if groups > 1 and rollouts >= _MAX_UNREWARDED and now - since >= _MAX_UNREWARDED_S:
            raise RuntimeError(
                f"no reward could be computed for the last {rollouts} rollouts, over "
                f"{(now - since) / 60:.0f} minutes. The last one: {failures[-1]}. Fix the "
                "reward code (the log shows where it failed), or raise its limits with "
                "rewards.timeout_s and rewards.memory_gb"
            )

    async def _collect_training_batch(self, step: int):
        """Take finished rollout groups off the shared buffer and pack exactly
        one ``TrainingBatch``. Returns ``(packed_batch, rollout_groups)``; the
        groups are kept for the reward metric in the per-window log line.

        Groups come out of upstream's ``RolloutGroupWorkBuffer`` (windowed
        FIFO, generated concurrently by its rollout loops) and go through the
        training batch builder actor, which packs once
        ``num_prompts_per_train_step`` trainable groups have accumulated.
        Untrainable groups release their buffer slot at once (upstream's
        _training_batch_builder_loop contract); trained slots are released
        after the next weight pull, preserving born-fresh."""
        del step
        rollout_groups = []
        packed = None
        while packed is None:
            group = await self._group_buffer.take_finalized()
            if group is None:
                raise RuntimeError(
                    "rollout group buffer closed while a training batch "
                    "was still being collected"
                )
            self._check_rewards(group)
            self._check_prompt_length(group)
            rollout_groups.append(group)
            packed, trainable = await self.training_batch_builder.add_group.call_one(
                rollout_group=group
            )
            if not trainable:
                await self._group_buffer.release_active_groups(
                    1, reason="untrainable_group"
                )
        return packed, rollout_groups

    async def _forward_backward(self, packed) -> float:
        """One training batch's forward/backward on every DP rank (each gets
        its column of the microbatch grid, as upstream's _trainer_loop sends
        it). Returns the mean loss."""
        try:
            results = await asyncio.gather(
                *(
                    trainer_at_dp_rank.forward_backward.call(
                        [[row[dp_rank] for row in group] for group in packed.microbatch_groups],
                        packed.global_loss_token_counts,
                        packed.global_routing_token_counts,
                    )
                    for dp_rank, trainer_at_dp_rank in enumerate(self.trainer.by_dp_rank)
                )
            )
        finally:
            # Every rank has read its column (or the step failed).
            self.training_batch_builder.maybe_release_oldest_batch.broadcast()
        # Under PP only the last stage's ranks compute the loss.
        metrics = next(r for r in results[0].values() if r is not None)
        return metrics["loss/mean"]

    async def _optim_step(self):
        """The optimizer step; returns rank 0's output (``.policy_version``,
        ``.metrics``). The rollouter's state rides the checkpoint it may save."""
        return self._get_rank_0_value(
            await self.trainer.all_ranks.optim_step.call(
                resume_state=self._rollouter.state_dict()
            )
        )

    async def _apply_training_batch(self, packed):
        """Forward/backward, then the optimizer step unless the loss diverged.
        Returns ``(optim_output or None, loss)``."""
        loss = await self._forward_backward(packed)
        if not math.isfinite(loss):
            return None, loss  # never step on a non-finite loss (upstream breaks here too)
        if self._producers_started:
            # Consumed groups may be left out of the next checkpoint's replay.
            self._rollouter.commit_training_sample_ids(packed.group_ids)
        return await self._optim_step(), loss

    @functools.cached_property
    def _hand_off_transport(self) -> str:
        return hand_off_transport(getattr(self.config, "model_state_dict_transport", None))

    async def _push_weights(self) -> float:
        """Stage the trainer's weights for this replica's generators; the
        seconds it took."""
        t0 = time.perf_counter()
        await self.trainer.all_ranks.push_model_state_dict.call()
        return time.perf_counter() - t0

    async def _pull_weights(self, version: int, push_s: float) -> None:
        """Load ``version`` into every generator and log the whole hand-off: the
        trainer's staging (``push_s``) and the generators' read and load."""
        t0 = time.perf_counter()
        await self.generator_router.pull_model_state_dict.call_one(version)
        logger.info(
            "weight hand-off v%d: trainer stage %.2fs, generator read+load %.2fs, over %s",
            version, push_s, time.perf_counter() - t0, self._hand_off_transport,
        )

    async def _pull_and_release(self, version: int, push_s: float) -> None:
        """Load ``version`` into every generator, then admit the next rollout
        groups: a new rollout starts on the current policy (born-fresh)."""
        await self._pull_weights(version, push_s)
        await self._group_buffer.release_active_groups(
            self.config.async_loop.num_prompts_per_train_step, reason="trained"
        )

    async def _settle_weight_sync(self) -> None:
        """Wait for the in-flight weight pull, if any."""
        task, self._pull_task = self._pull_task, None
        if task is not None:
            await task

    async def _refresh_generators(self, version: int) -> None:
        """Hand the just-updated policy to this replica's generators, as
        upstream's _trainer_loop does: the previous pull must land before the
        push overwrites what it reads; the push is awaited; the pull and the
        slot release then overlap the next step's forward/backward."""
        await self._settle_weight_sync()
        push_s = await self._push_weights()
        self._pull_task = asyncio.create_task(self._pull_and_release(version, push_s))

    async def _sync_log_step(self, step: int) -> None:
        """Tell every actor which step its logs belong to."""
        await self.trainer.all_ranks.sync_log_step.call(step)
        # Not awaited: it would wait behind an in-flight add_group.
        self.training_batch_builder.sync_log_step.broadcast(step)
        if self.generator_router is not None:
            await self.generator_router.sync_log_step.call_one(step)
            await self._rollouter.sync_log_step(step)

    def _training_batch_builder_kwargs(self) -> dict:
        """What ``Controller.setup_async`` builds the training batch builder
        with, for a strategy that spawns it without the rest of that setup."""
        config = self.config
        parallelism = config.trainer.parallelism
        model = config.trainer.model
        return {
            "num_tokens_per_microbatch_per_dp_rank": (
                config.trainer.training.num_tokens_per_microbatch_per_dp_rank
            ),
            "max_context_length": model.max_context_length,
            "num_prompts_per_train_step": config.async_loop.num_prompts_per_train_step,
            "dp_degree": self.trainer_dp_degree,
            "num_pp_microbatches": (
                parallelism.num_pp_microbatches
                if parallelism.pipeline_parallel_degree > 1
                else 1
            ),
            "pad_id": self.tokenizer.eos_id,
            "temperature": self._sampling.temperature,
            "num_topk_logprobs": config.num_topk_logprobs,
            "replays_kept_sets": config.generator.sampling.filters_vocab,
            "build_mrope_positions": (
                isinstance(model, MultimodalModel.Config) and model.uses_mrope_positions
            ),
            "output_dir": config.dump_folder,
            "enable_structured_logging": config.trainer.debug.enable_structured_logging,
            "vision_processor": config.vision_processor,
        }


# Why an RL run that stopped on a diverged loss has no export of its last state (shown
# to the user on that step's checkpoint).
STOPPED_ON_DIVERGENCE = (
    "training stopped early because the loss diverged, so the state it stopped on "
    "was not exported"
)


class RLControllerMixin:
    """The shared controller loop for RLTrainer-based coordinators.

    Requires the host class to be (or subclass) torchtitan's RLTrainer, with a
    `Config` exposing `sync_every: int`, `num_outer_steps: int`,
    `train_seconds: float`, and `replica_id: int`.
    Provides `__init__` (initializes `_policy_version`) and `train`; subclasses
    override the `_window_sync` / `_train_*` hooks for their coordination work.
    """

    # The reward and answer length (completion tokens) of each rollout trained on in this
    # window, for its log line.
    _window_answers: tuple[tuple[float, int], ...] = ()

    def __init__(self, config):
        super().__init__(config)
        self._policy_version = 0

    # ------------------------------------------------------------------ #
    # Generation/training split (the pipelining building blocks).
    # ------------------------------------------------------------------ #

    async def _collect_and_build(self, step: int):
        """Rollout collection + training-batch packing (generator-mesh + CPU
        work only; no trainer-mesh fwd/bwd). Launched one step ahead of the
        previous step's trainer-mesh work by _run_window's pipeline.

        Returns ``(packed_batch, rollout_groups)`` from the RLTrainer base's
        ``_collect_training_batch``; the groups are kept for the reward metric
        in the per-window log line."""
        await self._sync_log_step(step)
        return await self._collect_training_batch(step)

    async def _train_on(self, packed, rollout_groups) -> dict:
        """forward/backward + optimizer step + generator weight refresh
        (trainer-mesh work). A non-finite loss skips the step and the refresh;
        the window loop stops on it."""
        pre_optim_policy_version = self._policy_version

        optim_output, last_loss = await self._apply_training_batch(packed)
        if optim_output is not None:
            self._policy_version = optim_output.policy_version
            await self._refresh_generators(self._policy_version)

        scored = [r for g in rollout_groups for r in g.rollouts if r.reward is not None]
        rewards = [r.reward for r in scored]
        self._window_answers += tuple(
            (r.reward, sum(len(t.completion_token_ids) for t in r.turns)) for r in scored
        )
        reward_mean = sum(rewards) / len(rewards) if rewards else float("nan")
        # A task's own metrics, for the window's metrics line.
        self._window_metrics.extend(
            metric
            for g in rollout_groups
            for r in g.rollouts
            for turn in r.turns
            for metric in turn.metrics
            if metric.key.startswith(WINDOW_METRICS)
        )
        staleness = self._batch_staleness(
            pre_optim_policy_version, packed.min_policy_versions
        )
        return {
            "loss": last_loss,
            "reward_mean": reward_mean,
            "policy_version": self._policy_version,
            "num_rollouts": len(rewards),
            "staleness": staleness,
            "teacher": teacher_metrics(rollout_groups),
        }

    def _batch_staleness(
        self, pre_optim_policy_version: int, min_policy_versions
    ) -> int:
        """The staleness (in versions) of the just-consumed batch, for the
        per-window log line. The packed batch carries ``min_policy_versions``
        (the versions its samples' GENERATORS held), so the two operands are in
        the same version space: generators pull per optim step tagged with the
        trainer's ``policy_version``, so the gap to the pre-optim policy_version
        is the steps of lag the IS-corrected loss absorbed. Always >= 0; grows
        if generation lags training (expected under the always-on one-step
        pipeline). Pure learners override this: their samples carry relay/hub
        checkpoint versions, which a local optim-step counter is not comparable
        to."""
        return (
            pre_optim_policy_version - min(min_policy_versions)
            if min_policy_versions
            else 0
        )

    # ------------------------------------------------------------------ #
    # Window runner.
    # ------------------------------------------------------------------ #

    async def _run_window(self, sync_every: int, start_step: int):
        """Run one window of ``sync_every`` inner steps, always
        pipelined: overlap ``_collect_and_build(h+1)`` with ``_train_on(h)``
        (LlamaRL-style one-step-ahead generation/training overlap). Collection
        is never launched on the window's last inner step, so the pipeline
        can't straddle the caller's outer sync boundary.

        Returns ``(window_rewards, last, global_step, diverged)``. The caller
        (train) applies the coordinator's post-window sync via _window_sync
        and stops on ``diverged``.
        """
        window_rewards: list[float] = []
        last = None
        global_step = start_step
        # Trainer idle: wall time the trainer mesh spent blocked on the
        # collection task instead of doing fwd/bwd. High fraction => generation
        # is the bottleneck (add generators); ~0 => trainer-bound.
        self._window_wait_s = 0.0
        self._window_metrics: list[m.Metric] = []

        global_step += 1
        pending = asyncio.create_task(self._collect_and_build(global_step))
        try:
            for _h in range(sync_every):
                iter_t0 = time.perf_counter()
                packed, rollout_groups = await pending
                self._window_wait_s += time.perf_counter() - iter_t0
                pending = None
                if _h != sync_every - 1:
                    global_step += 1
                    pending = asyncio.create_task(self._collect_and_build(global_step))
                last = await self._train_on(packed, rollout_groups)
                window_rewards.append(last["reward_mean"])
                # "step: N" is the progress contract an external supervisor greps
                # for (same line pretrain emits) -- the step trained in iteration
                # _h is start_step + _h + 1 (the pipelined `global_step` already
                # points at the NEXT step's collection).
                logger.info(
                    "[replica %d] step: %d",
                    self.config.replica_id,
                    start_step + _h + 1,
                )
                if not math.isfinite(float(last["loss"])):
                    return window_rewards, last, global_step, True
                await self._after_inner_step(iter_t0)
        finally:
            # Divergence return or a raising _train_on must not leak the
            # in-flight collection task.
            if pending is not None and not pending.done():
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)

        return window_rewards, last, global_step, False

    # ------------------------------------------------------------------ #
    # Validation on a fixed eval set.
    # ------------------------------------------------------------------ #

    async def _validate_fixed(self, step: int):
        """validate() on the held-out set; upstream rebuilds it on every call,
        so every pass scores the same prompts. Greedy reward on this set is
        the metric that should trend up; train rollout reward is noisy."""
        return await self.validate(step=step)

    def _aggregate_validation(self, metrics) -> dict:
        from torchtitan.rl.observability import metrics as m

        return m.MetricsProcessor._aggregate_metrics(metrics)

    # ------------------------------------------------------------------ #
    # Coordination hooks (all no-ops for a standalone worker).
    # ------------------------------------------------------------------ #

    async def _train_setup(self) -> None:
        """Runs once, after pre-training validation and before the first
        window (e.g. start rollout producers)."""

    async def _after_inner_step(self, iter_t0: float) -> None:
        """Runs after each inner step of a window (not after a divergence
        stop). ``iter_t0`` is the step's start time (time.perf_counter) —
        subclass-side per-step instrumentation or pacing (e.g. the
        benchmark's slow-worker emulation) hooks in here."""

    def _window_yield_snapshot(self) -> dict | None:
        """This window's rollout-accounting counters ({groups_consumed,
        dropped_stale, dropped_zero_std}), or None on paths that don't track
        them (the co-located collector drops zero-std groups inside the
        upstream builder, invisibly from here). Read-and-reset."""
        return None

    #: Consecutive failed outer syncs before train() gives up. A replica that
    #: keeps training locally but never merges looks healthy and produces
    #: nothing, so an unreachable hub must eventually be fatal -- just not on
    #: the first socket stall.
    _MAX_SYNC_FAILURES = 3

    async def _window_sync(self, t0: float) -> str | None:
        """The coordinator's window-boundary work, between the window's last
        optim_step and its validation pass (e.g. HeLoCo's push/pull). ``t0``
        is the window's start time (time.perf_counter). May adjust
        ``self._sync_every`` for the next window (DyLU). Returns an extra
        detail line to log after the standard window line, or None."""
        return None

    async def _after_validation(self) -> None:
        """Runs after each window's validation pass (e.g. resume producers)."""

    async def _train_teardown(self) -> None:
        """Runs once, after the last window and before post-training
        validation (e.g. quiesce producers so post-val measures the final
        policy)."""

    async def _train_cleanup(self) -> None:
        """Always runs on the way out of train(), including on divergence or
        error (e.g. cancel producer tasks)."""

    # ------------------------------------------------------------------ #
    # The outer training loop.
    # ------------------------------------------------------------------ #

    async def train(self):
        """Run windows until the step or time bound, validating and emitting
        the standard per-window log line (the format ___benchmark/analyze.py's
        WINDOW_RE parses -- change them together) after each.

        A trainer that loaded a save goes on from its step (``start_step``):
        its policy version and step count continue, and a step bound counts
        the steps already trained, so the first window only finishes the one
        the save fell in."""
        cfg = self.config
        rid = cfg.replica_id
        self._sync_every = cfg.sync_every
        # getattr: the unit tests drive train() on bare fakes.
        global_step = self._policy_version = getattr(self, "start_step", 0)

        logger.info("[replica %d] pre-training validation", rid)
        pre_acc = self._aggregate_validation(await self._validate_fixed(global_step))

        try:
            await self._train_setup()
            # After pre-training validation (idle engines for it) and after
            # _train_setup (the coordinator connection precedes any rollout
            # work, same order as the serial loop).
            # getattr: the mixin's documented host is RLTrainer, but the unit
            # tests drive train() on bare fakes; producer hooks are optional there.
            start_producers = getattr(
                self, "_start_producers_if_local_generation", None
            )
            if start_producers is not None:
                start_producers()

            outer = global_step // self._sync_every
            steps = self._sync_every - global_step % self._sync_every
            sync_failures = 0
            diverged = False
            deadline = (
                time.monotonic() + cfg.train_seconds
                if cfg.train_seconds > 0
                else float("inf")
            )
            while time.monotonic() < deadline and (
                cfg.num_outer_steps == 0 or outer < cfg.num_outer_steps
            ):
                t0 = time.perf_counter()
                window_rewards, last, global_step, diverged = await self._run_window(
                    steps, global_step
                )
                if diverged:
                    # A supervisor greps for this line, as for "step: N" above.
                    logger.error("[replica %d] loss diverged; stopping", rid)
                    break

                # A failed outer sync must not kill the run. torchft's contract
                # is "drop the push, keep training on the current params,
                # retry at the next window boundary" (AsyncDiLoCo class
                # docstring), but that catch-all lives in its
                # _step_post_hook -- the decentralized_rl replicas call
                # client.push directly and inherited none of it. One 60 s
                # socket stall on the hub therefore ended run 947642665102
                # four steps in, with the PS holding perfectly good weights.
                try:
                    # Pause admission during the merge so no rollout is BORN
                    # under weights the sync is about to replace ("keep the
                    # deepest stale sample inside a window" — the preset's
                    # target_offpolicy_steps < sync_every contract). In-flight
                    # groups keep generating and are IS-priced by version.
                    if getattr(self, "_producers_started", False):
                        await self._group_buffer.pause()
                        # The merge reads/replaces trainer weights: the last
                        # step's overlapped pull must settle first.
                        await self._settle_weight_sync()
                    extra = await self._window_sync(t0)
                    sync_failures = 0
                except Exception:
                    sync_failures += 1
                    logger.warning(
                        "[replica %d] window %d: outer sync failed (%d in a "
                        "row); dropping this window's pseudo-gradient and "
                        "retrying at the next boundary",
                        rid,
                        outer,
                        sync_failures,
                        exc_info=True,
                    )
                    if sync_failures >= self._MAX_SYNC_FAILURES:
                        raise
                    extra = None
                if getattr(self, "_producers_started", False):
                    await self._group_buffer.resume()
                val_agg = self._aggregate_validation(
                    await self._validate_fixed(global_step)
                )
                val_reward = float(val_agg.get("validation_reward/_mean", float("nan")))
                await self._after_validation()

                reward_mean = sum(window_rewards) / len(window_rewards)
                # getattr: tests drive train() on bare fakes.
                without_reward = getattr(self, "_without_reward", 0)
                self._without_reward = 0
                too_long = getattr(self, "_too_long", 0)
                self._too_long = 0
                if too_long:
                    logger.warning(
                        "[replica %d] window %d: %d prompt(s) skipped because the prompt "
                        "alone filled the context, so the model never answered them and "
                        "nothing was trained on them. Shorten the prompts, or make the "
                        "images smaller with vision_processor.resize.max_pixels",
                        rid,
                        outer,
                        too_long,
                    )
                logger.info(
                    "[replica %d] window %2d | loss %+.4f | reward %+.3f | "
                    "val %+.3f | rollouts %d | sync_every=%d | staleness=%d | %.1fs%s%s",
                    rid,
                    outer,
                    last["loss"],
                    reward_mean,
                    val_reward,
                    last["num_rollouts"],
                    self._sync_every,
                    last.get("staleness", 0),
                    time.perf_counter() - t0,
                    f" | {without_reward} without a reward" if without_reward else "",
                    f" | {too_long} prompts too long" if too_long else "",
                )
                if extra:
                    logger.info("[replica %d] %s", rid, extra)
                # The window's metrics, keyed by global step. This loop
                # replaces upstream's trainer loop, the only caller of the
                # metrics processor, so it hands them over itself: to the
                # PFMETRICS stdout line the control plane charts
                # (StdoutJsonLogger, which the engine's loader gives every
                # run; keys are additive) and to each experiment tracker the
                # run turned on.
                pf: dict = {
                    "loss": float(last["loss"]),
                    "reward_mean": reward_mean,
                    "rollouts": last["num_rollouts"],
                    "rollouts_without_reward": without_reward,
                    "groups_prompt_too_long": too_long,
                    "sync_every": self._sync_every,
                    "staleness": last.get("staleness", 0),
                    "window_s": round(time.perf_counter() - t0, 3),
                }
                if not math.isnan(val_reward):
                    pf["val_reward"] = val_reward
                pf.update(last.get("teacher", {}))  # the window's last step, as loss
                answers, self._window_answers = self._window_answers, ()
                if answers:
                    # The spread of the window's rewards and the length of its answers:
                    # a reward being gamed shows in them before it shows in the mean.
                    pf["reward_std"] = statistics.pstdev(a for a, _ in answers)
                    pf["answer_tokens"] = statistics.fmean(n for _, n in answers)
                # getattr: tests drive train() with a stubbed _run_window.
                pf["trainer_idle_frac"] = round(
                    getattr(self, "_window_wait_s", 0.0)
                    / max(pf["window_s"], 1e-9),
                    3,
                )
                window_yield = self._window_yield_snapshot()
                if window_yield:
                    pf.update(window_yield)
                # getattr: tests drive train() with a stubbed _run_window.
                pf.update(
                    m.MetricsProcessor._aggregate_metrics(getattr(self, "_window_metrics", []))
                )
                self.metrics_processor.log(
                    step=global_step,
                    metrics=[Metric(key, NoReduce(value)) for key, value in pf.items()],
                )
                outer += 1
                steps = self._sync_every  # as the window sync may have retargeted it

            # Idle the engines before the held-out pass (mirrors run()'s
            # producers-then-validate teardown order); the finally's stop is
            # then a no-op on this path.
            stop_producers = getattr(self, "_stop_producers_if_started", None)
            if stop_producers is not None:
                await stop_producers()
            if diverged:
                # The state it stopped on is not to be served: its checkpoint says
                # so, unless that step's export already ran (a no-op unless the
                # control plane asked for exports). Producers are idle by now.
                await self.trainer.all_ranks.stop_export.call(STOPPED_ON_DIVERGENCE)
                # Raised, so the process exits non-zero: the run did not complete.
                raise RuntimeError(
                    f"replica {rid}: training diverged (loss {float(last['loss'])})"
                )
            await self._train_teardown()
            # The serving export of the state training ended on (a no-op unless the
            # control plane asked for one): every strategy's trainer actor has it.
            await self.trainer.all_ranks.finish_export.call()
            logger.info("[replica %d] post-training validation", rid)
            post_acc = self._aggregate_validation(
                await self._validate_fixed(global_step)
            )
            logger.info("[replica %d] pre=%s -> post=%s", rid, pre_acc, post_acc)
        finally:
            stop_producers = getattr(self, "_stop_producers_if_started", None)
            if stop_producers is not None:
                await stop_producers()
            await self._train_cleanup()


class PureLearnerReplica(RLControllerMixin, RLTrainer):
    """Base for a trainer that runs no local generation and consumes all
    training rollouts from a remote generator pool via a queue. Subclasses
    implement ``_next_rollout_batch`` (the queue source), ``_staleness_reference``
    (the version this replica compares consumed rollouts against), and
    ``_window_sync`` (their coordination), and call ``_spawn_trainer_only`` from
    their ``setup_async``, with ``trainer_actor`` set to their trainer class."""

    @dataclass(kw_only=True, slots=True)
    class Config(RLTrainer.Config):
        sync_every: int = 4
        """Local training steps per logged window."""
        num_outer_steps: int = 0
        """Fixed number of windows to run (step-bound). Mutually exclusive with
        train_seconds: set exactly one."""
        train_seconds: float = 0.0
        """Wall-clock training budget (time-bound). Mutually exclusive with
        num_outer_steps: set exactly one."""
        replica_id: int = 0
        """Identifier for logging."""
        num_generators: int = 0
        """Always 0: a pure learner runs no local vLLM (generation is fully
        decoupled onto the remote worker pool). Kept as an explicit field so
        ``decentralized_rl/train.py`` provisions only the trainer GPU and spawns no
        generator meshes."""
        max_staleness: int = 4
        """Maximum version lag (in the subclass's staleness-reference space) of
        a consumed rollout batch; staler batches are dropped at consume time
        (async_level, enforced by dropping)."""
        buffer_groups: int = 0
        """Rollout-buffer capacity in groups; a full buffer back-pressures the
        consumer. 0 = two steps' worth
        (2 * async_loop.num_prompts_per_train_step)."""
        queue_poll_interval_s: float = 0.5
        """Seconds to wait before re-polling the rollout source when it yields
        nothing (only relevant for a non-blocking source, e.g. a remote hub)."""
        rollout_stall_timeout_s: float = 900.0
        """Fail the run if no rollout arrives for this many seconds while the
        trainer is waiting on the buffer. The remote generator pool is this
        trainer's ONLY rollout source, and a worker crash is invisible from
        here (the queue/hub stays reachable, just empty forever) -- without
        this bound the trainer polls silently for the rest of the run. Must
        comfortably exceed a worker cold start (vLLM engine init + first
        checkpoint pull + first round, ~3-5 min). 0 disables the bound."""

        def __post_init__(self):
            # A pure learner runs no local generator, so the base Controller
            # config's generator-centric validations (num_generators>=1,
            # sampling, the weight transport) don't apply; the trainer's model
            # is validated when the trainer builds it.
            if self.sync_every < 1:
                raise ValueError(f"sync_every must be >= 1, got {self.sync_every}")
            if (self.num_outer_steps > 0) == (self.train_seconds > 0):
                raise ValueError(
                    "Set exactly one of num_outer_steps (step-bound run) or "
                    "train_seconds (time-bound run); got num_outer_steps="
                    f"{self.num_outer_steps}, train_seconds={self.train_seconds}"
                )
            if self.max_staleness < 1:
                raise ValueError(
                    f"max_staleness must be >= 1, got {self.max_staleness}"
                )
            if self.num_generators != 0:
                raise ValueError(
                    "a pure learner runs no local generators (generation is "
                    "fully decoupled onto the remote worker pool); "
                    f"num_generators must be 0, got {self.num_generators}"
                )

    # ------------------------------------------------------------------ #
    # Generator-less actor spawn.
    # ------------------------------------------------------------------ #

    async def _spawn_trainer_only(self) -> None:
        """Spawn ONLY the trainer actor (``trainer_actor``) and the training
        batch builder -- no generators, no router, no weight transport.
        ``generator_router`` stays None, which close() tolerates."""
        cfg = self.config
        parallelism = cfg.trainer.parallelism
        self.trainer_dp_degree = parallelism.data_parallel_replicate_degree * max(
            parallelism.data_parallel_shard_degree, 1
        )
        self.actor_system = await self._build_actor_system()
        await self.actor_system.provision(
            trainer_parallelism=parallelism,
            generator_parallelism=cfg.generator.parallelism,
            num_generators=0,
        )
        self.trainer = await self.actor_system.spawn_trainer(
            cfg.trainer,
            dp_degree=self.trainer_dp_degree,
            precision=cfg.precision,
            hf_assets_path=cfg.hf_assets_path,
            max_num_documents=cfg.async_loop.training_batch_builder.max_num_documents,
            output_dir=cfg.dump_folder,
        )
        # The step of the save the trainer loaded, if any, which train() goes on from;
        # the weights a subclass publishes before then are that version's.
        self.start_step = await self.trainer.rank0.get_policy_version.call_one()
        self._policy_version = self.start_step
        self.training_batch_builder = (
            await self.actor_system.spawn_training_batch_builder(
                cfg.async_loop.training_batch_builder,
                **self._training_batch_builder_kwargs(),
            )
        )

    # ------------------------------------------------------------------ #
    # Rollout source + staleness reference (subclass-provided).
    # ------------------------------------------------------------------ #

    async def _next_rollout_batch(self):
        """Return one ``(worker_id, version, groups)`` batch from the remote
        generator pool, or ``None`` if none is available right now (the base
        consumer then waits ``queue_poll_interval_s`` and retries)."""
        raise NotImplementedError

    def _staleness_reference(self) -> int:
        """The current version a consumed rollout's stamped version is compared
        against for the ``max_staleness`` bound (e.g. the latest published
        checkpoint version, or the shared parameter-server revision)."""
        raise NotImplementedError

    def _newest_possible_version(self) -> int | None:
        """The newest version a rollout can legitimately be stamped with, for a
        subclass that publishes every version itself (so it knows); None when
        it can't know -- several trainers advance a shared version, and a
        worker may already hold one this trainer has not seen yet."""
        return None

    # ------------------------------------------------------------------ #
    # Consumer side.
    # ------------------------------------------------------------------ #

    async def _consume_remote_rollouts(self) -> None:
        """Drain the remote generator pool into the local buffer, tagging each
        group with the batch's generation version. Runs until cancelled."""
        while True:
            batch = await self._next_rollout_batch()
            if batch is None:
                await asyncio.sleep(self.config.queue_poll_interval_s)
                continue
            _worker_id, version, groups = batch
            for group in groups:
                await self._buffer.put((group, version))

    async def _buffer_get_checked(self):
        """buffer.get that fails fast when the feed is gone, instead of
        waiting forever (there are no local producers):
          - the single remote-consumer task died or exited; or
          - nothing has arrived for rollout_stall_timeout_s. A crashed remote
            WORKER is invisible from here -- the queue/hub stays reachable,
            just empty forever -- so an empty buffer past any plausible worker
            cold start means the generator pool is dead."""
        timeout = self.config.rollout_stall_timeout_s
        deadline = asyncio.get_running_loop().time() + timeout if timeout > 0 else None
        get_task = asyncio.ensure_future(self._buffer.get())
        try:
            while not get_task.done():
                consumer = self._remote_consumer_task
                if consumer.done():
                    if not consumer.cancelled() and consumer.exception() is not None:
                        raise RuntimeError(
                            "remote rollout consumer died"
                        ) from consumer.exception()
                    raise RuntimeError(
                        "remote rollout consumer exited while the trainer "
                        "still needs data"
                    )
                remaining = None
                if deadline is not None:
                    remaining = deadline - asyncio.get_running_loop().time()
                    if remaining <= 0:
                        raise RuntimeError(
                            f"no rollout arrived for {timeout:.0f}s -- the "
                            "remote generator pool is likely dead (worker "
                            "crash?) or unable to reach this trainer's queue; "
                            "check the worker logs. (rollout_stall_timeout_s "
                            "bounds this wait; 0 disables it.)"
                        )
                await asyncio.wait(
                    {get_task, consumer},
                    return_when=asyncio.FIRST_COMPLETED,
                    timeout=remaining,
                )
            return get_task.result()
        finally:
            if not get_task.done():
                get_task.cancel()

    async def _collect_and_build(self, step: int):
        """Assemble one training step's batch from the buffer, dropping groups
        staler than max_staleness (in the subclass's staleness-reference
        space). This overrides the mixin's generator-fanout collector, so
        _run_window's always-on pipeline overlaps this pop+build+batch with
        training instead of driving local generation.

        Each surviving remote group goes to the training batch builder actor
        until it packs a batch. Returns ``(packed_batch, rollout_groups)``."""
        await self._sync_log_step(step)
        rollout_groups = []
        packed = None
        # Silent-hang guard (training_sample_builder's own TODO(robustness)): if
        # every group is dropped -- too stale, zero-std reward, or untrainable --
        # this loop consumes the queue forever, trains nothing, and says nothing,
        # because the drop counters live in metrics that only flush AT a train
        # step. Diagnosing that once cost an hour of a paid 4B cluster's time, so
        # the loop now reports itself. Counted per call; a batch that legitimately
        # needs several groups is normal and stays quiet.
        seen = stale = future = untrainable = 0
        while packed is None:
            group, version = await self._buffer_get_checked()
            seen += 1
            ceiling = self._newest_possible_version()
            if ceiling is not None and version > ceiling:
                # Stamped with a version this trainer never published: left in
                # the queue by another run (the queue outlived it, the relay
                # did not). The staleness gate passes these -- reference minus
                # version is negative -- and one such window trained on 48
                # rollouts from another run's policy, logged as staleness=-32.
                self._num_dropped += 1
                future += 1
                if future & (future - 1) == 0:  # 1, 2, 4, ...: escalate, don't flood
                    logger.warning(
                        "[replica %d] step %d: dropped %d rollout group(s) stamped "
                        "newer than anything this trainer published (latest v%d, got "
                        "v%d) -- left in the rollout queue by another run; restart "
                        "the queue between runs", self.config.replica_id, step,
                        future, ceiling, version)
                continue
            if self._staleness_reference() - version > self.config.max_staleness:
                self._num_dropped += 1
                stale += 1
                self._warn_if_starved(step, seen, stale, untrainable)
                continue
            self._check_rewards(group)
            self._check_prompt_length(group)
            rollout_groups.append(group)
            packed, trainable = await self.training_batch_builder.add_group.call_one(
                rollout_group=group
            )
            if not trainable:
                untrainable += 1
            if packed is None:
                self._warn_if_starved(step, seen, stale, untrainable)
        # Window-level accounting for the PFMETRICS line: trainable yield is
        # THE decoupled health number (a 4B DAPO run measured 84% of groups
        # discarded as zero-std -- every throughput and $ metric is off ~6x
        # unless read against it). Lazy init tolerates the object.__new__
        # test fakes.
        y = getattr(self, "_win_yield", None)
        if y is None:
            y = self._win_yield = {
                "groups_consumed": 0, "dropped_stale": 0, "dropped_future": 0,
                "dropped_zero_std": 0,
            }
        y["groups_consumed"] += seen
        y["dropped_stale"] += stale
        y["dropped_future"] += future
        y["dropped_zero_std"] += untrainable
        return packed, rollout_groups

    def _window_yield_snapshot(self) -> dict | None:
        y = getattr(self, "_win_yield", None)
        self._win_yield = None
        return y

    async def _after_validation(self) -> None:
        """Add the generator pool's split to this window's metrics line: each
        worker's share of the groups in flight and the finish spread
        (RolloutQueuePopClient.generator_metrics; subclasses set _queue_client)."""
        metrics = await self._queue_client.generator_metrics()
        if metrics:
            self._win_yield = {**(getattr(self, "_win_yield", None) or {}), **metrics}

    # Warn once per power-of-two so a long starvation escalates in the log
    # without flooding it.
    _STARVE_WARN_AT = 32

    def _warn_if_starved(
        self, step: int, seen: int, stale: int, untrainable: int
    ) -> None:
        """Say something when a train step cannot be assembled.

        `_collect_and_build` is unbounded by design (rollouts arrive
        asynchronously), so the failure mode is silence, not an exception. Emit
        at 32 groups and then at every doubling, naming WHY groups are going
        away -- the reason is otherwise unrecoverable, since the builder's
        drop counters flush only at a completed train step.
        """
        if seen < self._STARVE_WARN_AT or seen & (seen - 1):
            return
        logger.warning(
            "[replica %d] step %d: consumed %d rollout group(s) without "
            "assembling a batch (%d dropped as too stale > max_staleness=%d, "
            "%d dropped as untrainable/zero-std reward). Generation is feeding "
            "the queue but nothing is trainable -- check the reward function "
            "and rollout_reward/group_zero_std_frac.",
            self.config.replica_id, step, seen, stale,
            self.config.max_staleness, untrainable,
        )

    def _batch_staleness(
        self, pre_optim_policy_version: int, min_policy_versions
    ) -> int:
        """A pure learner's samples are stamped with the relay/hub checkpoint
        version their remote generator loaded -- a SHARED counter that advances
        per publish, not per local optim step -- so the mixin's default
        (local ``policy_version`` minus sample version) would subtract across
        two unrelated spaces and grow without bound. Measure against the same
        reference the ``max_staleness`` consume gate uses instead: the logged
        number is then directly comparable to ``config.max_staleness``."""
        del pre_optim_policy_version  # local optim-step space; not comparable
        return (
            self._staleness_reference() - min(min_policy_versions)
            if min_policy_versions
            else 0
        )

    async def _refresh_generators(self, version: int) -> None:
        """No-op: there is no local generator to refresh (the remote workers
        pull weights from the relay tier, out of band from the train step)."""

    # ------------------------------------------------------------------ #
    # No trainer-side validation (a pure learner runs no generator).
    # ------------------------------------------------------------------ #

    async def _validate_fixed(self, step: int):
        """Validation needs greedy generation, which a pure learner can't do
        (no vLLM here). Skip it: the learning curve is instead the per-window
        mean reward of the remote workers' rollouts, which train() already logs
        as it consumes them (it tracks a greedy held-out eval closely -- corr
        ~0.77, gap ~0.03 across the overnight runs). Returns no metrics so the
        mixin's train() logs val=nan without touching a generator."""
        return []

    # ------------------------------------------------------------------ #
    # Controller-loop hooks shared by both strategies.
    # ------------------------------------------------------------------ #

    async def _train_setup(self) -> None:
        cfg = self.config
        self._buffer = asyncio.Queue(
            maxsize=cfg.buffer_groups or 2 * cfg.async_loop.num_prompts_per_train_step
        )
        self._num_dropped = 0
        self._remote_consumer_task = asyncio.create_task(
            self._consume_remote_rollouts(), name="remote_rollout_consumer"
        )

    async def _train_cleanup(self) -> None:
        task = getattr(self, "_remote_consumer_task", None)
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

