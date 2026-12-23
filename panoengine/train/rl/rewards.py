# Copyright (c) Panocular AI.
#
# Runs a run's own reward code in a reward process (reward_process.py). load_config calls
# contain_rewards on every run's config, so a preset or an overlay writes its rewards as
# before: a Rubric of RewardFns, or a Verifiers taskset (harness.py scores those).

from __future__ import annotations

import asyncio
import json
import logging
import statistics
import sys
from dataclasses import dataclass, field, fields
from typing import Any

from torchtitan.rl.observability import metrics as m
from torchtitan.rl.rollout.rollouter import BaseRolloutWorker
from torchtitan.rl.rollout.rubric import Rubric, RubricOutput
from torchtitan.rl.rollout.types import Rollout

from panoengine.train.rl.reward_process import (
    RewardFailure,
    RewardLimits,
    RewardProcess,
    plain,
)

logger = logging.getLogger(__name__)

#: The entry of ``Rollout.logs`` that says why its reward was not computed.
REWARD_FAILURE = "reward_failure"

#: The metrics a reward can add to a turn.
_METRICS = {
    cls.__name__: cls
    for cls in (m.Mean, m.Max, m.Min, m.Sum, m.Std, m.SummaryStats, m.NoReduce)
}


def contain_rewards(config: Any) -> None:
    """Have the run's own reward code run in a reward process, with ``config.rewards``.
    Rewards that come with torchtitan or the engine stay in the rollout worker."""
    if getattr(config, "num_generators", 1) == 0:
        return  # a pure learner: its rollouts arrive scored
    worker = config.rollouter.worker
    limits: RewardLimits = config.rewards
    limits.environment()  # a wrong setting ends the run here, before anything starts
    if limits.in_process:
        logger.warning(
            "rewards run inside the rollout worker (rewards.in_process): one that never "
            "returns stops the run, and they can read all of its environment"
        )
        return
    rubric = worker.rubric
    if not all(map(_comes_with_the_engine, (rubric, *rubric.reward_fns))):
        worker.rubric = ContainedRubric.Config(rubric=rubric, limits=limits)
    if _class_of(worker).score_group is not BaseRolloutWorker.score_group:
        logger.warning(
            "%s scores its rollouts itself, inside the rollout worker: move that code to a "
            "Rubric or a RewardFn to run it with time and memory limits",
            _class_of(worker).__name__,
        )
    # Loaded only by a run that uses it.
    bridge = sys.modules.get("torchtitan.rl.examples.verifiers.rollouter")
    if bridge and isinstance(worker, bridge.VerifiersRolloutWorker.Config):
        from panoengine.train.rl.harness import ContainedVerifiersWorker

        if type(worker) is bridge.VerifiersRolloutWorker.Config:
            config.rollouter.worker = ContainedVerifiersWorker.Config(
                **{f.name: getattr(worker, f.name) for f in fields(worker)}, limits=limits
            )
        elif not isinstance(worker, ContainedVerifiersWorker.Config):
            logger.warning(
                "%s runs its taskset's rewards inside the rollout worker, without limits: "
                "derive it from panoengine.train.rl.harness.ContainedVerifiersWorker",
                _class_of(worker).__name__,
            )


def _class_of(config: Any) -> type:
    """The class a config builds."""
    return type(config)._owner or type(config)


def _comes_with_the_engine(config: Any) -> bool:
    return _class_of(config).__module__.split(".")[0] in ("torchtitan", "panoengine")


def note_failure(rollout: Rollout, failure: RewardFailure, reason: str) -> None:
    """Record on ``rollout`` why its reward was not computed, and count it."""
    rollout.logs[REWARD_FAILURE] = reason
    if rollout.turns:
        rollout.turns[-1].metrics.append(
            m.Metric(f"reward_process/{failure.kind}", m.Sum(1.0))
        )
    logger.warning(
        "no reward for rollout group=%d/rollout=%d: %s",
        rollout.group_id, rollout.rollout_id, reason,
    )


class ContainedRubric(Rubric):
    """A Rubric whose reward functions live in a reward process, for the life of the
    rollout worker: what they keep between calls stays, until a limit ends the process.

    A reward returns numbers, and can add metrics to a turn and entries to
    ``rollout.logs``; other changes it makes to a rollout stay in its process."""

    @dataclass(kw_only=True, slots=True)
    class Config(Rubric.Config):
        rubric: Rubric.Config
        limits: RewardLimits = field(default_factory=RewardLimits)

    def __init__(self, config: Config) -> None:
        # Not super().__init__, which builds the reward functions here.
        rubric = config.rubric
        # Siblings are scored one by one, so that one of them that breaks a limit costs
        # the others nothing, unless the rubric compares them.
        self._together = _class_of(rubric).score_group is not Rubric.score_group
        self._error_reward = rubric.error_reward
        self._process = RewardProcess(config.limits, _Scorer, rubric)

    async def score_group(self, rollouts: list[Rollout], env_input: object) -> list[RubricOutput]:
        parts = [rollouts] if self._together else [[r] for r in rollouts]
        scored = await asyncio.gather(*(self._score(part, env_input) for part in parts))
        outputs = [output for part in scored for output in part]
        # The reward code failed, not the answer: with the mean of the others its advantage
        # is 0 and theirs do not move. (mean() is exact: equal rewards stay equal.)
        rewards = [output.reward for output in outputs if output is not None]
        mean = statistics.mean(rewards) if rewards else 0.0
        return [output or _not_computed(mean) for output in outputs]

    async def _score(
        self, rollouts: list[Rollout], env_input: object
    ) -> list[RubricOutput | None]:
        """None: no reward, through no fault of the rollout's own."""
        try:
            results = await self._process.call(rollouts, env_input)
        except RewardFailure as failure:
            for rollout in rollouts:
                note_failure(rollout, failure, self._process.failure(failure))
            if self._error_reward is not None:
                return [_not_computed(self._error_reward)] * len(rollouts)
            # The answer may well be why a reward takes too long: that counts as wrong.
            limit = failure.kind in ("timeout", "memory")
            return [_not_computed(0.0) if limit else None] * len(rollouts)
        outputs = []
        for rollout, (reward, breakdown, metrics, logs) in zip(rollouts, results, strict=True):
            for turn, key, kind, state in metrics:
                value = _METRICS[kind](0.0)
                vars(value).update(state)
                rollout.turns[turn].metrics.append(m.Metric(key, value))
            rollout.logs.update(logs)
            outputs.append(RubricOutput(reward=reward, reward_breakdown=breakdown))
        return outputs


def _not_computed(reward: float) -> RubricOutput:
    return RubricOutput(reward=reward, reward_breakdown={REWARD_FAILURE: reward})


class _Scorer:
    """The rubric, in the reward process."""

    def __init__(self, config: Rubric.Config) -> None:
        self._rubric = config.build()

    async def __call__(self, rollouts: list[Rollout], env_input: object) -> list[tuple]:
        before = [([len(t.metrics) for t in r.turns], entries(r.logs)) for r in rollouts]
        outputs = await self._rubric.score_group(rollouts, env_input)
        return [
            (
                float(output.reward),
                {name: float(reward) for name, reward in output.reward_breakdown.items()},
                [
                    (i, metric.key, _kind(metric), vars(metric.value))
                    for i, (turn, known) in enumerate(zip(rollout.turns, counts, strict=False))
                    for metric in turn.metrics[known:]
                ],
                changed(logs, rollout.logs),
            )
            for output, rollout, (counts, logs) in zip(outputs, rollouts, before, strict=True)
        ]


def _kind(metric: m.Metric) -> str:
    kind = type(metric.value).__name__
    if _METRICS.get(kind) is not type(metric.value):
        raise TypeError(
            f"the metric {metric.key!r} is a {kind}; a reward can add {', '.join(_METRICS)}"
        )
    return kind


def entries(logs: dict[str, Any]) -> dict[str, str]:
    """A dict's entries, each as JSON. What JSON has no form for is a number, a list or
    text there: a log entry must not cost a rollout its reward."""

    def text(value: Any) -> str:
        try:
            return json.dumps(value, default=plain)
        except (TypeError, ValueError):  # a key that is not text, or a circle
            return json.dumps(str(value))

    return {str(key): text(value) for key, value in logs.items()}


def changed(before: dict[str, str], after: dict[str, Any]) -> dict[str, Any]:
    """What a reward added or replaced since ``before``, the entries() of the same dict."""
    return {k: json.loads(v) for k, v in entries(after).items() if before.get(k) != v}
