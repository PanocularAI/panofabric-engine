# Copyright (c) Panocular AI.
#
# Effort levels: one RL run teaches a model to answer at several lengths. Each prompt gets
# a level (low, medium, high, ...) with a token budget, stated in the prompt; the reward
# keeps the task's own score and takes off a penalty for every token past the budget.
#
#   reward = task_reward - length_penalty * clip((length - budget) / budget, 0, 1)
#
# The penalty starts at the budget and is full at twice the budget (DAPO's overlong reward
# shaping, arXiv:2503.14476, counts only the tokens past a limit the same way), and long
# wrong answers pay it too (as in Kimi k1.5, arXiv:2501.12599), so a group with no right
# answer still teaches length. With a right/wrong task reward and length_penalty below 1,
# a right answer scores at least 1 - length_penalty > 0 and a wrong one at most 0: a short
# wrong answer never beats a right one.
#
# apply_effort turns effort levels on for a task: its dataset, environment and rubric are
# wrapped, and nothing of the task is rewritten.

from __future__ import annotations

import random
from collections.abc import Iterator
from dataclasses import dataclass, field, fields, replace

from renderers import Message
from torchtitan.rl.observability import metrics as m
from torchtitan.rl.rollout.data import RLDataset
from torchtitan.rl.rollout.message_env import (
    MessageEnv,
    MessageEnvInitOutput,
    MessageEnvStepOutput,
)
from torchtitan.rl.rollout.rollouter import MessageEnvRolloutWorker, Rollouter
from torchtitan.rl.rollout.rubric import Rubric, RubricOutput
from torchtitan.rl.rollout.types import Rollout

#: The prefix of the per-level metrics a rollout carries; each window's metrics line
#: reports them.
EFFORT_METRICS = "effort/"


@dataclass(frozen=True, kw_only=True, slots=True)
class EffortInput:
    """A task's sample with the effort level it is asked at."""

    sample: object
    """What the task's own dataset gave."""
    level: str
    budget_tokens: int
    """Response tokens the level allows (all turns, thinking included)."""


def effort_note(level: str, budget_tokens: int) -> str:
    """The line added to a prompt to state its level. Serve the model with the same line."""
    return f"Reasoning effort: {level}. Keep your response under about {budget_tokens} tokens."


class EffortDataset(RLDataset):
    """A task's dataset, each sample with an effort level. Every run of
    ``len(levels)`` samples has each level once, in a random order, so each level gets
    its share of every training step."""

    @dataclass(kw_only=True, slots=True)
    class Config(RLDataset.Config):
        dataset: RLDataset.Config
        """The task's own dataset."""
        levels: list[str] = field(default_factory=lambda: ["low", "medium", "high"])
        budgets: list[int] = field(default_factory=lambda: [512, 2048, 8192])
        """Response tokens per level, in the order of ``levels``."""
        seed: int = 0

        def __post_init__(self) -> None:
            if not self.levels or len(self.levels) != len(self.budgets):
                raise ValueError(
                    f"effort levels {self.levels} and budgets {self.budgets} need one "
                    "budget per level, and at least one level"
                )
            if len(set(self.levels)) != len(self.levels):
                raise ValueError(f"effort levels must have different names: {self.levels}")
            if min(self.budgets) < 1:
                raise ValueError(f"effort budgets are token counts above 0: {self.budgets}")

    def __init__(self, config: Config) -> None:
        self._dataset = config.dataset.build()
        self._iterator = iter(self._dataset)
        self._budgets = dict(zip(config.levels, config.budgets, strict=True))
        self._rng = random.Random(config.seed)
        self._next_levels: list[str] = []

    def __iter__(self) -> Iterator[EffortInput]:
        return self

    def __next__(self) -> EffortInput:
        if not self._next_levels:
            self._next_levels = self._rng.sample(list(self._budgets), k=len(self._budgets))
        level = self._next_levels.pop()
        return EffortInput(
            sample=next(self._iterator), level=level, budget_tokens=self._budgets[level]
        )

    def state_dict(self) -> dict:
        """The task dataset's state and where the level order stands, to resume both."""
        return {
            "dataset": self._dataset.state_dict(),
            "rng_state": self._rng.getstate(),
            "next_levels": list(self._next_levels),
        }

    def load_state_dict(self, state_dict: dict) -> None:
        """Restore what `state_dict` returned."""
        self._dataset.load_state_dict(state_dict["dataset"])
        self._iterator = iter(self._dataset)
        self._rng.setstate(state_dict["rng_state"])
        self._next_levels = list(state_dict["next_levels"])


class EffortEnv(MessageEnv):
    """The task's environment, with the level stated at the end of the last user message
    of the opening prompt."""

    @dataclass(kw_only=True, slots=True)
    class Config(MessageEnv.Config):
        env: MessageEnv.Config
        """The task's own environment."""

    def __init__(self, config: Config, *, env_input: EffortInput) -> None:
        self._env = config.env.build(env_input=env_input.sample)
        self._note = effort_note(env_input.level, env_input.budget_tokens)

    async def init(self) -> MessageEnvInitOutput:
        """The task's opening, with the level stated."""
        opening = await self._env.init()
        messages = list(opening.init_prompt_messages)
        users = [i for i, message in enumerate(messages) if message.get("role") == "user"]
        if not users or not isinstance(messages[users[-1]].get("content"), str):
            raise ValueError(
                "effort levels need a task whose opening prompt ends with a text user "
                "message, to state the level in"
            )
        last = messages[users[-1]]
        messages[users[-1]] = {**last, "content": f"{last['content']}\n\n{self._note}"}
        return replace(opening, init_prompt_messages=messages)

    async def step(self, completion_message: Message) -> MessageEnvStepOutput:
        """The task's own step."""
        return await self._env.step(completion_message)

    async def close(self) -> None:
        """Close the task's environment."""
        await self._env.close()


class EffortRubric(Rubric):
    """The task's rubric, less a penalty for the tokens past the level's budget (the
    formula is at the top of this module). Each rollout's last turn carries the metrics
    ``effort/<level>/length`` (response tokens) and ``effort/<level>/accuracy`` (the
    task's own reward: for a right/wrong task, the share answered right)."""

    @dataclass(kw_only=True, slots=True)
    class Config(Rubric.Config):
        length_penalty: float = 0.5
        """What an answer of twice its budget or longer loses. Below 1, so that with a
        right/wrong task a right answer always beats a wrong one."""

        def __post_init__(self) -> None:
            Rubric.Config.__post_init__(self)  # super() breaks in a slots dataclass
            if not 0 <= self.length_penalty < 1:
                raise ValueError(
                    "length_penalty must be at least 0 and below 1, so that a right answer "
                    f"always scores above a wrong one; got {self.length_penalty}"
                )

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self._length_penalty = config.length_penalty

    async def _score_single_rollout(
        self, rollout: Rollout, env_input: EffortInput
    ) -> RubricOutput:
        # This hook, not score_group: siblings stay scored one by one in the reward process.
        scored = await super()._score_single_rollout(rollout, env_input.sample)
        length = sum(len(turn.completion_token_ids) for turn in rollout.turns)
        budget = env_input.budget_tokens
        penalty = self._length_penalty * min(1.0, max(0.0, (length - budget) / budget))
        if rollout.turns:
            prefix = f"{EFFORT_METRICS}{env_input.level}"
            rollout.turns[-1].metrics.extend(
                [
                    m.Metric(f"{prefix}/length", m.Mean(length)),
                    m.Metric(f"{prefix}/accuracy", m.Mean(scored.reward)),
                ]
            )
        return RubricOutput(
            reward=scored.reward - penalty,
            reward_breakdown={**scored.reward_breakdown, "length_penalty": penalty},
        )


def apply_effort(rollouter: Rollouter.Config) -> None:
    """Train ``rollouter``'s task at effort levels, in place: its training and validation
    prompts each get a level, and its rubric the length penalty. The task must run on a
    MessageEnvRolloutWorker scored by a plain Rubric (a Rubric subclass may score in ways
    the penalty would undo)."""
    worker = rollouter.worker
    plain = isinstance(worker, MessageEnvRolloutWorker.Config) and type(worker.rubric) is (
        Rubric.Config
    )
    if not plain:
        raise ValueError(
            "effort levels need a task with a message environment and a plain Rubric"
        )
    loader = rollouter.training_dataloader
    loader.dataset = EffortDataset.Config(dataset=loader.dataset)
    rollouter.validation_dataset = EffortDataset.Config(dataset=rollouter.validation_dataset)
    worker.message_env = EffortEnv.Config(env=worker.message_env)
    rubric = worker.rubric
    worker.rubric = EffortRubric.Config(**{f.name: getattr(rubric, f.name) for f in fields(rubric)})
