"""Effort levels: each prompt asks for a level with a token budget, and the reward keeps
the task's score less a penalty for the tokens past the budget."""

import asyncio
from dataclasses import dataclass

import numpy as np
import pytest
from torchtitan.rl.observability import metrics as m
from torchtitan.rl.rollout.data import RLDataset
from torchtitan.rl.rollout.message_env import (
    MessageEnv,
    MessageEnvInitOutput,
    MessageEnvStepOutput,
)
from torchtitan.rl.rollout.rubric import RewardFn
from torchtitan.rl.rollout.types import Rollout, RolloutStatus, RolloutTurn, RolloutTurnID

from panoengine.train import cli
from panoengine.train.rl.reward_process import RewardLimits
from panoengine.train.rl.rewards import ContainedRubric
from panoengine.train.rl.effort import (
    EffortDataset,
    EffortEnv,
    EffortInput,
    EffortRubric,
    effort_note,
)


class Correct(RewardFn):
    """The task's right/wrong reward, as the sample says."""

    @dataclass(kw_only=True, slots=True)
    class Config(RewardFn.Config):
        pass

    async def __call__(self, rollout: Rollout, env_input: object) -> float:
        return env_input["correct"]


def answer(length: int) -> Rollout:
    turn = RolloutTurn(
        rollout_id=RolloutTurnID(group_id=0, rollout_id=0, turn_id=0),
        prompt_prefix_len=0,
        prompt_delta_token_ids=np.zeros(4, dtype=np.int32),
        completion_token_ids=np.zeros(length, dtype=np.int32),
        completion_logprobs=np.zeros(length, dtype=np.float32),
    )
    return Rollout(group_id=0, rollout_id=0, turns=[turn], status=RolloutStatus.COMPLETED)


def score(rollout: Rollout, *, correct: float, level: str = "low", budget: int = 100):
    rubric = EffortRubric.Config(reward_fns=[Correct.Config()], length_penalty=0.5).build()
    effort = EffortInput(sample={"correct": correct}, level=level, budget_tokens=budget)
    return asyncio.run(rubric.score_group([rollout], effort))[0]


@pytest.mark.parametrize(
    ("correct", "length", "reward"),
    [
        (1.0, 80, 1.0),  # right, under the budget
        (1.0, 100, 1.0),  # right, at the budget
        (1.0, 150, 0.75),  # right, half the budget over: half the penalty
        (1.0, 300, 0.5),  # right, twice the budget or more: the whole penalty
        (0.0, 50, 0.0),  # wrong, under the budget
        (0.0, 150, -0.25),  # wrong, over: long wrong answers pay too
        (0.0, 400, -0.5),
    ],
)
def test_reward_is_the_task_score_less_the_tokens_past_the_budget(correct, length, reward):
    output = score(answer(length), correct=correct)
    assert output.reward == pytest.approx(reward)
    assert output.reward_breakdown == {
        "Correct": correct,
        "length_penalty": pytest.approx(correct - reward),
    }


def test_reward_never_ranks_a_short_wrong_answer_above_a_right_one():
    lengths = [1, 100, 101, 199, 200, 10_000]
    right = min(score(answer(n), correct=1.0).reward for n in lengths)
    wrong = max(score(answer(n), correct=0.0).reward for n in lengths)
    assert right > wrong


def test_reward_reports_length_and_accuracy_per_level():
    rollout = answer(120)
    score(rollout, correct=1.0, level="medium")
    metrics = rollout.turns[-1].metrics
    assert [metric.key for metric in metrics] == ["effort/medium/length", "effort/medium/accuracy"]
    assert m.MetricsProcessor._aggregate_metrics(metrics) == {
        "effort/medium/length/mean": 120.0,
        "effort/medium/accuracy/mean": 1.0,
    }


def test_reward_and_its_metrics_come_back_from_the_reward_process():
    """A task's own reward code is scored in a process of its own (rewards.py)."""
    contained = ContainedRubric.Config(
        rubric=EffortRubric.Config(reward_fns=[Correct.Config()]), limits=RewardLimits()
    ).build()
    rollout = answer(150)
    effort = EffortInput(sample={"correct": 1.0}, level="low", budget_tokens=100)
    try:
        output = asyncio.run(contained.score_group([rollout], effort))[0]
    finally:
        contained._process.close()
    assert output.reward == pytest.approx(0.75)
    assert [metric.key for metric in rollout.turns[-1].metrics] == [
        "effort/low/length",
        "effort/low/accuracy",
    ]


@pytest.mark.parametrize("length_penalty", [-0.1, 1.0, 2.0])
def test_length_penalty_that_could_rank_wrong_above_right_is_refused(length_penalty):
    with pytest.raises(ValueError, match="length_penalty"):
        EffortRubric.Config(reward_fns=[Correct.Config()], length_penalty=length_penalty)


class Counting(RLDataset):
    """0, 1, 2, ..."""

    @dataclass(kw_only=True, slots=True)
    class Config(RLDataset.Config):
        pass

    def __init__(self, config: Config) -> None:
        self._next = 0

    def __iter__(self):
        return self

    def __next__(self) -> int:
        self._next += 1
        return self._next - 1

    def state_dict(self) -> dict:
        return {"next": self._next}

    def load_state_dict(self, state_dict: dict) -> None:
        self._next = state_dict["next"]


def effort_dataset(**kwargs) -> EffortDataset:
    return EffortDataset.Config(dataset=Counting.Config(), **kwargs).build()


def test_every_run_of_levels_has_each_level_once_with_its_budget():
    dataset = effort_dataset(levels=["low", "medium", "high"], budgets=[10, 20, 30], seed=7)
    inputs = [next(dataset) for _ in range(30)]
    assert [effort.sample for effort in inputs] == list(range(30))  # the task's order
    budgets = {"low": 10, "medium": 20, "high": 30}
    assert all(effort.budget_tokens == budgets[effort.level] for effort in inputs)
    runs = [{effort.level for effort in inputs[i : i + 3]} for i in range(0, 30, 3)]
    assert runs == [set(budgets)] * 10
    orders = {tuple(effort.level for effort in inputs[i : i + 3]) for i in range(0, 30, 3)}
    assert len(orders) > 1  # in a random order


def test_levels_resume_where_the_checkpoint_left_them():
    dataset = effort_dataset(seed=3)
    for _ in range(4):
        next(dataset)
    state = dataset.state_dict()
    ahead = [next(dataset) for _ in range(7)]
    resumed = effort_dataset(seed=3)
    resumed.load_state_dict(state)
    assert [next(resumed) for _ in range(7)] == ahead


@pytest.mark.parametrize(
    ("levels", "budgets"),
    [(["low"], [10, 20]), ([], []), (["low", "low"], [10, 20]), (["low"], [0])],
)
def test_levels_without_one_good_budget_each_are_refused(levels, budgets):
    with pytest.raises(ValueError, match="effort"):
        EffortDataset.Config(dataset=Counting.Config(), levels=levels, budgets=budgets)


class Question(MessageEnv):
    """A system message and a question; the first answer ends the episode."""

    @dataclass(kw_only=True, slots=True)
    class Config(MessageEnv.Config):
        content: object = "What is 2 + 2?"

    def __init__(self, config: Config, *, env_input: object) -> None:
        self.messages = [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": config.content},
        ]

    async def init(self) -> MessageEnvInitOutput:
        return MessageEnvInitOutput(init_prompt_messages=self.messages)

    async def step(self, completion_message) -> MessageEnvStepOutput:
        return MessageEnvStepOutput(done=True)


def test_env_states_the_level_at_the_end_of_the_user_message():
    effort = EffortInput(sample=None, level="low", budget_tokens=512)
    env = EffortEnv.Config(env=Question.Config()).build(env_input=effort)
    opening = asyncio.run(env.init())
    system, user = opening.init_prompt_messages
    assert system == {"role": "system", "content": "Be brief."}
    assert user == {"role": "user", "content": f"What is 2 + 2?\n\n{effort_note('low', 512)}"}
    assert "low" in effort_note("low", 512) and "512" in effort_note("low", 512)
    # The task's own messages are left as they were: a second opening states it once.
    assert asyncio.run(env.init()).init_prompt_messages[1] == user
    assert asyncio.run(env.step({"role": "assistant", "content": "4"})).done


def test_env_refuses_a_task_with_no_text_user_message_to_state_the_level_in():
    effort = EffortInput(sample=None, level="low", budget_tokens=512)
    env = EffortEnv.Config(env=Question.Config(content=[{"type": "image"}])).build(
        env_input=effort
    )
    with pytest.raises(ValueError, match="text user message"):
        asyncio.run(env.init())


def test_dapo_math_effort_preset_is_the_math_task_at_effort_levels():
    pytest.importorskip("math_verify")
    from torchtitan.rl.examples.dapo_math.data import AIME2025Dataset, DapoMathDataset
    from torchtitan.rl.examples.dapo_math.env import DapoMathEnv
    from torchtitan.rl.examples.dapo_math.rubric import RewardMathVerify

    from panoengine.train.rl import config_registry as reg

    cfg = reg.rl_solo_dapo_math_effort_qwen3_0_6b()
    plain = reg.rl_solo_dapo_math_qwen3_0_6b()
    rollouter = cfg.rollouter
    train, validation = rollouter.training_dataloader.dataset, rollouter.validation_dataset
    assert isinstance(train, EffortDataset.Config)
    assert isinstance(train.dataset, DapoMathDataset.Config)
    assert isinstance(validation.dataset, AIME2025Dataset.Config)
    assert (train.levels, train.budgets) == (["low", "medium", "high"], [512, 2048, 8192])
    assert isinstance(rollouter.worker.message_env.env, DapoMathEnv.Config)
    rubric = rollouter.worker.rubric
    assert isinstance(rubric, EffortRubric.Config)
    assert [type(fn) for fn in rubric.reward_fns] == [RewardMathVerify.Config]
    assert rubric.error_reward == 0.0
    # Everything else is the math recipe.
    assert cfg.trainer.model.max_context_length == plain.trainer.model.max_context_length
    assert cfg.generator.sampling == plain.generator.sampling
    worker = reg.rl_async_inference_worker_dapo_math_effort_qwen3_0_6b()
    assert isinstance(worker.rollouter.worker.rubric, EffortRubric.Config)


def test_levels_budgets_and_penalty_are_set_by_flags():
    pytest.importorskip("math_verify")
    from panoengine.train.rl import config_registry as reg

    cfg = reg.rl_solo_dapo_math_effort_qwen3_0_6b()
    dataset = "rollouter.training_dataloader.dataset"
    cli.apply_flags(
        cfg,
        [
            (f"{dataset}.levels", "short,long"),
            (f"{dataset}.budgets", "256,4096"),
            ("rollouter.worker.rubric.length_penalty", "0.3"),
        ],
    )
    train = cfg.rollouter.training_dataloader.dataset
    assert (train.levels, train.budgets) == (["short", "long"], [256, 4096])
    assert cfg.rollouter.worker.rubric.length_penalty == 0.3
