"""Effort levels: each prompt asks for a level with a token budget, and the reward keeps
the task's score less a penalty that grows from the budget to max_tokens."""

import asyncio
import itertools
import operator
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
from torchtitan.rl.observability import metrics as m
from torchtitan.rl.rollout.advantage import AdvantageEstimator
from torchtitan.rl.rollout.data import IterableRolloutDataLoader, RLDataset
from torchtitan.rl.rollout.message_env import (
    MessageEnv,
    MessageEnvInitOutput,
    MessageEnvStepOutput,
)
from torchtitan.rl.rollout.rubric import RewardFn
from torchtitan.rl.rollout.types import (
    Rollout,
    RolloutGroup,
    RolloutStatus,
    RolloutTurn,
    RolloutTurnID,
)

from panoengine.train import cli
from panoengine.train.rl.effort import (
    EffortDataset,
    EffortEnv,
    EffortInput,
    EffortRubric,
    EffortValidationDataset,
    effort_note,
    follow_max_tokens,
)
from panoengine.train.rl.reward_process import RewardLimits
from panoengine.train.rl.rewards import ContainedRubric


class Correct(RewardFn):
    """The task's right/wrong reward, as the sample says."""

    @dataclass(kw_only=True, slots=True)
    class Config(RewardFn.Config):
        pass

    async def __call__(self, rollout: Rollout, env_input: object) -> float:
        return env_input["correct"]


class Formatted(RewardFn):
    """A second reward: whether the answer is formatted, as the sample says."""

    @dataclass(kw_only=True, slots=True)
    class Config(RewardFn.Config):
        pass

    async def __call__(self, rollout: Rollout, env_input: object) -> float:
        return env_input["formatted"]


def answer(length: int, status: RolloutStatus = RolloutStatus.COMPLETED) -> Rollout:
    turn = RolloutTurn(
        rollout_id=RolloutTurnID(group_id=0, rollout_id=0, turn_id=0),
        prompt_prefix_len=0,
        prompt_delta_token_ids=np.zeros(4, dtype=np.int32),
        completion_token_ids=np.zeros(length, dtype=np.int32),
        completion_logprobs=np.zeros(length, dtype=np.float32),
    )
    return Rollout(group_id=0, rollout_id=0, turns=[turn], status=status)


def score(
    rollout: Rollout,
    *,
    correct: float,
    level: str = "low",
    budget: int = 100,
    max_tokens: int = 300,
    **rubric,
):
    config = EffortRubric.Config(
        reward_fns=[Correct.Config()], length_penalty=0.5, max_tokens=max_tokens, **rubric
    )
    effort = EffortInput(sample={"correct": correct}, level=level, budget_tokens=budget)
    return asyncio.run(config.build().score_group([rollout], effort))[0]


@pytest.mark.parametrize(
    ("correct", "length", "reward"),
    [
        (1.0, 80, 1.0),  # right, under the budget
        (1.0, 100, 1.0),  # right, at the budget
        (1.0, 150, 0.875),  # right, a quarter of the way from the budget to max_tokens
        (1.0, 250, 0.625),  # three quarters of the way
        (1.0, 300, 0.5),  # at max_tokens: the whole penalty
        (1.0, 400, 0.5),  # past it (over several turns): no more than the whole penalty
        (0.0, 50, 0.0),  # wrong, under the budget
        (0.0, 200, -0.25),  # wrong, past it: long wrong answers pay too
        (0.0, 300, -0.5),
    ],
)
def test_reward_is_the_task_score_less_a_penalty_from_the_budget_to_max_tokens(
    correct, length, reward
):
    output = score(answer(length), correct=correct)
    assert output.reward == pytest.approx(reward)
    assert output.reward_breakdown == {
        "Correct": correct,
        "length_penalty": pytest.approx(correct - reward),
    }


def test_every_length_past_the_budget_scores_differently_and_teaches_the_group():
    """Right answers far past a low budget still differ in reward, so the group's
    advantages are not all 0 (a penalty whole at twice the budget scored them all alike)."""
    lengths = (1100, 3000, 6000, 8192)
    rollouts = [answer(n) for n in lengths]
    for rollout in rollouts:
        rollout.reward = score(rollout, correct=1.0, budget=512, max_tokens=8192).reward
    rewards = [rollout.reward for rollout in rollouts]
    assert rewards == sorted(rewards, reverse=True) and len(set(rewards)) == len(lengths)
    assert rewards[-1] == pytest.approx(0.5)
    advantages = AdvantageEstimator.Config(should_std_normalize=False).build()(
        RolloutGroup(group_id=0, rollouts=rollouts)
    )
    assert all(advantage != 0 for advantage in advantages)


def test_a_budget_at_or_past_max_tokens_is_never_penalized():
    assert score(answer(300), correct=1.0, budget=300).reward == 1.0
    assert score(answer(500), correct=1.0, budget=400).reward == 1.0  # past it, over turns


def test_reward_never_ranks_a_short_wrong_answer_above_a_right_one():
    lengths = [1, 100, 101, 199, 200, 300, 10_000]
    statuses = [RolloutStatus.COMPLETED, RolloutStatus.TRUNCATED_LENGTH]
    rubric = {"truncation_penalty": 0.4}
    right = min(
        score(answer(n, s), correct=1.0, **rubric).reward for n in lengths for s in statuses
    )
    wrong = max(
        score(answer(n, s), correct=0.0, **rubric).reward for n in lengths for s in statuses
    )
    assert right > wrong


@pytest.mark.parametrize(
    ("status", "rubric", "accuracy"),
    [
        (RolloutStatus.COMPLETED, {}, 1.0),
        # The rubric's truncation penalty is no part of being right.
        (RolloutStatus.TRUNCATED_LENGTH, {"truncation_penalty": 0.2}, 1.0),
        (RolloutStatus.ERROR, {"error_reward": 0.0}, 0.0),  # errored: not right
    ],
)
def test_reward_reports_length_and_accuracy_per_level(status, rubric, accuracy):
    rollout = answer(120, status)
    score(rollout, correct=1.0, level="medium", **rubric)
    metrics = rollout.turns[-1].metrics
    assert [metric.key for metric in metrics] == ["effort/medium/length", "effort/medium/accuracy"]
    assert m.MetricsProcessor._aggregate_metrics(metrics) == {
        "effort/medium/length/mean": 120.0,
        "effort/medium/accuracy/mean": accuracy,
    }


def test_reward_and_its_metrics_come_back_from_the_reward_process():
    """A task's own reward code is scored in a process of its own (rewards.py)."""
    contained = ContainedRubric.Config(
        rubric=EffortRubric.Config(reward_fns=[Correct.Config()], max_tokens=300),
        limits=RewardLimits(),
    ).build()
    rollout = answer(150)
    effort = EffortInput(sample={"correct": 1.0}, level="low", budget_tokens=100)
    try:
        output = asyncio.run(contained.score_group([rollout], effort))[0]
    finally:
        contained._process.close()
    assert output.reward == pytest.approx(0.875)
    assert [metric.key for metric in rollout.turns[-1].metrics] == [
        "effort/low/length",
        "effort/low/accuracy",
    ]


@pytest.mark.parametrize(
    "rubric",
    [
        {"length_penalty": -0.1},
        {"length_penalty": 1.0},
        {"length_penalty": 2.0},
        {"length_penalty": 0.5, "truncation_penalty": 0.5},
    ],
)
def test_length_penalty_that_could_rank_wrong_above_right_is_refused(rubric):
    with pytest.raises(ValueError, match="length_penalty"):
        EffortRubric.Config(reward_fns=[Correct.Config()], max_tokens=300, **rubric)


def test_a_task_with_more_than_one_reward_function_is_refused():
    """Right but unformatted would score below wrong but formatted and short."""
    with pytest.raises(ValueError, match="one right/wrong reward function, not 2"):
        EffortRubric.Config(reward_fns=[Correct.Config(), Formatted.Config()], max_tokens=300)


def test_max_tokens_follows_the_run_s_generator():
    rollouter = SimpleNamespace(
        worker=SimpleNamespace(
            rubric=EffortRubric.Config(reward_fns=[Correct.Config()], max_tokens=8192)
        )
    )
    follow_max_tokens(rollouter, 4096)
    assert rollouter.worker.rubric.max_tokens == 4096
    plain = SimpleNamespace(worker=SimpleNamespace(rubric=object()))
    follow_max_tokens(plain, 4096)  # any other rubric, or none, is left alone
    follow_max_tokens(None, 4096)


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


def test_levels_resume_through_the_training_loader():
    """The loader replays the samples handed out but not committed, levels included."""
    config = EffortDataset.Config(
        dataset=Counting.Config(), levels=["a", "b", "c"], budgets=[1, 2, 3], seed=3
    )
    loader = IterableRolloutDataLoader.Config(dataset=config).build()
    handed = [next(loader) for _ in range(5)]
    loader.commit([0, 1])
    state = loader.state_dict()
    ahead = [next(loader) for _ in range(6)]
    resumed = IterableRolloutDataLoader.Config(dataset=config).build()
    resumed.load_state_dict(state)
    assert [next(resumed) for _ in range(9)] == handed[2:] + ahead


def test_validation_asks_every_problem_at_every_level():
    config = EffortValidationDataset.Config(
        dataset=Counting.Config(), levels=["low", "high"], budgets=[10, 30]
    )
    inputs = list(itertools.islice(config.build(), 6))
    assert [(effort.sample, effort.level, effort.budget_tokens) for effort in inputs] == [
        (0, "low", 10),
        (0, "high", 30),
        (1, "low", 10),
        (1, "high", 30),
        (2, "low", 10),
        (2, "high", 30),
    ]


@pytest.mark.parametrize("config", [EffortDataset.Config, EffortValidationDataset.Config])
@pytest.mark.parametrize(
    ("levels", "budgets"),
    [(["low"], [10, 20]), ([], []), (["low", "low"], [10, 20]), (["low"], [0])],
)
def test_levels_without_one_good_budget_each_are_refused(config, levels, budgets):
    with pytest.raises(ValueError, match="effort"):
        config(dataset=Counting.Config(), levels=levels, budgets=budgets)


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
    env = EffortEnv.Config(env=Question.Config(content=[{"type": "image"}])).build(env_input=effort)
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
    assert isinstance(validation, EffortValidationDataset.Config)
    assert isinstance(validation.dataset, AIME2025Dataset.Config)
    levels = (["low", "medium", "high"], [512, 2048, 6144])
    assert (train.levels, train.budgets) == (validation.levels, validation.budgets) == levels
    # All 30 problems, each at the 3 levels.
    assert cfg.async_loop.validation.steps == 3 * plain.async_loop.validation.steps == 90
    assert isinstance(rollouter.worker.message_env.env, DapoMathEnv.Config)
    rubric = rollouter.worker.rubric
    assert isinstance(rubric, EffortRubric.Config)
    assert [type(fn) for fn in rubric.reward_fns] == [RewardMathVerify.Config]
    assert rubric.error_reward == 0.0
    # The top budget is below the longest response, so every level learns its length.
    assert rubric.max_tokens == cfg.generator.sampling.max_tokens > max(train.budgets)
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


@pytest.mark.parametrize(
    ("owner", "field", "value"),
    [
        ("rollouter.training_dataloader.dataset", "budgets", "0,0,0"),
        ("rollouter.worker.rubric", "length_penalty", "1.5"),
    ],
)
def test_a_bad_flag_is_refused_when_the_run_builds_it(owner, field, value):
    """Flags skip a config's own checks; building the dataset or rubric runs them."""
    pytest.importorskip("math_verify")
    from panoengine.train.rl import config_registry as reg

    cfg = reg.rl_solo_dapo_math_effort_qwen3_0_6b()
    cli.apply_flags(cfg, [(f"{owner}.{field}", value)])
    with pytest.raises(ValueError, match=field):
        operator.attrgetter(owner)(cfg).build()
