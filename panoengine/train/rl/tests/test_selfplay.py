"""Proposer-solver self-play: the checker never takes the proposer's word for an answer,
each role is rewarded and normalized on its own, a set without spread is not trained on,
and the window line reports each role."""

import asyncio
import dataclasses
import json
import logging
import statistics
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
from torchtitan.rl.observability import metrics as m
from torchtitan.rl.rollout.types import Rollout, RolloutStatus, RolloutTurn, RolloutTurnID
from torchtitan.rl.trainer.training_sample_builder import TrainingSampleBuilder

from panoengine.train.rl import config_registry
from panoengine.train.rl.controller import RLControllerMixin
from panoengine.train.rl.selfplay import (
    ArithmeticChecker,
    HeldOutArithmetic,
    Problem,
    SelfPlayWorker,
    final_answer,
    learnability,
    selfplay_rollouter,
    value_of,
)
from panoengine.train.rl.tests.test_decentralized_rl import _LoopHost

CHECKER = ArithmeticChecker.Config().build()


@pytest.mark.parametrize(
    "reply, problem",
    [
        ("Problem: (17 * 23) - 45 = 346", Problem("(17 * 23) - 45", Fraction(346), Fraction(346))),
        # Work first, a chain of steps, bold, LaTeX operators, a fraction.
        (
            "Let me see.\n**Problem:** $7 \\div 2 + 1$ = 3.5 + 1 = \\frac{9}{2}.",
            Problem("7 / 2 + 1", Fraction(9, 2), Fraction(9, 2)),
        ),
        ("Problem: -3 × (2 − 5) = 9", Problem("-3 * (2 - 5)", Fraction(9), Fraction(9))),
        # The last line counts; it may start below its label.
        (
            "Problem: 1 + 1 = 3\nNo, wait:\nProblem:\n1 + 2 = 3",
            Problem("1 + 2", Fraction(3), Fraction(3)),
        ),
        # The checker works the value out: a wrong or missing claim is only noted.
        ("Problem: 17 * 23 = 392", Problem("17 * 23", Fraction(391), Fraction(392))),
        ("Problem: 17 * 23", Problem("17 * 23", Fraction(391))),
        ("Problem: 17 * 23 = ?\nAnswer: 391", Problem("17 * 23", Fraction(391))),
    ],
)
def test_the_checker_works_out_the_value_of_a_problem(reply, problem):
    assert CHECKER.problem(reply) == problem


@pytest.mark.parametrize(
    "reply",
    [
        "17 * 23 = 391",  # no problem
        "Problem: 2 ** 10 = 1024",  # not + - * /
        "Problem: __import__('os') = 0",
        "Problem: 5 / (3 - 3) = 0",  # a division by zero
        "Problem: 1234567 + 1 = 1234568",  # a number of 7 digits
        f"Problem: {' + '.join(['1'] * 70)} = 70",  # longer than 120 characters
        "Problem: 1e3 + 1 = 1001",
        "Problem: 8537492 / 217888 ≈ 38.95",
    ],
)
def test_the_checker_refuses_any_other_problem(reply):
    assert CHECKER.problem(reply) is None


@pytest.mark.parametrize(
    "reply, answer",
    [
        ("so it is 12.\nAnswer: 1,234", Fraction(1234)),
        ("Answer: 3\nwait, no.\nFinal answer: \\boxed{-7/3}", Fraction(-7, 3)),
        ("**Answer:** $\\dfrac{1881}{13}$.", Fraction(1881, 13)),
        ("Answer: 2.5", Fraction(5, 2)),
        ("Answer:\n42", Fraction(42)),
        ("Answer: 60/36 = 5/3", Fraction(5, 3)),
        ("so $$\\boxed{-7465}$$", Fraction(-7465)),  # no Answer line: the last box
        ("\\boxed{3}\nAnswer: 4", Fraction(4)),
        ("Answer: - 7 / 3", Fraction(-7, 3)),
        ("Answer: 2 1/2", None),  # never 21/2
        ("Answer: 5 6", None),  # never 56
        ("Answer: 1/0", None),
        ("Answer: 1e999999999", None),  # never computed: no huge numbers
        ("Answer: about 5", None),
        ("the answer is 5", None),
    ],
)
def test_final_answer(reply, answer):
    assert final_answer(reply) == answer


def test_value_of_is_exact():
    assert value_of("(17 * 23) - 45 / 6", 6) == Fraction(767, 2)
    assert value_of("12 * 12", 1) is None  # numbers of one digit only


def test_learnability_rewards_problems_solved_only_sometimes():
    assert [learnability(s) for s in (0.0, 0.25, 0.5, 1.0)] == [0.0, 0.75, 0.5, 0.0]


def test_the_held_out_problems_are_fixed_and_checked():
    first = [p for p, _ in zip(HeldOutArithmetic.Config().build(), range(64))]
    again = [p for p, _ in zip(HeldOutArithmetic.Config().build(), range(64))]
    assert first == again and len({p.expression for p in first}) > 60
    assert all(value_of(p.expression, 2) == p.answer for p in first)


# --- One group, with the generator played by a script -------------------------------

# The proposals, by rollout id, and how the solver answers each problem.
PROPOSALS = [
    "Problem: 2 ** 3 = 8",  # invalid: not + - * /
    "Problem: 1 + 1 = 2",  # always solved
    "Problem: 7 * 8 = 54",  # never solved; its claimed value is wrong
    "Problem: 12 * 12 = 144",  # solved half the time
]
SOLVER = {
    "1 + 1": lambda rid: "Answer: 2",
    "7 * 8": lambda rid: "Answer: 54",
    "12 * 12": lambda rid: "Answer: 144" if rid % 2 else "Answer: 124",
}


def _worker(script, *, solver_attempts=4) -> SelfPlayWorker:
    config = dataclasses.replace(selfplay_rollouter(256).worker, solver_attempts=solver_attempts)
    worker = config.build()
    worker.flush_process_metrics = lambda group_id: []

    def make_env_group(*, sample, group_size):
        async def close():
            pass

        return [SimpleNamespace(prompt=sample, close=close) for _ in range(group_size)]

    async def run_single_rollout(*, env, group_id, rollout_id, **kwargs):
        reply = script(env.prompt, rollout_id)
        if reply is None:  # the generator failed
            return Rollout(
                group_id=group_id, rollout_id=rollout_id, status=RolloutStatus.ERROR_INFRA
            )
        turn = RolloutTurn(
            rollout_id=RolloutTurnID(group_id, rollout_id, 0),
            prompt_prefix_len=0,
            prompt_delta_token_ids=np.array([1], dtype=np.int32),
            completion_token_ids=np.array([2], dtype=np.int32),
            completion_logprobs=np.array([0.0], dtype=np.float32),
            prompt_messages=[{"role": "user", "content": env.prompt}],
            completion_message={"role": "assistant", "content": reply},
        )
        return Rollout(
            group_id=group_id, rollout_id=rollout_id, turns=[turn], status=RolloutStatus.COMPLETED
        )

    worker.make_env_group = make_env_group
    worker._run_single_rollout = run_single_rollout
    return worker


def _expression(prompt: str) -> str:
    """The expression a solver's prompt asks for."""
    return prompt.removeprefix("Compute the exact value of ").split("\n")[0]


def _script(prompt, rollout_id):
    if prompt.startswith("Write one arithmetic problem about fractions:"):
        return PROPOSALS[rollout_id]
    return SOLVER[_expression(prompt)](rollout_id)


def _run(worker, sample, group_size):
    sampling = SimpleNamespace(seed=None)
    return asyncio.run(
        worker.run_group(
            generate_fn=None,
            release_session_fn=None,
            sample=sample,
            group_id=7,
            group_size=group_size,
            sampling=sampling,
        )
    )


def _by_problem(group):
    """The group's proposals, and its answers by the problem they answer."""
    proposers = [r for r in group.rollouts if r.rollout_id < 4]
    answers = {}
    for r in (r for r in group.rollouts[4:] if r.turns):
        prompt = r.turns[0].prompt_messages[0]["content"]
        answers.setdefault(
            prompt.split("\n")[0].removeprefix("Compute the exact value of "), []
        ).append(r)
    return proposers, answers


def test_each_role_is_rewarded_on_hand_made_episodes():
    group = _run(_worker(_script), "fractions", 4)
    proposers, answers = _by_problem(group)
    # Invalid, always solved, never solved: 0. Solved half the time: 1 - 0.5.
    assert [p.reward for p in proposers] == [0.0, 0.0, 0.0, 0.5]
    # The invalid problem is never asked; each valid one 4 times, ids after the proposals.
    assert sorted(answers) == ["1 + 1", "12 * 12", "7 * 8"]
    assert [r.rollout_id for r in group.rollouts] == list(range(4 + 3 * 4))
    assert [r.reward for r in answers["1 + 1"]] == [1.0] * 4
    assert [r.reward for r in answers["7 * 8"]] == [0.0] * 4
    assert [r.reward for r in answers["12 * 12"]] == [0.0, 1.0, 0.0, 1.0]


def test_each_role_s_advantages_are_its_own():
    group = _run(_worker(_script), "fractions", 4)
    proposers, answers = _by_problem(group)
    # Proposals against each other (rewards 0, 0, 0, 0.5), never against the answers'.
    proposals = [p.advantage for p in proposers]
    assert proposals == pytest.approx([-(3**-0.5)] * 3 + [3**0.5], abs=1e-4)
    # Answers against the other answers to the same problem only.
    solutions = [r.advantage for r in answers["12 * 12"]]
    assert solutions == pytest.approx([-1, 1, -1, 1], abs=1e-4)
    # Each set to unit spread, so the proposer's small rewards weigh as much as the solver's.
    for advantages in (proposals, solutions):
        assert statistics.pstdev(advantages) == pytest.approx(1, abs=1e-4)


def _trained(group) -> list[int]:
    """The ids of the rollouts of ``group`` the trainer trains on."""
    builder = TrainingSampleBuilder.Config().build()
    trained = []
    builder.rollout_to_training_samples = lambda r: trained.append(r.rollout_id) or []
    builder.build_from_group(rollout_group=group)
    return trained


def test_a_set_without_spread_is_not_trained_on():
    group = _run(_worker(_script), "fractions", 4)
    proposers, answers = _by_problem(group)
    # Answers to a problem always or never solved all score the same: no signal.
    flat = answers["1 + 1"] + answers["7 * 8"]
    assert {r.status for r in flat} == {RolloutStatus.DROPPED}
    assert _trained(group) == [r.rollout_id for r in proposers + answers["12 * 12"]]
    # Their rewards and metrics still count.
    assert [r.reward for r in flat] == [1.0] * 4 + [0.0] * 4
    assert all(r.turns[0].metrics for r in flat)


def test_a_group_without_any_spread_is_not_trained_on():
    def script(prompt, rollout_id):  # one invalid problem and three always solved
        if prompt.startswith("Write"):
            return ["Problem: 2 ** 3", "Problem: 1 + 1", "Problem: 2 + 2", "Problem: 3 + 3"][
                rollout_id
            ]
        return f"Answer: {value_of(_expression(prompt), 6)}"

    group = _run(_worker(script), "fractions", 4)
    assert len(group.rollouts) == 4 + 3 * 4
    assert {r.status for r in group.rollouts} == {RolloutStatus.DROPPED}
    assert _trained(group) == []


def test_each_role_has_its_own_metrics():
    group = _run(_worker(_script), "fractions", 4)
    metrics = m.MetricsProcessor._aggregate_metrics(
        metric for r in group.rollouts for turn in r.turns for metric in turn.metrics
    )
    assert metrics == pytest.approx(
        {
            "selfplay/proposer/reward/mean": 0.125,
            "selfplay/proposer/valid_rate/mean": 0.75,
            "selfplay/proposer/claim_matches/mean": 2 / 3,  # of the 3 valid problems
            "selfplay/solver/reward/mean": 0.5,  # 4 + 0 + 2 right of 12
        }
    )
    # The standard reward breakdown splits the roles too.
    proposers, _ = _by_problem(group)
    assert {key for r in group.rollouts for key in r.reward_breakdown} == {"learnability", "Solved"}
    assert all(set(p.reward_breakdown) == {"learnability"} for p in proposers)


def test_a_proposal_whose_answers_all_failed_is_not_trained_on():
    def script(prompt, rollout_id):
        if "1 + 1" in prompt and not prompt.startswith("Write"):
            return None
        return _script(prompt, rollout_id)

    group = _run(_worker(script), "fractions", 4)
    proposers, _ = _by_problem(group)
    assert proposers[1].status is RolloutStatus.DROPPED and proposers[1].reward is None
    # The rest (rewards 0, 0, 0.5) are normalized without it.
    rest = [proposers[i].advantage for i in (0, 2, 3)]
    assert rest == pytest.approx([-(2**-0.5), -(2**-0.5), 2**0.5], abs=1e-4)


def test_a_held_out_problem_is_only_solved():
    problem = Problem("12 * 12", Fraction(144))
    group = _run(_worker(_script), problem, 4)
    assert len(group.rollouts) == 4
    assert [r.reward for r in group.rollouts] == [0.0, 1.0, 0.0, 1.0]
    assert {metric.key for r in group.rollouts for metric in r.turns[0].metrics} == {
        "selfplay/solver/reward",
    }


def test_one_answer_per_problem_is_refused():
    with pytest.raises(ValueError, match="solver_attempts must be at least 2"):
        dataclasses.replace(selfplay_rollouter(256).worker, solver_attempts=1)


def test_the_presets():
    cfg = config_registry.rl_solo_selfplay_math_qwen3_0_6b()
    assert isinstance(cfg.rollouter.worker, SelfPlayWorker.Config)
    assert cfg.async_loop.validation.steps == 64
    worker = config_registry.rl_async_inference_worker_selfplay_math_qwen3_0_6b()
    assert isinstance(worker.rollouter.worker, SelfPlayWorker.Config)
    names = {n for n in dir(config_registry) if "_selfplay_math_" in n}
    assert len(names) == 7 * 3  # every strategy, every Qwen3 size


def test_the_topics_and_the_answers_per_problem_are_flags():
    from panoengine.train.cli import _build, apply_flags

    flags = [
        ("rollouter.training_dataloader.dataset.topics", "fractions,negative numbers"),
        ("rollouter.worker.solver_attempts", "4"),
    ]
    cfg, rest = _build(config_registry.__name__, "rl_solo_selfplay_math_qwen3_0_6b", flags)
    apply_flags(cfg, rest)
    assert cfg.rollouter.training_dataloader.dataset.topics == ["fractions", "negative numbers"]
    assert cfg.rollouter.worker.solver_attempts == 4


# --- The window's metrics line ------------------------------------------------------


class _SelfPlayLoopHost(_LoopHost):
    """_LoopHost whose windows train for real, on stubbed trainer calls, on one group a
    step whose rollouts carry per-role metrics."""

    _run_window = RLControllerMixin._run_window

    async def _collect_and_build(self, step):
        def rollout(reward, *metrics):
            turn = SimpleNamespace(
                metrics=[m.Metric(k, m.Mean(v)) for k, v in metrics], completion_token_ids=[]
            )
            return Rollout(
                group_id=step,
                rollout_id=0,
                turns=[turn],
                status=RolloutStatus.COMPLETED,
                reward=reward,
            )

        rollouts = [
            rollout(0.5, ("selfplay/proposer/reward", 0.5), ("selfplay/proposer/valid_rate", 1)),
            rollout(0.0, ("selfplay/proposer/reward", 0.0), ("selfplay/proposer/valid_rate", 0)),
            rollout(1.0, ("selfplay/solver/reward", 1), ("generator/queue_time_ms", 5)),
        ]
        packed = SimpleNamespace(min_policy_versions=[0])
        return packed, [SimpleNamespace(group_id=step, rollouts=rollouts)]

    async def _apply_training_batch(self, packed):
        return SimpleNamespace(policy_version=self._policy_version + 1), 0.1

    async def _refresh_generators(self, version):
        pass


def test_the_window_line_reports_each_role(caplog):
    host = _SelfPlayLoopHost(num_outer_steps=1, sync_every=2)
    with caplog.at_level(logging.INFO):
        asyncio.run(host.train())
    (window,) = [
        json.loads(r.getMessage().removeprefix("PFMETRICS "))
        for r in caplog.records
        if r.getMessage().startswith("PFMETRICS ")
    ]
    assert window["selfplay/proposer/reward/mean"] == 0.25
    assert window["selfplay/proposer/valid_rate/mean"] == 0.5
    assert window["selfplay/solver/reward/mean"] == 1.0
    assert not any(key.startswith("generator/") for key in window)
