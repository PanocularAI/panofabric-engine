# Copyright (c) Panocular AI.
#
# Proposer-solver self-play with one shared model: the rl_<strategy>_selfplay_math_*
# presets. examples/rl_selfplay_math/README.md shows a run.
#
# A training sample is a seed topic. For each one the model, prompted as the proposer,
# writes `group_size` arithmetic problems on it, each with the answer it worked out. The
# checker works out each problem's value itself, as Absolute Zero runs a proposed program
# to get its output: a problem it cannot read, too long, or with a division by zero, is
# invalid. The proposer's own answer only feeds a metric. The same model, prompted as the
# solver, then answers each valid problem `solver_attempts` times.
#
# Rewards:
#   solver    1 for the checker's answer, else 0.
#   proposer  0 for an invalid problem. For a valid one, 1 - s, where s is the share of
#             its answers that are right; 0 when every answer is right or none is. The
#             learnability reward of Absolute Zero (Zhao et al., 2025): the proposer
#             gains most from problems the solver gets right only sometimes.
#
# Credit per role: the proposals of one topic are compared with each other, and the
# answers to one problem with each other, each set scaled to unit spread. One role's
# rewards never reach the other role's advantages. A set whose rewards all match teaches
# nothing, so it is not trained on (its metrics still count).
#
# A validation sample is a fixed problem (HeldOutArithmetic), which the model only
# solves, so the validation reward is the solver's accuracy on problems it never trained
# on.

from __future__ import annotations

import ast
import asyncio
import operator
import random
import re
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from fractions import Fraction

from renderers import Message
from torchtitan.config import Configurable
from torchtitan.rl.observability import metrics as m
from torchtitan.rl.rollout.advantage import AdvantageEstimator
from torchtitan.rl.rollout.data import IterableRolloutDataLoader, RLDataset
from torchtitan.rl.rollout.message_env import (
    MessageEnv,
    MessageEnvInitOutput,
    MessageEnvStepOutput,
)
from torchtitan.rl.rollout.rollouter import MessageEnvRolloutWorker, Rollouter
from torchtitan.rl.rollout.rubric import RewardFn, Rubric
from torchtitan.rl.rollout.token_env import TokenEnv
from torchtitan.rl.rollout.types import Rollout, RolloutGroup, RolloutStatus

#: The start of every per-role metric's name. The window's metrics line carries them
#: (controller.WINDOW_METRICS).
SELFPLAY_METRICS = "selfplay/"

#: What the proposer writes about, one topic per group.
DEFAULT_TOPICS = (
    "adding and subtracting three-digit numbers",
    "multiplying two-digit numbers",
    "the order of operations",
    "negative numbers",
    "fractions",
    "dividing whole numbers",
    "nested parentheses",
    "expressions with four or more numbers",
)

# What follows "Problem:" or "Answer:" at the start of a line (bold or not): the rest of
# that line, or the next line with text when that is empty.
_PROBLEM = re.compile(r"^\W*problem\W*:\s*(.*)$", re.IGNORECASE | re.MULTILINE)
_ANSWER = re.compile(r"^\W*(?:final\s+)?answer\W*:\s*(.*)$", re.IGNORECASE | re.MULTILINE)
_BOXED = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}")
# A whole number, a decimal or a fraction. Bounded, so no answer is a huge number.
_NUMBER = re.compile(r"-?\d{1,30}(?:\.\d{1,30}|/\d{1,30})?")
_EXPRESSION = re.compile(r"[\d\s+\-*/()]+")
# Other ways to write an operator, and the one the checker reads.
_SYMBOLS = {"\\times": "*", "\\cdot": "*", "\\div": "/", "×": "*", "÷": "/", "−": "-"}
_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def value_of(expression: str, max_digits: int) -> Fraction | None:
    """The exact value of ``expression``: whole numbers of at most ``max_digits`` digits,
    ``+ - * /`` and parentheses. None for anything else, and for a division by zero.

    Example: value_of("(17 * 23) - 45 / 6", 6) == Fraction(767, 2)"""
    if not _EXPRESSION.fullmatch(expression):
        return None
    try:
        return _value(ast.parse(expression.strip(), mode="eval").body, 10**max_digits)
    except (SyntaxError, ValueError, ZeroDivisionError):
        return None


def _value(node: ast.expr, limit: int) -> Fraction:
    if isinstance(node, ast.Constant) and type(node.value) is int and node.value < limit:
        return Fraction(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_value(node.operand, limit)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_value(node.left, limit), _value(node.right, limit))
    raise ValueError(f"not whole-number arithmetic: {ast.dump(node)}")


def number_of(text: str) -> Fraction | None:
    """The number ``text`` is: a whole number, a decimal or a fraction (``-7/3``, also
    in LaTeX), or None.

    Example: number_of(" **$\\frac{7}{3}$**.") == Fraction(7, 3)"""
    # "- 7 / 3" is -7/3, but "2 1/2" and "5 6" are no number.
    text = re.sub(r"-\s+", "-", re.sub(r"\s*/\s*", "/", text))
    text = text.strip(" $`*").rstrip(".").strip(" $`*")
    text = re.sub(r"^\\boxed\{(.*)\}$", r"\1", text)
    text = re.sub(r"^(-?)\\d?frac\{(\d+)\}\{(\d+)\}$", r"\1\2/\3", text)
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)  # 1,234
    if not _NUMBER.fullmatch(text):
        return None
    try:
        return Fraction(text)
    except ZeroDivisionError:  # 1/0
        return None


def final_answer(reply: str) -> Fraction | None:
    """The number the reply ends on: the last ``Answer:`` line's (after its last ``=``),
    else the last ``\\boxed{}``'s. None if that is not a number.

    Example: final_answer("Answer: 60/36 = 5/3") == Fraction(5, 3)"""
    lines = _ANSWER.findall(reply) or _BOXED.findall(reply)
    return number_of(lines[-1].split("=")[-1]) if lines else None


def reply_of(rollout: Rollout) -> str:
    """The text of the rollout's last reply; empty when it has none."""
    message = rollout.turns[-1].completion_message if rollout.turns else None
    content = message.get("content") if message else None
    return content if isinstance(content, str) else ""


@dataclass(frozen=True, slots=True)
class Problem:
    """A checked problem: the expression the solver is shown, and its value as the checker
    worked it out (never the proposer's word for it). ``claimed`` is the value the
    proposer gave, None if it gave none; it only feeds a metric."""

    expression: str
    answer: Fraction
    claimed: Fraction | None = None

    def prompt(self) -> str:
        """What the solver is asked."""
        return (
            f"Compute the exact value of {self.expression}\n"
            "Give it as a whole number or a fraction (numerator/denominator), on the last "
            'line of your reply, after "Answer:".'
        )

    def solved(self, reply: str) -> bool:
        """Whether ``reply`` ends on the right answer."""
        return final_answer(reply) == self.answer


class ArithmeticChecker(Configurable):
    """Asks the proposer for an arithmetic problem, and checks the one it writes."""

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        max_chars: int = 120
        """The longest expression a valid problem has."""

        max_digits: int = 6
        """The most digits of any number in a valid problem."""

    def __init__(self, config: Config) -> None:
        self._config = config

    def prompt(self, topic: str) -> str:
        """What the proposer is asked, for one seed topic."""
        return (
            f"Write one arithmetic problem about {topic}: a single expression of whole "
            f"numbers (at most {self._config.max_digits} digits each), +, -, *, / and "
            "parentheses. Make it hard enough that it is solved only some of the time. You "
            "may work out its value first. End your reply with one line that starts with "
            '"Problem:", then the expression, an equals sign and its exact value (a whole '
            "number or a fraction). The problem counts even if your value is wrong: the "
            "exact value is worked out for you."
        )

    def problem(self, reply: str) -> Problem | None:
        """The problem on a proposer's last ``Problem:`` line, if it is valid: an expression
        the checker can work out (no division by zero), no longer than ``max_chars``. What
        follows its last ``=`` is the proposer's claimed value. None for any other reply.

        Example: problem("Problem: 98 * 57 + 13 = 5586 + 13 = 5599") is
        Problem("98 * 57 + 13", Fraction(5599), claimed=Fraction(5599))"""
        found = _PROBLEM.findall(reply)
        if not found:
            return None
        expression, *rest = found[-1].split("=")  # in a = b = c, a is the problem
        expression = expression.strip(" $`*")
        for symbol, plain in _SYMBOLS.items():
            expression = expression.replace(symbol, plain)
        expression = " ".join(expression.split())
        if len(expression) > self._config.max_chars:
            return None
        value = value_of(expression, self._config.max_digits)
        if value is None:
            return None
        return Problem(expression, value, number_of(rest[-1]) if rest else None)


def learnability(solve_rate: float) -> float:
    """The proposer's reward for a valid problem whose answers are right ``solve_rate``
    of the time: 1 - solve_rate, and 0 for a problem always or never solved."""
    return 1.0 - solve_rate if 0.0 < solve_rate < 1.0 else 0.0


def _note(rollout: Rollout, role: str, **values: float) -> None:
    """Add a per-role metric (a mean over rollouts) to the rollout's last turn."""
    if rollout.turns:
        rollout.turns[-1].metrics.extend(
            m.Metric(f"{SELFPLAY_METRICS}{role}/{name}", m.Mean(value))
            for name, value in values.items()
        )


def _drop_without_spread(rollouts: list[Rollout], role: str) -> None:
    """Drop one role's set of scored rollouts when their rewards all match: their
    advantages are all 0, so they would only add tokens to the loss's count. The trainer
    drops such a group itself, but a self-play group holds every set of both roles, and
    it judges them together. Their metrics still count."""
    scored = [r for r in rollouts if r.reward is not None and r.status.is_trainable()]
    if len({r.reward for r in scored}) == 1:
        for rollout in scored:
            rollout.status = RolloutStatus.DROPPED
            rollout.logs["dropped"] = f"every {role} reward in its set is the same"


class Solved(RewardFn):
    """The solver's reward: 1 for an answer that is the problem's, else 0."""

    @dataclass(kw_only=True, slots=True)
    class Config(RewardFn.Config):
        pass

    async def __call__(self, rollout: Rollout, env_input: Problem) -> float:
        return float(env_input.solved(reply_of(rollout)))


class PromptEnv(MessageEnv):
    """One turn: the prompt it is built with, and the model's reply ends the episode."""

    @dataclass(kw_only=True, slots=True)
    class Config(MessageEnv.Config):
        pass

    def __init__(self, config: Config, *, env_input: str) -> None:
        del config
        self._prompt = env_input

    async def init(self) -> MessageEnvInitOutput:
        return MessageEnvInitOutput(
            init_prompt_messages=[{"role": "user", "content": self._prompt}]
        )

    async def step(self, completion_message: Message) -> MessageEnvStepOutput:
        del completion_message
        return MessageEnvStepOutput(done=True)


class SeedTopics(RLDataset):
    """The training samples: seed topics, drawn at random without end."""

    @dataclass(kw_only=True, slots=True)
    class Config(RLDataset.Config):
        topics: list[str] = field(default_factory=lambda: list(DEFAULT_TOPICS))
        """What the proposer writes problems about."""

        seed: int = 42

        def __post_init__(self) -> None:
            if not self.topics:
                raise ValueError("topics must name at least one topic")

    def __init__(self, config: Config) -> None:
        self._topics = list(config.topics)
        self._rng = random.Random(config.seed)

    def __iter__(self) -> Iterator[str]:
        return self

    def __next__(self) -> str:
        return self._rng.choice(self._topics)

    def state_dict(self) -> dict:
        return {"rng_state": self._rng.getstate()}

    def load_state_dict(self, state_dict: dict) -> None:
        self._rng.setstate(state_dict["rng_state"])


class HeldOutArithmetic(RLDataset):
    """The validation samples: fixed problems of three two-digit numbers, the same for
    the same seed, e.g. ``(47 * 18) - 23``. The model never trains on them."""

    @dataclass(kw_only=True, slots=True)
    class Config(RLDataset.Config):
        seed: int = 99

    def __init__(self, config: Config) -> None:
        self._seed = config.seed

    def __iter__(self) -> Iterator[Problem]:
        rng = random.Random(self._seed)
        while True:
            a, b, c = (rng.randint(2, 99) for _ in range(3))
            x, y = rng.choice("+-*/"), rng.choice("+-*/")
            forms = (f"({a} {x} {b}) {y} {c}", f"{a} {x} ({b} {y} {c})", f"{a} {x} {b} {y} {c}")
            expression = rng.choice(forms)
            value = value_of(expression, 2)
            if value is not None:  # None: a division by zero
                yield Problem(expression, value)


class SelfPlayWorker(MessageEnvRolloutWorker):
    """Runs one group of proposer-solver self-play for a seed topic (text; the top of this
    file says how), or solves one held-out problem (anything else: a Problem, or an object
    with its ``prompt()`` and ``solved(reply)``). ``message_env`` is a PromptEnv; the rubric
    scores the solver's answers, with the problem as their sample."""

    @dataclass(kw_only=True, slots=True)
    class Config(MessageEnvRolloutWorker.Config):
        checker: ArithmeticChecker.Config = field(default_factory=ArithmeticChecker.Config)
        """Asks for problems and checks them."""

        solver_attempts: int = 8
        """Answers to each valid problem: its solve rate is the share of them that is right."""

        def __post_init__(self) -> None:
            if self.solver_attempts < 2:
                raise ValueError(
                    f"solver_attempts must be at least 2, got {self.solver_attempts}: with "
                    "one answer every problem is always or never solved, and the proposer "
                    "learns nothing"
                )

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self._checker: ArithmeticChecker = config.checker.build()
        self._solver_attempts = config.solver_attempts

    async def run_group(
        self, *, generate_fn, release_session_fn, sample, group_id, group_size, sampling
    ) -> RolloutGroup:
        async def run(prompt: str, count: int, first_id: int) -> list[Rollout]:
            """``count`` replies to one prompt, with rollout ids from ``first_id``."""
            envs = self.make_env_group(sample=prompt, group_size=count)
            try:
                return list(
                    await asyncio.gather(
                        *(
                            self._run_single_rollout(
                                generate_fn=generate_fn,
                                release_session_fn=release_session_fn,
                                env=env,
                                sampling=(
                                    sampling
                                    if sampling.seed is None
                                    else replace(sampling, seed=sampling.seed + rollout_id)
                                ),
                                group_id=group_id,
                                rollout_id=rollout_id,
                            )
                            for rollout_id, env in enumerate(envs, first_id)
                        )
                    )
                )
            finally:
                await asyncio.gather(*(env.close() for env in envs), return_exceptions=True)

        if isinstance(sample, str):  # a seed topic
            rollouts = await self._self_play(run, sample, group_id, group_size)
        else:  # a held-out problem: only solved
            rollouts = await run(sample.prompt(), group_size, 0)
            await self._score_solvers(rollouts, sample, group_id)
        group = RolloutGroup(group_id=group_id, rollouts=rollouts)
        group.metrics += self.flush_process_metrics(group_id)
        return group

    async def _self_play(self, run, topic: str, group_id: int, group_size: int) -> list[Rollout]:
        proposers = await run(self._checker.prompt(topic), group_size, 0)
        problems = [
            self._checker.problem(reply_of(p)) if p.status.is_trainable() else None
            for p in proposers
        ]
        valid = [i for i, problem in enumerate(problems) if problem is not None]
        k = self._solver_attempts
        answers = await asyncio.gather(
            *(run(problems[i].prompt(), k, group_size + n * k) for n, i in enumerate(valid))
        )
        solve_rates: dict[int, float | None] = {}
        for i, solvers in zip(valid, answers, strict=True):
            solve_rates[i] = await self._score_solvers(solvers, problems[i], group_id)
            _drop_without_spread(solvers, "solver")
        self._score_proposers(proposers, problems, solve_rates, group_id)
        _drop_without_spread(proposers, "proposer")
        return proposers + [solver for solvers in answers for solver in solvers]

    async def _score_solvers(
        self, solvers: list[Rollout], problem: Problem, group_id: int
    ) -> float | None:
        """Score the answers to one problem with the rubric, their advantages against each
        other. Returns their solve rate, or None when none of them was scored."""
        await self.make_scored_group(rollouts=solvers, sample=problem, group_id=group_id)
        solved = []
        for solver in solvers:
            if solver.reward is not None:
                solved.append(float(problem.solved(reply_of(solver))))
                _note(solver, "solver", reward=solver.reward)
        return sum(solved) / len(solved) if solved else None

    def _score_proposers(
        self,
        proposers: list[Rollout],
        problems: list[Problem | None],
        solve_rates: dict[int, float | None],
        group_id: int,
    ) -> None:
        """Reward the proposals of one topic and set their advantages against each other.
        ``solve_rates`` has the solve rate of each valid problem, by its proposal's index."""
        scored = []
        for i, (proposer, problem) in enumerate(zip(proposers, problems, strict=True)):
            if not proposer.status.is_trainable():
                continue
            if problem is None:
                reward = 0.0
            elif solve_rates[i] is None:
                # Not one answer to it was scored (the generator failed them): nothing
                # says how hard the problem is, so the proposal is not trained on.
                proposer.status = RolloutStatus.DROPPED
                proposer.logs["dropped"] = "no answer to its problem was scored"
                continue
            else:
                reward = learnability(solve_rates[i])
            proposer.reward = reward
            proposer.reward_breakdown = {"learnability": reward}
            _note(proposer, "proposer", reward=reward, valid_rate=float(problem is not None))
            if problem is not None:  # the share of valid problems whose claimed value is right
                _note(proposer, "proposer", claim_matches=float(problem.claimed == problem.answer))
            scored.append(proposer)
        if scored:
            advantages = self.advantage_estimator(RolloutGroup(group_id=group_id, rollouts=scored))
            for proposer, advantage in zip(scored, advantages, strict=True):
                proposer.advantage = advantage


def selfplay_rollouter(max_rollout_tokens: int) -> Rollouter.Config:
    """The selfplay_math task: seed topics to train on, fixed problems to validate on, and
    single-turn replies within ``max_rollout_tokens`` (prompt and reply together)."""
    return Rollouter.Config(
        training_dataloader=IterableRolloutDataLoader.Config(dataset=SeedTopics.Config()),
        validation_dataset=HeldOutArithmetic.Config(),
        worker=SelfPlayWorker.Config(
            rubric=Rubric.Config(reward_fns=[Solved.Config()], error_reward=0.0),
            message_env=PromptEnv.Config(),
            token_env=TokenEnv.Config(max_rollout_tokens=max_rollout_tokens, max_num_turns=1),
            # Each set to unit spread: the proposer's rewards (1 - s, often near 0) spread
            # far less than the solver's (0 or 1), so centering alone gives it far less weight.
            advantage=AdvantageEstimator.Config(should_std_normalize=True),
        ),
    )
