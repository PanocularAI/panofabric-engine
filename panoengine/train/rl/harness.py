# Copyright (c) Panocular AI.
#
# Bring-your-own agent harness for kind: rl, on torchtitan's Verifiers bridge
# (torchtitan/rl/examples/verifiers).
#
# The default rollout path drives a TitanRL MessageEnv one turn at a time. Here
# YOUR agent loop runs the episode instead: it talks to the live policy through
# an ordinary OpenAI client, calls its tools, and keeps going until it is done.
# Verifiers' interception server sits behind that client, records every turn
# token-exact, and hands the finished trace back to the trainer -- so an
# existing OpenAI-client harness plugs in unchanged, pointed at a different
# base URL. Tool calls in the replies are parsed by the run's renderer
# (Qwen3.5's XML format via the qwen3_5 presets), not by a vLLM parser.
#
# What a user writes (a workspace code overlay, models/<pkg>/):
#   - one module exporting, via __all__, a vf.Taskset (the tasks, with
#     @vf.reward methods scoring each finished trace) AND an AgentHarness
#     subclass (the agent loop). Verifiers loads a taskset module's own harness
#     by default, which is what lets both cross into its env-server process.
#   - config_registry.py: an rl_* preset that takes one of the engine's presets
#     and swaps in ``verifiers_rollouter(MyTasksetConfig(), ...)``.
# examples/rl_tool_agent is a complete one.

from __future__ import annotations

import asyncio
import ctypes
import importlib
import inspect
import json
import logging
import sys
import threading
import time
from collections.abc import Callable, Coroutine
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path
from types import FrameType
from typing import Any

import grain.python as grain
import verifiers.v1 as vf
from torchtitan.rl.examples.verifiers.data import VerifiersTaskDataset, VerifiersTaskSample
from torchtitan.rl.examples.verifiers.generation_server import GenerationServer
from torchtitan.rl.examples.verifiers.rollouter import (
    RewardFromVerifiers,
    VerifiersRolloutWorker,
)
from torchtitan.rl.examples.verifiers.worker_setup import register_local_taskset_alias
from torchtitan.rl.rollout.data import IterableRolloutDataLoader
from torchtitan.rl.rollout.rollouter import Rollouter
from torchtitan.rl.rollout.rubric import Rubric
from verifiers.v1.dialects.chat import message_to_wire
from verifiers.v1.errors import TaskError
from verifiers.v1.runtimes.backends.subprocess import SubprocessBackend
from verifiers.v1.runtimes.runtime import Runtime
from verifiers.v1.trace import Reward, Usage
from verifiers.v1.utils.loaders import load_taskset

from panoengine.train.rl.reward_process import RewardFailure, RewardLimits, RewardProcess
from panoengine.train.rl.rewards import changed, entries, note_failure

logger = logging.getLogger(__name__)


#: Seconds an episode's agent loop may run when neither the task nor the run sets a limit.
EPISODE_TIMEOUT_S = 1800.0
#: Seconds agent code may hold its event loop without awaiting before it gets an exception
#: (see _AgentLoop).
BLOCKED_S = 60.0
_TICK_S = 1.0


class AgentHarness(vf.Harness[vf.HarnessConfig]):
    """A Verifiers harness that runs your agent loop in-process.

    Implement ``run_agent``. Make EVERY model call through the ``client`` it is
    given: that client's base URL is the interception server, and a call that
    bypasses it is invisible to training. Stash whatever your rewards need
    (tool results, failed calls) in ``trace.info``; the taskset's ``@vf.reward``
    methods read it from the same trace. An exception fails the rollout, which
    then scores the rubric's ``error_reward``.

    Run a command the model asked for through the episode's ``runtime``: give
    ``run_agent`` a ``runtime`` parameter to get it. An agent run puts each such
    command in a box of its own (box.py); a command started any other way runs
    as the job's user, with its files, secrets and network.

    The loop runs on an event loop of its own, in a thread of its own, shared by
    the worker's episodes. An episode fails after ``EPISODE_TIMEOUT_S`` when
    neither the task (``TaskData.timeout.agent``) nor the run sets a limit, and
    when its code holds that loop for ``BLOCKED_S`` without awaiting (_AgentLoop).
    """

    APPENDS_SYSTEM_PROMPT = True
    EXECUTES_CODE = False   # Verifiers' own programs don't run; the loop is here
    NEEDS_CONTAINER = False

    async def run_agent(
        self,
        client: Any,
        model: str,
        messages: list[dict],
        data: vf.TaskData,
        trace: vf.Trace,
    ) -> None:
        """Run one episode. ``client`` is an ``openai.AsyncOpenAI``; ``messages``
        is the task's opening conversation in OpenAI wire format. Declare a
        ``runtime`` keyword parameter to also get the episode's runtime."""
        raise NotImplementedError

    async def launch(self, ctx, trace, runtime, endpoint, secret, mcp_urls, data):
        from openai import AsyncOpenAI

        system_prompt, prompt = self.resolve_prompt(data)
        messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
        if isinstance(prompt, str):
            messages.append({"role": "user", "content": prompt})
        elif prompt is not None:
            messages += [message_to_wire(m) for m in prompt]
        wanted = inspect.signature(self.run_agent).parameters
        extra = {"runtime": runtime} if "runtime" in wanted else {}

        async def episode() -> None:
            async with AsyncOpenAI(base_url=endpoint, api_key=secret) as client:
                await self.run_agent(client, ctx.model, messages, data, trace, **extra)

        # Verifiers keeps a limit the task or the run sets; this one is for the others.
        own_limit = trace.agent.config.timeout.rollout or data.timeout.agent
        await _AGENT_LOOP.run(
            episode, None if own_limit else EPISODE_TIMEOUT_S, who="the agent loop",
            limit="the engine's limit for an episode whose task sets no timeout.agent",
        )
        return vf.ProgramResult(exit_code=0, stdout="", stderr="")


class _AgentLoop:
    """The event loop the worker's agent code runs on, in a thread of its own: code that
    holds it without awaiting (time.sleep, a busy loop, a call without a timeout) stops
    the episodes on it, not the rollout worker. A callback that holds it for BLOCKED_S
    gets an exception, which fails its episode. A loop that the same callback still holds
    BLOCKED_S later (code blocked in C does not see the exception until it returns) is
    given up: its episodes fail, and the next ones run on a new loop.

    Code that holds the GIL in C (a slow regular expression) stops every thread of the
    worker, this watch too, until it returns; then it is not told apart from the next
    callback, which gets its full time."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._beat = 0.0
        # The callback that holds the loop (its frame), since when, and when it got the
        # exception.
        self._held: FrameType | None = None
        self._since = 0.0
        self._interrupted: float | None = None

    async def run(self, work: Callable[[], Coroutine], limit_s: float | None, *, who: str,
                  limit: str) -> None:
        """Run ``work()`` there; fail it after ``limit_s`` (None: no limit of ours).
        ``who`` and ``limit`` name the code and that limit in its errors."""

        async def guarded() -> None:
            try:
                await work()
            except _Held:
                if asyncio.get_running_loop() is self._loop:  # else nobody waits for it
                    raise vf.HarnessError(
                        f"{who} held its event loop for more than {BLOCKED_S:g} s without "
                        "awaiting (time.sleep, a busy loop or a call without a timeout)"
                    ) from None

        future, loop = self._submit(guarded())
        done = asyncio.wrap_future(future)
        deadline = None if limit_s is None else time.monotonic() + limit_s
        try:
            while not (await asyncio.wait({done}, timeout=_TICK_S))[0]:
                if self._given_up(loop):
                    raise vf.HarnessError(
                        "the event loop of the agent loops stayed held after the code holding "
                        f"it got an exception ({2 * BLOCKED_S:g} s in all), so the episodes on "
                        "it were stopped"
                    )
                if deadline is not None and time.monotonic() > deadline:
                    raise vf.HarnessError(f"{who} ran for more than {limit_s:g} s, {limit}")
            done.result()
        finally:
            future.cancel()  # its task on the agent loop, if it still runs

    def _submit(self, coro: Coroutine) -> tuple[Future, asyncio.AbstractEventLoop]:
        with self._lock:
            if self._loop is None:
                self._loop = asyncio.new_event_loop()
                self._beat = time.monotonic()
                self._thread = threading.Thread(
                    target=self._serve, args=(self._loop,), name="agent-loop", daemon=True
                )
                self._thread.start()
            return asyncio.run_coroutine_threadsafe(coro, self._loop), self._loop

    def _serve(self, loop: asyncio.AbstractEventLoop) -> None:
        asyncio.set_event_loop(loop)
        loop.call_soon(self._tick, loop)
        try:
            while True:
                try:
                    loop.run_forever()
                    return
                except _Held:
                    continue  # it landed in the loop's own code, between two callbacks
        finally:
            loop.close()

    def _tick(self, loop: asyncio.AbstractEventLoop) -> None:
        with self._lock:
            current = loop is self._loop
            if current:
                self._beat = time.monotonic()
        if not current and not asyncio.all_tasks(loop):  # given up, and its episodes ended
            loop.stop()
            return
        loop.call_later(_TICK_S, self._tick, loop)

    def _given_up(self, loop: asyncio.AbstractEventLoop) -> bool:
        """Whether ``loop`` was given up. Interrupts the callback that holds it for
        BLOCKED_S, and gives it up when that does not free it in BLOCKED_S more."""
        with self._lock:
            if loop is not self._loop:
                return True
            now = time.monotonic()
            # Which callback holds the loop, once it missed two beats.
            callback = None if now - self._beat < 2 * _TICK_S else _callback(self._thread)
            if callback is not self._held:  # another one, or none: its time starts now
                self._held, self._since, self._interrupted = callback, now, None
                return False
            if callback is None or now - self._since < BLOCKED_S:
                return False
            gave_up = self._interrupted is not None
            if not gave_up:
                self._interrupted = now
                _interrupt(self._thread, callback)
            elif now - self._interrupted < BLOCKED_S:
                return False
            else:
                self._loop = self._held = None
        if not gave_up:
            logger.warning(
                "code of an agent loop held its event loop for more than %g s; it gets an "
                "exception", BLOCKED_S,
            )
            return False
        logger.warning(
            "the agent loops' event loop stayed held: its episodes fail, and the next ones "
            "run on a new loop"
        )
        return True


class _Held(BaseException):
    """Raised in agent code that held its event loop for too long. Not an Exception, so
    that code which catches those (Verifiers' scoring, an agent's tool calls) lets it
    pass, as it does asyncio's CancelledError."""


_HANDLE_RUN = asyncio.events.Handle._run.__code__


def _interrupt(thread: threading.Thread, callback: FrameType) -> None:
    """Raise _Held in ``callback``, the code ``thread`` runs: at once in Python, once it
    returns from C. Taken back when the thread left that callback before it landed, as it
    would then land in other code."""
    ident = ctypes.c_ulong(thread.ident)
    ctypes.pythonapi.PyThreadState_SetAsyncExc(ident, ctypes.py_object(_Held))
    if _callback(thread) is not callback:
        ctypes.pythonapi.PyThreadState_SetAsyncExc(ident, None)


def _callback(thread: threading.Thread) -> FrameType | None:
    """The frame of the event loop callback that ``thread`` runs now (a task's step)."""
    frame = sys._current_frames().get(thread.ident)
    while frame is not None and frame.f_code is not _HANDLE_RUN:
        frame = frame.f_back
    return frame


_AGENT_LOOP = _AgentLoop()


class ContainedVerifiersWorker(VerifiersRolloutWorker):
    """A Verifiers rollout worker that scores each finished trace in a reward process:
    the task's ``@vf.reward`` and ``@vf.metric`` methods, its judges, and the programs
    they start through ``runtime``. The agent loop, its tools and the task's other hooks
    run in this process. So do the rewards of a task when one of them takes a ``runtime``
    that is not a local folder (a box too), or the ``deployment``: only this process has
    those. They run on the agent loop (_AgentLoop), with rewards.timeout_s.

    A reward can change the trace's rewards, metrics and ``info``, record judge usage and
    drop the trace; other changes stay in its process."""

    @dataclass(kw_only=True, slots=True)
    class Config(VerifiersRolloutWorker.Config):
        limits: RewardLimits = field(default_factory=RewardLimits)

    def __init__(self, config: Config) -> None:
        # A public environment's ChatHarness, under the plain id Verifiers imports it by.
        register_local_taskset_alias("panoengine.train.rl.chat_harness")
        super().__init__(config)
        task_type = self._verifiers_env.taskset.task_type()
        self._process = RewardProcess(config.limits, _TaskScorer, task_type)
        self._failures: dict[str, RewardFailure] = {}
        self._warned = False
        score_here = task_type.score

        async def score(task, trace, runtime=None, deployment=None) -> None:
            if not self._needs_this_process(task, runtime):
                return await self._score_trace(task, trace, runtime)
            # On the agent loop, which fails code that holds it, not on the worker's.
            own_limit = trace.agent.config.timeout.scoring or task.data.timeout.scoring
            try:
                await _AGENT_LOOP.run(
                    lambda: score_here(task, trace, runtime, deployment),
                    None if own_limit else config.limits.timeout_s,
                    who="the reward code", limit="rewards.timeout_s",
                )
            except vf.HarnessError as error:
                raise TaskError(f"scoring: {error}") from None

        # Verifiers calls the task's own score() deep inside an episode. Only this
        # process's class changes: the reward process scores with the original.
        task_type.score = score

    def _needs_this_process(self, task: vf.Task, runtime: Runtime | None) -> bool:
        local = runtime is None or isinstance(runtime.backend, SubprocessBackend)
        only_here = {"deployment"} if local else {"deployment", "runtime"}
        judges = (judge.score for judge in task.plugged_judges())
        for fn in (*task.hooks("metric"), *task.hooks("reward"), *judges):
            if only_here & inspect.signature(fn).parameters.keys():
                if not self._warned:
                    self._warned = True
                    logger.warning(
                        "%s.%s takes the episode's runtime or deployment, which only the "
                        "rollout worker has: this task's rewards run there, with time limits "
                        "but without the reward process's memory limit and walls",
                        type(task).__name__, fn.__name__,
                    )
                return True
        return False

    async def _score_trace(self, task: vf.Task, trace: vf.Trace, runtime: Runtime | None) -> None:
        if task.scoring_deferred or trace.is_format_violation:
            return
        limit = trace.agent.config.timeout.scoring or task.data.timeout.scoring
        # What watches the live trace belongs to this process.
        sent = trace.model_copy()
        sent._on_change = sent._replay_view = None
        sent._pending, sent._head_index = {}, {}
        place = None
        if runtime is not None and isinstance(runtime.backend, SubprocessBackend):
            backend = runtime.backend
            place = (backend.config, backend.name, str(backend.workdir), dict(runtime.env))
        try:
            scored = await self._process.call(task, sent, place, limit_s=limit)
        except RewardFailure as failure:
            self._failures[trace.id] = failure
            raise TaskError(f"scoring: {self._process.failure(failure)}") from None
        except asyncio.CancelledError:  # Verifiers' own clock for the same limit was first
            self._failures[trace.id] = RewardFailure("timeout", "the scoring limit was reached")
            raise
        trace.rewards = {
            name: reward and Reward(**reward) for name, reward in scored["rewards"].items()
        }
        trace.metrics = scored["metrics"]
        trace.info.update(scored["info"])
        trace.extra_usage += [Usage(**usage) for usage in scored["usage"]]
        if scored["dropped"] is not None:
            trace.drop(scored["dropped"])

    async def make_scored_group(self, *, rollouts, sample, group_id):
        for rollout in rollouts:
            failure = self._failures.pop(rollout.logs.get("verifiers_trace_id"), None)
            if failure is not None:
                note_failure(rollout, failure, self._process.failure(failure))
        return await super().make_scored_group(
            rollouts=rollouts, sample=sample, group_id=group_id
        )

    async def close(self) -> None:
        await super().close()
        self._process.close()


class _TaskScorer:
    """Scores traces with their task, in the reward process."""

    def __init__(self, task_type: type[vf.Task]) -> None:
        del task_type  # sent so that its module loads, or fails to, at the start

    async def __call__(self, task: vf.Task, trace: vf.Trace, place: tuple | None) -> dict:
        runtime = None
        if place is not None:
            config, name, workdir, env = place
            backend = SubprocessBackend(config, name)
            backend.workdir = Path(workdir)
            runtime = Runtime(backend, env=env)
        info, usage = entries(trace.info), len(trace.extra_usage)
        await task.score(trace, runtime)
        return {
            "rewards": {k: r and r.model_dump() for k, r in trace.rewards.items()},
            "metrics": trace.metrics,
            "info": changed(info, trace.info),
            "usage": [u.model_dump(mode="json") for u in trace.extra_usage[usage:]],
            "dropped": trace.dropped,
        }


class KeptTaskDataset(VerifiersTaskDataset):
    """The tasks of a Verifiers taskset that a task file names by ``task_key``, one JSON
    object a line: the ``kept.jsonl`` that ``python -m panoengine.eval.filter`` writes."""

    @dataclass(kw_only=True, slots=True)
    class Config(VerifiersTaskDataset.Config):
        tasks_file: str
        """The task file, on the machine that builds the dataset (e.g. in the overlay)."""

        def to_dict(self) -> dict[str, Any]:
            return {**VerifiersTaskDataset.Config.to_dict(self), "tasks_file": self.tasks_file}

    def __init__(self, config: Config) -> None:
        # Not super().__init__, which takes every task of the taskset.
        text = Path(config.tasks_file).read_text()
        keys = {json.loads(line)["task_key"] for line in text.splitlines() if line.strip()}
        if not keys:
            raise ValueError(
                f"{config.tasks_file} names no task: the filter kept none. Filter again "
                "with a higher --max-solve-rate or a lower --min-solves, or train on every "
                "task (no tasks_file)"
            )
        taskset = load_taskset(config.verifiers_taskset.model_copy(
            update={"id": register_local_taskset_alias(config.verifiers_taskset.id)}
        )).include(keys=sorted(keys))
        if config.shuffle:
            taskset = taskset.shuffle(config.seed)
        tasks = list(taskset)
        if len(tasks) != len(keys):
            raise ValueError(
                f"{config.tasks_file} names {len(keys)} tasks, and the taskset "
                f"{config.verifiers_taskset.id!r} has {len(tasks)} of them. A task's key "
                "covers all of the task, its system prompt too, and the filter scores the "
                "taskset with its default settings: train with the taskset config at its "
                "defaults, or make this run's settings the defaults, then filter again "
                "(python -m panoengine.eval.filter)"
            )
        samples = [
            VerifiersTaskSample(verifiers_task_data=task.data.model_dump(mode="json"))
            for task in tasks
        ]
        self._iterator = iter(grain.MapDataset.source(samples).repeat().to_iter_dataset())


def local_taskset_id(module_name: str) -> str:
    """The Verifiers taskset id of the taskset module ``module_name``.

    Verifiers resolves a taskset (and the harness it exports) by a plain module
    name; an overlay's ``models.<pkg>.<mod>`` is dotted, which its lookup
    rejects. torchtitan registers the alias here and again in each rollout
    worker process, which loads the environment.

    The module must also export its own Harness: Verifiers falls back to its
    built-in ``bash`` harness for a taskset that ships none, which hands the
    model a shell on the island -- never the intent here, so refuse instead.
    Re-exporting one of Verifiers' built-in harnesses is refused for the same
    reason (``null`` also downloads its packages at run time)."""
    module = importlib.import_module(module_name)
    exported = [getattr(module, name, None) for name in getattr(module, "__all__", ())]
    if not any(
        isinstance(o, type)
        and issubclass(o, vf.Harness)
        and not o.__module__.startswith("verifiers.")
        for o in exported
    ):
        raise ValueError(
            f"{module_name} must export its AgentHarness subclass in __all__ "
            "next to the Taskset (Verifiers would otherwise run its bash harness)"
        )
    return register_local_taskset_alias(module_name)


def _local(taskset: vf.TasksetConfig) -> vf.TasksetConfig:
    """``taskset`` with its id set to the importable alias of its module. One that
    names its id already is an installed package's, which Verifiers imports by it."""
    if taskset.id:
        return taskset
    return taskset.model_copy(
        update={"id": local_taskset_id(type(taskset).__module__)}
    )


def verifiers_rollouter(
    taskset: vf.TasksetConfig,
    *,
    max_rollout_tokens: int,
    validation_taskset: vf.TasksetConfig | None = None,
    max_turns: int | None = None,
    error_reward: float = 0.0,
    harness: vf.HarnessConfig | None = None,
    tasks_file: Path | str | None = None,
) -> Rollouter.Config:
    """A rollouter whose episodes run in your taskset's harness.

    ``taskset`` is your ``vf.TasksetConfig`` subclass instance; its module must
    export the Taskset and the AgentHarness (environment.py names an installed
    package's instead). ``max_rollout_tokens`` bounds a prompt (the whole
    conversation so far) -- keep it within the preset's
    ``seq_len``. ``validation_taskset`` defaults to ``taskset`` in fixed order;
    it must share the training taskset's task class and config, because each
    rollout worker loads one environment, built from ``taskset``. Episodes run
    concurrently inside the rollout worker processes. ``harness`` names the agent's
    harness by its Verifiers id; None is the one the taskset's module exports.
    ``tasks_file`` trains on only the tasks it names (see ``KeptTaskDataset``);
    validation keeps them all.
    """
    train = _local(taskset)
    validation = _local(validation_taskset or taskset)
    dataset = (
        VerifiersTaskDataset.Config(verifiers_taskset=train, seed=42)
        if tasks_file is None
        else KeptTaskDataset.Config(verifiers_taskset=train, seed=42, tasks_file=str(tasks_file))
    )
    return Rollouter.Config(
        training_dataloader=IterableRolloutDataLoader.Config(dataset=dataset),
        validation_dataset=VerifiersTaskDataset.Config(
            verifiers_taskset=validation, seed=99, shuffle=False
        ),
        worker=VerifiersRolloutWorker.Config(
            rubric=Rubric.Config(
                reward_fns=[RewardFromVerifiers.Config(weight=1.0)],
                error_reward=error_reward,
            ),
            environment=vf.SingleAgentEnvConfig(
                taskset=train,
                agent=vf.AgentConfig(
                    # The harness runs in-process, but every episode still gets
                    # a runtime; the default (Prime) would provision a cloud box.
                    # A run's load swaps this for boxes (sandbox.box_commands).
                    runtime=vf.SubprocessConfig(),
                    max_turns=max_turns,
                    # None = the taskset module's own harness.
                    harness=harness,
                ),
            ),
            generation_server=GenerationServer.Config(
                max_rollout_tokens=max_rollout_tokens
            ),
        ),
    )
