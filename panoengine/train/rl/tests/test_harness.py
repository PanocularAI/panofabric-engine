# Copyright (c) Panocular AI.
#
# verifiers_rollouter: the bring-your-own-harness rollouter. The episode itself
# needs a generator and is exercised on GPU (examples/rl_tool_agent).

import asyncio
import os
import sys
import textwrap
from types import SimpleNamespace

import pytest

pytest.importorskip("verifiers")

import verifiers.v1 as vf  # noqa: E402

from torchtitan.rl.rollout.types import Rollout, RolloutStatus  # noqa: E402
from verifiers.v1.errors import TaskError  # noqa: E402
from verifiers.v1.runtimes.backends.subprocess import SubprocessBackend  # noqa: E402

from panoengine.train.rl import harness as harness_mod  # noqa: E402
from panoengine.train.rl.harness import (  # noqa: E402
    ContainedVerifiersWorker,
    local_taskset_id,
    verifiers_rollouter,
)
from panoengine.train.rl.reward_process import RewardLimits  # noqa: E402
from panoengine.train.rl.rewards import REWARD_FAILURE, contain_rewards  # noqa: E402

_TASKSET = """
import verifiers.v1 as vf
from panoengine.train.rl.harness import AgentHarness

class LookupTask(vf.Task[vf.TaskData]):
    pass

class LookupConfig(vf.TasksetConfig):
    pass

class LookupTaskset(vf.Taskset[LookupTask, LookupConfig]):
    def load(self):
        return [LookupTask(vf.TaskData(idx=0, prompt="hi"), self.config.task)]

class LookupHarness(AgentHarness):
    pass

__all__ = {exports}
"""


def _module(tmp_path, monkeypatch, name, exports):
    (tmp_path / f"{name}.py").write_text(textwrap.dedent(_TASKSET.format(exports=exports)))
    monkeypatch.syspath_prepend(str(tmp_path))
    __import__(name)
    return sys.modules[name]


def test_rollouter_runs_the_tasksets_own_harness_locally(tmp_path, monkeypatch):
    mod = _module(tmp_path, monkeypatch, "pf_lookup_ok", '["LookupTaskset", "LookupHarness"]')
    cfg = verifiers_rollouter(mod.LookupConfig(), max_rollout_tokens=2048)
    env = cfg.worker.environment
    # Unset = the taskset module's own harness; the runtime is local, never
    # Verifiers' default cloud sandbox.
    assert env.agent.harness is None
    assert isinstance(env.agent.runtime, vf.SubprocessConfig)
    assert env.taskset.id == "pf_lookup_ok"
    assert cfg.training_dataloader.dataset.verifiers_taskset.id == "pf_lookup_ok"
    assert cfg.validation_dataset.shuffle is False
    assert cfg.worker.generation_server.max_rollout_tokens == 2048


def test_rollouter_refuses_a_taskset_without_a_harness(tmp_path, monkeypatch):
    # Verifiers would silently fall back to its bash harness: a shell for the model.
    mod = _module(tmp_path, monkeypatch, "pf_lookup_bare", '["LookupTaskset"]')
    with pytest.raises(ValueError, match="AgentHarness"):
        verifiers_rollouter(mod.LookupConfig(), max_rollout_tokens=2048)


def test_a_reexported_builtin_harness_is_not_the_tasksets_own(tmp_path, monkeypatch):
    # The null harness downloads its packages at run time; bash is a shell.
    mod = _module(tmp_path, monkeypatch, "pf_lookup_null", '["LookupTaskset", "NullHarness"]')
    from verifiers.v1.harnesses.null import NullHarness

    mod.NullHarness = NullHarness
    with pytest.raises(ValueError, match="AgentHarness"):
        local_taskset_id("pf_lookup_null")


_THREE = """
import verifiers.v1 as vf
from panoengine.train.rl.harness import AgentHarness

class ThreeConfig(vf.TasksetConfig):
    pass

class ThreeTaskset(vf.Taskset[vf.Task[vf.TaskData], ThreeConfig]):
    def load(self):
        return [vf.Task(vf.TaskData(prompt=f"task {i}")) for i in range(3)]

class ThreeHarness(AgentHarness):
    pass

__all__ = ["ThreeTaskset", "ThreeHarness"]
"""


def test_a_tasks_file_trains_on_only_the_tasks_it_names(tmp_path, monkeypatch):
    (tmp_path / "pf_three.py").write_text(textwrap.dedent(_THREE))
    monkeypatch.syspath_prepend(str(tmp_path))
    mod = __import__("pf_three")
    keys = [task.key for task in mod.ThreeTaskset(mod.ThreeConfig())]
    kept = tmp_path / "kept.jsonl"
    kept.write_text("".join(f'{{"task_key": "{k}", "solves": 1}}\n' for k in keys[1:]))
    cfg = verifiers_rollouter(mod.ThreeConfig(), max_rollout_tokens=2048, tasks_file=kept)
    dataset = cfg.training_dataloader.dataset.build()
    prompts = {next(dataset).verifiers_task_data["prompt"] for _ in range(6)}
    assert prompts == {"task 1", "task 2"}
    assert cfg.training_dataloader.dataset.to_dict()["tasks_file"] == str(kept)
    assert cfg.validation_dataset.build()  # validation keeps every task
    # A taskset that changed since the filter ran is refused, never trained on in part.
    kept.write_text(kept.read_text() + '{"task_key": "gone"}\n')
    with pytest.raises(ValueError, match="names 3 tasks, and the taskset .* has 2 of them"):
        cfg.training_dataloader.dataset.build()
    kept.write_text("")
    with pytest.raises(ValueError, match="names no task: the filter kept none"):
        cfg.training_dataloader.dataset.build()


_SCORED = """
import asyncio, os, sys
import verifiers.v1 as vf
from panoengine.train.rl.harness import AgentHarness

class Data(vf.TaskData):
    answer: str

class ScoredTask(vf.Task[Data]):
    @vf.reward(weight=2.0)
    async def right(self, task, trace) -> float:
        while trace.info["said"] == "loop":
            pass
        if trace.info["said"] == "raise":
            raise LookupError("no such judge")
        if trace.info["said"] == "wait":
            await asyncio.sleep(3)
        trace.info["pid"] = os.getpid()
        if trace.info["said"] == "drop":
            trace.drop("the reference is wrong")
        return float(trace.info["said"] == task.answer)

    @vf.reward
    async def runs(self, trace, runtime) -> dict:
        code = "import os; print(os.environ.get('PF_TEST_JOB_TOKEN'), os.getcwd())"
        result = await runtime.run([sys.executable, "-c", code], {})
        trace.info["program"] = result.stdout.split()
        return {"exit": result.exit_code}

    @vf.metric
    async def length(self, trace) -> float:
        return len(trace.info["said"])

class ScoredConfig(vf.TasksetConfig):
    pass

class ScoredTaskset(vf.Taskset[ScoredTask, ScoredConfig]):
    def load(self):
        return [ScoredTask(Data(idx=0, prompt="hi", answer="yes"), self.config.task)]

class ScoredHarness(AgentHarness):
    pass

__all__ = ["ScoredTaskset", "ScoredHarness"]
"""


def _worker(tmp_path, monkeypatch, name, **limits):
    """The rollout worker a run with this taskset gets."""
    (tmp_path / f"{name}.py").write_text(textwrap.dedent(_SCORED))
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setitem(os.environ, "PYTHONPATH", os.pathsep.join(p for p in sys.path if p))
    __import__(name)
    config = SimpleNamespace(
        rollouter=verifiers_rollouter(
            sys.modules[name].ScoredConfig(), max_rollout_tokens=2048),
        rewards=RewardLimits(**limits),
    )
    contain_rewards(config)
    assert type(config.rollouter.worker) is ContainedVerifiersWorker.Config
    return config.rollouter.worker.build()


async def _finished(worker, said, scoring_s=None, backend=None) -> vf.Trace:
    """A trace that Verifiers has scored: of an episode that ended with ``said``."""
    [task] = worker._verifiers_env.taskset.load()
    if scoring_s is not None:
        task = task.with_data(timeout=vf.TaskTimeout(scoring=scoring_s))
    agent = vf.AgentInfo(config=worker._config.environment.agent, name="agent")
    trace = vf.Trace(task=vf.TraceTask(type="t", data=task.data), agent=agent)
    trace.watch(lambda t: None)  # a live watcher: it can't leave this process
    trace.info["said"] = said
    backend = backend or SubprocessBackend(vf.SubprocessConfig())
    await backend.start()
    try:
        await task.score(trace, backend.bind(), object())
    except TaskError as error:
        trace.info["error"] = str(error)
    finally:
        await backend.stop()
    return trace


def test_a_taskset_s_rewards_run_in_a_reward_process(tmp_path, monkeypatch):
    monkeypatch.setenv("PF_TEST_JOB_TOKEN", "secret")
    worker = _worker(tmp_path, monkeypatch, "pf_scored", timeout_s=2.0)

    async def scenario():
        yes, looped, dropped, raised = await asyncio.gather(
            *(_finished(worker, said) for said in ("yes", "loop", "drop", "raise")))
        assert {k: r.value for k, r in yes.rewards.items()} == {"right": 2.0, "exit": 0.0}
        assert yes.metrics == {"length": 3.0} and yes.dropped is None
        assert yes.info["pid"] != os.getpid()
        token, workdir = yes.info["program"]
        assert token == "None" and "subprocess" in workdir
        assert dropped.dropped == "the reference is wrong"
        assert "2 s (rewards.timeout_s)" in looped.info["error"]
        assert "LookupError: no such judge" in raised.info["error"]

        rollouts = [
            Rollout(group_id=1, rollout_id=i, status=status, logs={"verifiers_trace_id": t.id})
            for i, (t, status) in enumerate(
                ((yes, RolloutStatus.COMPLETED), (looped, RolloutStatus.ERROR),
                 (raised, RolloutStatus.ERROR)))
        ]
        group = await worker.make_scored_group(rollouts=rollouts, sample=None, group_id=1)
        assert [REWARD_FAILURE in r.logs for r in group.rollouts] == [False, True, True]
        # A limit that the task sets replaces ours, longer or shorter.
        assert "error" not in (await _finished(worker, "wait", scoring_s=20.0)).info
        short = await _finished(worker, "wait", scoring_s=1.0)
        assert "1 s (the task's own scoring limit)" in short.info["error"]

    try:
        asyncio.run(scenario())
    finally:
        worker._process.close()


def test_rewards_that_need_the_rollout_worker_run_there(tmp_path, monkeypatch, caplog):
    """The runtime of a sandbox can't leave this process: as before, and the log says so."""
    monkeypatch.setenv("PF_TEST_JOB_TOKEN", "secret")

    class Sandbox(SubprocessBackend):
        """Any runtime but the local folder."""

    monkeypatch.setattr(harness_mod, "SubprocessBackend", type("Other", (), {}))
    worker = _worker(tmp_path, monkeypatch, "pf_scored_sandbox")

    async def scenario():
        return [await _finished(worker, "yes", backend=Sandbox(vf.SubprocessConfig()))
                for _ in range(2)]

    try:
        for trace in asyncio.run(scenario()):
            assert trace.rewards["right"].value == 2.0 and trace.info["pid"] == os.getpid()
    finally:
        worker._process.close()
    warnings = [r.getMessage() for r in caplog.records if "without limits" in r.getMessage()]
    assert len(warnings) == 1 and "ScoredTask.runs takes the episode's runtime" in warnings[0]
