"""A run's own reward code runs in a process of its own: what it does wrong costs one
rollout its reward, not the run; what it did right before still works."""

import asyncio
import json
import os
import re
import resource
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from torchtitan.rl.examples.alphabet_sort.rubric import RewardAlphabetSort
from torchtitan.rl.observability import metrics as m
from torchtitan.rl.rollout.advantage import AdvantageEstimator
from torchtitan.rl.rollout.rollouter import MessageEnvRolloutWorker
from torchtitan.rl.rollout.rubric import RewardFn, Rubric, RubricOutput
from torchtitan.rl.rollout.types import (
    Rollout,
    RolloutGroup,
    RolloutStatus,
    RolloutTurn,
    RolloutTurnID,
)

from panoengine.train.rl import controller as controller_mod
from panoengine.train.rl import reward_process
from panoengine.train.rl.config_registry import rl_solo_qwen3_0_6b
from panoengine.train.rl.controller import RLTrainer
from panoengine.train.rl.reward_process import RewardError, RewardFailure, RewardLimits
from panoengine.train.rl.rewards import REWARD_FAILURE, ContainedRubric, contain_rewards

SECRET = "PF_TEST_JOB_TOKEN"
MARKER = "marker-of-the-job-token"


class Graded(RewardFn):
    """Does what the last message of the rollout says."""

    @dataclass(kw_only=True, slots=True)
    class Config(RewardFn.Config):
        scale: float = 1.0

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self._scale = config.scale
        self._calls = 0
        self._lock = asyncio.Lock()

    async def __call__(self, rollout: Rollout, env_input: object) -> float:
        self._calls += 1
        return await getattr(self, rollout.turns[-1].completion_message["content"])(
            rollout, env_input
        )

    async def good(self, rollout, env_input):
        return self._scale * env_input["score"]

    async def calls(self, rollout, env_input):
        return self._calls

    async def judge(self, rollout, env_input):
        await asyncio.sleep(0.3)
        return 1.0

    async def loop(self, rollout, env_input):
        while True:
            pass

    async def loop_in_c(self, rollout, env_input):
        re.match(r"(a+)+$", "a" * 60 + "b")  # never lets go of the interpreter lock

    async def loop_in_a_thread(self, rollout, env_input):
        await asyncio.to_thread(lambda: asyncio.run(self.loop(rollout, env_input)))

    async def never_answers(self, rollout, env_input):
        await asyncio.Event().wait()

    async def hung_program(self, rollout, env_input):
        program = await asyncio.create_subprocess_exec("sleep", "600")
        Path(env_input["pids"]).write_text(str(program.pid))
        await program.wait()

    async def program(self, rollout, env_input):
        with open(env_input["runs"], "a") as runs:
            runs.write("x")
        program = await asyncio.create_subprocess_exec("sleep", "5")
        await program.wait()
        return 1.0

    async def keeps_the_lock(self, rollout, env_input):
        await self._lock.acquire()
        await asyncio.Event().wait()

    async def needs_the_lock(self, rollout, env_input):
        async with self._lock:
            return 1.0

    async def loop_with_children(self, rollout, env_input):
        # One in its own session, one whose parent has gone.
        kept = subprocess.Popen(["sleep", "600"], start_new_session=True).pid
        left = subprocess.run("sleep 600 >&2 & echo $!", shell=True, stdout=-1, text=True)
        Path(env_input["pids"]).write_text(f"{kept} {left.stdout}")
        await self.loop(rollout, env_input)

    async def leak(self, rollout, env_input):
        kept = []
        while True:
            kept.append(bytearray(20_000_000))

    async def leak_in_a_child(self, rollout, env_input):
        code = "k = []\nwhile True: k.append(bytearray(20_000_000))"
        await asyncio.to_thread(subprocess.run, [sys.executable, "-c", code])

    async def die(self, rollout, env_input):
        os.kill(os.getpid(), signal.SIGSEGV)

    async def exit(self, rollout, env_input):
        sys.exit(1)

    async def token(self, rollout, env_input):
        return len(os.environ[SECRET])

    async def look_around(self, rollout, env_input):
        """Everything it can read of the user's processes that holds the token."""
        found = []
        for path in Path("/proc").glob("[0-9]*/environ"):
            try:
                if MARKER.encode() in path.read_bytes():
                    found.append(str(path))
            except OSError:
                pass
        rollout.logs["found"] = found
        shell = subprocess.run("cat /proc/[0-9]*/environ", shell=True, capture_output=True)
        rollout.logs["found_by_a_child"] = MARKER.encode() in shell.stdout
        rollout.logs["env"] = dict(os.environ)
        return 0.0

    async def annotate(self, rollout, env_input):
        rollout.turns[-1].metrics.append(m.Metric("judge/tokens", m.Mean(6.0, count=2)))
        rollout.logs["judge"] = {"why": "é"}
        return 0.5

    async def odd_entries(self, rollout, env_input):
        rollout.logs |= {
            "number": np.float32(0.5),
            "array": np.arange(3),
            "set": {1},
            "keys": {(1, 2): "a", "n": np.int64(3)},
            "object": Path("x"),
        }
        return np.float32(0.25)

    async def odd_metric(self, rollout, env_input):
        class Median(m.Mean):
            pass

        rollout.turns[-1].metrics.append(m.Metric("judge/median", Median(1.0)))
        return 1.0


class Ranked(Rubric):
    """Scores siblings against each other."""

    @dataclass(kw_only=True, slots=True)
    class Config(Rubric.Config):
        pass

    async def score_group(self, rollouts, env_input):
        return [RubricOutput(reward=float(i), reward_breakdown={"n": len(rollouts)})
                for i, _ in enumerate(rollouts)]


class Unbuildable(RewardFn):
    @dataclass(kw_only=True, slots=True)
    class Config(RewardFn.Config):
        pass

    def __init__(self, config):
        raise FileNotFoundError("no reward model at /models/rm")

    async def __call__(self, rollout, env_input):
        return 0.0


def _rollout(what: str, rollout_id: int = 0) -> Rollout:
    turn = RolloutTurn(
        rollout_id=RolloutTurnID(1, rollout_id, 0),
        prompt_prefix_len=0,
        prompt_delta_token_ids=np.arange(3, dtype=np.int32),
        completion_token_ids=np.arange(4, dtype=np.int32),
        completion_logprobs=np.zeros(4, np.float32),
        completion_message={"role": "assistant", "content": what},
    )
    return Rollout(group_id=1, rollout_id=rollout_id, turns=[turn], status=RolloutStatus.COMPLETED)


@pytest.fixture
def rubric():
    """Builds the rubric a run would have, from its RewardFns."""
    built = []

    def build(*fns, limits=None, cls=Rubric, **kwargs) -> Rubric:
        config = cls.Config(reward_fns=list(fns) or [Graded.Config()], **kwargs)
        built.append(ContainedRubric.Config(rubric=config, limits=limits or RewardLimits()).build())
        return built[-1]

    yield build
    for r in built:
        r._process.close()


def _score(rubric, *whats, env_input=None) -> tuple[list[float], list[Rollout]]:
    rollouts = [_rollout(what, i) for i, what in enumerate(whats)]
    outputs = asyncio.run(rubric.score_group(rollouts, env_input or {"score": 1.0}))
    return [output.reward for output in outputs], rollouts


def _log_shows(capfd, text: str) -> bool:
    """Whether the reward process prints ``text`` soon."""
    seen, deadline = "", time.monotonic() + 15
    while text not in seen and time.monotonic() < deadline:
        time.sleep(0.05)
        seen += capfd.readouterr().err
    return text in seen


@pytest.mark.parametrize(
    "bad", ["loop", "loop_in_c", "loop_in_a_thread", "never_answers"]
)
def test_a_reward_that_never_returns_is_stopped_and_the_others_count(rubric, bad, capfd):
    contained = rubric(limits=RewardLimits(timeout_s=1.0), error_reward=-1.0)
    rewards, rollouts = _score(contained, "good", bad, "judge", "good")
    assert rewards == [1.0, -1.0, 1.0, 1.0]
    assert "1 s (rewards.timeout_s)" in rollouts[1].logs[REWARD_FAILURE]
    assert [REWARD_FAILURE in r.logs for r in rollouts] == [False, True, False, False]
    assert rollouts[1].turns[-1].metrics[-1].key == "reward_process/timeout"
    # The log shows where it was: a thread that goes on takes the process with it.
    assert _log_shows(capfd, "in never_answers" if bad == "never_answers" else "in loop")
    assert _score(contained, "good", "good")[0] == [1.0, 1.0]


def test_rewards_that_hang_together_are_stopped_together(rubric):
    contained = rubric(limits=RewardLimits(timeout_s=2.0))
    start = time.monotonic()
    rewards, _ = _score(contained, *["never_answers"] * 8, *["judge"] * 8)
    assert time.monotonic() - start < 6  # not 2 s for each of them
    assert rewards == [0.0] * 8 + [1.0] * 8


def test_one_that_hangs_costs_the_others_nothing(rubric):
    """The process it waits in still works, and keeps its state."""
    contained = rubric(limits=RewardLimits(timeout_s=1.0))
    before = _score(contained, "calls")[0][0]
    assert _score(contained, "never_answers", "judge")[0] == [0.0, 1.0]
    assert _score(contained, "calls")[0][0] == before + 3


def test_what_a_stopped_reward_broke_does_not_stay_broken(rubric):
    """It was stopped with a lock in its hand: all who need that would wait for ever."""
    contained = rubric(limits=RewardLimits(timeout_s=1.0))
    assert _score(contained, "keeps_the_lock")[0] == [0.0]
    assert _score(contained, "needs_the_lock", "needs_the_lock")[0] == [0.0, 0.0]
    assert _score(contained, "needs_the_lock")[0] == [1.0]


def test_a_stopped_reward_leaves_the_programs_of_others_alone(rubric, tmp_path):
    process = rubric()._process
    runs = tmp_path / "runs"

    async def scenario():
        program = process.call([_rollout("program")], {"runs": str(runs)}, limit_s=60.0)
        hangs = process.call([_rollout("never_answers")], {}, limit_s=1.0)
        return await asyncio.gather(program, hangs, return_exceptions=True)

    [[reward, *_]], failure = asyncio.run(scenario())
    assert reward == 1.0 and isinstance(failure, RewardFailure)
    assert runs.read_text() == "x"  # it ran once


def test_a_program_that_a_stopped_reward_waited_for_is_gone(rubric, tmp_path):
    pids = tmp_path / "pids"
    contained = rubric(limits=RewardLimits(timeout_s=1.0))
    _score(contained, "hung_program", env_input={"pids": str(pids)})
    deadline = time.monotonic() + 15
    while Path(f"/proc/{pids.read_text()}").exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not Path(f"/proc/{pids.read_text()}").exists()
    assert _score(contained, "good")[0] == [1.0]


@pytest.mark.parametrize("bad", ["leak", "leak_in_a_child"])
def test_a_reward_that_eats_memory_is_stopped_and_the_others_count(rubric, bad):
    contained = rubric(limits=RewardLimits(memory_gb=2.0))
    rewards, rollouts = _score(contained, "judge", bad, "judge")
    assert rewards == [1.0, 0.0, 1.0]
    assert "2 GB of memory (rewards.memory_gb)" in rollouts[1].logs[REWARD_FAILURE]


def test_a_reward_that_dies_costs_only_its_own_rollout(rubric):
    contained = rubric()
    rewards, rollouts = _score(contained, "judge", "die", "judge")
    assert rewards == [1.0, 1.0, 1.0]  # its own: the mean of the others
    assert [REWARD_FAILURE in r.logs for r in rollouts] == [False, True, False]
    assert "SIGSEGV" in rollouts[1].logs[REWARD_FAILURE]


def test_a_kernel_without_landlock_hides_the_other_processes_too():
    """A user namespace does it there. Each in a process of its own: neither can be undone."""
    code = (
        "import ctypes, os\n"
        "from panoengine.train.rl.reward_process import _close_off\n"
        "class Old:\n"
        "    real = ctypes.CDLL(None, use_errno=True)\n"
        "    prctl, unshare = real.prctl, real.unshare\n"
        "    def syscall(self, *args): return -1\n"
        "before = open(f'/proc/{os.getppid()}/environ').read(1)\n"
        "_close_off(Old())\n"
        "try: print('open', open(f'/proc/{os.getppid()}/environ').read(1))\n"
        "except PermissionError: print('closed')\n"
    )
    if subprocess.run(["unshare", "--user", "true"], capture_output=True).returncode:
        pytest.skip("this machine allows no user namespace")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    out = subprocess.run([sys.executable, "-c", code], env=env, stdout=-1, text=True).stdout
    assert out.strip() == "closed"


def test_a_reward_that_fails_by_itself_does_not_train_as_a_wrong_answer(rubric):
    """The answer is not to blame, so its advantage is 0: it gets its group's mean."""
    contained = rubric()

    def advantages(rewards):
        rollouts = [_rollout("good", i) for i, _ in enumerate(rewards)]
        for rollout, reward in zip(rollouts, rewards, strict=True):
            rollout.reward = reward
        estimator = AdvantageEstimator.Config(should_std_normalize=True).build()
        return estimator(RolloutGroup(group_id=1, rollouts=rollouts))

    for bad in ("token", "die"):  # it raises; it takes the process with it
        rewards, rollouts = _score(contained, "good", bad, "annotate", "annotate")
        assert rewards == [1.0, 2 / 3, 0.5, 0.5]
        assert REWARD_FAILURE in rollouts[1].logs
        assert abs(advantages(rewards)[1]) < 1e-9
        assert sum(advantages(rewards)) == pytest.approx(0.0)
    # Equal siblings stay equal: such a group trains on nothing, as without it.
    rewards, _ = _score(contained, "good", "token", "good", "good", env_input={"score": 0.1})
    assert rewards == [0.1] * 4
    assert _score(contained, "token", "token")[0] == [0.0, 0.0]
    # A limit is different: there the answer may well be the cause, and counts as wrong.
    limited = rubric(limits=RewardLimits(timeout_s=1.0))
    rewards, _ = _score(limited, "good", "never_answers", "token")
    assert rewards == [1.0, 0.0, 0.5]
    assert abs(advantages(rewards)[2]) < 1e-9


def test_the_same_error_is_shown_once(rubric, capfd):
    _score(rubric(), "token", "token", "token", "exit")
    assert _log_shows(capfd, "SystemExit(1)")
    contained = rubric()
    _score(contained, "token", "token", "token")
    _score(contained, "token")
    time.sleep(0.5)
    assert capfd.readouterr().err.count(f"KeyError: '{SECRET}'\n") == 1


def test_what_a_stopped_reward_started_is_gone(rubric, tmp_path):
    pids = tmp_path / "pids"
    contained = rubric(limits=RewardLimits(timeout_s=1.5))
    _score(contained, "loop_with_children", env_input={"pids": str(pids)})
    kept, left = map(int, pids.read_text().split())
    for pid in (kept, left):
        status = Path(f"/proc/{pid}/status")
        assert not status.exists() or "Z (zombie)" in status.read_text()


def test_waiting_for_other_rewards_is_not_the_reward_s_own_time(rubric):
    """32 judge calls overlap; 8 that each hold the process for 0.4 s are not stopped
    for the time they queue."""
    contained = rubric(limits=RewardLimits(timeout_s=1.5))
    start = time.monotonic()
    assert _score(contained, *["judge"] * 32)[0] == [1.0] * 32
    assert time.monotonic() - start < 5  # 9.6 s one after the other

    class Slow(RewardFn):
        @dataclass(kw_only=True, slots=True)
        class Config(RewardFn.Config):
            pass

        async def __call__(self, rollout, env_input):
            await asyncio.sleep(0)
            time.sleep(0.4)
            return 1.0

    slow = rubric(Slow.Config(), limits=RewardLimits(timeout_s=1.5))
    assert _score(slow, *["x"] * 8)[0] == [1.0] * 8


def test_rewards_see_nothing_of_the_job_s_secrets(rubric, monkeypatch):
    monkeypatch.setenv(SECRET, MARKER)
    monkeypatch.setenv("HTTPS_PROXY", f"http://user:{MARKER}@proxy:3128")
    # The environment another process of the job was started with.
    job = subprocess.Popen(["sleep", "600"], start_new_session=True)
    try:
        while not (environ := Path(f"/proc/{job.pid}/environ").read_bytes()):
            time.sleep(0.01)
        assert MARKER.encode() in environ  # readable to this process, of the same user
        _, [rollout] = _score(rubric(), "look_around")
    finally:
        job.kill()
        job.wait()
    assert rollout.logs["found"] == [] and rollout.logs["found_by_a_child"] is False
    assert MARKER not in json.dumps(rollout.logs["env"])
    assert rollout.logs["env"]["CUDA_VISIBLE_DEVICES"] == ""
    assert rollout.logs["env"]["PATH"] == os.environ["PATH"]


def test_a_reward_gets_the_variables_it_names(rubric, monkeypatch):
    monkeypatch.setenv(SECRET, MARKER)
    rewards, [_, without] = _score(rubric(error_reward=-1.0), "good", "token")
    assert rewards == [1.0, -1.0]
    assert re.search(
        rf"KeyError.*(?s:.*){SECRET}: set for the run.*rewards.env", without.logs[REWARD_FAILURE])
    assert without.turns[-1].metrics[-1].key == "reward_process/error"
    contained = rubric(limits=RewardLimits(env=[SECRET, "CUDA_VISIBLE_DEVICES=7"]))
    assert _score(contained, "token")[0] == [len(MARKER)]
    _, [rollout] = _score(contained, "look_around")
    assert rollout.logs["env"]["CUDA_VISIBLE_DEVICES"] == "7"


def test_what_worked_in_the_rollout_worker_still_does(rubric):
    contained = rubric(Graded.Config(scale=0.5))
    assert _score(contained, "good", env_input={"score": 0.5})[0] == [0.25]
    # What a reward keeps between calls stays.
    first = _score(contained, "calls")[0][0]
    assert _score(contained, "calls")[0] == [first + 1]
    _, [rollout] = _score(contained, "annotate")
    assert rollout.logs == {"judge": {"why": "é"}}
    [metric] = rollout.turns[-1].metrics
    assert (metric.key, type(metric.value), vars(metric.value)) == (
        "judge/tokens", m.Mean, {"value": 6.0, "count": 2.0})
    # A sys.exit() is an error of that reward, and of no other.
    rewards, [other, left] = _score(contained, "judge", "exit")
    assert rewards == [1.0, 1.0] and REWARD_FAILURE not in other.logs
    assert "SystemExit(1)" in left.logs[REWARD_FAILURE]
    # A rubric that compares siblings gets them together.
    ranked = rubric(cls=Ranked)
    assert _score(ranked, "good", "good", "good")[0] == [0.0, 1.0, 2.0]


def test_an_odd_log_entry_costs_no_reward(rubric):
    rewards, [rollout] = _score(rubric(), "odd_entries")
    assert rewards == [0.25]
    assert rollout.logs == {
        "number": 0.5, "array": [0, 1, 2], "set": "{1}", "object": "x",
        "keys": str({(1, 2): "a", "n": np.int64(3)}),
    }
    _, [rollout] = _score(rubric(), "odd_metric")
    assert "'judge/median' is a Median; a reward can add Mean, " in rollout.logs[REWARD_FAILURE]


def test_a_reward_whose_caller_gave_up_is_not_run_again(rubric):
    contained = rubric(limits=RewardLimits(timeout_s=1.0))

    async def scenario():
        gone = asyncio.create_task(contained.score_group([_rollout("judge")], {}))
        loop = asyncio.create_task(contained.score_group([_rollout("loop")], {}))
        await asyncio.sleep(0.1)
        gone.cancel()
        await loop  # the process is stopped, with the cancelled one in it
        return await contained.score_group([_rollout("calls")], {})

    assert asyncio.run(scenario())[0].reward == 1.0  # the first one of the new process


@pytest.mark.parametrize("broken", ["start", "watch"])
def test_a_fault_in_the_owner_thread_leaves_no_reward_waiting(rubric, monkeypatch, broken):
    contained = rubric(limits=RewardLimits(timeout_s=1.0))
    process = contained._process

    def fault(*args):
        raise RewardError("no memory") if broken == "start" else ZeroDivisionError("a fault")

    async def scenario():
        if broken == "watch":
            monkeypatch.setattr(reward_process._Child, "broken", fault)
        else:
            # Its caller has given up on a reward that waits while no process can start.
            monkeypatch.setattr(reward_process, "_Child", fault)
            os.kill(process._child._process.pid, signal.SIGKILL)
            await asyncio.sleep(0.5)
        calls = [asyncio.create_task(process.call([_rollout("judge")], {})) for _ in range(3)]
        await asyncio.sleep(0)
        calls[0].cancel()
        ends = await asyncio.wait_for(asyncio.gather(*calls, return_exceptions=True), 10)
        with pytest.raises(RewardFailure, match="a fault|no memory"):
            await asyncio.wait_for(process.call([_rollout("judge")], {}), 10)
        return ends

    ends = asyncio.run(scenario())
    assert all(isinstance(end, RewardFailure) for end in ends[1:]), ends


def test_closing_fails_what_is_open_and_what_comes_later(rubric):
    process = rubric()._process

    async def scenario():
        judge = asyncio.create_task(process.call([_rollout("never_answers")], {}))
        await asyncio.sleep(0.2)
        process.close()
        for call in (judge, process.call([_rollout("good")], {})):
            with pytest.raises(RewardFailure, match="was closed"):
                await asyncio.wait_for(call, 10)

    asyncio.run(scenario())
    for _ in range(10_000):  # nobody reads these: it must not wait for room
        process._wake()


def test_a_worker_with_many_open_files(rubric):
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (min(4096, hard), hard))
    files = [open(os.devnull) for _ in range(1100)]
    try:
        assert _score(rubric(), "good")[0] == [1.0]
    finally:
        for file in files:
            file.close()
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


@pytest.mark.parametrize(
    ("limits", "error"),
    [
        (RewardLimits(env=["PF_TEST_UNSET"]), "rewards.env names PF_TEST_UNSET, which is not set"),
        (RewardLimits(timeout_s=0), "must be positive"),
    ],
)
def test_a_wrong_setting_is_named_before_the_run_starts(limits, error):
    config = rl_solo_qwen3_0_6b()
    config.rewards = limits
    with pytest.raises(ValueError, match=error):
        contain_rewards(config)


def test_a_reward_that_cannot_be_built_fails_at_the_start(rubric):
    with pytest.raises(RewardError, match="could not be started(?s:.*)no reward model at"):
        rubric(Unbuildable.Config())


def test_the_process_ends_with_the_rollout_worker():
    code = (
        "import os, signal, sys\n"
        "from panoengine.train.rl.tests.test_rewards import *\n"
        "from panoengine.train.rl.tests.test_rewards import _rollout\n"
        "r = ContainedRubric.Config(rubric=Rubric.Config(reward_fns=[Graded.Config()])).build()\n"
        "children = open(f'/proc/self/task/{r._process._thread.native_id}/children').read()\n"
        "async def main():\n"
        "    loop = asyncio.create_task(r.score_group([_rollout('loop')], {}))\n"
        "    await asyncio.sleep(0.5)\n"  # in its loop: it reads nothing any more
        "    print(children, flush=True); os.kill(os.getpid(), signal.SIGKILL)\n"
        "asyncio.run(main())\n"
    )
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    out = subprocess.run([sys.executable, "-c", code], env=env, stdout=-1, text=True).stdout
    child = int(out.split()[-1])
    deadline = time.monotonic() + 10
    while Path(f"/proc/{child}/status").exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not Path(f"/proc/{child}/status").exists()


# ------------------------------------------------------------------ in a run's config


def test_a_run_s_own_rewards_are_contained_and_the_engine_s_are_not(caplog, monkeypatch):
    monkeypatch.setattr(Graded, "__module__", "models.mine.rewards")
    config = rl_solo_qwen3_0_6b()
    contain_rewards(config)
    assert type(config.rollouter.worker.rubric) is Rubric.Config  # alphabet sort is torchtitan's

    rubric = Rubric.Config(reward_fns=[RewardAlphabetSort.Config(), Graded.Config()])
    config.rollouter.worker.rubric = rubric
    config.rewards.timeout_s = 7.0
    contain_rewards(config)
    contained = config.rollouter.worker.rubric
    assert contained.rubric is rubric and contained.limits.timeout_s == 7.0
    contain_rewards(config)
    assert config.rollouter.worker.rubric is contained  # once

    config.rollouter.worker.rubric = rubric
    config.rewards.in_process = True
    contain_rewards(config)
    assert config.rollouter.worker.rubric is rubric
    assert "can read all of its environment" in caplog.text


class OwnScoring(MessageEnvRolloutWorker):
    @dataclass(kw_only=True, slots=True)
    class Config(MessageEnvRolloutWorker.Config):
        pass

    async def score_group(self, rollouts, env_input):
        return []


def test_a_worker_that_scores_by_itself_is_named(caplog):
    config = rl_solo_qwen3_0_6b()
    worker = config.rollouter.worker
    config.rollouter.worker = OwnScoring.Config(
        rubric=worker.rubric, message_env=worker.message_env, token_env=worker.token_env)
    contain_rewards(config)
    assert "OwnScoring scores its rollouts itself" in caplog.text


def test_a_run_whose_rewards_always_fail_ends_with_the_reason(monkeypatch):
    def group(*failed):
        rollouts = [_rollout("good", i) for i, _ in enumerate(failed)]
        for rollout, bad in zip(rollouts, failed, strict=True):
            rollout.reward = 0.0
            if bad:
                rollout.logs[REWARD_FAILURE] = "a reward took more than 120 s"
        return RolloutGroup(group_id=1, rollouts=rollouts)

    host = SimpleNamespace(_unrewarded=(0, 0, 0.0), _without_reward=0, _unscored=(0, 0, 0.0))
    now = [1000.0]
    monkeypatch.setattr(controller_mod.time, "monotonic", lambda: now[0])

    def check(*failed, after=0.0):
        now[0] += after
        RLTrainer._check_rewards(host, group(*failed))

    check(*[True] * 16)  # one odd prompt
    check(True, False, after=700)  # a reward was computed
    check(*[True] * 8)
    check(*[True] * 8, after=300)  # a judge that is away for a while
    check(after=300)  # a group whose generation failed says nothing about rewards
    with pytest.raises(
        RuntimeError, match="last 24 rollouts, over 10 minutes(?s:.*)took more than 120 s"
    ):
        check(*[True] * 8)
    assert host._without_reward == 16 + 1 + 8 + 8 + 8


def test_calls_that_come_in_while_a_new_process_starts_are_not_lost(rubric):
    contained = rubric(limits=RewardLimits(timeout_s=1.0))

    async def scenario():
        looping = asyncio.create_task(contained.score_group([_rollout("loop")], {"score": 1.0}))
        rewards = []
        while not looping.done():
            [output] = await contained.score_group([_rollout("good")], {"score": 1.0})
            rewards.append(output.reward)
        return rewards

    assert set(asyncio.run(scenario())) == {1.0}
