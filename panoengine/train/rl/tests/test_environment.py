# Copyright (c) Panocular AI.
#
# use_environment: a public Verifiers environment, named by the run. A tiny local
# package stands in for an installed public one. Its episodes need a generator and
# are exercised on GPU.

import asyncio
import os
import sys
import textwrap
from types import SimpleNamespace

import pytest

pytest.importorskip("verifiers")

from panoengine.train.rl.chat_harness import ChatHarness  # noqa: E402
from panoengine.train.rl.environment import Environment, use_environment  # noqa: E402
from panoengine.train.rl.harness import ContainedVerifiersWorker  # noqa: E402
from panoengine.train.rl.reward_process import RewardLimits  # noqa: E402
from panoengine.train.rl.rewards import contain_rewards  # noqa: E402

CHAT = "panoengine_train_rl_chat_harness"

_PACKAGE = """
import verifiers.v1 as vf
from verifiers.v1.harnesses.null import NullHarness
from panoengine.train.rl.harness import AgentHarness

class TinyTask(vf.Task[vf.TaskData]):
    pass

class TinyConfig(vf.TasksetConfig):
    split: str = "test"

class TinyTaskset(vf.Taskset[TinyTask, TinyConfig]):
    def load(self):
        return [TinyTask(vf.TaskData(idx=0, prompt=self.config.split), self.config.task)]

class TinyHarness(AgentHarness):
    pass

__all__ = {exports}
"""


def _package(tmp_path, monkeypatch, name, exports='["TinyTaskset"]'):
    """An installed environment package ``name`` that exports ``exports``."""
    (tmp_path / name).mkdir()
    (tmp_path / name / "__init__.py").write_text(textwrap.dedent(_PACKAGE.format(exports=exports)))
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setitem(os.environ, "PYTHONPATH", os.pathsep.join(p for p in sys.path if p))


def _config(name="", args="{}", **limits):
    return SimpleNamespace(
        environment=Environment(name=name, args=args),
        rewards=RewardLimits(**limits),
        generator=SimpleNamespace(model=SimpleNamespace(max_context_length=1024)),
        rollouter="the preset's task",
    )


def test_a_named_environment_replaces_the_preset_s_task(tmp_path, monkeypatch):
    _package(tmp_path, monkeypatch, "pf_env_plain")
    config = _config("pf_env_plain", '{"split": "train"}')
    use_environment(config)
    env = config.rollouter.worker.environment
    assert env.taskset.id == "pf_env_plain" and env.taskset.split == "train"
    assert config.rollouter.training_dataloader.dataset.verifiers_taskset.id == "pf_env_plain"
    # It exports no harness: one reply, never Verifiers' bash harness.
    assert env.agent.harness.id == CHAT
    assert config.rollouter.worker.generation_server.max_rollout_tokens == 1024


def test_an_environment_s_own_harness_runs_its_episodes(tmp_path, monkeypatch):
    _package(tmp_path, monkeypatch, "pf_env_own", '["TinyTaskset", "TinyHarness"]')
    config = _config("pf_env_own")
    use_environment(config)
    assert config.rollouter.worker.environment.agent.harness.id == "pf_env_own"


def test_a_reexported_builtin_harness_is_not_taken(tmp_path, monkeypatch):
    _package(tmp_path, monkeypatch, "pf_env_null", '["TinyTaskset", "NullHarness"]')
    config = _config("pf_env_null")
    use_environment(config)
    assert config.rollouter.worker.environment.agent.harness.id == CHAT


def test_a_name_verifiers_has_a_taskset_of_is_refused(tmp_path, monkeypatch):
    """Verifiers would load its own openenv taskset, not the package installed by the run."""
    _package(tmp_path, monkeypatch, "openenv")
    with pytest.raises(ValueError, match="ships with Verifiers"):
        use_environment(_config("openenv"))


def test_no_environment_keeps_the_preset_s_task():
    config = _config()
    use_environment(config)
    assert config.rollouter == "the preset's task"


@pytest.mark.parametrize(
    ("args", "error"),
    [
        ("{split: train}", "not JSON"),
        ('["train"]', "a JSON object"),
        ('{"splt": "train"}', "splt"),
    ],
)
def test_wrong_args_are_refused(tmp_path, monkeypatch, args, error):
    _package(tmp_path, monkeypatch, "pf_env_args")
    with pytest.raises(ValueError, match=error):
        use_environment(_config("pf_env_args", args))


def test_the_engine_s_harness_needs_the_reward_process(tmp_path, monkeypatch):
    _package(tmp_path, monkeypatch, "pf_env_inproc")
    with pytest.raises(ValueError, match="rewards.in_process"):
        use_environment(_config("pf_env_inproc", in_process=True))


def test_the_rollout_worker_loads_the_engine_s_harness(tmp_path, monkeypatch):
    _package(tmp_path, monkeypatch, "pf_env_worker")
    config = _config("pf_env_worker", '{"split": "train"}')
    use_environment(config)
    contain_rewards(config)
    # A rollout worker process starts without the alias this process registered.
    monkeypatch.delitem(sys.modules, CHAT)
    assert type(config.rollouter.worker) is ContainedVerifiersWorker.Config
    worker = config.rollouter.worker.build()
    try:
        assert [type(h) for h in worker._verifiers_env._harnesses.values()] == [ChatHarness]
        [task] = worker._verifiers_env.taskset.load()
        assert task.data.prompt == "train"
    finally:
        worker._process.close()


def test_the_chat_harness_asks_for_one_reply():
    asked = []

    async def create(**request):
        asked.append(request)

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    messages = [{"role": "user", "content": "2 + 2?"}]
    harness = ChatHarness.__new__(ChatHarness)
    asyncio.run(harness.run_agent(client, "policy", messages, None, None))
    assert asked == [{"model": "policy", "messages": messages}]
