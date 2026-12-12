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

import importlib
from typing import Any

import verifiers.v1 as vf
from torchtitan.rl.examples.verifiers.data import VerifiersTaskDataset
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


class AgentHarness(vf.Harness[vf.HarnessConfig]):
    """A Verifiers harness that runs your agent loop in-process.

    Implement ``run_agent``. Make EVERY model call through the ``client`` it is
    given: that client's base URL is the interception server, and a call that
    bypasses it is invisible to training. Stash whatever your rewards need
    (tool results, failed calls) in ``trace.info``; the taskset's ``@vf.reward``
    methods read it from the same trace. An exception fails the rollout, which
    then scores the rubric's ``error_reward``.
    """

    APPENDS_SYSTEM_PROMPT = True
    EXECUTES_CODE = False   # the loop runs here; the model gets no shell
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
        is the task's opening conversation in OpenAI wire format."""
        raise NotImplementedError

    async def launch(self, ctx, trace, runtime, endpoint, secret, mcp_urls, data):
        from openai import AsyncOpenAI

        system_prompt, prompt = self.resolve_prompt(data)
        messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
        if isinstance(prompt, str):
            messages.append({"role": "user", "content": prompt})
        elif prompt is not None:
            messages += [message_to_wire(m) for m in prompt]
        async with AsyncOpenAI(base_url=endpoint, api_key=secret) as client:
            await self.run_agent(client, ctx.model, messages, data, trace)
        return vf.ProgramResult(exit_code=0, stdout="", stderr="")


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
    """``taskset`` with its id set to the importable alias of its module."""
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
) -> Rollouter.Config:
    """A rollouter whose episodes run in your taskset's harness.

    ``taskset`` is your ``vf.TasksetConfig`` subclass instance; its module must
    export the Taskset and the AgentHarness. ``max_rollout_tokens`` bounds a
    prompt (the whole conversation so far) -- keep it within the preset's
    ``seq_len``. ``validation_taskset`` defaults to ``taskset`` in fixed order;
    it must share the training taskset's task class and config, because each
    rollout worker loads one environment, built from ``taskset``. Episodes run
    concurrently inside the rollout worker processes.
    """
    train = _local(taskset)
    validation = _local(validation_taskset or taskset)
    return Rollouter.Config(
        training_dataloader=IterableRolloutDataLoader.Config(
            dataset=VerifiersTaskDataset.Config(verifiers_taskset=train, seed=42)
        ),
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
                    runtime=vf.SubprocessConfig(),
                    max_turns=max_turns,
                    # None = the taskset module's own harness.
                    harness=None,
                ),
            ),
            generation_server=GenerationServer.Config(
                max_rollout_tokens=max_rollout_tokens
            ),
        ),
    )
