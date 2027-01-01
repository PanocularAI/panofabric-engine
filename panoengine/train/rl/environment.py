# Copyright (c) Panocular AI.
#
# A public Verifiers environment, named by the run instead of uploaded with it.
#
# Open Verifiers environments are Python packages (on PyPI, or on the Prime
# Environments Hub) that export a vf.Taskset. The control plane installs the one a run
# names, at the exact version and file hash it pinned, into the run's environment;
# the run then passes ``--environment.name=<package> --environment.args=<JSON>`` and
# load_config calls use_environment, which swaps the preset's task for that taskset.
#
# Its episodes run like a code overlay's (harness.py): through Verifiers' own loader,
# in the rollout workers, with the package's own AgentHarness when it exports one and
# chat_harness.ChatHarness (one reply, no tools) when it does not. Commands that its
# tasks and rewards run go through the episode's runtime.

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


@dataclass(kw_only=True, slots=True)
class Environment:
    """A public Verifiers environment that the run installed."""

    name: str = ""
    """The id Verifiers loads its taskset by: the package's name (``gsm8k``), or
    ``owner/name`` for one from the Prime Environments Hub. Empty: the preset's
    own task."""
    args: str = "{}"
    """Settings of its taskset, as a JSON object (``{"split": "train"}``)."""


def use_environment(config: Any) -> None:
    """Swap the preset's task for ``config.environment``'s taskset, when one is named.
    A prompt and its whole conversation are held to the generator's context length."""
    env: Environment = config.environment
    if not env.name:
        return
    # Lazy: only a run that names an environment needs Verifiers.
    from verifiers.v1.utils.loaders import taskset_class, taskset_config_type

    from panoengine.train.rl.harness import verifiers_rollouter

    try:
        args = json.loads(env.args)
    except ValueError as e:
        raise ValueError(f"--environment.args is not JSON: {e}") from None
    if not isinstance(args, dict):
        raise ValueError(f"--environment.args must be a JSON object, got {env.args!r}")
    # Verifiers loads a taskset of its own by that name before any installed package.
    if taskset_class(env.name).__module__.startswith("verifiers."):
        raise ValueError(
            f"--environment.name={env.name} is also the name of a taskset that ships with "
            "Verifiers, which loads in place of the installed package: that package can't "
            "be used by this name"
        )
    taskset = taskset_config_type(env.name).model_validate({**args, "id": env.name})
    harness = _harness(env.name)
    if harness.id != env.name and config.rewards.in_process:
        raise ValueError(
            f"{env.name} brings no harness of its own, and the engine's own runs only "
            "while rewards run in a reward process: leave out rewards.in_process"
        )
    config.rollouter = verifiers_rollouter(
        taskset,
        max_rollout_tokens=config.generator.model.max_context_length,
        harness=harness,
    )


def _harness(name: str):
    """The package's own harness, or ChatHarness when it exports none. One that
    Verifiers itself ships (its bash harness hands the model a shell) is not taken.
    Verifiers takes no dotted module names, so ChatHarness's module is registered
    under a plain id: here, and by ContainedVerifiersWorker in the rollout workers."""
    import verifiers.v1 as vf
    from torchtitan.rl.examples.verifiers.worker_setup import register_local_taskset_alias
    from verifiers.v1.utils.loaders import default_harness_id, harness_class

    if (
        default_harness_id(name) == name
        and not harness_class(name).__module__.startswith("verifiers.")
    ):
        return vf.HarnessConfig(id=name)
    return vf.HarnessConfig(id=register_local_taskset_alias("panoengine.train.rl.chat_harness"))
