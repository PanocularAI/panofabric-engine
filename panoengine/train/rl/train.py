# Copyright (c) Panocular AI.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Copyright (c) Panocular AI.
#
# Worker launch entrypoint for every decentralized_rl coordination strategy (the
# --config picks the strategy; mirrors torchtitan.rl.train):
#
#   python -m panoengine.train.rl.train \
#       --module decentralized_rl --config rl_heloco_qwen3_0_6b
#
# and likewise for rl_diloco_* / rl_async_inference_* configs. Launch plumbing
# (server/lighthouse/relay addresses, replica ids) comes from the environment
# -- exported by the launchers -- rather than CLI flags, so one launch script
# serves any config; see _ENV_OVERRIDES below. The async_inference
# inference-worker role has its own entrypoint (worker.py): it spawns no
# trainer, so it doesn't fit this replica lifecycle.

# Run as the entry point, the RL process environment (the CUDA allocator
# config) must be in place before anything imports torch; the actor processes
# re-apply it at bootstrap. worker.py imports this module and applies it itself.
if __name__ == "__main__":
    from torchtitan.rl._env import apply_env_defaults

    apply_env_defaults()

import asyncio
import logging
import os
import sys

from torchtitan.observability.logging import init_logger

from panoengine.train.cli import EngineConfigLoader
from panoengine.train.rl.environment import use_environment
from panoengine.train.rl.rewards import contain_rewards
from panoengine.train.rl.teacher import use_teacher

logger = logging.getLogger(__name__)

#: config field -> (env-var candidates, cast). Applied after the flags, to
#: fields the loaded config actually has (each strategy's Config declares a
#: different subset). First set (non-empty) env var wins.
_ENV_OVERRIDES = {
    "server_address": (("DILOCO_SERVER_ADDR",), str),
    "heartbeat_address": (("DILOCO_HB_ADDR",), str),
    "lighthouse_address": (("DILOCO_LIGHTHOUSE_ADDR",), str),
    "num_replicas": (("DILOCO_NUM_REPLICAS",), int),
    "relay_addresses": (("ASYNC_INFERENCE_RELAY_ADDRS",), str),
    "replica_id": (("DILOCO_REPLICA_ID", "ASYNC_INFERENCE_REPLICA_ID"), int),
    "rollout_queue_address": (("ROLLOUT_QUEUE_ADDR",), str),
}


def load_config(env_overrides: dict) -> object:
    """The run's config: the preset plus its flags (EngineConfigLoader), then
    the launch plumbing from ``env_overrides``' environment variables. Its own
    reward code is set up to run in a reward process (rewards.py), a teacher it names to
    distill from is put in place (teacher.py), and the commands of its agent episodes
    run in boxes (sandbox.py)."""
    config = EngineConfigLoader().load()
    for field, (env_names, cast) in env_overrides.items():
        if not hasattr(config, field):
            continue
        for env_name in env_names:
            if os.environ.get(env_name):
                setattr(config, field, cast(os.environ[env_name]))
                break
    use_environment(config)  # a public environment it names replaces the preset's task
    contain_rewards(config)
    use_teacher(config)  # after: the task's own rewards keep their reward process
    if "verifiers.v1" in sys.modules:  # an agent run: its preset loaded Verifiers
        from panoengine.train.rl.sandbox import box_commands

        box_commands(config)
    return config


def _ensure_cuda_toolchain() -> None:
    """Point CUDA_HOME at a toolkit matching torch's CUDA before spawning actors.

    vLLM's FlashInfer sampler JIT-compiles with nvcc, found through CUDA_HOME and
    then PATH, so the Monarch-spawned generator subprocess inherits whatever is
    set here. A system /usr/bin/nvcc may be too old, or another CUDA major than
    the one torch was built for (a CUDA 13 torch cannot use a CUDA 12 toolkit), so
    prefer an explicit CUDA_HOME, then the newest /usr/local/cuda-<major>*.

    Only direct launches need this. controld sets VLLM_USE_FLASHINFER_SAMPLER=0
    on every RL island (the runtime-only image has no usable nvcc: the one pip
    ships under nvidia/cu13 is version-mixed and FlashInfer rejects it), so
    vLLM's native sampler runs and nothing is compiled.
    """
    import glob

    import torch

    major = (torch.version.cuda or "").split(".")[0]
    candidates = [os.environ["CUDA_HOME"]] if os.environ.get("CUDA_HOME") else []
    candidates += sorted(glob.glob(f"/usr/local/cuda-{major}*"), reverse=True)
    for home in candidates:
        if os.path.isfile(os.path.join(home, "bin", "nvcc")):
            os.environ["CUDA_HOME"] = home
            os.environ["PATH"] = (
                os.path.join(home, "bin") + os.pathsep + os.environ.get("PATH", "")
            )
            logger.info("CUDA toolchain set to %s", home)
            return
    logger.warning(
        "no CUDA %s toolkit (nvcc) found; vLLM's FlashInfer sampler cannot JIT -- "
        "set CUDA_HOME or VLLM_USE_FLASHINFER_SAMPLER=0", major,
    )


def run_main(main) -> None:
    """``asyncio.run(main())``, then the exit upstream's RL entry point takes.

    ``main`` returns the actor system (or None). After the run its client is
    shut down and the process exits without interpreter finalization: before
    CPython 3.14, finalization ends Monarch's daemon threads inside PyO3 calls
    and the process aborts (exit 134) after a clean run. Errors raised in
    ``main`` take the normal exit path."""
    actor_system = asyncio.run(main())
    if actor_system is not None:
        actor_system.shutdown()
    logging.shutdown()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


async def main():
    _ensure_cuda_toolchain()
    # Give THIS process a stdout handler. Without one, Python's `lastResort`
    # handler (level WARNING) drops every logger.info -- including
    # `_run_window`'s "[replica %d] step: %d", the progress line controld's
    # readiness gate greps. Six healthy 4B decoupled runs were once killed at
    # the quorum deadline because of it.
    init_logger()
    replica = load_config(_ENV_OVERRIDES).build()
    try:
        await replica.setup_async()
        await replica.train()
    finally:
        await replica.close()
    return replica.actor_system


if __name__ == "__main__":
    run_main(main)
