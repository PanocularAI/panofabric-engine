# Copyright (c) Panocular AI.
#
# Config entry points for the decentralized_rl coordination strategies, loaded
# by the engine's EngineConfigLoader via ``--module decentralized_rl --config
# <function_name>`` (or the fully-qualified ``--module
# panoengine.train.rl``).
#
# ``base_rl_config`` + ``wrap_replica`` are the shared building blocks: a plain
# RLTrainer.Config with the common loss/data choices, and a helper that
# copies it into one of the coordinator Configs (each a strict superset of
# RLTrainer.Config) plus the coordinator-specific extras. The ``rl_*`` entry
# points are generated at the bottom of this file, one per strategy x model
# (x task) -- see "Presets" there.
#
# Adding a new RL model: add it to ``_MODEL_BUILDERS`` and
# ``_RENDERER_BY_MODEL`` below, and its checkpoint to ``_DEFAULT_HF_ASSETS_PATH``
# (which is also what gives it named presets).
#
# Every preset takes ``trainer_parallelism`` and ``generator_parallelism``:
# upstream derives the model configs from them while it builds them, so the
# loader passes ``--trainer.parallelism.*`` / ``--generator.parallelism.*``
# flags in as those parameters rather than setting fields afterwards. Any other
# flag sets a field of the returned config, so a size/flavor/model switch needs
# its own named entry point to be reachable from the command line.

import copy
import dataclasses
import functools
import hashlib
import inspect
import logging
import os

from renderers import DefaultRendererConfig, Qwen3RendererConfig, Qwen35RendererConfig
from torchtitan import rl as _rl_pkg
from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.data.multimodal.vision_processor import VisionProcessor
from torchtitan.components.loss import ChunkedLossWrapper
from torchtitan.components.optim import (
    AdamW,
    LRSchedulersContainer,
    Optim,
    OptimizersContainer,
)
from torchtitan.components.renderer import from_renderers
from torchtitan.config import DebugConfig, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.llama3 import build_model_config as _build_llama3
from torchtitan.models.qwen3 import build_model_config as _build_qwen3
from torchtitan.models.qwen3_5 import QWEN3_5_VISION_PROCESSOR_KWARGS
from torchtitan.rl.controller.controller import AsyncLoopConfig, ValidationConfig
from torchtitan.rl.examples.geometry3k import Geometry3kDataset
from torchtitan.rl.generator.generator import Generator
from torchtitan.rl.generator.parallelism import InferenceParallelismConfig
from torchtitan.rl.generator.types import SamplingConfig
from torchtitan.rl.observability.metrics import MetricsProcessor
from torchtitan.rl.rollout.data import IterableRolloutDataLoader
from torchtitan.rl.rollout.rollouter import MessageEnvRolloutWorker, Rollouter
from torchtitan.rl.rollout.rubric import Rubric
from torchtitan.rl.rollout.token_env import TokenEnv
from torchtitan.rl.routing.inter_generator import InterGeneratorRouter
from torchtitan.rl.routing.strategies import (
    LeastLoadedRoutingStrategy,
    RoundRobinRoutingStrategy,
)
from torchtitan.rl.trainer.losses import (
    CISPOLoss,
    DAPOLoss,
    DPPOLoss,
    GRPOLoss,
    IcePopLoss,
    PolicyGradientLoss,
)
from torchtitan.rl.trainer.trainer import Trainer
from torchtitan.rl.trainer.training_batch_builder import TrainingBatchBuilder
from torchtitan_recipes.rl.model_configs import build_rl_model_configs

from panoengine.train.rl.controller import RLTrainer
from panoengine.train.rl.replicas import (
    AsyncInferenceReplica,
    DiLoCoRLReplica,
    HeLoCoAsyncInferenceReplica,
    HeLoCoRLReplica,
    SoloRLReplica,
)
from panoengine.train.rl.selfplay import selfplay_rollouter
from panoengine.train.rl.worker import AsyncInferenceWorker

logger = logging.getLogger(__name__)


def _build_qwen3_5(flavor: str, **kwargs):
    """Qwen3.5 through the engine's own ``models.qwen3_5``, not torchtitan's
    builder: its text flavors drop the vision tower (nothing to train or sync
    for a text task), and its adapter refuses a load that leaves decoder
    weights at their init. Lazy import: the wrapper pulls in the FT stack."""
    from models.qwen3_5 import build_model_config

    return build_model_config(flavor, **kwargs)


#: Model -> its ``build_model_config(flavor, *, parallelism, seq_len,
#: attn_backend)``. ``build_rl_model_configs`` builds the trainer's and the
#: generator's configs from it, each for its own parallelism, with the RL
#: defaults (fp32 lm_head logits: GRPO's ratio compares trainer and generator
#: logprobs).
_MODEL_BUILDERS = {
    "qwen3": _build_qwen3,
    "llama3": _build_llama3,
    "qwen3_5": _build_qwen3_5,
}

#: Chat template per model (the `renderers` package). llama3 keeps the generic
#: "default" template it has always used here. Qwen3.5 needs its own: it emits
#: XML tool calls (``<function=f><parameter=k>v</parameter></function>``), which
#: the qwen3 renderer's JSON parser reads as ``invalid_json`` -- every correct
#: tool call would score as an error. (Upstream's Qwen3.5 RL presets use the
#: qwen3 renderer, which only works because their task has no tools.)
_RENDERER_BY_MODEL = {
    "qwen3": lambda: Qwen3RendererConfig(enable_thinking=False),
    "llama3": lambda: DefaultRendererConfig(),
    "qwen3_5": lambda: Qwen35RendererConfig(enable_thinking=False),
}

_EXAMPLE_CHECKPOINT_DIR = os.path.join(_rl_pkg.__path__[0], "example_checkpoint")

#: Default hf_assets_path per (model, flavor): conventional paths under an
#: example_checkpoint dir the caller downloads a checkpoint into. The control
#: plane always passes --hf_assets_path.
_DEFAULT_HF_ASSETS_PATH = {
    ("qwen3", "0.6B"): os.path.join(_EXAMPLE_CHECKPOINT_DIR, "Qwen3-0.6B"),
    ("qwen3", "1.7B"): os.path.join(_EXAMPLE_CHECKPOINT_DIR, "Qwen3-1.7B"),
    ("qwen3", "4B"): os.path.join(_EXAMPLE_CHECKPOINT_DIR, "Qwen3-4B-Base"),
    ("llama3", "8B"): os.path.join(_EXAMPLE_CHECKPOINT_DIR, "Llama-3.1-8B"),
    ("qwen3_5", "0.8B"): os.path.join(_EXAMPLE_CHECKPOINT_DIR, "Qwen3.5-0.8B"),
    ("qwen3_5", "9B"): os.path.join(_EXAMPLE_CHECKPOINT_DIR, "Qwen3.5-9B"),
}

#: Packed training width (tokens per trainer microbatch = 2 x this) and the
#: model's context bound; alphabet-sort's prompt + 700-token response fits.
_SEQ_LEN = 2048


def _alphabet_sort_rollouter(max_rollout_tokens: int) -> Rollouter.Config:
    """The alphabet-sort example task (torchtitan's own rollouter wiring)."""
    from torchtitan.rl.examples.alphabet_sort.data import AlphabetSortDataset
    from torchtitan.rl.examples.alphabet_sort.env import AlphabetSortEnv
    from torchtitan.rl.examples.alphabet_sort.rubric import RewardAlphabetSort

    return Rollouter.Config(
        training_dataloader=IterableRolloutDataLoader.Config(
            dataset=AlphabetSortDataset.Config(seed=42)
        ),
        validation_dataset=AlphabetSortDataset.Config(seed=99),
        worker=MessageEnvRolloutWorker.Config(
            rubric=Rubric.Config(reward_fns=[RewardAlphabetSort.Config(weight=1.0)]),
            message_env=AlphabetSortEnv.Config(),
            token_env=TokenEnv.Config(max_rollout_tokens=max_rollout_tokens),
        ),
    )


def _optim(lr: float, scheduler: LRSchedulersContainer.Config, **adamw) -> Optim.Config:
    return Optim.Config(
        optimizer=OptimizersContainer.Config(
            optimizers=[AdamW.Config(pattern=r".*", lr=lr, **adamw)]
        ),
        lr_scheduler=scheduler,
    )


def base_rl_config(
    hf_assets_path: str | None = None,
    *,
    model: str = "qwen3",
    flavor: str = "0.6B",
    trainer_parallelism: ParallelismConfig | None = None,
    generator_parallelism: InferenceParallelismConfig | None = None,
    rollouter=None,
    seq_len: int = _SEQ_LEN,
    vision_processor: VisionProcessor.Config | None = None,
) -> RLTrainer.Config:
    """Shared base RLTrainer config: stock GRPO loss, no metric backends.

    ``model``/``flavor`` select the model (via ``_MODEL_BUILDERS``) and the
    default checkpoint path (via ``_DEFAULT_HF_ASSETS_PATH``); hf_assets_path
    overrides the default (e.g. for a fine-tuned checkpoint of the same flavor,
    or any (model, flavor) with no default).

    ``trainer_parallelism``/``generator_parallelism`` default to one GPU per
    role; the model configs are built for them. The GPU mesh the replica
    spawns (and so the GPU count a launch needs) scales with them.

    vLLM's KV-cache budget is deliberately NOT pinned here: it stays at
    ``Generator.Config.gpu_memory_limit``'s own default. Every generator owns a
    disjoint GPU slice, so a lower pin only threw the rest of the card away --
    measured on a decoupled H100 generator: 9.4 GiB used of 79, and vLLM capped
    at ~3.2 concurrent full-length requests while ~68 GiB sat idle. Tune it per
    run instead: `--generator.gpu_memory_limit=0.35` (spec `overrides`), which
    is how a shared box should ask for less.

    ``rollouter`` is the task bundle (dataset + reward rubric + environment, a
    ``Rollouter.Config``); it defaults to the alphabet-sort example task and
    flows through ``wrap_replica`` unchanged, so a different task/reward needs
    no coordinator changes.

    ``vision_processor`` is the image preprocessing a flavor with a vision tower
    (``*_mm``) needs, shared by the renderer, the generator and the trainer.
    """
    if model not in _MODEL_BUILDERS:
        raise ValueError(
            f"unknown RL model {model!r} (known: {sorted(_MODEL_BUILDERS)}); add "
            "it to _MODEL_BUILDERS/_RENDERER_BY_MODEL in this file"
        )
    resolved_hf_assets_path = hf_assets_path or _DEFAULT_HF_ASSETS_PATH.get(
        (model, flavor)
    )
    if resolved_hf_assets_path is None:
        raise ValueError(
            f"no default hf_assets_path for {model} {flavor!r}; add one to "
            "_DEFAULT_HF_ASSETS_PATH in this file or pass hf_assets_path "
            "explicitly"
        )
    if trainer_parallelism is None:
        trainer_parallelism = ParallelismConfig(data_parallel_shard_degree=1)
    if generator_parallelism is None:
        generator_parallelism = InferenceParallelismConfig()
    trainer_model, generator_model = build_rl_model_configs(
        _MODEL_BUILDERS[model],
        flavor,
        trainer_parallelism=trainer_parallelism,
        generator_parallelism=generator_parallelism,
        seq_len=seq_len,
        attn_backend="varlen",
    )
    loss = GRPOLoss.Config(global_vocab_size=decoder_vocab_size(trainer_model))
    if model == "qwen3_5":
        # Upstream's Qwen3.5 RL recipe chunks the loss over the sequence: the
        # fp32 lm_head over a 248K vocab is ~1 GB of logits per 1K tokens.
        loss = ChunkedLossWrapper.Config(num_chunks=8, loss_fn=loss)
    no_traces = DebugConfig(enable_structured_logging=False)
    return RLTrainer.Config(
        hf_assets_path=resolved_hf_assets_path,
        vision_processor=vision_processor,
        async_loop=AsyncLoopConfig(
            num_training_steps=10,
            num_prompts_per_train_step=5,
            num_samples_per_prompt=8,
            # decentralized_rl replicas drive a windowed loop
            # (RLControllerMixin), so no off-policy buffering: target 0 sizes the
            # active buffer to exactly one step's groups, whose slots free only
            # after the post-step weight pull, so every group is generated under
            # the just-published policy. windowed_fifo_batches=1 is FIFO by batch
            # (None would be greedy, taking any finished group).
            target_offpolicy_steps=0,
            windowed_fifo_batches=1,
            # Training batches reach the trainer inside Monarch messages, not
            # over RDMA: an island may have no RDMA NIC, and the builder runs on
            # the trainer's own host.
            training_batch_builder=TrainingBatchBuilder.Config(
                rdma_min_tensor_bytes=None
            ),
            # Greedy, on a fixed set: the curve that should trend up.
            validation=ValidationConfig(steps=20, temperature=0.0),
        ),
        rollouter=(
            rollouter if rollouter is not None else _alphabet_sort_rollouter(seq_len)
        ),
        renderer=from_renderers(_RENDERER_BY_MODEL[model]()),
        generator_router=InterGeneratorRouter.Config(
            strategy=RoundRobinRoutingStrategy.Config()
        ),
        metrics=MetricsProcessor.Config(),
        trainer=Trainer.Config(
            model=trainer_model,
            # Structured-logging JSONL traces are a debugging aid that costs
            # real disk (hundreds of MB/hour per actor); off by default here
            # since decentralized_rl runs are typically many-hour, many-actor swarms.
            debug=no_traces,
            optim=_optim(
                2e-6, LRSchedulersContainer.Config(warmup_steps=2, decay_type="linear")
            ),
            training=TrainingConfig(
                # Packed RL batches change their varlen metadata every step, which
                # graph capture cannot replay (upstream's RL presets all
                # disable it too).
                disable_accelerator_graphs=True,
                num_tokens_per_microbatch_per_dp_rank=2 * seq_len,
            ),
            parallelism=trainer_parallelism,
            checkpointer=CheckpointManager.Config(
                initial_load_in_hf=True,
                interval=10,
                last_save_model_only=False,
                # A full checkpoint (fp32 params + AdamW state) is ~12 bytes per
                # parameter: ~108 GB at 9B. torchtitan's default keeps 10 of
                # them, which filled a 2 TB node within one long run. The newest
                # plus one fallback (in case a write is interrupted) is enough
                # to resume.
                keep_latest_k=2,
            ),
            loss=loss,
        ),
        generator=Generator.Config(
            model=generator_model,
            debug=copy.deepcopy(no_traces),
            parallelism=generator_parallelism,
            checkpointer=None,
            # Full-vocabulary sampling: top-p needs a top-k (the loss replays
            # each token's kept set), and upstream's recipe samples this way.
            sampling=SamplingConfig(temperature=0.8, max_tokens=700),
        ),
    )


def wrap_replica(cls, base: RLTrainer.Config, **kwargs):
    """Copy every field of a plain RLTrainer.Config ``base`` into ``cls.Config``
    (one of the coordinator Configs, each a strict superset of RLTrainer.Config),
    plus the coordinator-specific extras in ``kwargs`` (sync_every,
    num_replicas, should_quantize, ...). Avoids repeating the full field list
    in every config function.

    A coordinator Config may redeclare a base field with a different default
    (PureLearnerReplica: ``num_generators = 0``). For a field the caller left
    at the base default and did not pass in kwargs, the coordinator's
    redeclared default wins -- blindly copying the base's untouched value
    would silently defeat the redeclaration. A value the caller explicitly
    set on ``base`` still copies through (and still trips the coordinator's
    validation if incompatible)."""
    base_fields = {}
    base_defaults = {}
    for f in dataclasses.fields(base):
        base_fields[f.name] = getattr(base, f.name)
        base_defaults[f.name] = f.default
    for f in dataclasses.fields(cls.Config):
        if (
            f.name not in kwargs
            and f.name in base_fields
            and f.default is not dataclasses.MISSING
            and base_defaults[f.name] is not dataclasses.MISSING
            and f.default != base_defaults[f.name]
            and base_fields[f.name] == base_defaults[f.name]
        ):
            base_fields[f.name] = f.default
    base_fields.update(kwargs)
    return cls.Config(**base_fields)


# === Presets =================================================================
#
# A preset is named ``<strategy>[_<task>]_<model>_<size>``, e.g.
# rl_heloco_qwen3_5_9b or rl_heloco_async_inference_worker_dapo_math_qwen3_4b.
# The tasks: dapo_math (Qwen3, text), geometry3k (Qwen3.5-0.8B with its vision
# tower: a diagram per problem), distill_math (Qwen3: GSM8K, scored by a teacher) and
# selfplay_math (proposer-solver self-play: selfplay.py).
# The names are the API (specs pin them, controld getattr()s them, derives the
# generator preset by inserting "_worker" after the strategy segment, and reads
# the size off the suffix), so they are all defined -- but generated from the
# tables below rather than written out per strategy x model x task. One preset
# exists per strategy and per _DEFAULT_HF_ASSETS_PATH entry.
#
# A preset takes keyword overrides from Python: any base_rl_config argument
# (seq_len, hf_assets_path, flavor, trainer_parallelism, ...) or any field of
# the strategy's Config (sync_every, num_outer_steps, group_size, ...). From
# the command line only the two parallelism parameters and ``loss`` are
# reachable; every other flag sets a field of the returned config.

#: The policy losses a trainer preset's ``loss`` parameter picks by name
#: (``--loss=icepop``); torchtitan's rl/trainer/losses/README.md compares them.
#: Left unset, a preset keeps its own: DAPO for the dapo_math presets, GRPO for
#: the rest.
_POLICY_LOSSES = {
    "grpo": GRPOLoss,
    "dapo": DAPOLoss,
    "icepop": IcePopLoss,
    "cispo": CISPOLoss,
    "dppo": DPPOLoss,
}


def _set_policy_loss(cfg, name: str) -> None:
    """Swap the trainer's policy loss for the one ``name`` picks, in place. The
    preset's loss chunking and the settings every policy loss shares carry
    over; the new loss's own settings start at its defaults, and flags can set
    them after (``--trainer.loss.ratio_mask_high=4``). Naming the preset's own
    loss keeps it as the preset tuned it (dapo_math's clip-higher bound)."""
    if name not in _POLICY_LOSSES:
        raise ValueError(f"--loss={name}: one of {sorted(_POLICY_LOSSES)}")
    trainer = getattr(cfg, "trainer", None)
    if trainer is None:
        raise ValueError(
            f"--loss={name}: a worker preset trains nothing; give it to the trainer"
        )
    holder, attr = trainer, "loss"
    if isinstance(trainer.loss, ChunkedLossWrapper.Config):
        holder, attr = trainer.loss, "loss_fn"
    current = getattr(holder, attr)
    wanted = _POLICY_LOSSES[name].Config
    if type(current) is not wanted:
        shared = dataclasses.fields(PolicyGradientLoss.Config)
        setattr(holder, attr, wanted(**{f.name: getattr(current, f.name) for f in shared}))
    logger.info("--loss=%s: the trainer uses %s", name, _POLICY_LOSSES[name].__name__)


#: Strategy segment -> (Config class, role, values that differ from that
#: Config's own defaults). The classes' docstrings describe each strategy.
#: "colocated": every island runs its own trainer + generators (2 GPUs at the
#: default TP=1). "learner": a pure-learner trainer (no local vLLM) fed by a
#: remote worker pool through the rollout queue. "worker": that pool's
#: generator process, no trainer actor at all.
_STRATEGIES = {
    "rl_solo": (SoloRLReplica, "colocated", {}),
    "rl_diloco": (DiLoCoRLReplica, "colocated", {}),
    "rl_heloco": (HeLoCoRLReplica, "colocated", {"should_quantize": True}),
    "rl_async_inference": (AsyncInferenceReplica, "learner", {}),
    "rl_heloco_async_inference": (
        HeLoCoAsyncInferenceReplica,
        "learner",
        {"should_quantize": True},
    ),
    # 4 groups (32 sequences) in flight: at the default 2, four L40S workers
    # made ~31 groups/min against a 9B H200:2 trainer's ~44 with their KV
    # cache 8% full (run a8acf96f4daa) -- generation was latency-bound.
    "rl_async_inference_worker": (
        AsyncInferenceWorker,
        "worker",
        {"groups_per_round": 4},
    ),
    # Bigger rounds, so a small pool fills several trainers' windows quickly.
    "rl_heloco_async_inference_worker": (
        AsyncInferenceWorker,
        "worker",
        {"groups_per_round": 8},
    ),
}

#: Per-(model, flavor) layout. Qwen3.5-9B is sized for an H100:8 island: the
#: fp32 trainer state alone is ~144 GB, so the trainer runs TP=4 (~36 GB/GPU;
#: its 4 KV heads cap TP at 4) next to four TP=1 generators. num_generators
#: only applies to colocated islands; a decoupled launch sets the trainer's TP
#: from the island's GPU count (controld), so this is only its default.
_LAYOUT = {
    ("qwen3_5", "9B"): {
        "trainer_parallelism": ParallelismConfig(
            data_parallel_shard_degree=1, tensor_parallel_degree=4
        ),
        "num_generators": 4,
    },
}

#: DAPO-Math budgets: 8K response inside a 10K packed context.
_DAPO_MATH_SEQ_LEN = 10240
_DAPO_MATH_MAX_RESPONSE_TOKENS = 8192


def _dapo_math_rollouter(max_total_tokens: int) -> Rollouter.Config:
    """Upstream's DAPO-Math task wiring (its ``_dapo_math_rollouter_config``):
    DAPO-Math-17k train, all 30 AIME 2025 problems for validation, a binary
    Math-Verify reward, single-turn rollouts within ``max_total_tokens``."""
    # Lazy: the rubric imports math_verify at module level. A top-level import
    # here would take the WHOLE registry down without it -- every preset,
    # alphabet-sort included -- and the loader reports that as a missing
    # preset.
    from torchtitan.rl.examples.dapo_math.data import AIME2025Dataset, DapoMathDataset
    from torchtitan.rl.examples.dapo_math.env import DapoMathEnv
    from torchtitan.rl.examples.dapo_math.rubric import RewardMathVerify
    from torchtitan.rl.rollout.advantage import AdvantageEstimator

    return Rollouter.Config(
        training_dataloader=IterableRolloutDataLoader.Config(
            dataset=DapoMathDataset.Config()
        ),
        validation_dataset=AIME2025Dataset.Config(num_samples=30),
        worker=MessageEnvRolloutWorker.Config(
            rubric=Rubric.Config(
                reward_fns=[RewardMathVerify.Config(weight=1.0)],
                error_reward=0.0,
            ),
            message_env=DapoMathEnv.Config(),
            token_env=TokenEnv.Config(
                max_rollout_tokens=max_total_tokens, max_num_turns=1
            ),
            advantage=AdvantageEstimator.Config(should_std_normalize=False),
        ),
    )


def _apply_dapo_math(cfg: RLTrainer.Config, *, colocated: bool) -> None:
    """Overlay the single-node DAPO-Math reference recipe
    (torchtitan_recipes/rl/dapo_math.py, the Qwen3-4B presets) onto a
    base_rl_config, in place, so ``rl_heloco_dapo_math_qwen3_4b`` is
    upstream's recipe run on N replicas with no override pile.

    Everything the reference sets that is not a single-node topology choice is
    here: the task (DAPO-Math-17k train / AIME 2025 validation, math-verify
    reward), thinking on, temperature/top-p 1.0, the 8K response / 10K packing
    budgets, DAPO clip [0.2, 0.28] (arXiv:2503.14476) under a chunked loss,
    the 8 prompts x 16 samples train step at up to 4 steps of lag, and the 1e-6
    CONSTANT LR with betas (0.9, 0.98).

    Not carried over: ``num_generators`` and the trainer's tensor-parallel
    degree (topology, owned by the launcher and the island's GPU count), and
    the reference's vLLM cudagraph capture (a memory and warmup tradeoff that
    is not the recipe).

    Needs math-verify on every island that scores rollouts (and the hub).
    """
    seq_len = cfg.trainer.model.max_context_length
    cfg.rollouter = _dapo_math_rollouter(seq_len)
    cfg.renderer = from_renderers(Qwen3RendererConfig(enable_thinking=True))
    cfg.generator.sampling.temperature = 1.0
    cfg.generator.sampling.top_p = 1.0
    cfg.generator.sampling.max_tokens = _DAPO_MATH_MAX_RESPONSE_TOKENS
    # The packed width is ONE sequence per rank, and at this length that is not
    # a tuning preference: measured on an H200, a 4B trainer peaks at 112 GiB at
    # one 10K sequence and OOMs a 140 GiB card at two (there is no activation
    # checkpointing in this config). base_rl_config's 2x is sized for
    # alphabet-sort's 2048-token budget, not a 10K one.
    cfg.trainer.training.num_tokens_per_microbatch_per_dp_rank = seq_len
    cfg.async_loop.validation.steps = 30  # all of AIME 2025
    # The reference train step: 8 prompt groups x 16 samples = 128 rollouts.
    # A worker preset takes this as its group_size (see _build).
    cfg.async_loop.num_prompts_per_train_step = 8
    cfg.async_loop.num_samples_per_prompt = 16
    cfg.trainer.loss = ChunkedLossWrapper.Config(
        num_chunks=8,
        loss_fn=DAPOLoss.Config(
            ratio_clip_low=0.2,
            ratio_clip_high=0.28,
            global_vocab_size=decoder_vocab_size(cfg.trainer.model),
        ),
    )
    # 1e-6 held CONSTANT (warmup 0, floor factor 1.0) -- base_rl_config's
    # 2e-6 warmup+linear-decay is alphabet-sort's schedule, not this recipe's.
    cfg.trainer.optim = _optim(
        1e-6,
        LRSchedulersContainer.Config(warmup_steps=0, min_lr_factor=1.0),
        betas=(0.9, 0.98),
        weight_decay=0.1,
    )
    if not colocated:
        # A pure learner consumes the shared queue, where lag is bounded by
        # max_staleness, and has no local generator pool to route between.
        return
    # The reference's rollout lag. base_rl_config pins 0 -- fully on-policy,
    # which caps in-flight work at ONE train step's worth (128 sequences) and
    # leaves a replica's generators idle waiting for each publish. At 4 the cap
    # is 640; the loss is importance-sampling corrected (_batch_staleness), so
    # the lag is priced in rather than silently biasing the update. Keep it
    # below sync_every so the deepest stale sample still sits INSIDE a window
    # instead of straddling a parameter-server merge.
    cfg.async_loop.target_offpolicy_steps = 4
    # base_rl_config pins FIFO-by-batch for the on-policy default; the
    # reference recipe uses upstream's greedy default, so restore it here.
    cfg.async_loop.windowed_fifo_batches = None
    # Generators finish at different times under an 8K budget; round-robin
    # hands work to a generator that is still busy.
    cfg.generator_router.strategy = LeastLoadedRoutingStrategy.Config()


#: Distillation's answer budget: GSM8K's worked answers take a few hundred tokens.
_DISTILL_MATH_MAX_RESPONSE_TOKENS = 1024


def _apply_distill_math(cfg: RLTrainer.Config) -> None:
    """Overlay the distillation task onto a base_rl_config, in place: GSM8K's training
    problems, scored by DAPO-Math's Math-Verify reward, with the first 200 of its test
    problems held out for validation. The student samples at temperature 1 over the
    whole vocabulary, as distilling from a teacher needs (teacher.py); the teacher
    itself is the run's (--teacher.url and --teacher.model).

    Needs math-verify on every island that scores rollouts (and the hub)."""
    from torchtitan.rl.examples.dapo_math.env import DapoMathEnv
    from torchtitan.rl.examples.dapo_math.rubric import RewardMathVerify

    from panoengine.train.rl.gsm8k import Gsm8kDataset

    cfg.rollouter = Rollouter.Config(
        training_dataloader=IterableRolloutDataLoader.Config(dataset=Gsm8kDataset.Config()),
        validation_dataset=Gsm8kDataset.Config(split="test[:200]", shuffle=False),
        worker=MessageEnvRolloutWorker.Config(
            rubric=Rubric.Config(
                reward_fns=[RewardMathVerify.Config(weight=1.0)], error_reward=0.0
            ),
            message_env=DapoMathEnv.Config(),
            token_env=TokenEnv.Config(
                max_rollout_tokens=cfg.trainer.model.max_context_length, max_num_turns=1
            ),
        ),
    )
    cfg.generator.sampling.temperature = 1.0
    cfg.generator.sampling.top_p = 1.0
    cfg.generator.sampling.max_tokens = _DISTILL_MATH_MAX_RESPONSE_TOKENS
    cfg.async_loop.validation.steps = 200


#: Geometry3K's responses: upstream's recipe budget. A diagram takes 64-700 image
#: tokens (median 96) of the 2048-token context.
_GEOMETRY3K_MAX_RESPONSE_TOKENS = 1024
#: The largest image the preset feeds the model, in pixels (896 x 896): 784 image tokens,
#: which leaves room for the problem and a 1024-token answer in the 2048-token context.
#: A larger image is scaled down to it. Geometry3K's diagrams all fit as they are.
_MAX_IMAGE_PIXELS = 802_816
#: Where the dataset writes the images it reads from the Hugging Face release, on each
#: machine that renders prompts: a folder per dataset under it. The prompt carries the
#: image's bytes from there on.
_GEOMETRY3K_IMAGE_DIR = "./assets/datasets/geometry3k/images"


class Geometry3kDatasetOwnImageDir(Geometry3kDataset):
    """Upstream's Geometry3K dataset, with the images of each dataset in a folder of
    their own under ``image_dir``. Upstream skips an image file that is already there, so
    two datasets in one folder would show the second one's problems with the first one's
    images."""

    @dataclasses.dataclass(kw_only=True, slots=True)
    class Config(Geometry3kDataset.Config):
        pass

    def __init__(self, config: Config) -> None:
        # shortcut: keyed by the dataset's path, so a dataset changed in place under the
        # same path keeps its old images; key by the images' bytes if that bites.
        folder = hashlib.sha256(config.path.encode()).hexdigest()[:16]
        super().__init__(
            dataclasses.replace(config, image_dir=os.path.join(config.image_dir, folder))
        )


def _apply_geometry3k(cfg: RLTrainer.Config) -> None:
    """Overlay upstream's Geometry3K task (torchtitan_recipes/rl/geometry3k.py) onto a
    base_rl_config of a model with a vision tower, in place: a geometry diagram and its
    problem, the final answer graded by Math-Verify, and the renderer that reads images.
    The vision processor comes with the model (``_build``): the Config refuses a model
    with a vision tower and no vision processor.

    Images stay inline once a prompt is rendered: the rollout worker reads each diagram
    from its own copy of the dataset and the prompt carries the file's bytes, through the
    generator, the rollout batch and the trainer's packing. No path crosses machines.
    """
    # Lazy, like the dapo_math task: the reward imports math_verify at module level.
    from renderers import CustomRendererConfig
    from torchtitan.rl.examples.dapo_math import RewardMathVerify
    from torchtitan.rl.examples.geometry3k import Geometry3kEnv

    seq_len = cfg.trainer.model.max_context_length
    cfg.rollouter = Rollouter.Config(
        training_dataloader=IterableRolloutDataLoader.Config(
            dataset=Geometry3kDatasetOwnImageDir.Config(
                split="train", image_dir=_GEOMETRY3K_IMAGE_DIR, seed=42
            )
        ),
        validation_dataset=Geometry3kDatasetOwnImageDir.Config(
            split="test", image_dir=_GEOMETRY3K_IMAGE_DIR, seed=99
        ),
        worker=MessageEnvRolloutWorker.Config(
            rubric=Rubric.Config(reward_fns=[RewardMathVerify.Config(weight=1.0)]),
            message_env=Geometry3kEnv.Config(),
            token_env=TokenEnv.Config(max_rollout_tokens=seq_len),
        ),
    )
    cfg.renderer = from_renderers(
        CustomRendererConfig(
            import_path="torchtitan.models.qwen3_5.renderer.Qwen35ImageRefRenderer",
            enable_thinking=False,
        )
    )
    cfg.generator.sampling.temperature = 1.0
    cfg.generator.sampling.max_tokens = _GEOMETRY3K_MAX_RESPONSE_TOKENS
    # Linear-attention (GDN) CUDA graphs need capture sizes <= max_model_len.
    cfg.generator.max_num_batched_tokens = seq_len


_BASE_RL_CONFIG_ARGS = frozenset(inspect.signature(base_rl_config).parameters)


def _build(strategy: str, model: str, flavor: str, task: str | None, **kwargs):
    """Build one preset: base_rl_config, the task overlay, then the strategy's
    Config. ``kwargs`` win over every table default."""
    cls, role, overrides = _STRATEGIES[strategy]
    kwargs = {"model": model, "flavor": flavor, **overrides, **kwargs}
    layout = copy.deepcopy(_LAYOUT.get((kwargs["model"], kwargs["flavor"]), {}))
    kwargs = {**layout, **kwargs}
    if task == "dapo_math":
        kwargs.setdefault("seq_len", _DAPO_MATH_SEQ_LEN)
    if task == "geometry3k":
        # The published checkpoint ships the vision tower; the _mm flavor keeps it.
        key = (kwargs["model"], kwargs["flavor"])
        kwargs.setdefault("hf_assets_path", _DEFAULT_HF_ASSETS_PATH.get(key))
        kwargs["flavor"] += "_mm"
        # One processor for the renderer, the generator and the trainer: they must agree
        # on every image's size.
        resize = QWEN3_5_VISION_PROCESSOR_KWARGS["resize"]
        kwargs.setdefault(
            "vision_processor",
            VisionProcessor.Config(
                **{
                    **QWEN3_5_VISION_PROCESSOR_KWARGS,
                    "resize": dataclasses.replace(resize, max_pixels=_MAX_IMAGE_PIXELS),
                }
            ),
        )
    if role != "colocated":
        kwargs.pop("num_generators", None)  # no local generators in this role
    base = base_rl_config(
        **{k: kwargs.pop(k) for k in _BASE_RL_CONFIG_ARGS & kwargs.keys()}
    )
    if task == "dapo_math":
        _apply_dapo_math(base, colocated=role == "colocated")
    if task == "distill_math":
        _apply_distill_math(base)
    if task == "geometry3k":
        _apply_geometry3k(base)
    if role == "worker":
        # A worker emits whole GRPO groups; a trainer expecting N siblings
        # cannot use groups of any other size.
        kwargs.setdefault("group_size", base.async_loop.num_samples_per_prompt)
        return AsyncInferenceWorker.Config(
            hf_assets_path=base.hf_assets_path,
            generator=base.generator,
            precision=base.precision,
            num_topk_logprobs=base.num_topk_logprobs,
            rollouter=base.rollouter,
            renderer=base.renderer,
            vision_processor=base.vision_processor,
            **kwargs,
        )
    # Run-bound by wall clock unless a step count is given (exactly one is set).
    kwargs.setdefault("train_seconds", 0.0 if kwargs.get("num_outer_steps") else 3600.0)
    return wrap_replica(cls, base, **kwargs)


def _register(namespace: dict, strategy, model, flavor, task, build, apply=None):
    """Define the preset ``<strategy>[_<task>]_<model>_<size>`` in
    ``namespace``: ``build(**kwargs)``, then ``apply`` if given."""
    size = flavor.lower().replace(".", "_")
    name = "_".join(filter(None, (strategy, task, model, size)))

    def preset(
        *,
        trainer_parallelism=None,
        generator_parallelism=None,
        loss: str | None = None,
        **kwargs,
    ):
        # Named parameters, so the loader can see them and pass the
        # --trainer.parallelism.* / --generator.parallelism.* flags in here (the
        # model configs are built for them) and --loss (see _POLICY_LOSSES).
        layout = {
            "trainer_parallelism": trainer_parallelism,
            "generator_parallelism": generator_parallelism,
        }
        cfg = build(**{k: v for k, v in layout.items() if v is not None}, **kwargs)
        cfg = apply(cfg) if apply else cfg
        if loss is not None:  # after an overlay's apply: the run's choice wins
            _set_policy_loss(cfg, loss)
        return cfg

    preset.__name__ = preset.__qualname__ = name
    preset.__module__ = namespace["__name__"]
    preset.__doc__ = f"{strategy} on {model} {flavor}" + (f" ({task})" if task else "")
    namespace[name] = preset


def register_task(namespace: dict, task: str, apply, *, model: str, **kwargs) -> None:
    """For a code overlay: define ``<strategy>_<task>_<model>_<size>`` in
    ``namespace`` (the overlay's ``globals()``) for every strategy and every
    checkpoint of ``model`` -- the engine preset built with ``kwargs`` (e.g.
    ``seq_len``), then passed through ``apply``, which returns the config.
    ``apply`` gets trainer and worker Configs alike, so it should only set what
    both carry (rollouter, renderer, generator)."""
    for strategy in _STRATEGIES:
        for m, flavor in _DEFAULT_HF_ASSETS_PATH:
            if m == model:
                build = functools.partial(_build, strategy, m, flavor, None, **kwargs)
                _register(namespace, strategy, m, flavor, task, build, apply)


for _strategy in _STRATEGIES:
    for _model, _flavor in _DEFAULT_HF_ASSETS_PATH:
        _args = (_strategy, _model, _flavor)
        _register(globals(), *_args, None, functools.partial(_build, *_args, None))
        if _model == "qwen3":  # the recipe pins the Qwen3 (thinking) renderer
            _build_dapo = functools.partial(_build, *_args, "dapo_math")
            _register(globals(), *_args, "dapo_math", _build_dapo)
            # Qwen3 sizes share a tokenizer, so a bigger one can teach a smaller one.
            _build_distill = functools.partial(_build, *_args, "distill_math")
            _register(globals(), *_args, "distill_math", _build_distill)
        if (_model, _flavor) == ("qwen3_5", "0.8B"):  # the smallest model that sees
            _build_vision = functools.partial(_build, *_args, "geometry3k")
            _register(globals(), *_args, "geometry3k", _build_vision)


def _apply_selfplay_math(cfg):
    """The selfplay_math task on a preset: the model writes arithmetic problems and
    solves them (selfplay.py), and validates on 64 fixed problems."""
    cfg.rollouter = selfplay_rollouter(_SEQ_LEN)
    if hasattr(cfg, "async_loop"):  # a trainer: a worker runs no validation
        cfg.async_loop.validation.steps = 64
    return cfg


register_task(globals(), "selfplay_math", _apply_selfplay_math, model="qwen3")
