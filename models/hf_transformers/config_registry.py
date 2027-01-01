# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# The HF repo id is NOT baked into presets — it arrives as the ``hf_model``
# parameter (``--hf_model``, from RunSpec.model.hf_model), so two presets cover
# all models. The backend reads that repo's config.json while the preset builds.

from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.components.loss import CrossEntropyLoss
from torchtitan.components.optim import LRSchedulersContainer, Optim
from torchtitan.config import CommConfig, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import DefaultActivationRematConfig
from torchtitan.experiments.torchft.checkpoint import TorchFTCheckpointManager
from torchtitan.experiments.transformers_modeling_backend import TitanModelConfig
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.observability.profiler import KinetoTraceProfiler, Profiler

from panoengine.train.config import EngineTrainer
from panoengine.train.dpo import preference_preset
from panoengine.train.strategies import adamw, semi_sync

from . import _untied_flavor, build_model_config


def hf_debugmodel(
    seq_len: int = 2048,
    *,
    hf_model: str = "Qwen/Qwen3-0.6B",
    parallelism: ParallelismConfig | None = None,
) -> EngineTrainer.Config:
    # hf_model is the architecture donor for smoke tests; the debugmodel flavor
    # re-applies tiny dims (dim=256, 2 layers) after the HF config load.
    model = build_model_config("debugmodel", seq_len=seq_len, hf_model=hf_model)
    return EngineTrainer.Config(
        loss=CrossEntropyLoss.Config(),
        hf_assets_path="tests/assets/tokenizer",
        dump_folder="./outputs",
        profiler=Profiler.Config(),
        metrics=MetricsProcessor.Config(log_freq=1),
        model=model,
        optim=Optim.Config(
            optimizer=adamw(lr=8e-4, eps=1e-8),
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=2,
                decay_ratio=0.8,
                decay_type="linear",
                min_lr_factor=0.0,
            ),
            max_norm=1.0,
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=8 * seq_len,
            steps=100,
        ),
        dataloader=GrainDataLoader.Config(
            dataset=ConcatThenSplitPackingConfig(dataset=DATASETS["c4_test"]),
        ),
        parallelism=parallelism or ParallelismConfig(),
        checkpointer=TorchFTCheckpointManager.Config(
            enable_ft_dataloader_checkpoints=False,
            folder="checkpoint",
            interval=10,
            last_save_model_only=False,
            export_dtype="float32",
        ),
        activation_remat=DefaultActivationRematConfig(),
        comm=CommConfig(train_timeout_seconds=15),
        fault_tolerance=semi_sync(num_fragments=1),  # no fragment_fn: whole-model DiLoCo
    )


def hf_full(
    seq_len: int = 8192,
    *,
    hf_model: str = "",
    parallelism: ParallelismConfig | None = None,
) -> EngineTrainer.Config:
    # hf_model is required (RunSpec.model.hf_model); hf_assets_path too, which
    # the launcher derives (--hf_assets_path).
    model = build_model_config("full", seq_len=seq_len, hf_model=hf_model)
    return EngineTrainer.Config(
        loss=CrossEntropyLoss.Config(),
        hf_assets_path="",
        dump_folder="./outputs",
        profiler=Profiler.Config(
            trace=KinetoTraceProfiler.Config(save_folder="profile_trace", freq=100),
        ),
        metrics=MetricsProcessor.Config(log_freq=10),
        model=model,
        optim=Optim.Config(
            optimizer=adamw(lr=3e-4, eps=1e-8),
            lr_scheduler=LRSchedulersContainer.Config(warmup_steps=200),
            max_norm=1.0,
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=1 * seq_len,
            steps=1000,
        ),
        dataloader=GrainDataLoader.Config(
            dataset=ConcatThenSplitPackingConfig(dataset=DATASETS["c4"]),
        ),
        parallelism=parallelism or ParallelismConfig(),
        checkpointer=TorchFTCheckpointManager.Config(
            enable_ft_dataloader_checkpoints=False,
            folder="checkpoint",
            interval=500,
            last_save_model_only=True,
            export_dtype="float32",
        ),
        activation_remat=DefaultActivationRematConfig(),
        fault_tolerance=semi_sync(num_fragments=1),  # no fragment_fn: whole-model DiLoCo
    )


def hf_finetune(
    seq_len: int = 8192,
    *,
    hf_model: str = "",
    parallelism: ParallelismConfig | None = None,
) -> EngineTrainer.Config:
    """Full-parameter FINE-TUNING of any dense CausalLM repo: hf_full's
    architecture (the repo's real dims from config.json) plus the repo's
    pretrained safetensors loaded at startup via the backend's state-dict
    adapter. The control plane fetches the weights into hf_assets_path before
    launch; the launcher scopes the checkpoint folder per run/replica like the
    LoRA presets."""
    config = hf_full(seq_len, hf_model=hf_model, parallelism=parallelism)
    # Full fine-tuning moves every weight: ~10x cooler than the pretrain
    # schedule (3e-4) or gradients shear the pretrained features off.
    config.optim.optimizer = adamw(lr=2e-5, eps=1e-8)
    config.optim.lr_scheduler.warmup_steps = 20
    config.enable_checkpoint = True                  # the initial HF-weight load is gated on it
    config.checkpointer.initial_load_in_hf = True   # pretrained safetensors from hf_assets_path
    return config


def hf_dpo(
    seq_len: int = 2048,
    *,
    hf_model: str = "",
    parallelism: ParallelismConfig | None = None,
) -> EngineTrainer.Config:
    """Preference tuning (DPO, panoengine.train.dpo) of every weight of a dense
    CausalLM repo: hf_finetune's model and starting weights, pairs from
    --dataset_path, and a frozen copy of the starting weights as the reference.
    A block-causal mask keeps a pair's two answers from seeing each other."""
    config = hf_finetune(seq_len, hf_model=hf_model, parallelism=parallelism)
    config.model = _untied_flavor(TitanModelConfig(attn_mask_type="block_causal"))
    config.model.load_hf_config(
        hf_model_id=hf_model, max_context_length=seq_len, deterministic=False
    )
    # Full DPO moves every weight on a signal of a few pairs: well below hf_finetune.
    return preference_preset(config, lr=5e-7)
