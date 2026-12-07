# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Text-only Qwen3.5 presets.

torchtitan ships text-only Qwen3.5 flavors (``9B``; the vision variants are
``9B_mm``), and its adapter loads a published checkpoint's decoder into one, so
these presets train the decoder on text without a vision tower.

Run as:  --module models.qwen3_5 --config qwen35_9b
"""

from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optim import LRSchedulersContainer, Optim
from torchtitan.config import TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import FullActivationRematConfig
from torchtitan.experiments.torchft.checkpoint import TorchFTCheckpointManager
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.observability.profiler import Profiler

from panoengine.train.config import EngineTrainer
from panoengine.train.strategies import adamw, semi_sync

from . import build_model_config


def qwen35_debugmodel(
    seq_len: int = 1024, *, parallelism: ParallelismConfig | None = None
) -> EngineTrainer.Config:
    """Tiny Qwen3.5 for smoke tests: exercises the hybrid GatedDeltaNet +
    full-attention stack (and therefore the linear-attention kernels) without a
    real GPU budget. Run this before a 9B to prove the stack imports and steps."""
    parallelism = parallelism or ParallelismConfig()
    model = build_model_config("debugmodel", seq_len=seq_len, parallelism=parallelism)
    return EngineTrainer.Config(
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=decoder_vocab_size(model),
            ),
        ),
        hf_assets_path="./tests/assets/tokenizer",
        dump_folder="./outputs",
        profiler=Profiler.Config(),
        metrics=MetricsProcessor.Config(log_freq=1),
        model=model,
        optim=Optim.Config(
            optimizer=adamw(lr=3e-4),
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=2,
            ),
            max_norm=1.0,
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=4 * model.max_context_length,
            steps=10,
            # Required, not a preference: GatedDeltaNet consumes per-batch
            # document offsets (cu_seqlens), so the forward's auxiliary inputs
            # change shape from step to step and graph capture aborts with
            # "CUDA graph auxiliary input structure must remain constant".
            disable_accelerator_graphs=True,
        ),
        dataloader=GrainDataLoader.Config(
            dataset=ConcatThenSplitPackingConfig(dataset=DATASETS["c4_test"]),
        ),
        parallelism=parallelism,
        checkpointer=TorchFTCheckpointManager.Config(
            enable_ft_dataloader_checkpoints=False,
            folder="checkpoint",
            interval=50,
            last_save_model_only=False,
            export_dtype="float16",
        ),
        activation_remat=FullActivationRematConfig(),
        fault_tolerance=semi_sync(),
    )


def qwen35_9b(
    seq_len: int = 4096, *, parallelism: ParallelismConfig | None = None
) -> EngineTrainer.Config:
    """Qwen3.5-9B's text decoder.

    Parallelism and remat mirror torchtitan's own ``qwen35_9b``: TP=2 with full
    remat.

    Trains from scratch as written. To fine-tune from published weights, set
    ``model.init_from`` on the run spec (e.g. ``Qwen/Qwen3.5-9B``): the control
    plane fetches that repo's safetensors and emits the ``--enable_checkpoint``
    and ``--checkpointer.*`` flags that load them, so this one preset serves both."""
    parallelism = parallelism or ParallelismConfig(tensor_parallel_degree=2)
    model = build_model_config("9B", seq_len=seq_len, parallelism=parallelism)
    return EngineTrainer.Config(
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=decoder_vocab_size(model),
            ),
        ),
        hf_assets_path="./assets/hf/Qwen3.5-9B",
        dump_folder="./outputs",
        profiler=Profiler.Config(),
        metrics=MetricsProcessor.Config(log_freq=10),
        model=model,
        optim=Optim.Config(
            optimizer=adamw(lr=5e-4),
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=20,
            ),
            max_norm=1.0,
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=4 * model.max_context_length,
            steps=1000,
            disable_accelerator_graphs=True,  # see qwen35_debugmodel
        ),
        dataloader=GrainDataLoader.Config(
            dataset=ConcatThenSplitPackingConfig(dataset=DATASETS["c4"]),
        ),
        parallelism=parallelism,
        checkpointer=TorchFTCheckpointManager.Config(
            enable_ft_dataloader_checkpoints=False,
            folder="checkpoint",
            interval=500,
            last_save_model_only=False,
            export_dtype="float16",
        ),
        activation_remat=FullActivationRematConfig(),
        fault_tolerance=semi_sync(),
    )
