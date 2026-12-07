# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.components.loss import CrossEntropyLoss
from torchtitan.components.optim import LRSchedulersContainer, Optim
from torchtitan.config import TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import (
    DefaultActivationRematConfig,
    FullActivationRematConfig,
)
from torchtitan.experiments.torchft.checkpoint import TorchFTCheckpointManager
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.observability.profiler import Profiler

from panoengine.train.config import EngineTrainer
from panoengine.train.strategies import adamw, semi_sync

from . import build_model_config


def qwen3_0_6b(
    seq_len: int = 4096, *, parallelism: ParallelismConfig | None = None
) -> EngineTrainer.Config:
    parallelism = parallelism or ParallelismConfig()
    model = build_model_config("0.6B", seq_len=seq_len, parallelism=parallelism)
    return EngineTrainer.Config(
        loss=CrossEntropyLoss.Config(global_vocab_size=decoder_vocab_size(model)),
        hf_assets_path="./assets/hf/Qwen3-0.6B",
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
            steps=1000,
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
        activation_remat=DefaultActivationRematConfig(),
        fault_tolerance=semi_sync(),
    )


def qwen3_1_7b(
    seq_len: int = 4096, *, parallelism: ParallelismConfig | None = None
) -> EngineTrainer.Config:
    parallelism = parallelism or ParallelismConfig()
    model = build_model_config("1.7B", seq_len=seq_len, parallelism=parallelism)
    return EngineTrainer.Config(
        loss=CrossEntropyLoss.Config(global_vocab_size=decoder_vocab_size(model)),
        hf_assets_path="./assets/hf/Qwen3-1.7B",
        dump_folder="./outputs",
        profiler=Profiler.Config(),
        metrics=MetricsProcessor.Config(log_freq=10),
        model=model,
        optim=Optim.Config(
            optimizer=adamw(lr=8e-4),
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=20,
            ),
            max_norm=1.0,
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=4 * model.max_context_length,
            steps=1000,
        ),
        dataloader=GrainDataLoader.Config(
            dataset=ConcatThenSplitPackingConfig(dataset=DATASETS["c4"]),
        ),
        parallelism=parallelism,
        checkpointer=TorchFTCheckpointManager.Config(
            enable_ft_dataloader_checkpoints=False,
            folder="checkpoint",
            interval=50,
            last_save_model_only=False,
            export_dtype="float16",
        ),
        activation_remat=DefaultActivationRematConfig(),
        fault_tolerance=semi_sync(),
    )


def qwen3_32b(
    seq_len: int = 4096, *, parallelism: ParallelismConfig | None = None
) -> EngineTrainer.Config:
    # Preset for 8 H100 GPUs with 96 GiB memory
    parallelism = parallelism or ParallelismConfig()
    model = build_model_config("32B", seq_len=seq_len, parallelism=parallelism)
    return EngineTrainer.Config(
        loss=CrossEntropyLoss.Config(global_vocab_size=decoder_vocab_size(model)),
        hf_assets_path="./assets/hf/Qwen3-32B",
        dump_folder="./outputs",
        profiler=Profiler.Config(),
        metrics=MetricsProcessor.Config(log_freq=10),
        model=model,
        optim=Optim.Config(
            optimizer=adamw(lr=8e-4),
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=600,
            ),
            max_norm=1.0,
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=2 * model.max_context_length,
            steps=3000,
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


def qwen3_moe_debug(
    seq_len: int = 4096, *, parallelism: ParallelismConfig | None = None
) -> EngineTrainer.Config:
    parallelism = parallelism or ParallelismConfig()
    model = build_model_config("debugmodel_moe", seq_len=seq_len, parallelism=parallelism)
    return EngineTrainer.Config(
        loss=CrossEntropyLoss.Config(global_vocab_size=decoder_vocab_size(model)),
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
        ),
        dataloader=GrainDataLoader.Config(
            dataset=ConcatThenSplitPackingConfig(dataset=DATASETS["c4_test"]),
        ),
        parallelism=parallelism,
        checkpointer=TorchFTCheckpointManager.Config(
            enable_ft_dataloader_checkpoints=False,
            folder="checkpoint",
            interval=10,
            last_save_model_only=False,
            export_dtype="float16",
        ),
        activation_remat=DefaultActivationRematConfig(),
        fault_tolerance=semi_sync(),
    )
