# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.components.loss import CrossEntropyLoss
from torchtitan.components.optim import LRSchedulersContainer, Optim
from torchtitan.config import CommConfig, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import DefaultActivationRematConfig
from torchtitan.experiments.torchft.checkpoint import TorchFTCheckpointManager
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.observability.profiler import KinetoTraceProfiler, Profiler

from panoengine.train.config import EngineTrainer
from panoengine.train.strategies import adamw, semi_sync

from . import build_model_config


def llama3_8b(
    seq_len: int = 8192, *, parallelism: ParallelismConfig | None = None
) -> EngineTrainer.Config:
    parallelism = parallelism or ParallelismConfig()
    model = build_model_config("8B", seq_len=seq_len, parallelism=parallelism)
    return EngineTrainer.Config(
        loss=CrossEntropyLoss.Config(global_vocab_size=decoder_vocab_size(model)),
        hf_assets_path="./assets/hf/Llama-3.1-8B",
        dump_folder="./outputs",
        profiler=Profiler.Config(
            trace=KinetoTraceProfiler.Config(save_folder="profile_trace", freq=100),
        ),
        metrics=MetricsProcessor.Config(log_freq=10),
        model=model,
        optim=Optim.Config(
            optimizer=adamw(lr=3e-4),
            lr_scheduler=LRSchedulersContainer.Config(warmup_steps=200),
            max_norm=1.0,
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=1 * model.max_context_length,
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
            last_save_model_only=True,
            export_dtype="float32",
        ),
        activation_remat=DefaultActivationRematConfig(),
        fault_tolerance=semi_sync(),
    )


def llama3_debugmodel(
    seq_len: int = 2048, *, parallelism: ParallelismConfig | None = None
) -> EngineTrainer.Config:
    parallelism = parallelism or ParallelismConfig()
    model = build_model_config("debugmodel", seq_len=seq_len, parallelism=parallelism)
    return EngineTrainer.Config(
        loss=CrossEntropyLoss.Config(global_vocab_size=decoder_vocab_size(model)),
        # The forks are SIBLINGS now, not submodules (no ./torchtitan here).
        # Only a bare local run uses this; the launcher always passes
        # --hf_assets_path explicitly.
        hf_assets_path="../torchtitan/tests/assets/tokenizer",
        dump_folder="./outputs",
        profiler=Profiler.Config(
            trace=KinetoTraceProfiler.Config(
                save_folder="profile_trace", freq=10, active=10, warmup=0
            ),
        ),
        metrics=MetricsProcessor.Config(log_freq=1),
        model=model,
        optim=Optim.Config(
            optimizer=adamw(lr=8e-4),
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=2,
                decay_ratio=0.8,
                decay_type="linear",
                min_lr_factor=0.0,
            ),
            max_norm=1.0,
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=8 * model.max_context_length,
            steps=100,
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
            export_dtype="float32",
        ),
        activation_remat=DefaultActivationRematConfig(),
        comm=CommConfig(train_timeout_seconds=15),
        fault_tolerance=semi_sync(),
    )
