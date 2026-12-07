# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from torchtitan.components.optim import LRSchedulersContainer, Optim
from torchtitan.config import PrecisionConfig, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.experiments.torchft.checkpoint import TorchFTCheckpointManager
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.observability.profiler import Profiler

from panoengine.train.config import EngineTrainer
from panoengine.train.strategies import adamw, semi_sync

from .datasets.cifar10 import NoTokenizer, cifar10_dataloader
from .model.loss import ResNetCrossEntropyLoss

from . import model_registry


def _resnet_cifar10(
    flavor: str, parallelism: ParallelismConfig | None
) -> EngineTrainer.Config:
    # ResNetModel.parallelize applies data parallelism only, so the trainer's
    # activation_remat default never reaches the model.
    return EngineTrainer.Config(
        tokens_per_sample=1,  # one image: --local_batch_size counts images
        loss=ResNetCrossEntropyLoss.Config(),
        hf_assets_path="",
        tokenizer=NoTokenizer.Config(),
        dump_folder="./outputs",
        profiler=Profiler.Config(),
        metrics=MetricsProcessor.Config(log_freq=1),
        model=model_registry(flavor),
        optim=Optim.Config(
            optimizer=adamw(lr=0.01),
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=2,
                decay_ratio=0.8,
                decay_type="linear",
                min_lr_factor=0.0,
            ),
            max_norm=1.0,
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=64,  # one token per image
            steps=10000,
        ),
        precision=PrecisionConfig(param_dtype="float32"),
        dataloader=cifar10_dataloader(),
        parallelism=parallelism or ParallelismConfig(),
        checkpointer=TorchFTCheckpointManager.Config(
            enable_ft_dataloader_checkpoints=False,
            folder="checkpoint",
            interval=10,
            last_save_model_only=False,
            export_dtype="float32",
        ),
        fault_tolerance=semi_sync(num_fragments=1),
    )


def resnet18_cifar10(*, parallelism: ParallelismConfig | None = None) -> EngineTrainer.Config:
    return _resnet_cifar10("18", parallelism)


def resnet34_cifar10(*, parallelism: ParallelismConfig | None = None) -> EngineTrainer.Config:
    return _resnet_cifar10("34", parallelism)


def resnet50_cifar10(*, parallelism: ParallelismConfig | None = None) -> EngineTrainer.Config:
    return _resnet_cifar10("50", parallelism)


def resnet152_cifar10(*, parallelism: ParallelismConfig | None = None) -> EngineTrainer.Config:
    return _resnet_cifar10("152", parallelism)
