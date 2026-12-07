# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# torchtitan's own fault-tolerant llama3: the native model plus the `_fragment`
# hook DiLoCo splits it with, so every recipe is `models.<pkg>`.
from torchtitan.experiments.torchft.llama3 import build_model_config as _build

from panoengine.train.config import context_parallel


def build_model_config(flavor: str, **kwargs):
    """A llama3 flavor, fault-tolerant, with CP attention when asked."""
    return context_parallel(_build(flavor, **kwargs), kwargs.get("parallelism"))
