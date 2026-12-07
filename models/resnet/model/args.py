from dataclasses import dataclass
from typing import Any, Literal, Mapping, Optional

import math
from torch import nn

from torchtitan.models.base.model import BaseModel
from torchtitan.models.base.module import Module


# This is ResNetModel.Config; build() comes from Configurable and constructs
# ResNetModel(config=...).
@dataclass(kw_only=True, slots=True)
class ResNetModelArgs(BaseModel.Config):
    """
    Configuration for building a ResNet-50 backbone.
    """
    num_classes: int = 10
    n_layers: int = 4  # number of layers to include (max 4)
    block: Literal["ResidualBlock", "BottleNeckBlock"] = "ResidualBlock"
    layers: Optional[list[int]] = None  # number of blocks in each layer
    max_context_length: int = 32
    """CIFAR-10's image side. The trainer hands it to the FLOPs estimator as
    ``seq_len``; nothing reads it as a sequence length."""

    def get_parameter_counts(self, model: Module) -> tuple[int, int]:
        n = sum(p.numel() for p in model.parameters())
        return n, n

    def build_flops_estimator(self, model: Module, *, seq_len: int):
        """Training FLOPs of a microbatch: 3x the forward (backward is ~2x)."""
        per_image = 3 * _forward_flops(model, seq_len)

        def estimate(input_dict: Mapping[str, Any]) -> int:
            return int(per_image * input_dict["input"].shape[0])

        return estimate


def _forward_flops(model: nn.Module, side: int) -> float:
    """Forward FLOPs of one ``side`` x ``side`` image."""
    nflops = 0.0

    in_channels = 3
    h, w = side, side

    for layer in model.modules():
        if isinstance(layer, nn.Conv2d):
            k_h, k_w = layer.kernel_size
            s_h, s_w = layer.stride
            p_h, p_w = layer.padding
            g = layer.groups
            out_channels = layer.out_channels

            # compute output spatial dimensions
            h_out = math.floor((h + 2*p_h - k_h) / s_h + 1)
            w_out = math.floor((w + 2*p_w - k_w) / s_w + 1)

            # FLOPs for this conv: 2 * Cout * Hout * Wout * (Cin/group) * Kh * Kw
            nflops += 2 * out_channels * h_out * w_out * (in_channels / g) * k_h * k_w

            # output of this layer will be input to next
            in_channels = out_channels
            h, w = h_out, w_out

        elif isinstance(layer, nn.Linear):
            nflops += 2 * layer.in_features * layer.out_features

    return nflops
