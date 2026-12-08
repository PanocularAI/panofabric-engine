from dataclasses import dataclass
from typing import Any

import torch

from torchtitan.components.loss import Loss, LossResult


def cross_entropy_loss(pred: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Cross-entropy loss for image classification.

    Uses sum reduction (not mean) so the trainer can normalize by the global
    sample count (``global_loss_token_counts``) across data-parallel ranks,
    matching how the LLM losses are accounted for. ``pred`` is
    ``[batch, num_classes]`` and ``labels`` is ``[batch]``, so the count equals
    the batch size and ``sum / batch`` recovers the mean cross-entropy.
    """
    return torch.nn.functional.cross_entropy(pred.float(), labels, reduction="sum")


class ResNetCrossEntropyLoss(Loss[torch.Tensor]):
    """Cross-entropy loss for ResNet image classification."""

    @dataclass(kw_only=True, slots=True)
    class Config(Loss.Config):
        pass

    def __init__(self, config: Config):
        del config

    def __call__(
        self,
        pred: torch.Tensor,
        labels: torch.Tensor,
        global_loss_token_counts: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> LossResult:
        loss = cross_entropy_loss(pred, labels)
        if global_loss_token_counts is not None:
            loss = loss / global_loss_token_counts
        return loss, {}
