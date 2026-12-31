"""The held-out loss: the run's model scored on data it does not train on.

``--held_out_every=<steps>`` turns it on (``panoengine.train.config`` builds the
validator below from it). Each score is torchtitan's validator over the first
``HELD_OUT_TOKENS`` tokens of the held-out set, read whole on every rank of every
island, one sequence per microbatch: the same tokens for every island and every run,
whatever its batch or its parallel shape (its sequence length aside), so runs compare
on one set. A microbatch of the run's own size would leave out a different partial
last batch, and fit a different number of batches in the budget.

A run that synchronizes scores its GLOBAL model, under ``held_out_loss_global``. The
global copy each semi-sync algorithm keeps beside the island's own weights (torchft
DiLoCo's per-fragment backups; the parameter server's model as this island last
adopted it) goes into the model for the pass and back out after it, so with
fragments, or between syncs, the score is still of the global model as of each
fragment's last sync. A run that does not synchronize scores its only model, under
``held_out_loss``.

Every island scores, at the same step. In lockstep DiLoCo the islands hold the same
global model, so the numbers agree; a pass on one island alone would save no time,
as the others would wait for it at the next sync, and a long one could make the
quorum go on without it.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor
from torchft.local_sgd import DiLoCo
from torchtitan.components.validator import Validator

from panoengine.decentralized.async_diloco import AsyncDiLoCo, _local_shard_slices

__all__ = ["GLOBAL_METRIC", "HELD_OUT_TOKENS", "OWN_METRIC", "HeldOutValidator", "global_model"]

logger = logging.getLogger(__name__)

#: Tokens one score reads: a set shorter than this is read whole, once.
HELD_OUT_TOKENS = 1 << 18
#: The metric of a run that synchronizes: its global model's score.
GLOBAL_METRIC = "held_out_loss_global"
#: The metric of a run that does not: its one model's score.
OWN_METRIC = "held_out_loss"


class HeldOutValidator(Validator):
    """torchtitan's validator, scoring the held-out set as the module docstring says."""

    @dataclass(kw_only=True, slots=True)
    class Config(Validator.Config):
        metric: str = OWN_METRIC
        """The name the score is logged under, which says the model it scored."""

    def __init__(
        self,
        config: Config,
        *,
        seq_len: int,
        metrics_processor: Any,
        parallelism: Any,
        parallelism_context: Any,
        **kwargs: Any,
    ):
        microbatches = parallelism.num_pp_microbatches if parallelism_context.pp_enabled else 1
        # Every rank reads the whole set, one sequence per microbatch.
        kwargs.update(dp_world_size=1, dp_rank=0, num_tokens_per_microbatch=seq_len)
        super().__init__(
            dataclasses.replace(
                config, steps=max(1, HELD_OUT_TOKENS // (seq_len * microbatches))
            ),
            seq_len=seq_len,
            metrics_processor=_HeldOutSink(metrics_processor, config.metric),
            parallelism=parallelism,
            parallelism_context=parallelism_context,
            **kwargs,
        )
        # A set shorter than the budget ends the pass instead of being read again.
        self.dl_config = dataclasses.replace(self.dl_config, repeat=False)
        # The trainer's optimizers, set once the trainer is built: the semi-sync
        # algorithm, and with it the global model, hangs on their step hooks.
        self.optimizers: torch.optim.Optimizer | None = None

    def should_validate(self, step: int) -> bool:
        return step % self.config.freq == 0

    def validate(self, model_parts, step: int) -> None:
        with global_model(self.optimizers):
            super().validate(model_parts, step)


class _HeldOutSink:
    """The trainer's metrics processor as a held-out pass sees it: one number, under
    the metric's own name, to the run's metric loggers (PFMETRICS among them). The
    training window's counters are left alone."""

    def __init__(self, processor: Any, metric: str):
        self._processor = processor
        self._metric = metric
        self.ntokens_since_last_log = 0

    def reset(self) -> None:
        self.ntokens_since_last_log = 0

    def log_validation(self, loss: float, step: int, extra_metrics: Any = None) -> None:
        for sink in self._processor.loggers:
            sink.log({self._metric: loss}, step)
        logger.info("held-out step %d: %s %.4f", step, self._metric, loss)


@contextmanager
def global_model(optimizers: torch.optim.Optimizer | None) -> Iterator[None]:
    """The model holds the run's global model inside, its own weights again after.

    Nothing changes for a run that does not synchronize, or under LocalSGD, which
    averages the weights in place at a sync (``--held_out_every`` is a multiple of
    its sync steps there)."""
    sync = _semi_sync(optimizers) if optimizers is not None else None
    kept: list[tuple[torch.Tensor, torch.Tensor]] = []
    try:
        with torch.no_grad():
            for local, value in _global_values(sync):
                kept.append((local, local.to("cpu", copy=True)))
                local.copy_(value)
        yield
    finally:
        with torch.no_grad():
            for local, own in kept:
                local.copy_(own)


def _semi_sync(optimizers: torch.optim.Optimizer) -> DiLoCo | AsyncDiLoCo | None:
    """The semi-sync algorithm training runs under, found where it hangs: on the
    optimizer's step hooks, the one reference to it the trainer keeps."""
    for hook in optimizers._optimizer_step_post_hooks.values():
        owner = getattr(hook, "__self__", None)
        if isinstance(owner, (DiLoCo, AsyncDiLoCo)):
            return owner
    return None


def _global_values(
    sync: DiLoCo | AsyncDiLoCo | None,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """(this rank's part of a parameter, the global value for that part) per parameter."""
    if isinstance(sync, DiLoCo):
        # A fragment's backup is its global value at its last sync, already this
        # rank's shard.
        for fragment in sync._fragments:
            for name, p in fragment._model_fragment.named_parameters():
                yield _local(p), fragment.original_parameters[name]
    elif isinstance(sync, AsyncDiLoCo):
        # Only the replica's lead keeps the global model, whole: it goes to the other
        # ranks one parameter at a time, as at a sync.
        for name, p in sync._model.named_parameters():
            full = (
                sync._global_params[name]
                if sync._is_lead
                else torch.empty(tuple(p.shape), dtype=p.dtype)
            )
            if sync._replica_pg is not None:
                dist.broadcast(full, src=sync._lead_rank, group=sync._replica_pg)
            local = _local(p)
            yield local, full if local.shape == p.shape else full[_local_shard_slices(p)]


def _local(p: torch.Tensor) -> torch.Tensor:
    """This rank's part of a parameter, sharing its storage."""
    return p.to_local() if isinstance(p, DTensor) else p.data
