"""The held-out loss: the run's model scored on data it does not train on.

``--held_out_every=<steps>`` turns it on (``panoengine.train.config`` builds the
validator below from it). The held-out set is read once, at start: its first
``HELD_OUT_TOKENS`` tokens, one sequence per microbatch, the same sequences on every
rank of every island, whatever the run's batch or parallel shape (its sequence length
aside), so runs compare on one set. A set that cannot be read, or holds no full
sequence, stops the run there rather than at its first score. Each score splits those
sequences across the island's data-parallel ranks and adds the losses up once, so it
costs one forward pass per sequence per island.

A run that synchronizes scores its GLOBAL model, under ``held_out_loss_global``. The
global copy each semi-sync algorithm keeps beside the island's own weights (torchft
DiLoCo's per-fragment backups; the parameter server's model as this island last
adopted it) goes into the model for the pass and back out after it, so with
fragments, or between syncs, the score is still of the global model as of each
fragment's last sync. Under HeLoCo that copy is the server's look-ahead model,
``theta - lr * mu * m`` (its weights one momentum step ahead, where islands restart
from): an island holds neither the server's own weights nor its momentum to undo
the step. A run that does not synchronize scores its only model, under
``held_out_loss``.

Every island scores, at the same step. In lockstep DiLoCo the islands hold the same
global model, so the numbers agree; a pass on one island alone would save no time,
as the others would wait for it at the next sync, and a long one could make the
quorum go on without it. HeLoCo islands hold the revision each last pulled, so
theirs differ.
"""

from __future__ import annotations

import dataclasses
import itertools
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor
from torchtitan.components.loss import IGNORE_INDEX
from torchtitan.components.validator import Validator

if TYPE_CHECKING:
    from torchft.local_sgd import DiLoCo

    from panoengine.decentralized.async_diloco import AsyncDiLoCo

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
        semi_sync: str | None = None
        """The run's semi-sync method, whose global model is scored; None when the run
        does not synchronize, and its only model is."""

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
        metric = OWN_METRIC if config.semi_sync is None else GLOBAL_METRIC
        # The parent's pass reads the sequences this rank's share holds, once each.
        kwargs.update(dp_world_size=1, dp_rank=0, num_tokens_per_microbatch=seq_len)
        super().__init__(
            dataclasses.replace(config, steps=-1),
            seq_len=seq_len,
            metrics_processor=_HeldOutSink(metrics_processor, metric),
            parallelism=parallelism,
            parallelism_context=parallelism_context,
            **kwargs,
        )
        sequences = self._read()
        dp = parallelism_context.get_mesh("dp") if parallelism_context.dp_enabled else None
        self.dl_config = _Read(
            _share(
                sequences,
                dp.size() if dp is not None else 1,
                dp.get_local_rank() if dp is not None else 0,
                parallelism.num_pp_microbatches if parallelism_context.pp_enabled else 1,
            ),
            self.dl_config.max_num_documents,
        )
        # The semi-sync algorithm, which keeps the global model: found once training
        # has started (find_global_model), as it is made then.
        self._sync: DiLoCo | AsyncDiLoCo | None = None

    def _read(self) -> list[Any]:
        """The held-out set's first ``HELD_OUT_TOKENS`` tokens, one sequence each."""
        loader = self.dl_config.build(
            dp_world_size=1,
            dp_rank=0,
            tokenizer=self.tokenizer,
            max_context_length=self.seq_len,
            num_tokens_per_microbatch=self.seq_len,
            vision_processor=self.vision_processor,
            build_mrope_positions=self.build_mrope_positions,
        )
        try:
            sequences = list(itertools.islice(loader, max(1, HELD_OUT_TOKENS // self.seq_len)))
        finally:
            loader.close()
        if not sequences:
            raise ValueError(
                f"the held-out set holds no full sequence of {self.seq_len} tokens: give "
                "it more data (a local dataset holds out its last part), or name a "
                "larger held-out set"
            )
        return sequences

    def find_global_model(self, optimizers: torch.optim.Optimizer) -> None:
        """Find the semi-sync algorithm the run trains under, once it has started: a
        run that should synchronize and has none would score the island's own
        weights as the global model, so it stops here instead."""
        expected = _sync_class(self.config.semi_sync)
        if expected is None:  # nothing kept apart: the model is scored as it is
            return
        self._sync = _semi_sync(optimizers, expected)
        if self._sync is None:
            raise RuntimeError(
                f"the held-out loss of a {self.config.semi_sync} run scores the global "
                f"model {expected.__name__} keeps, and the optimizer has no "
                f"{expected.__name__} step hook: it would score this island's own "
                "weights instead"
            )

    def should_validate(self, step: int) -> bool:
        return step % self.config.freq == 0

    def validate(self, model_parts, step: int) -> None:
        # shortcut: a score that fails on some ranks only leaves the others waiting in
        # its collectives; the held-out data is read at start, so what is left to fail
        # (the model's own pass) fails alike on every rank.
        try:
            with global_model(self._sync):
                super().validate(model_parts, step)
        except Exception:  # boundary: a failed score is skipped, training goes on
            logger.exception("the held-out score at step %d failed; training goes on", step)


def _sync_class(method: str | None) -> type[DiLoCo | AsyncDiLoCo] | None:
    """The class keeping the global model under the semi-sync ``method``, if it keeps
    one apart. Imported only then: a run without it, or an export, needs no torchft."""
    if method == "diloco":
        from torchft.local_sgd import DiLoCo

        return DiLoCo
    if method == "heloco":
        from panoengine.decentralized.async_diloco import AsyncDiLoCo

        return AsyncDiLoCo
    return None


def _share(sequences: list[Any], size: int, rank: int, group: int) -> list[Any]:
    """Data-parallel rank ``rank`` of ``size``'s share of ``sequences``: every
    ``size``-th one, then copies that score nothing (no label counts) up to the same
    whole number of ``group``-microbatch steps as every other rank, as the pass's
    collectives need. Every sequence is scored once, on any layout."""
    mine = sequences[rank::size]
    steps = -(-len(sequences) // (size * group))
    blank = dataclasses.replace(
        sequences[0],
        labels=torch.full_like(sequences[0].labels, IGNORE_INDEX),
        loss_token_counts=torch.zeros_like(sequences[0].loss_token_counts),
    )
    return mine + [blank] * (steps * group - len(mine))


@dataclass(frozen=True, slots=True)
class _Read:
    """The held-out set as read at start, standing in for the loader config the
    parent's pass builds a loader from: each pass reads the same sequences."""

    sequences: list[Any]
    max_num_documents: int | None

    def build(self, **_: Any) -> "_Sequences":
        return _Sequences(self.sequences)


class _Sequences(list):
    """A loader over sequences in memory: nothing to close."""

    def close(self) -> None:
        pass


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
def global_model(sync: DiLoCo | AsyncDiLoCo | None) -> Iterator[None]:
    """The model holds the run's global model inside, its own weights again after.

    Nothing changes for a run that does not synchronize, or under LocalSGD, which
    averages the weights in place at a sync (``--held_out_every`` is a multiple of
    its sync steps there)."""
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


def _semi_sync(
    optimizers: torch.optim.Optimizer, cls: type[DiLoCo | AsyncDiLoCo]
) -> DiLoCo | AsyncDiLoCo | None:
    """The semi-sync algorithm (a ``cls``) training runs under, found where it hangs:
    on the optimizer's step hooks, the one reference to it the trainer keeps."""
    for hook in optimizers._optimizer_step_post_hooks.values():
        owner = getattr(hook, "__self__", None)
        if isinstance(owner, cls):
            return owner
    return None


def _global_values(
    sync: DiLoCo | AsyncDiLoCo | None,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """(this rank's part of a parameter, the global value for that part) per parameter."""
    if sync is None:
        return
    from torchft.local_sgd import DiLoCo

    from panoengine.decentralized.async_diloco import AsyncDiLoCo, _local_shard_slices

    if isinstance(sync, DiLoCo):
        # A fragment's backup is its global value at its last sync, already this
        # rank's shard.
        for fragment in sync._fragments:
            for name, p in fragment._model_fragment.named_parameters():
                yield _local(p), fragment.original_parameters[name]
    elif isinstance(sync, AsyncDiLoCo) and not _holds_global(sync):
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


def _holds_global(sync: AsyncDiLoCo) -> bool:
    """Whether the model already is the global one: right after a whole-model adopt
    with nothing blended in, before a local step. Only the lead knows whether its last
    sync failed, so it decides for the replica."""
    holds = torch.tensor(
        [
            sync._is_lead
            and sync._local_step == 0
            and sync._num_fragments == 1
            and sync._fragment_update_alpha == 0.0
            and not sync._pending_resync
        ],
        dtype=torch.int64,
    )
    if sync._replica_pg is not None:
        dist.broadcast(holds, src=sync._lead_rank, group=sync._replica_pg)
    return bool(holds.item())


def _local(p: torch.Tensor) -> torch.Tensor:
    """This rank's part of a parameter, sharing its storage."""
    return p.to_local() if isinstance(p, DTensor) else p.data
