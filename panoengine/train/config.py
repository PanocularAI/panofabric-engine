"""The engine's trainer: torchtitan's FaultTolerantTrainer plus the knobs the control plane sets.

Upstream torchtitan configures data and optimizers in Python only, and a
checkpointer is on exactly when it is not None. The control plane still chooses a
dataset, a learning rate and checkpointing per run from the command line, so the
engine owns those flags:

    --dataset=<DATASETS key>   --dataset_path=<dir | HF repo>
    --lr=<float>               --enable_checkpoint

A pretokenized dataset (``panoengine.tokenize``'s token files) replaces the preset's
dataset and is read at a position that follows the step, so a resumed run picks up
its data where it was without a saved cursor:

    --token_dataset=<dir>   [--token_data_step_samples=<samples> --token_data_offset=<samples>
                             --token_data_island_samples=<samples>]

The last three give this island its slice of each step's samples when several islands
read the same files (torchtitan's ``TokenFileDataLoader``).

A held-out loss, every so many steps, on a set named like the training set
(``panoengine.train.held_out``):

    --held_out_every=<steps>   [--held_out_dataset=<DATASETS key>
                                --held_out_dataset_path=<dir | HF repo>]

Unnamed, the held-out set is the training dataset's validation split when torchtitan
has one (``c4`` -> ``c4_validation``), read from where the training set is (its Hub
repo, or the local copy at ``--dataset_path``), else the last ``HELD_OUT_PERCENT``% of
a dataset read by index, which training then leaves out. A held-out set that is the
training set is refused.

The optimizer inside each island: the preset's AdamW, or Muon on the hidden weight
matrices with that AdamW for the rest (``panoengine.train.strategies.muon``):

    --optimizer=<adamw | muon>

It also keeps the control plane's batch shape, in samples, which upstream replaced
with token counts:

    --local_batch_size=<samples>   --global_batch_size=<samples>

Only the engine can translate those, because a batch in tokens is ``samples x
tokens per sample``, and the control plane does not know a preset's context
length. ``--seq_len`` is not a knob here: a preset takes ``seq_len`` as a
parameter and builds its model, its RoPE cache and its batch from it
(``panoengine.train.cli``).

They are applied in ``EngineTrainer.__init__``, not in ``Config.__post_init__``,
which also runs on the preset itself: nulling the checkpointer there would leave
no ``checkpointer`` for ``--checkpointer.*`` flags to set.

Every recipe under ``models/`` returns an ``EngineTrainer.Config`` (or a subclass).
"""

from __future__ import annotations

import dataclasses
import logging
import os
import time
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Literal

from torchtitan.components.data.sources import HuggingFaceRandomAccessSource
from torchtitan.components.data.text_datasets import DATASETS, TextProcessor
from torchtitan.components.data.token_files import TokenFileDataLoader
from torchtitan.experiments.torchft.trainer import FaultTolerantTrainer
from torchtitan_recipes.data import c4_document_capacity

from panoengine.tokenize import check_tokenizer
from panoengine.train import dpo, resume, save_upload, strategies
from panoengine.train.held_out import HeldOutValidator
from panoengine.train.export import (
    UPLOAD_WAIT_S,
    _destroy,
    export_group,
    install_from_env,
)

logger = logging.getLogger(__name__)

__all__ = ["HELD_OUT_PERCENT", "EngineTrainer", "apply_cli_knobs", "fault_tolerant"]

#: The share of a local dataset held out when it has no validation split.
HELD_OUT_PERCENT = 5


class EngineTrainer(FaultTolerantTrainer):
    @dataclass(kw_only=True, slots=True)
    class Config(FaultTolerantTrainer.Config):
        dataset: str | None = None
        """A torchtitan ``DATASETS`` key (``c4``, ``c4_test``, ...) replacing the
        preset's dataset. Its packing is kept."""

        dataset_path: str | None = None
        """Where the dataset lives: a local directory or an HF dataset repo id.
        Replaces the dataset source's ``path`` (and its ``data_files``)."""

        lr: float | None = None
        """Learning rate for every optimizer the preset builds."""

        optimizer: Literal["adamw", "muon"] = "adamw"
        """The optimizer inside each island. ``muon`` puts Muon on the hidden weight
        matrices and keeps the preset's AdamW for the rest."""

        enable_checkpoint: bool = False
        """Checkpointing is on only when set; the preset's ``checkpointer`` block
        supplies everything else (folder, interval, HF load)."""

        local_batch_size: int | None = None
        """Samples per microbatch per DP rank. Sets
        ``training.num_tokens_per_microbatch_per_dp_rank``."""

        global_batch_size: int | None = None
        """Samples per optimizer step over all DP ranks. Sets
        ``training.num_tokens_per_train_step``."""

        tokens_per_sample: int | None = None
        """Tokens one sample counts as, for the batch knobs above. None means the
        model's context length (a text sequence); ResNet sets 1 (one image)."""

        token_dataset: str | None = None
        """A directory of token files (``index.json`` and its shards) read in place
        of the preset's dataset, at a position that follows the step."""

        token_data_step_samples: int | None = None
        """Samples all islands read per step together. None: this island alone."""

        token_data_offset: int = 0
        """Where this island's samples start in each step's block."""

        token_data_island_samples: int | None = None
        """The samples this island's slice holds; the loader refuses to read another
        number per step."""

        held_out_every: int | None = None
        """Steps between held-out scores. None: no held-out loss."""

        held_out_dataset: str | None = None
        """The held-out set as a torchtitan ``DATASETS`` key, like ``dataset``."""

        held_out_dataset_path: str | None = None
        """Where the held-out set lives, like ``dataset_path``."""

        def __post_init__(self) -> None:
            # Accelerator graphs (on by default) need a fixed document capacity
            # per microbatch, and upstream's validation refuses a config without
            # one on a GPU host. Upstream's recipes size it from their token
            # budget; the engine's presets leave it None and get that estimate.
            if self.dataloader.max_num_documents is None:
                self.dataloader.max_num_documents = c4_document_capacity(
                    self.training.num_tokens_per_microbatch_per_dp_rank
                )
            super(EngineTrainer.Config, self).__post_init__()

    def __init__(self, config: Config):
        config = apply_cli_knobs(config)
        if config.token_dataset is not None:
            check_tokenizer(Path(config.token_dataset), Path(config.hf_assets_path))
        preference = isinstance(config.loss, dpo.DPOLoss.Config)
        if preference:
            dpo.check_config(config)
        super().__init__(config)
        # A save from the run's bucket to start from (PF_CKPT_RESUME), fetched before
        # train() loads the checkpoint folder; none when a live peer heals this island.
        resume.seed_from_env(self.engine)
        # Past its first quorum, which comes by sync_steps steps in (one fragment every
        # sync_steps / num_fragments steps; a model without fragment hooks syncs whole),
        # a replica holds one state on all its ranks, healed from a live peer if it
        # skipped the run's save for one (PF_CKPT_PEER).
        ft = config.fault_tolerance
        self._first_sync = ft.sync_steps if ft.enable else None
        if ft.enable:
            # The parameter-server worker, built inside train(), weights each push
            # by the tokens behind it and reads its settings from the env.
            os.environ.setdefault("PF_TOKENS_PER_STEP", str(tokens_per_step(self)))
        self._peer_heals = os.environ.get("PF_CKPT_PEER") == "1"
        self._steps_run = 0
        # Saves kept on the run's storage destination (PF_CKPT_*). Installed first, so
        # an export (wrapped around it) never delays a save's upload.
        self._save_upload = save_upload.install_from_env(self.engine)
        # Serving-format exports, when the control plane asked for them (PF_EXPORT_*).
        self._serving_export = install_from_env(self.engine, config.hf_assets_path)
        # Preference tuning (DPO): a reference pass before each microbatch's own.
        self._preferences = dpo.Preferences(self) if preference else None

    def train(self):
        ended = False
        try:
            super().train()
            # Data that runs out before the last step skips the last-step save, and
            # with it the export a `final` run exists for: export the state it ended on.
            if self._serving_export is not None:
                self._serving_export.finish(self.engine)
            ended = True
        finally:
            self._wait_for_uploads(ended)

    _trains = False
    _preferences: dpo.Preferences | None = None

    def train_step(self, data_iterator):
        validator = getattr(self, "validator", None)
        if not self._trains and isinstance(validator, HeldOutValidator):
            # The semi-sync algorithm hangs on the optimizer once training has started.
            validator.find_global_model(self.engine.optim.optimizers)
        _place_token_data(self)
        if self._preferences is not None:
            data_iterator = self._preferences.with_reference(data_iterator)
        super().train_step(data_iterator)
        if not self._trains:
            self._trains = True
            resume.remove_unused(self.engine)
        if self._first_sync is not None:
            self._steps_run += 1
            if self._steps_run == self._first_sync:  # the same call on every rank
                self._first_sync = None
                _check_ranks_agree(self.engine)
                if self._peer_heals:
                    _check_healed(self.engine, self._steps_run)

    def _wait_for_uploads(self, ended: bool) -> None:
        """What was saved or exported still goes up, after a failure too, within one
        deadline from training's end: PF_CKPT_DRAIN_S with a storage destination, else
        the export's own. The fault-tolerance manager stops first, so a peer still
        training forms its quorums without this replica instead of timing out on it.
        A normal end then waits for every rank, so no node's exit takes the job down
        while rank 0 still uploads. The group for that wait is made before rank 0's
        waits, while every rank arrives together; a failed rank may never arrive, so a
        failure skips it."""
        if self._save_upload is None and self._serving_export is None:
            return
        _stop_fault_tolerance(self.engine)
        budget = self._save_upload.settings.drain_s if self._save_upload else UPLOAD_WAIT_S
        deadline = time.monotonic() + budget
        group = None
        try:
            if ended:
                group = export_group(timeout=timedelta(seconds=budget + 120))
        except Exception:  # boundary: the uploads are waited for regardless
            logger.exception("joining the other ranks at the trainer's end failed")
        try:
            if self._serving_export is not None:
                self._serving_export.publisher.wait(budget)
            if self._save_upload is not None:
                self._save_upload.drain(max(0.0, deadline - time.monotonic()))
            if group is not None:
                import torch.distributed as dist

                dist.barrier(group=group)
        except Exception:  # boundary: the trainer's exit must not fail on this
            logger.exception("waiting for the uploads at the trainer's end failed")
        finally:
            _destroy(group)


def tokens_per_step(trainer: FaultTolerantTrainer) -> int:
    """Tokens one optimizer step of this island trains, over all its ranks (the
    fault-tolerance manager's DP degree counts every island; this is the island's)."""
    ctx = trainer.engine.parallelism_context
    dp = ctx.get_mesh("dp").size() if ctx.dp_enabled else 1
    return (
        trainer.gradient_accumulation_steps
        * trainer.num_pp_microbatches
        * trainer.config.training.num_tokens_per_microbatch_per_dp_rank
        * dp
    )


def _check_ranks_agree(engine) -> None:
    """Past its first quorum, every rank of this replica at one step. Where every
    replica is at torchft's step 0, torchft picks the replica each rank heals from by
    the rank's place in its group: a replica can come out with ranks of two replicas,
    at two steps. Training on would mix them; it stops instead."""
    # ponytail: once, after the first quorum, the one place ranks are known to part. A
    # check every step would catch any later one, at a sync every step.
    import torch.distributed as dist

    if not dist.is_initialized() or dist.get_world_size() == 1:
        return
    steps: list[int | None] = [None] * dist.get_world_size()
    dist.all_gather_object(steps, engine.num_completed_steps)
    if len(set(steps)) > 1:
        raise resume.ResumeError(
            "the ranks of this island hold different steps after its first sync "
            f"({', '.join(map(str, sorted(set(steps))))}): their states came from "
            "different replicas, so it stops rather than train on a mix of them"
        )


def _check_healed(engine, steps_run: int) -> None:
    """Past the first quorum of an island that skipped the run's save for a live peer
    (PF_CKPT_PEER), ``steps_run`` steps in: it must hold the run's state, healed from the
    peer (whose step it then takes) or loaded from its own disk. Its step still counts
    only the steps it ran, so it would train from scratch and save over the run's
    progress: it stops instead, and its relaunch downloads the save. (Until then it
    steps on its fresh weights; the heal replaces them.)"""
    if engine.num_completed_steps <= steps_run:
        raise resume.ResumeError(
            "this island skipped the run's save for a live peer, but no peer healed it at "
            "its first quorum: it stops, and its relaunch downloads the save"
        )


def _stop_fault_tolerance(engine) -> None:
    """Stop this replica's torchft manager, and with it its heartbeats to the
    lighthouse, once training is over. Otherwise the lighthouse counts a replica that
    only waits on its uploads as healthy, and a peer still training (a relaunched one
    counts its own steps) cannot form a quorum without it."""
    ft = getattr(engine, "ft_manager", None)
    if ft is None or not ft.enabled:
        return
    try:
        ft.manager.shutdown(wait=False)
    except Exception:  # boundary: the uploads are waited for regardless
        logger.exception("stopping the fault-tolerance manager failed")


def _place_token_data(trainer) -> None:
    """Token files are read where the step says: place them before every step, with
    this island's own DP rank and size. A resume or a heal from a peer moves the step."""
    loader = trainer.dataloader
    if not isinstance(loader, TokenFileDataLoader):
        return
    context = trainer.engine.parallelism_context
    mesh = context.get_mesh("dp") if context.dp_enabled else None
    loader.seek(
        trainer.engine.num_completed_steps,
        microbatches_per_step=trainer.gradient_accumulation_steps
        * trainer.num_pp_microbatches,
        dp_rank=mesh.get_local_rank() if mesh is not None else 0,
        dp_size=mesh.size() if mesh is not None else 1,
    )


def apply_cli_knobs(config: EngineTrainer.Config) -> EngineTrainer.Config:
    """``config`` with the engine-owned knobs folded into the upstream fields."""
    changes = {}
    if config.token_dataset is not None:
        if config.dataset is not None or config.dataset_path is not None:
            raise ValueError(
                "--token_dataset replaces the preset's dataset: drop --dataset and "
                "--dataset_path"
            )
        changes["dataloader"] = _token_loader(config)
    elif config.dataset is not None or config.dataset_path is not None:
        changes["dataloader"] = _with_dataset(
            config.dataloader, config.dataset, config.dataset_path
        )
    optimizer = config.optim.optimizer
    if config.optimizer == "muon":
        optimizer = strategies.muon(config.model, optimizer, config.parallelism)
    if config.lr is not None:
        optimizer = dataclasses.replace(
            optimizer,
            optimizers=[dataclasses.replace(o, lr=config.lr) for o in optimizer.optimizers],
        )
    if optimizer is not config.optim.optimizer:
        changes["optim"] = dataclasses.replace(config.optim, optimizer=optimizer)
    if not config.enable_checkpoint:
        changes["checkpointer"] = None
    training = _with_batch_shape(config)
    if training is not config.training:
        changes["training"] = training
        # A capacity still at the estimate for the preset's budget follows the
        # new one; a value set any other way stands.
        old, new = (
            t.num_tokens_per_microbatch_per_dp_rank for t in (config.training, training)
        )
        dataloader = changes.get("dataloader", config.dataloader)
        if dataloader.max_num_documents == c4_document_capacity(old):
            changes["dataloader"] = dataclasses.replace(
                dataloader, max_num_documents=c4_document_capacity(new)
            )
    if config.held_out_every is not None:
        changes["dataloader"], changes["validator"] = _held_out(
            config, changes.get("dataloader", config.dataloader)
        )
    config = dataclasses.replace(config, **changes) if changes else config
    if config.token_dataset is not None:
        _check_document_cap(config)
    return config


def _held_out(config: EngineTrainer.Config, train):
    """(the training dataloader, the held-out validator) for ``--held_out_every``."""
    every = config.held_out_every
    ft = config.fault_tolerance
    if ft.enable and ft.semi_sync_method == "local_sgd" and every % ft.sync_steps:
        raise ValueError(
            f"--held_out_every={every} must be a multiple of --fault_tolerance.sync_steps="
            f"{ft.sync_steps} under local_sgd: its islands hold the averaged model only "
            "right after a sync"
        )
    if config.held_out_dataset is not None or config.held_out_dataset_path is not None:
        # Token files leave no text dataset to swap: the held-out set takes the preset's.
        base = config.dataloader if config.token_dataset is not None else train
        held = _with_dataset(base, config.held_out_dataset, config.held_out_dataset_path)
        if config.token_dataset is None and _source(held) == _source(train):
            raise ValueError(
                "the held-out set is the training set, so its loss says nothing about "
                "data the run has not seen: name another one"
            )
    elif config.token_dataset is not None:
        raise ValueError(
            "--token_dataset has no held-out split: name a held-out set with "
            "--held_out_dataset or --held_out_dataset_path"
        )
    else:
        train, held = _split_held_out(config, train)
    return train, HeldOutValidator.Config(
        freq=every,
        dataloader=dataclasses.replace(held, max_num_documents=train.max_num_documents),
        semi_sync=ft.semi_sync_method if ft.enable else None,
    )


def _split_held_out(config: EngineTrainer.Config, dataloader):
    """(training, held-out) dataloaders over one dataset: its validation split when
    torchtitan has one, where the training set is read from (a local copy keeps it
    beside the training split), else its last ``HELD_OUT_PERCENT``%, which training
    leaves out. That cut needs a dataset read by index: a stream has no end to cut
    from, and reading a large local copy whole on every node is no default."""
    preset = getattr(getattr(config.dataloader, "dataset", None), "dataset", None)
    name = config.dataset or next((k for k, v in DATASETS.items() if v is preset), None)
    if name is not None and f"{name}_validation" in DATASETS:
        return dataloader, _with_dataset(dataloader, f"{name}_validation", config.dataset_path)
    single = getattr(getattr(dataloader, "dataset", None), "dataset", None)
    source = getattr(single, "source", None)
    if not isinstance(source, HuggingFaceRandomAccessSource.Config) or "[" in source.split:
        raise ValueError(
            "this dataset has no validation split, and is not read by index to hold its "
            "last part out of: name a held-out set with --held_out_dataset or "
            "--held_out_dataset_path"
        )
    cut = 100 - HELD_OUT_PERCENT
    return (
        _with_source(dataloader, dataclasses.replace(source, split=f"{source.split}[:{cut}%]")),
        _with_source(dataloader, dataclasses.replace(source, split=f"{source.split}[{cut}%:]")),
    )


def _with_source(dataloader, source):
    """The dataloader reading ``source`` in its one dataset."""
    packing = dataloader.dataset
    single = dataclasses.replace(packing.dataset, source=source)
    return dataclasses.replace(dataloader, dataset=dataclasses.replace(packing, dataset=single))


def _source(dataloader):
    """Where a dataloader's one dataset reads from, and which part of it."""
    return dataloader.dataset.dataset.source


def _check_document_cap(config: EngineTrainer.Config) -> None:
    """A token-file microbatch holds whole samples, each starting a document: a document
    cap below their number cannot hold one microbatch."""
    samples = (
        config.training.num_tokens_per_microbatch_per_dp_rank
        // config.model.max_context_length
    )
    cap = config.dataloader.max_num_documents
    if cap is not None and cap < samples:
        raise ValueError(
            f"dataloader.max_num_documents={cap} is below the {samples} samples in one "
            f"token-file microbatch: raise it to at least {samples}"
        )


def _with_batch_shape(config: EngineTrainer.Config):
    """``config.training`` with the batch-in-samples knobs turned into tokens."""
    training = config.training
    if config.local_batch_size is None and config.global_batch_size is None:
        return training
    per_sample = config.tokens_per_sample or config.model.max_context_length
    changes = {}
    if config.local_batch_size is not None:
        changes["num_tokens_per_microbatch_per_dp_rank"] = (
            config.local_batch_size * per_sample
        )
    if config.global_batch_size is not None:
        changes["num_tokens_per_train_step"] = config.global_batch_size * per_sample
    return dataclasses.replace(training, **changes)


def _token_loader(config: EngineTrainer.Config) -> TokenFileDataLoader.Config:
    """The preset's dataloader as a token-file one: its document capacity, MTP depth,
    seed and shuffle carry over."""
    dataloader = config.dataloader
    assert config.token_dataset is not None
    single = getattr(dataloader, "dataset", None)
    single = getattr(single, "dataset", single)  # inside a packing config
    processor = getattr(single, "processor", None)
    if processor is not None and not isinstance(processor, TextProcessor.Config):
        raise ValueError(
            f"--token_dataset trains on plain next-token prediction, and this preset "
            f"reads its data with {type(processor).__qualname__}: use a pretraining preset"
        )
    return TokenFileDataLoader.Config(
        path=config.token_dataset,
        step_samples=config.token_data_step_samples,
        offset=config.token_data_offset,
        island_samples=config.token_data_island_samples,
        max_num_documents=dataloader.max_num_documents,
        num_mtp_layers=dataloader.num_mtp_layers,
        seed=getattr(dataloader, "seed", 42),
        shuffle=getattr(dataloader, "shuffle", True),
    )


def _with_dataset(dataloader, name: str | None, path: str | None):
    """Swap the single dataset inside the preset's packing config.

    Presets wrap exactly one ``SingleDatasetConfig`` in a packing config
    (``ConcatThenSplitPackingConfig(dataset=...)``), or read one dataset unpacked
    (a preference preset's pairs); a preset built any other way has no single
    dataset to swap, and saying so beats guessing.
    """
    packing = dataloader.dataset
    unpacked = hasattr(packing, "source")
    single = packing if unpacked else getattr(packing, "dataset", None)
    if single is None or not hasattr(single, "source"):
        raise ValueError(
            f"--dataset/--dataset_path need a preset whose dataloader packs one "
            f"dataset; this one has {type(packing).__name__}"
        )
    if name is not None:
        if name not in DATASETS:
            raise ValueError(f"--dataset={name!r}: known datasets are {sorted(DATASETS)}")
        single = DATASETS[name]
    if path is not None:
        source = single.source
        # data_files are relative to the source path they came with; a new path
        # means the files are wherever that path points.
        kwargs = {
            k: v for k, v in source.load_dataset_kwargs.items() if k != "data_files"
        }
        single = dataclasses.replace(
            single,
            source=dataclasses.replace(source, path=path, load_dataset_kwargs=kwargs),
        )
    return dataclasses.replace(
        dataloader, dataset=single if unpacked else dataclasses.replace(packing, dataset=single)
    )


def fault_tolerant(model_cls, config):
    """``config`` rebuilt as ``model_cls.Config``.

    ``model_cls`` is a model's fault-tolerant subclass: same model, plus the
    ``_fragment`` hook the FT trainer hands to DiLoCo for fragment-wise sync.
    """
    return model_cls.Config(
        **{f.name: getattr(config, f.name) for f in dataclasses.fields(config)}
    )


def context_parallel(model, parallelism):
    """``model`` with context-parallel attention when ``parallelism`` shards the
    context, which upstream leaves to the recipe. KV all-gather, the scheme the
    control plane's cost model prices; an attention type without one (Qwen3.5's
    Gated DeltaNet) is refused here, at load."""
    if parallelism is None or parallelism.context_parallel_degree <= 1:
        return model
    from torchtitan.config.transform import (
        ContextParallelTransform,
        transform_model_config_,
    )
    from torchtitan.models.common import attention as attn
    from torchtitan.models.common.attention import cp_attention as cp

    kv_all_gather = {
        attn.VarlenInnerAttention: cp.AllGatherKVVarlenInnerAttention,
        attn.SlidingWindowVarlenInnerAttention: (
            cp.AllGatherKVSlidingWindowVarlenInnerAttention
        ),
        attn.FlexInnerAttention: cp.AllGatherKVFlexInnerAttention,
        attn.SlidingWindowFlexInnerAttention: (
            cp.AllGatherKVSlidingWindowFlexInnerAttention
        ),
    }
    transform = ContextParallelTransform(inner_attention_map=kv_all_gather)
    transform_model_config_(model, [transform])
    return model
