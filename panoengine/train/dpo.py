"""Preference tuning (DPO) on the engine's fine-tuning presets.

A preference file is JSON Lines, one pair per line::

    {"prompt": "How do I boil an egg?", "chosen": "Put it in boiling water...",
     "rejected": "Eggs cannot be boiled."}

``prompt`` is a string (one user message) or a list of chat messages, each
``{"role": ..., "content": "..."}``, that does not end with an assistant message.
``chosen`` and ``rejected`` are the two answers to it, as plain strings, and must
differ. Other keys are ignored. ``--dataset_path`` names the file, or a folder
whose ``*.jsonl`` files are read in name order (not those in its subfolders). The
whole file is read and checked when the dataloader is built, before the starting
weights load, and a bad line stops the run with its file and line number. A pair whose prompt and either answer do not fit
``seq_len`` tokens is left out, with one warning counting them; a file with no pair
that fits stops the run.

Each pair is rendered through the model's own chat template: the prompt with the
generation prompt, then each answer as the assistant's reply, ending in the
template's end-of-turn token. Prompt and answer are tokenized apart and joined, as
TRL does, so the answer's tokens never merge with the prompt's. The two sequences
of a pair are two documents of one microbatch (``PreferenceCollator``); the model
learns on the answer tokens only.

The loss is DPO's sigmoid loss (Rafailov et al., 2023), as TRL computes it::

    -log sigmoid(beta * ((pi_chosen - ref_chosen) - (pi_rejected - ref_rejected)))

where ``pi`` and ``ref`` are an answer's summed token log-probs under the model
being tuned and under the reference, the model it started from. ``beta``
(``--loss.beta``, 0.1 by default) is how far the tuned model may drift from it.

The reference costs no saved state, and is right after a restart because neither
form of it reads the trained weights:

* LoRA: the same model with its adapters off. No second copy.
* Full fine-tuning: a frozen copy of the model, built and sharded like the trained
  one, its weights read from ``hf_assets_path`` (the starting checkpoint).

Dropout is off in both, as TRL's ``disable_dropout`` turns it off: the reference
scores in eval mode, and the tuned model trains without it. So the two score a pair
alike before the first update, and the first step's loss is log 2.

Each log line adds TRL's preference metrics, averaged over the pairs since the
last one: ``dpo/reward_margin`` (``beta`` times the margin above), ``dpo/accuracy``
(the share of pairs with a positive margin), ``dpo/chosen_reward`` and
``dpo/rejected_reward``.

Pipeline and context parallelism split a pair's tokens across ranks, and are refused.
Tried on one GPU; sharding across GPUs and tensor parallelism are written for but not
yet tried.
"""

from __future__ import annotations

import contextlib
import json
import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed.checkpoint as dcp
import torch.nn.functional as F
from torchtitan.components.checkpointer.base import ModelWrapper
from torchtitan.components.data import (
    Collator,
    GrainDataLoader,
    SingleDatasetConfig,
    TextSequence,
)
from torchtitan.components.data.collators import HAS_PIN_MEMORY
from torchtitan.components.data.padding import pack_microbatch_fields
from torchtitan.components.data.types import (
    DatasetBuildContext,
    TokenizedTrainingMicrobatch,
)
from torchtitan.components.loss import IGNORE_INDEX, Loss, compute_logprobs
from torchtitan.config import TORCH_DTYPE_MAP
from torchtitan.distributed import utils as dist_utils
from torchtitan.distributed.spmd_types import spmd_mesh_group
from torchtitan.models.common.lora import _LoRAMixin
from torchtitan.models.common.mtp import get_mtp_token_counts
from torchtitan.tools import utils

from panoengine.train.strategies import adamw

logger = logging.getLogger(__name__)

__all__ = [
    "DPOLoss",
    "PreferenceCollator",
    "PreferenceDataError",
    "PreferenceDataset",
    "Preferences",
    "check_config",
    "preference_preset",
    "read_pairs",
]


class PreferenceDataError(ValueError):
    """A preference file a run cannot train on; the message says where and why."""


@dataclass(frozen=True, slots=True)
class Pair:
    """One checked line of a preference file."""

    where: str
    """``<file> line <n>``, for messages."""
    prompt: tuple[dict[str, str], ...]
    chosen: str
    rejected: str


def read_pairs(path: Path) -> list[Pair]:
    """Every pair in ``path`` (a ``.jsonl`` file, or a folder of them), checked."""
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    if not files:
        raise PreferenceDataError(f"{path} holds no .jsonl file of preference pairs")
    pairs = [pair for file in files for pair in _file_pairs(file)]
    if not pairs:
        raise PreferenceDataError(f"{path} holds no preference pairs")
    return pairs


def _file_pairs(file: Path) -> Iterator[Pair]:
    try:
        with file.open(encoding="utf-8") as lines:
            for n, line in enumerate(lines, 1):
                if line.strip():
                    yield _pair(line, f"{file} line {n}")
    except (OSError, UnicodeDecodeError) as error:
        raise PreferenceDataError(f"cannot read preference file {file}: {error}") from error


def _pair(line: str, where: str) -> Pair:
    try:
        row = json.loads(line)
    except json.JSONDecodeError as error:
        raise PreferenceDataError(f"{where}: not JSON ({error.msg})") from error
    if not isinstance(row, dict):
        raise PreferenceDataError(
            f"{where}: a pair is a JSON object with prompt, chosen and rejected"
        )
    missing = [key for key in ("prompt", "chosen", "rejected") if key not in row]
    if missing:
        raise PreferenceDataError(f"{where}: missing {', '.join(missing)}")
    for key in ("chosen", "rejected"):
        if not isinstance(row[key], str) or not row[key].strip():
            raise PreferenceDataError(f"{where}: {key} must be a non-empty string")
    if row["chosen"] == row["rejected"]:
        raise PreferenceDataError(f"{where}: chosen and rejected are the same answer")
    return Pair(where, _prompt(row["prompt"], where), row["chosen"], row["rejected"])


def _prompt(prompt: Any, where: str) -> tuple[dict[str, str], ...]:
    if isinstance(prompt, str) and prompt.strip():
        return ({"role": "user", "content": prompt},)
    if (
        not isinstance(prompt, list)
        or not prompt
        or not all(
            isinstance(m, dict)
            and isinstance(m.get("role"), str)
            and isinstance(m.get("content"), str)
            for m in prompt
        )
    ):
        raise PreferenceDataError(
            f'{where}: prompt must be a non-empty string or a list of {{"role", '
            '"content"}} messages'
        )
    if prompt[-1]["role"] == "assistant":
        raise PreferenceDataError(
            f"{where}: the prompt ends with an assistant message, and the answers "
            "come after the prompt: end it with the turn they answer"
        )
    return tuple({"role": m["role"], "content": m["content"]} for m in prompt)


def tokenize_pair(pair: Pair, tokenizer, max_len: int) -> tuple[TextSequence, TextSequence] | None:
    """The pair's chosen and rejected sequences, labels on the answer tokens only;
    None when either is longer than ``max_len`` tokens."""
    head = tokenizer.apply_chat_template(list(pair.prompt), add_generation_prompt=True)
    prompt_ids = tokenizer.encode(head, add_bos=True, add_eos=False)
    chosen, rejected = (
        _sequence(pair, tokenizer, head, prompt_ids, answer)
        for answer in (pair.chosen, pair.rejected)
    )
    if max(len(chosen.input_ids), len(rejected.input_ids)) > max_len:
        return None
    return chosen, rejected


def _sequence(pair: Pair, tokenizer, head: str, prompt_ids: list[int], answer: str) -> TextSequence:
    reply = {"role": "assistant", "content": answer}
    full = tokenizer.apply_chat_template(
        [*pair.prompt, reply], add_generation_prompt=False
    ).rstrip("\n")
    if not full.startswith(head):
        raise PreferenceDataError(
            f"{pair.where}: the model's chat template writes the prompt differently "
            "once an answer follows it, so the answer cannot be told apart"
        )
    tokens = prompt_ids + tokenizer.encode(full[len(head) :], add_bos=False, add_eos=False)
    labels = np.asarray(tokens[1:], dtype=np.int64)
    labels[: len(prompt_ids) - 1] = IGNORE_INDEX  # labels[j] is the target of tokens[j]
    return TextSequence(input_ids=np.asarray(tokens[:-1], dtype=np.int64), labels=labels)


@dataclass(frozen=True, kw_only=True, slots=True)
class PreferenceSource:
    """Where the pairs are. ``load_dataset_kwargs`` is unused: it is there so the
    engine's ``--dataset_path`` swaps the path as it does for torchtitan's sources."""

    path: str = ""
    load_dataset_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class _Rows:
    rows: tuple[tuple[TextSequence, TextSequence], ...]

    def build(self) -> tuple[tuple[TextSequence, TextSequence], ...]:
        return self.rows


@dataclass(frozen=True, kw_only=True, slots=True)
class PreferenceDataset:
    """Tokenized preference pairs, one row each. Shuffling, the data-parallel split
    and repeating are ``SingleDatasetConfig``'s."""

    source: PreferenceSource = field(default_factory=PreferenceSource)

    def build(self, *, context: DatasetBuildContext, dataset_iteration_policy):
        if not self.source.path:
            raise PreferenceDataError(
                "a preference preset reads its pairs from --dataset_path, and none was given"
            )
        # shortcut: every rank reads and tokenizes the whole file, which is fine for
        # thousands of pairs; read only this rank's share if sets grow to millions.
        pairs = read_pairs(Path(self.source.path))
        rows = [tokenize_pair(p, context.tokenizer, context.max_context_length) for p in pairs]
        kept = tuple(row for row in rows if row is not None)
        if len(kept) < len(rows):
            first = next(p for p, row in zip(pairs, rows, strict=True) if row is None)
            message = (
                f"{len(rows) - len(kept)} of {len(rows)} preference pairs do not fit "
                f"{context.max_context_length} tokens (seq_len), the first at {first.where}"
            )
            if not kept:
                raise PreferenceDataError(f"{message}: raise seq_len or shorten them")
            logger.warning("%s: they are left out", message)
        return SingleDatasetConfig(source=_Rows(kept)).build(
            context=context, dataset_iteration_policy=dataset_iteration_policy
        )


class PreferenceCollator(Collator):
    """Packs whole pairs into one microbatch, each pair's chosen then rejected
    sequence as two documents, and tags every answer token with its sequence for
    ``DPOLoss``: ``2i`` for the i-th pair's chosen answer, ``2i + 1`` for its
    rejected one, -1 elsewhere. A microbatch of ``N`` tokens holds
    ``N // (2 * seq_len)`` pairs, the most that always fit."""

    @dataclass(kw_only=True, slots=True)
    class Config(Collator.Config):
        pass

    def __init__(self, config: Config, *, context: DatasetBuildContext) -> None:
        del config
        self._num_tokens = context.num_tokens_per_microbatch
        self._max_context_length = context.max_context_length
        self._pairs = self._num_tokens // (2 * self._max_context_length)
        if self._pairs < 1:
            raise ValueError(
                f"a microbatch of {self._num_tokens} tokens cannot hold a preference pair "
                f"of two {self._max_context_length}-token sequences: give it two samples "
                "or more (local_batch_size)"
            )
        cap = context.max_num_documents
        if cap is not None and 2 * self._pairs > cap:
            raise ValueError(
                f"dataloader.max_num_documents={cap} is below the {2 * self._pairs} "
                "sequences in one preference microbatch: raise it"
            )

    def num_rows_per_microbatch(self) -> int:
        return self._pairs

    def __call__(
        self, rows: Sequence[tuple[TextSequence, TextSequence]]
    ) -> TokenizedTrainingMicrobatch:
        sequences = [s for pair in rows for s in pair]
        packed = pack_microbatch_fields(
            {
                "input_ids": [s.input_ids for s in sequences],
                "labels": [s.labels for s in sequences],
                "positions": [np.arange(len(s.input_ids)) for s in sequences],
                "padding_mask": [np.zeros(len(s.input_ids), dtype=np.bool_) for s in sequences],
                "dpo_seq": [
                    np.where(s.labels != IGNORE_INDEX, k, -1) for k, s in enumerate(sequences)
                ],
            },
            num_tokens=self._num_tokens,
            max_context_length=self._max_context_length,
            fill_values={"input_ids": 0, "labels": IGNORE_INDEX, "dpo_seq": -1},
            dtypes={"input_ids": torch.int64, "labels": torch.int64, "dpo_seq": torch.int64},
            pin_memory=HAS_PIN_MEMORY,
        )
        _, routing_token_counts = get_mtp_token_counts(
            target_mask=packed["labels"] != IGNORE_INDEX,
            positions=packed["positions"],
            padding_mask=packed["padding_mask"],
            num_mtp_layers=0,
        )
        return TokenizedTrainingMicrobatch(
            input=packed["input_ids"],
            labels=packed["labels"],
            positions=packed["positions"],
            padding_mask=packed["padding_mask"],
            # The loss is a mean over pairs, so pairs are what it is normalized by.
            loss_token_counts=torch.tensor(len(rows)),
            routing_token_counts=routing_token_counts,
            model_kwargs={"loss_kwargs": {"dpo_seq": packed["dpo_seq"]}},
        )


def dpo_terms(
    logprobs: torch.Tensor, ref_logprobs: torch.Tensor, dpo_seq: torch.Tensor, beta: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per pair slot: (loss, chosen reward, rejected reward, whether a pair is there),
    from per-token log-probs and the ``PreferenceCollator`` tags. A reward is
    ``beta * (pi - ref)`` of one answer; slots with no pair are 0."""
    answer = dpo_seq >= 0
    slots = 2 * ((dpo_seq.numel() + 1) // 2)
    index = torch.where(answer, dpo_seq, 0)
    diff = torch.where(answer, logprobs - ref_logprobs, 0.0)
    zeros = torch.zeros(slots, dtype=diff.dtype, device=diff.device)
    ratios = zeros.index_add(0, index, diff)
    counts = zeros.index_add(0, index, answer.to(diff.dtype))
    chosen, rejected = (beta * ratios).view(-1, 2).unbind(1)
    present = counts.view(-1, 2)[:, 0] > 0
    losses = torch.where(present, -F.logsigmoid(chosen - rejected), 0.0)
    return losses, chosen, rejected, present


class DPOLoss(Loss[torch.Tensor]):
    """DPO's sigmoid loss over the pairs of a microbatch, normalized by the pairs of
    the whole step. Needs the ``dpo_seq`` tags of ``PreferenceCollator`` and the
    reference's per-token log-probs (``ref_logprobs``, from ``Preferences``).

    It also sums each step's preference metrics for the log (``window_metrics``),
    on the host side of the step, so the forward and backward cannot be captured
    as an accelerator graph (``check_config``)."""

    @dataclass(kw_only=True, slots=True)
    class Config(Loss.Config):
        beta: float = 0.1
        """How far the tuned model may drift from the reference: a higher beta keeps
        it closer. 0.1 is the usual default (TRL's)."""

        global_vocab_size: int | None = None
        """Full vocabulary size, for vocab-parallel log-probs."""

    def __init__(self, config: Config) -> None:
        if not config.beta > 0:
            raise ValueError(f"loss.beta must be above 0, got {config.beta}")
        self.beta = config.beta
        self.global_vocab_size = config.global_vocab_size
        self._window: torch.Tensor | None = None

    def __call__(
        self,
        pred: torch.Tensor,
        labels: torch.Tensor,
        global_loss_token_counts: torch.Tensor | None = None,
        *,
        dpo_seq: torch.Tensor,
        ref_logprobs: torch.Tensor,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del kwargs
        logprobs = compute_logprobs(
            pred,
            labels,
            vocab_parallel_group=spmd_mesh_group("tp"),
            global_vocab_size=self.global_vocab_size,
        )
        losses, chosen, rejected, present = dpo_terms(
            logprobs, ref_logprobs, dpo_seq, self.beta
        )
        stats = torch.stack(
            [
                torch.where(present, chosen - rejected, 0.0).sum(),
                (present & (chosen > rejected)).sum(),
                torch.where(present, chosen, 0.0).sum(),
                torch.where(present, rejected, 0.0).sum(),
                present.sum(),
            ]
        ).detach()
        self._window = stats if self._window is None else self._window + stats
        loss = losses.sum()
        if global_loss_token_counts is not None:
            loss = loss / global_loss_token_counts.clamp_min(1)
        return loss, {}

    def window_metrics(self, dp_mesh) -> dict[str, torch.Tensor]:
        """The preference metrics of the pairs since the last call, over every
        data-parallel rank; every rank calls it."""
        if self._window is None:
            return {}
        totals, self._window = self._window, None
        if dp_mesh is not None:
            totals = dist_utils.dist_sum_tensor(totals, dp_mesh)
        margin, correct, chosen, rejected, pairs = totals.float()
        pairs = pairs.clamp_min(1)
        return {
            "dpo/reward_margin": margin / pairs,
            "dpo/accuracy": correct / pairs,
            "dpo/chosen_reward": chosen / pairs,
            "dpo/rejected_reward": rejected / pairs,
        }


def preference_preset(config, *, lr: float):
    """``config``, a fine-tuning preset, made preference tuning: pairs from
    ``--dataset_path``, the DPO loss, and its own learning rate."""
    config.loss = DPOLoss.Config(
        global_vocab_size=getattr(config.loss, "global_vocab_size", None)
    )
    config.dataloader = GrainDataLoader.Config(
        dataset=PreferenceDataset(), collator=PreferenceCollator.Config()
    )
    training = config.training
    training.disable_accelerator_graphs = True  # see DPOLoss
    # A microbatch holds whole pairs, so room for two sequences at least.
    training.num_tokens_per_microbatch_per_dp_rank = max(
        training.num_tokens_per_microbatch_per_dp_rank, 2 * config.model.max_context_length
    )
    config.optim.optimizer = adamw(lr=lr, eps=1e-8)
    return config


def check_config(config) -> None:
    """Refuse what a preference run cannot do, before the trainer is built."""
    if config.dataset is not None or config.token_dataset is not None:
        raise ValueError(
            "a preference preset reads pairs from --dataset_path; --dataset and "
            "--token_dataset name text to train on: drop them"
        )
    if config.held_out_every is not None:
        raise ValueError(
            "the held-out loss scores next-token loss on text, which a preference run "
            "does not train on: drop --held_out_every"
        )
    parallelism = config.parallelism
    if parallelism.pipeline_parallel_degree > 1 or parallelism.context_parallel_degree > 1:
        raise ValueError(
            "preference tuning sums each answer on one rank: pipeline and context "
            "parallelism split it, so set both to 1"
        )
    if not config.training.disable_accelerator_graphs:
        raise ValueError(
            "preference tuning keeps its metrics on the host between steps: set "
            "training.disable_accelerator_graphs"
        )


class Preferences:
    """What a preference run adds to the trainer: the reference's log-probs on every
    microbatch, before the trained model sees it, and the DPO metrics on every log
    line. The reference is the model with its LoRA adapters off, or, with none, a
    frozen copy of the starting weights."""

    def __init__(self, trainer) -> None:
        engine = trainer.engine
        self._engine = engine
        self._loss: DPOLoss = engine.loss_fn
        model = engine.model_parts[0]
        self._adapters = [m for m in model.modules() if isinstance(m, _LoRAMixin)]
        for part in engine.model_parts:
            _without_dropout(part)
        self._reference = (
            None if self._adapters else _frozen_copy(engine, trainer.config.hf_assets_path)
        )
        context = engine.parallelism_context
        dp_mesh = context.get_mesh("dp") if context.dp_enabled else None
        log_async = trainer.metrics_processor.log_async

        # The fault-tolerant trainer logs its own metrics only: add these to its line,
        # which the control plane reads as one row per step.
        def log_with_preferences(*args, extra_metrics=None, **kwargs):
            extra = {**(extra_metrics or {}), **self._loss.window_metrics(dp_mesh)}
            log_async(*args, extra_metrics=extra, **kwargs)

        trainer.metrics_processor.log_async = log_with_preferences

    def with_reference(self, microbatches: Iterator) -> Iterator:
        """``microbatches``, each with its reference log-probs in its loss inputs."""
        for microbatch in microbatches:
            loss_kwargs = microbatch.model_kwargs["loss_kwargs"]
            loss_kwargs["ref_logprobs"] = self._reference_logprobs(microbatch)
            yield microbatch

    @torch.no_grad()
    def _reference_logprobs(self, microbatch) -> torch.Tensor:
        engine = self._engine
        model = self._reference or engine.model_parts[0]
        context = engine.parallelism_context
        with context.activate_spmd():
            inputs, labels, model_kwargs, _ = model.preprocess_inputs(
                microbatch.to_input_dict(engine.device, non_blocking=True),
                parallelism_context=context,
                parallelism=engine.config.parallelism,
                max_num_documents=engine.max_num_documents,
                **engine.preprocess_inputs_kwargs,
            )
        with context.activate_spmd(), _adapters_off(self._adapters):
            logprobs = compute_logprobs(
                model(inputs, **model_kwargs),
                labels,
                vocab_parallel_group=spmd_mesh_group("tp"),
                global_vocab_size=self._loss.global_vocab_size,
            )
        # On the host, like the rest of a waiting microbatch, and free of this
        # forward's layout annotations, which the trained model's own pass adds again.
        return logprobs.float().cpu()


@contextlib.contextmanager
def _adapters_off(adapters: list[_LoRAMixin]) -> Iterator[None]:
    """The LoRA projections compute their base weights alone: ``base + 0 * lora``."""
    scalings = [m._lora_scaling for m in adapters]
    for m in adapters:
        m._lora_scaling = 0.0
    try:
        yield
    finally:
        for m, scaling in zip(adapters, scalings, strict=True):
            m._lora_scaling = scaling


def _without_dropout(model: torch.nn.Module) -> None:
    """Dropout off in ``model``, as TRL's ``disable_dropout`` does, and in Hugging Face
    attention too, which applies its ``attention_dropout`` rate in training mode."""
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
        if isinstance(getattr(module, "attention_dropout", None), float):
            module.attention_dropout = 0.0


def _frozen_copy(engine, hf_assets_path: str):
    """The model as it starts, frozen: built and sharded like the trained one, its
    weights read from the starting checkpoint rather than from the trained model, so
    a resumed run still compares against where it began."""
    context = engine.parallelism_context
    with (
        context.activate_spmd(),
        torch.device("meta"),
        utils.set_default_dtype(TORCH_DTYPE_MAP[engine.precision.dtype]),
    ):
        model = engine.model_config.build()
    model = model.parallelize(
        parallelism_context=context,
        precision=engine.precision,
        parallelism=engine.config.parallelism,
        activation_remat=None,
        dump_folder=engine.output_dir,
        **engine._parallelize_kwargs(),
    )
    with context.activate_spmd():
        model.to_empty(device=engine.device.type)
        with torch.no_grad():
            model.init_weights(buffer_device=None)
    model.requires_grad_(False).eval()  # eval: no dropout in the reference
    weights = ModelWrapper(model)
    adapter = engine.state_dict_adapter
    hf_state = adapter.to_hf(weights.state_dict())
    dcp.load(hf_state, storage_reader=adapter.get_hf_storage_reader(hf_assets_path))
    weights.load_state_dict(adapter.from_hf(hf_state))
    return model

