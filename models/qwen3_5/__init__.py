# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Qwen3.5 — torchtitan's NATIVE hybrid model, wrapped for fault tolerance.

Qwen3.5 interleaves GatedDeltaNet linear-attention layers with full attention.
That is why it must run through this module and NOT through
``models.hf_transformers``: the HF backend applies one causal BlockMask to every
layer and initializes weights from a class-name lookup that a GatedDeltaNet
matches nowhere, leaving ``A_log``/``dt_bias`` as uninitialized memory --
``-exp(A_log)`` then yields NaN on the first step. torchtitan's native
``models/qwen3_5`` builds the per-consumer mask dict and inits every parameter
explicitly.

The GatedDeltaNet kernels come from ``attn-gym[linear]`` (a required torchtitan
dependency since upstream #4389); ``flash-linear-attention`` is no longer needed.
"""

import dataclasses
import logging
from dataclasses import dataclass

import torch

from torchtitan.experiments.torchft.diloco import fragment_llm
from torchtitan.models.qwen3_5 import (
    build_model_config as _build,
    Qwen35Model,
    Qwen35MultimodalModel,
)
from torchtitan.models.qwen3_5.state_dict_adapter import Qwen35StateDictAdapter

from panoengine.train.config import context_parallel, fault_tolerant

logger = logging.getLogger(__name__)


class VerifyingQwen35StateDictAdapter(Qwen35StateDictAdapter):
    """Qwen3.5's HF adapter, made to fail loudly on a partial load.

    The base adapter translates HF checkpoint keys to torchtitan ones through a
    lookup table and skips anything it does not recognise::

        if hf_abstract_key not in self.from_hf_map:
            continue        # no warning, no error

    A checkpoint tensor whose name is missing from that table is therefore
    dropped in silence, and the parameter keeps the random value `init_weights`
    gave it. Nothing downstream notices: the run does not crash, does not NaN,
    and its loss still falls -- it is just quietly worse than the model it was
    supposed to start from, which is the most expensive kind of bug to find.

    So after translating, check that every parameter the model will ask for
    actually received a tensor.

    Decoder parameters raise: a fine-tune that silently starts part of the
    network from noise is not worth running.

    This is NOT redundant with DCP's own "Missing key in checkpoint state_dict"
    check, which fires when the checkpoint lacks a tensor the mapping knows to
    ask for. The gap this closes is the symmetric one: a key missing from
    `from_hf_map` is never asked for either, so DCP is satisfied and `from_hf`
    drops it -- the parameter keeps its init value and nothing says a word.

    Vision-tower parameters only warn rather than raise, since our presets feed
    text and the tower is then unused. In practice DCP raises first for a
    checkpoint with no vision weights at all (observed:
    "Missing key in checkpoint state_dict: model.visual.blocks.0.attn.proj.bias"),
    so this branch is a backstop, not the thing that makes a vision-free
    checkpoint work. The published Qwen3.5 checkpoints all ship the tower.

    The base adapter now reads the checkpoint's own key prefix, so a text-only
    flavor loads a published (multimodal) checkpoint: the decoder sits under
    ``model.language_model.*``.
    """

    def __init__(self, model_config, hf_assets_path):
        super().__init__(model_config, hf_assets_path)
        self._expected: frozenset[str] | None = None

    def _expected_params(self) -> frozenset[str]:
        """Parameter names of this config, from a meta build (allocates nothing)."""
        if self._expected is None:
            with torch.device("meta"):
                model = self.model_config.build()
            self._expected = frozenset(n for n, _ in model.named_parameters())
        return self._expected

    def from_hf(self, hf_state_dict, **kwargs):
        tt_state_dict = super().from_hf(hf_state_dict, **kwargs)
        if _is_vllm_side(self.model_config):
            # The RL generator's copy: torchtitan's vLLM wrapper swaps in layers
            # that register themselves with vLLM when built, so a second (meta)
            # build dies on "Duplicate GDN layer name". They add no parameters,
            # and the load this guard exists for is the trainer's.
            return tt_state_dict

        missing = self._expected_params() - set(tt_state_dict)
        vision = {n for n in missing if n.startswith("vision_encoder.")}
        decoder = sorted(missing - vision)

        if vision:
            logger.warning(
                "%d vision-tower parameters were not in the checkpoint and keep "
                "their initial values. Harmless for a text run (the tower is "
                "unused); a sign of the wrong checkpoint if you meant to train "
                "multimodally.", len(vision),
            )
        if decoder:
            shown = ", ".join(decoder[:8])
            more = f" (+{len(decoder) - 8} more)" if len(decoder) > 8 else ""
            raise ValueError(
                f"{len(decoder)} decoder parameters got no weights from the HF "
                f"checkpoint and would train from random init: {shown}{more}. "
                "Either the checkpoint does not match this model flavor, or "
                "Qwen35StateDictAdapter.from_hf_map is missing an entry for a "
                "renamed tensor. Fix the mapping rather than removing this check "
                "-- the load would otherwise succeed silently."
            )

        logger.info(
            "Loaded %d tensors from the HF checkpoint into %d model parameters.",
            len(tt_state_dict), len(self._expected_params()),
        )
        return tt_state_dict


def _is_vllm_side(model_config) -> bool:
    """Whether ``model_config`` is torchtitan's vLLM-generator rewrite of a
    Qwen3.5 config: the generator swaps each layer's attention (or its inner
    module) for a ``torchtitan.rl.generator`` class."""

    def rl_class(cfg, depth: int = 0) -> bool:
        if type(cfg).__module__.startswith("torchtitan.rl."):
            return True
        return depth < 2 and dataclasses.is_dataclass(cfg) and any(
            rl_class(getattr(cfg, f.name), depth + 1) for f in dataclasses.fields(cfg)
        )

    return any(rl_class(getattr(layer, "attention", None)) for layer in model_config.layers)


class FaultTolerantQwen35Model(Qwen35Model):
    """Qwen3.5 plus the `_fragment` hook DiLoCo splits the decoder with, loading
    through the verifying adapter above."""

    @dataclass(kw_only=True, slots=True)
    class Config(Qwen35Model.Config):
        pass

    _fragment = staticmethod(fragment_llm)
    state_dict_adapter_cls = VerifyingQwen35StateDictAdapter


class FaultTolerantQwen35MultimodalModel(Qwen35MultimodalModel):
    """The ``*_mm`` flavors' model (with the vision tower), with the same hooks."""

    @dataclass(kw_only=True, slots=True)
    class Config(Qwen35MultimodalModel.Config):
        pass

    _fragment = staticmethod(fragment_llm)
    state_dict_adapter_cls = VerifyingQwen35StateDictAdapter


def build_model_config(flavor: str, **kwargs) -> FaultTolerantQwen35Model.Config:
    """A Qwen3.5 flavor, fault-tolerant. ``kwargs`` go to torchtitan's qwen3_5
    ``build_model_config`` (``parallelism``, ``seq_len``, ``attn_backend``).

    The flavors without ``_mm`` are text-only: no vision tower. For a text
    workload the tower is pure cost (~0.4B of the 9B in parameters and optimizer
    state, and bytes on the wire at every HeLoCo boundary), and the loader plans
    from the model's own parameters, so a published checkpoint's vision tensors
    are simply never read. A ``*_mm`` flavor keeps it, for a multimodal run, which
    also needs the multimodal dataloader and tokenizer.
    """
    config = context_parallel(_build(flavor, **kwargs), kwargs.get("parallelism"))
    if isinstance(config, Qwen35MultimodalModel.Config):
        return fault_tolerant(FaultTolerantQwen35MultimodalModel, config)
    return fault_tolerant(FaultTolerantQwen35Model, config)
