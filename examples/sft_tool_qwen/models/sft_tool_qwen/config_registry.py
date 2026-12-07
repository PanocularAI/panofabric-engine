# Copyright (c) Panocular AI
# All rights reserved.
#

"""Config-as-code preset: tool-calling SFT of a Qwen3 model.

The engine's contract is one function per preset returning a fully formed
trainer Config (its parameters, such as seq_len, are filled from flags). This
one starts from the engine's `hf_finetune` (real
pretrained safetensors, full-parameter, HF-architecture backend) and changes
exactly three things:

  * the dataloader        -> ToolChatProcessor (multi-span assistant masking),
                             first-fit packed like upstream's SFT presets
  * the tokenizer         -> HFBackendTokenizer, which renders the repo's own
                             chat template (the base tokenizer leaves the
                             template's bos_token/eos_token variables empty)
  * attn_mask_type        -> "block_causal", so packed conversations cannot
                             attend across each other

Everything else -- FSDP, checkpointing, the torchft trainer, the state-dict
adapter that loads a tied checkpoint into the untied model -- is inherited.
"""

from pathlib import Path

from models.hf_transformers import _untied_flavor
from models.hf_transformers.config_registry import hf_finetune
from panoengine.train.config import EngineTrainer
from panoengine.train.strategies import adamw
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.components.data import (
    FirstFitPackingConfig,
    GrainDataLoader,
    HuggingFaceStreamingSource,
    SingleDatasetConfig,
)
from torchtitan.experiments.transformers_modeling_backend import TitanModelConfig
from torchtitan.experiments.transformers_modeling_backend.tokenizer import (
    HFBackendTokenizer,
)

from .tool_chat import (
    ConversationSource,
    ToolChatProcessor,
    conversation_processor,
    sharegpt_processor,
)

MODEL_REPO = "Qwen/Qwen3-4B"
DATA_FILE = Path(__file__).with_name("data.json")


def _tool_chat_loader(source, messages_fn) -> GrainDataLoader.Config:
    """First-fit packing of whole trajectories, as upstream's SFT presets do."""
    return GrainDataLoader.Config(
        dataset=FirstFitPackingConfig(
            dataset=SingleDatasetConfig(
                source=source,
                processor=ToolChatProcessor.Config(messages_fn=messages_fn),
                post_filters=(lambda sample: sample is not None,),
            ),
        ),
    )


def _sft_model(dims: TitanModelConfig, *, seq_len: int, hf_model: str):
    """``hf_model``'s config.json with a packed-sequence mask; ``dims`` sets
    only the fields that override it.

    `_untied_flavor` is the engine's own fix for tied word embeddings: FSDP
    shards tok_embeddings and lm_head separately, so a tied weight spanning
    both groups is rejected at the first forward. Qwen3-4B is tied, so reuse
    it rather than rediscovering the failure.
    """
    model = _untied_flavor(dims)
    model.load_hf_config(
        hf_model_id=hf_model, max_context_length=seq_len, deterministic=False
    )
    return model


# Tool schemas cost ~130 tokens each in the system prompt; a 15-tool
# trajectory does not fit in hf_full's 8192 either, but 4096 is enough for
# this demo set and halves activation memory.
def sft_tool_qwen(
    seq_len: int = 4096,
    *,
    hf_model: str = MODEL_REPO,
    parallelism: ParallelismConfig | None = None,
) -> EngineTrainer.Config:
    config = hf_finetune(seq_len, hf_model=hf_model, parallelism=parallelism)
    config.model = _sft_model(
        TitanModelConfig(attn_mask_type="block_causal"),
        seq_len=seq_len,
        hf_model=hf_model,
    )
    config.tokenizer = HFBackendTokenizer.Config()
    # The overlay is installed next to the engine's own model packages, so
    # the data travels with the code and needs no path in the spec. Point
    # data.dataset_path at a shared filesystem path or an HF dataset id for
    # anything bigger than a demo (the upload cap is 10 MiB compressed).
    config.dataloader = _tool_chat_loader(
        ConversationSource(path=str(DATA_FILE)), conversation_processor
    )
    # 4 sequences per microbatch, packed first-fit.
    config.training.num_tokens_per_microbatch_per_dp_rank = 4 * seq_len
    config.training.steps = 200
    # SFT on a small set: below hf_finetune's 2e-5, and warm up over ~5% of the
    # run rather than its 20 steps.
    config.optim.optimizer = adamw(lr=1e-5, eps=1e-8)
    config.optim.lr_scheduler.warmup_steps = 10
    config.metrics.log_freq = 5
    config.checkpointer.interval = 200
    return config


def sft_tool_qwen_debug(
    seq_len: int = 4096,
    *,
    hf_model: str = MODEL_REPO,
    parallelism: ParallelismConfig | None = None,
) -> EngineTrainer.Config:
    """Same pipeline, 2-layer random-init stand-in: shape/mask smoke test.

    The dims are built fresh rather than patched onto the "debugmodel" flavor:
    the backend snapshots which fields were EXPLICITLY set as its
    "these override config.json" list at construction, so an attribute assigned
    afterwards would not be injected.
    """
    config = sft_tool_qwen(seq_len, hf_model=hf_model, parallelism=parallelism)
    config.model = _sft_model(
        TitanModelConfig(
            dim=256,
            n_layers=2,
            n_heads=16,
            n_kv_heads=16,
            attn_mask_type="block_causal",
        ),
        seq_len=seq_len,
        hf_model=hf_model,
    )
    config.enable_checkpoint = False           # nothing to load into a stand-in
    config.checkpointer.initial_load_in_hf = False
    config.training.steps = 10
    return config


def sft_tool_qwen_hermes(
    seq_len: int = 8192,
    *,
    hf_model: str = MODEL_REPO,
    parallelism: ParallelismConfig | None = None,
) -> EngineTrainer.Config:
    """Same masking, streamed from a real hub dataset instead of the demo file.

    Nothing is downloaded up front: torchtitan's HuggingFaceStreamingSource
    shards the stream per DP rank, window-shuffles it, re-loops it, and keeps
    its cursor in the dataloader checkpoint, so a restart resumes the stream
    instead of replaying the shard from its start.
    """
    config = sft_tool_qwen(seq_len, hf_model=hf_model, parallelism=parallelism)
    config.dataloader = _tool_chat_loader(
        HuggingFaceStreamingSource.Config(
            path="NousResearch/hermes-function-calling-v1", split="train"
        ),
        sharegpt_processor,
    )
    # Hermes rows carry the tool schemas inline in a long system prompt, so
    # they run longer than the demo set: seq_len defaults to 8192.
    return config
