"""Decentralized-training strategy defaults, shared by the pretrain and finetune recipes.

Every recipe under ``models/`` returns a ``FaultTolerantTrainer.Config`` whose
fault-tolerance block is the one built below — so a recipe gets decentralized
training by writing ``fault_tolerance=semi_sync()`` and nothing else.

NOT used by RL. ``panoengine.train.rl`` reaches decentralized training through a
different mechanism entirely: its four replica classes in
``panoengine.train.rl.replicas`` (DiLoCo / HeLoCo / async-inference / both),
selected by preset rather than by a ``semi_sync_method`` flag. Nothing under
``panoengine/train/rl/`` imports this module.

WHERE THE STRATEGY IS ACTUALLY CHOSEN — two answers, depending on who launches:

    Standalone (``./run_train.sh``, ``python -m panoengine.train.cli``): whatever
    the preset built here. ``semi_sync(method="heloco")`` really does run
    HeLoCo — but see the function docstring, that path also needs a parameter
    server process and its URLs in the environment.

    Under controld: the preset's value is only a default. ``spec/launch.py``
    always emits an explicit

        --fault_tolerance.semi_sync_method=<diloco | local_sgd | heloco>

    derived from ``workload.strategy``, and the engine's loader applies it on top. controld
    also stands up whatever plane that strategy needs — for heloco that is
    ``HeLoCoPretrainHub``: a parameter server AND a lighthouse (the trainer
    derives its dataloader shard from the FT manager, so with fault tolerance
    off every island would train identical data).

    That is why every preset in this repo calls a bare ``semi_sync()``. There is
    ONE default here, not one factory per strategy, because a factory per
    strategy would suggest the preset decides — and in the deployment that
    matters, it does not.

WHERE EACH VALUE ACTUALLY RESOLVES — the torchtitan fork's
``experiments/torchft/manager.py`` branches on the final ``semi_sync_method``:

    "diloco"     -> ``torchft.local_sgd.DiLoCo``    (upstream torchft)
    "local_sgd"  -> ``torchft.local_sgd.LocalSGD``  (upstream torchft)
    "heloco"     -> ``panoengine.decentralized.async_diloco.AsyncDiLoCo``

That last one is not a typo. On the TRAINER side both parameter-server strategies
are the same class: ``AsyncDiLoCo`` POSTs its pseudo-gradient to the PS and pulls
back look-ahead global params. What makes a run HeLoCo rather than plain async
DiLoCo is SERVER-side — ``panoengine.decentralized.heloco``'s ``HeLoCoOptimizer``
(look-ahead init, tensor-block directional correction), which
``panoengine.decentralized.parameter_server`` runs.

So the algorithms live HERE, in ``panoengine.decentralized``, not in the forks.
What stays in the torchft fork is only what patches upstream internals in place:
``torchft.semi_async_diloco`` / ``torchft.semi_async_heloco`` (they extend the
private ``_StreamingDiLoCoFragment``) and the additive ``manager.py`` /
``local_sgd.py`` hooks. See FORK-DELTA.md.
"""

import dataclasses
import re
import sys

import torch
from torch import nn
from torch.distributed.tensor import Shard
from torchtitan.components.optim import AdamW, DistMuon, OptimizersContainer
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.flex_shard import BlockShard, BucketConfig, ComputeLayout, Owned
from torchtitan.experiments.torchft.config.job_config import FaultTolerance
from torchtitan.experiments.torchft.optimizer import TorchFTOptimizersContainer
from torchtitan.models.common.attention import QKVLinear
from torchtitan.models.common.attention.gdn import GDN
from torchtitan.models.common.linear import GroupedLinear
from torchtitan.models.qwen3_5.model import Qwen35Attention

__all__ = ["semi_sync", "adamw", "muon"]

#: The flag controld emits for a CENTRALIZED run. It emits the positive
#: `--fault_tolerance.enable` otherwise -- always one or the other, never
#: omission, because every preset here hardcodes enable=True and an omitted flag
#: would silently keep fault tolerance on. See ResolvedIsland.ft_flags().
_FT_DISABLED_FLAG = "--fault_tolerance.no_enable"

#: The values torchtitan's `maybe_semi_sync_training` dispatches on. "solo" is
#: NOT one of them — controld's strategy axis has it, and it means "leave
#: fault_tolerance off entirely", not "pass semi_sync_method=solo".
SEMI_SYNC_METHODS = ("diloco", "local_sgd", "heloco")


def semi_sync(
    *,
    method: str = "diloco",
    num_fragments: int = 2,
    **overrides,
) -> FaultTolerance:
    """The FT block every recipe under ``models/`` shares.

    ``method`` picks the algorithm. It is a real parameter — a preset CAN pin a
    strategy, and a standalone launch (``./run_train.sh``, ``python -m
    panoengine.train.cli``) will run whatever it says. Under controld it is only a
    default: the launcher always emits an explicit
    ``--fault_tolerance.semi_sync_method=...`` derived from ``workload.strategy``,
    and the engine's loader applies that on top. Which is why every preset in this repo just
    calls ``semi_sync()`` and lets the launcher decide.

    Picking ``"heloco"`` here is not sufficient on its own: that path POSTs
    pseudo-gradients to a parameter server, so it also needs
    ``panoengine.decentralized.parameter_server`` running and its URLs exported
    as ``$DILOCO_SERVER_ADDR`` / ``$DILOCO_HB_ADDR``. controld's
    ``HeLoCoPretrainHub`` does that for you; standalone, you do it yourself. The
    trainer fails loudly with the missing env var if you forget.

    ``num_fragments`` is the one field recipes genuinely differ on: it must be 1
    for a model whose spec has no ``fragment_fn`` (nothing can split it, so the
    whole model syncs), and the DiLoCo invariant is that ``sync_steps`` stays
    divisible by it — tests/test_config_registry.py enforces that. It must also
    match the parameter server's ``--num_fragments`` on the heloco path.

    ``process_group="gloo"`` because the pseudo-gradient exchange runs over the
    WAN between islands on CPU, not over NCCL inside one.

    Anything else in ``FaultTolerance`` can be set through ``**overrides``.
    """
    if method not in SEMI_SYNC_METHODS:
        raise ValueError(
            f"semi_sync_method must be one of {SEMI_SYNC_METHODS}, got {method!r}"
        )
    # The algorithm has exactly one spelling here: the `method` parameter. Its
    # FaultTolerance field name would otherwise slip through **overrides and win
    # the dict update below, and a cluster quietly running the other algorithm is
    # an expensive way to discover that. (`num_fragments` needs no such guard —
    # it is a named parameter, so Python binds it before **overrides sees it.)
    if "semi_sync_method" in overrides:
        raise TypeError(
            "pass the strategy as the named parameter `method=`, not as "
            "semi_sync_method= in **overrides"
        )
    fields = dict(
        enable=True,
        sync_steps=10,
        num_fragments=num_fragments,
        semi_sync_method=method,
        process_group="gloo",
        process_group_timeout_ms=10000,
    )
    fields.update(overrides)   # every default above is overridable
    return FaultTolerance(**fields)


def adamw(lr: float = 8e-4, **kwargs) -> OptimizersContainer.Config:
    """The optimizer every recipe under ``models/`` shares -- FT-aware.

    One catch-all ``AdamW`` (``kwargs`` are ``AdamW.Config`` fields; its defaults are
    betas (0.9, 0.95), eps 1e-8, weight_decay 0.1), in a ``TorchFTOptimizersContainer``
    unless the run is centralized. The FT trainer
    configures that container purely by its TYPE (``experiments/torchft/trainer.py``:
    ``isinstance(self.optim.optimizers, TorchFTOptimizersContainer)``), and its
    ``configure_fault_tolerance`` reads ``ft_manager.use_async_quorum``, which a
    DISABLED manager never sets -- so a preset that hardcodes the FT optimizer
    cannot run centralized at all. A centralized island should be plain torchtitan:
    no manager, no torchft optimizer wrapper.

    The preset is not handed that decision as a parameter: the engine's loader
    calls this registry function and then applies the remaining flags to what it
    returns. So the flag is read here from the argv the loader is about to apply.
    That is a real contract, not a guess -- the control plane always emits one of
    the two spellings.

    Standalone (``./run_train.sh`` with no FT flags) keeps the FT optimizer, which
    is what the presets' ``semi_sync()`` block expects.
    """
    container = (
        OptimizersContainer
        if _FT_DISABLED_FLAG in sys.argv
        else TorchFTOptimizersContainer
    )
    return container.Config(optimizers=[AdamW.Config(pattern=r".*", lr=lr, **kwargs)])


#: Where a transformer block's parameters start: ``layers.<n>.``, under whatever the
#: model puts in front (a Hugging Face model nests it in ``model.``).
_BLOCK = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def muon(model, optimizers: OptimizersContainer.Config, parallelism: ParallelismConfig):
    """``optimizers`` with Muon in front of the preset's AdamW, for ``--optimizer=muon``.

    Muon (torchtitan's ``DistMuon``) takes every hidden weight matrix of ``model``: the
    weight of each linear layer inside a transformer block. It splits them as the
    fork's own Muon recipes do (``torchtitan_recipes/models/qwen3_8_flash_next.py``):

    - A weight that packs several projections head by head (a fused query/key/value
      weight, Qwen3.5's query-and-gate) is one matrix per head, so every query, key,
      value and gate head gets an update of the same size. As one matrix, the parts
      with smaller gradients got smaller updates.
    - A stack of matrices (a fused gate/up weight, MoE experts) is split by matrix
      over the data-parallel ranks, one Newton-Schulz per matrix.
    - Any other weight is one matrix, gathered whole on one rank for its update.

    The preset's AdamW keeps the rest: embeddings, the output head, norms, biases,
    convolutions, and Qwen3.5's linear-attention input projection, which packs
    per-head decay and beta rows that Newton-Schulz would only rescale.

    Muon's settings are the fork's defaults, Keller Jordan's: momentum 0.95 with
    Nesterov, 5 Newton-Schulz steps with coefficients (3.4445, -4.7750, 2.0315). Its
    update is scaled to AdamW's size (``match_rms_adamw``, Moonlight's rule,
    arXiv 2502.16982), so it takes the preset's learning rate and weight decay, and
    ``--lr`` sets both optimizers.

    Each transformer block is one bucket: a rank stages one block's weights at a time,
    and the exchange of the next block overlaps the Newton-Schulz of this one. With
    FSDP's CPU offload, Newton-Schulz runs on the GPU.

    Tensor, context and expert parallelism shard matrices in ways these layouts do not
    cover, so they are refused.
    """
    for kind in ("tensor", "context", "expert"):
        degree = getattr(parallelism, f"{kind}_parallel_degree")
        if degree > 1:
            raise ValueError(
                f"--optimizer=muon does not support {kind} parallelism yet "
                f"({kind}_parallel_degree={degree}): use data parallelism, or AdamW"
            )
    adamw = optimizers.optimizers[-1] if len(optimizers.optimizers) == 1 else None
    if not isinstance(adamw, AdamW.Config):
        raise ValueError(
            "--optimizer=muon needs a preset with one AdamW for every weight, as the "
            f"engine's presets have; this one has {optimizers.optimizers}"
        )
    with torch.device("meta"):
        modules = dict(model.build().named_modules())
    head_dims: dict[str, int] = {}  # a fused projection's linear layer -> its head size
    adamw_only: set[str] = set()
    for name, module in modules.items():
        if isinstance(module, QKVLinear):
            head_dims[f"{name}.wqkv"] = module.head_dim
        elif isinstance(module, Qwen35Attention):
            head_dims[f"{name}.wq"] = module.head_dim  # per head: query rows, gate rows
        elif isinstance(module, GDN):
            adamw_only.add(f"{name}.in_proj")
    layouts = {}
    for name, module in modules.items():
        if not (
            isinstance(module, (nn.Linear, GroupedLinear))
            and _BLOCK.search(f"{name}.")
            and module.weight.requires_grad
            and name not in adamw_only
        ):
            continue
        if name in head_dims:
            placement = BlockShard(dim=0, block_sizes=(head_dims[name],))
        elif module.weight.ndim > 2:
            placement = Shard(0)
        else:
            placement = Owned()
        layouts[f"{name}.weight"] = ComputeLayout(
            shardings_by_mesh_axis={"dp_shard": placement}, compute_dtype=torch.bfloat16
        )
    if not layouts:
        raise ValueError(
            "--optimizer=muon found no linear layers in transformer blocks "
            "(layers.<n>.) in this model: use AdamW"
        )
    # The optimizer container matches names with wrappers in them (activation
    # checkpointing's), so the pattern allows any segments between block and leaf.
    leaves = sorted({_BLOCK.split(name, maxsplit=1)[-1] for name in layouts})
    pattern = rf"(?:^|\.)layers\.\d+\.(?:.+\.)?(?:{'|'.join(map(re.escape, leaves))})$"
    blocks = dict.fromkeys(_BLOCK.search(name)[1] for name in layouts)  # in model order
    hidden = DistMuon.Config(
        pattern=pattern,
        compute_sharding_by_fqn=layouts,
        bucket_configs=tuple(
            BucketConfig(name=f"layers.{i}", patterns=(f"*layers.{i}.*",)) for i in blocks
        ),
        lr=adamw.lr,
        weight_decay=adamw.weight_decay,
        adjust_lr_fn="match_rms_adamw",
        ns_device="accelerator" if parallelism.fsdp_enable_cpu_offloading else None,
    )
    return dataclasses.replace(optimizers, optimizers=[hidden, adamw])
