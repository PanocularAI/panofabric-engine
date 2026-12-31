"""--optimizer=muon (panoengine.train.strategies.muon): which weights Muon takes, its
state through a save and a resume, and a DiLoCo inner loop on it."""
import multiprocessing
import re
from fnmatch import fnmatch
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch import optim
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import Shard, distribute_tensor
from torchtitan.components.optim import AdamW, DistMuon, OptimizersContainer
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.flex_shard import BlockShard, Owned
from torchtitan.experiments.torchft.optimizer import TorchFTOptimizersContainer

from panoengine.decentralized.async_diloco import AsyncDiLoCo, AsyncDiLoCoServer
from panoengine.train import strategies
from panoengine.train.cli import EngineConfigLoader
from panoengine.train.config import apply_cli_knobs

LLAMA_MATRICES = (
    "attention.qkv_linear.wqkv.weight",
    "attention.wo.weight",
    "feed_forward.w13.weight",
    "feed_forward.w2.weight",
)


def _config(*flags, module="models.llama3", config="llama3_debugmodel"):
    return apply_cli_knobs(
        EngineConfigLoader().load(["--module", module, "--config", config, *flags])
    )


def _muon_names(config) -> tuple[set[str], torch.nn.Module]:
    pattern = config.optim.optimizer.optimizers[0].pattern
    with torch.device("meta"):
        model = config.model.build()
    return {n for n, _ in model.named_parameters() if re.search(pattern, n)}, model


def test_muon_takes_the_hidden_matrices_and_the_presets_adamw_the_rest():
    config = _config("--optimizer=muon", "--lr=1e-5")
    container = config.optim.optimizer
    muon, adamw = container.optimizers
    assert isinstance(container, TorchFTOptimizersContainer.Config)
    assert isinstance(muon, DistMuon.Config) and isinstance(adamw, AdamW.Config)
    assert adamw.pattern == ".*" and (muon.lr, adamw.lr) == (1e-5, 1e-5)
    assert muon.weight_decay == adamw.weight_decay
    assert (muon.momentum, muon.nesterov, muon.ns_steps) == (0.95, True, 5)
    assert muon.ns_coefficients == (3.4445, -4.7750, 2.0315)
    assert muon.adjust_lr_fn == "match_rms_adamw"
    names, model = _muon_names(config)
    layers = range(len(model.layers))
    assert names == {f"layers.{i}.{leaf}" for i in layers for leaf in LLAMA_MATRICES}
    assert set(muon.compute_sharding_by_fqn) == names
    # activation checkpointing wraps each block; the container matches wrapped names
    assert re.search(muon.pattern, "layers.3._checkpoint_wrapped_module.attention.wo.weight")
    assert not re.search(muon.pattern, "layers.3.attention_norm.weight")


@pytest.mark.parametrize(
    ("module", "preset", "muon", "adamw"),
    [
        (
            "models.qwen3_5", "qwen35_debugmodel",
            ["layers.0.attention.out_proj.weight", "layers.0.feed_forward.w13.weight",
             "layers.3.attention.wq.weight", "layers.3.attention.wk.weight"],
            # in_proj packs per-head decay and beta rows with q, k, v and z
            ["layers.0.attention.in_proj.weight", "layers.0.attention.conv_q.weight",
             "layers.0.attention.A_log", "layers.0.attention.norm.weight",
             "tok_embeddings.weight", "lm_head.weight"],
        ),
        (
            "models.gpt_oss", "gptoss_debugmodel",
            ["layers.0.feed_forward.routed_experts.w13.weight",
             "layers.0.feed_forward.router.gate.weight"],
            ["layers.0.feed_forward.routed_experts.w13.bias", "layers.0.attention.sinks",
             "layers.0.attention.wo.bias"],
        ),
    ],
)  # fmt: skip
def test_muon_leaves_vectors_biases_and_convolutions_to_adamw(module, preset, muon, adamw):
    names, _ = _muon_names(_config("--optimizer=muon", module=module, config=preset))
    assert set(muon) <= names and not set(adamw) & names


@pytest.mark.parametrize(
    ("module", "preset", "layouts"),
    [
        (
            "models.llama3", "llama3_debugmodel",
            {"attention.qkv_linear.wqkv": BlockShard(dim=0, block_sizes=(16,)),
             "attention.wo": Owned(), "feed_forward.w13": Shard(0), "feed_forward.w2": Owned()},
        ),
        (
            "models.qwen3_5", "qwen35_debugmodel",
            {"attention.wq": BlockShard(dim=0, block_sizes=(64,)), "attention.wk": Owned()},
        ),
        (
            "models.gpt_oss", "gptoss_debugmodel",
            {"attention.qkv_linear.wqkv": BlockShard(dim=0, block_sizes=(64,)),
             "feed_forward.routed_experts.w13": Shard(0), "feed_forward.router.gate": Owned()},
        ),
    ],
)  # fmt: skip
def test_muon_splits_fused_heads_and_stacks_and_buckets_each_block(module, preset, layouts):
    config = _config("--optimizer=muon", module=module, config=preset)
    muon = config.optim.optimizer.optimizers[0]
    names, model = _muon_names(config)
    block = 3 if module == "models.qwen3_5" else 0  # Qwen3.5's first full-attention block
    for leaf, placement in layouts.items():
        layout = muon.compute_sharding_by_fqn[f"layers.{block}.{leaf}.weight"]
        assert layout.shardings_by_mesh_axis == {"dp_shard": placement}, leaf
    # One bucket per block, in order, and every matrix in exactly one of them
    blocks = range(len(model.layers))
    assert [b.patterns for b in muon.bucket_configs] == [(f"*layers.{i}.*",) for i in blocks]
    for name in names:
        buckets = [b.name for b in muon.bucket_configs if fnmatch(name, b.patterns[0])]
        assert buckets == [".".join(name.split(".")[:2])], name
    assert muon.ns_device is None  # the weights are on the GPU already


def test_muon_runs_newton_schulz_on_the_gpu_when_fsdp_offloads_to_the_cpu():
    config = _config()
    offloaded = ParallelismConfig(fsdp_enable_cpu_offloading=True)
    hidden, _ = strategies.muon(config.model, config.optim.optimizer, offloaded).optimizers
    assert hidden.ns_device == "accelerator"


@pytest.mark.parametrize(
    ("module", "preset", "flag", "match"),
    [
        ("models.llama3", "llama3_debugmodel", "--parallelism.tensor_parallel_degree=2",
         "tensor parallelism"),
        ("models.llama3", "llama3_debugmodel", "--parallelism.context_parallel_degree=2",
         "context parallelism"),
        ("models.resnet", "resnet18_cifar10", "--lr=0.01", "no linear layers"),
    ],
)  # fmt: skip
def test_muon_refuses_what_its_layout_does_not_cover(module, preset, flag, match):
    with pytest.raises(ValueError, match=match):
        _config("--optimizer=muon", flag, module=module, config=preset)


def test_lora_refuses_muon():
    from models.lora.config_registry import lora_qwen3_0_6b

    config = lora_qwen3_0_6b()
    config.optimizer = "muon"
    with pytest.raises(ValueError, match="does not apply to LoRA"):
        config.build()


# ------------------------------------------- a real model, sharded with FSDP on CPU


def _llama(config, *, sharded: bool) -> torch.nn.Module:
    """The debug Llama with seeded weights, its blocks and root sharded over every rank
    as the trainer's FSDP does when ``sharded``."""
    torch.manual_seed(0)
    model = config.model.build()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(std=0.02)
    if sharded:
        mesh = init_device_mesh("cpu", (dist.get_world_size(),), mesh_dim_names=("dp_shard",))
        for block in model.layers.values():
            fully_shard(block, mesh=mesh)
        fully_shard(model, mesh=mesh)
    return model


def _grads(model: torch.nn.Module, seed: int) -> None:
    """The same full-rank gradient on every rank, sharded like each weight."""
    generator = torch.Generator().manual_seed(seed)
    for p in model.parameters():
        full = torch.randn(p.shape, generator=generator)
        p.grad = distribute_tensor(full, p.device_mesh, p.placements)


def _full(state: dict) -> dict:
    return {
        k: v.full_tensor() if hasattr(v, "full_tensor") else v
        for k, v in state.items()
        if isinstance(v, torch.Tensor)
    }


def _save_resume_main(rank: int, root: Path) -> None:
    """One rank of two: Muon steps, a save, a resume into a fresh trainer state, and a
    step on both that must agree to the bit."""
    dist.init_process_group("gloo", init_method=f"file://{root / 'store'}", rank=rank, world_size=2)
    try:
        config = _config("--optimizer=muon", "--lr=0.01")
        model = _llama(config, sharded=True)
        opt = config.optim.optimizer.build(model_parts=[model])
        opt.init_cache_state_dict()  # as the fault-tolerant checkpointer does
        muon, adamw = opt.optimizers
        assert isinstance(muon, DistMuon) and type(adamw).__name__ == "AdamW"
        layers = range(len(model.layers))
        expected = {f"layers.{i}.{leaf}" for i in layers for leaf in LLAMA_MATRICES}
        assert set(muon.param_groups[0]["param_names"]) == expected

        w2 = model.layers["0"].feed_forward.w2.weight
        before = w2.full_tensor().clone()
        _grads(model, seed=1)
        opt.step()
        # Muon's step is an orthogonalized matrix: its singular values sit close
        # together (Newton-Schulz leaves them in about [0.7, 1.2]). This 256x768
        # gradient's spread over almost 4x, and so would AdamW's first step.
        decayed = before * (1 - 0.01 * muon.param_groups[0]["weight_decay"])
        singular = torch.linalg.svdvals(decayed - w2.full_tensor())
        assert singular.max() / singular.min() < 2, singular
        _grads(model, seed=2)
        opt.step()

        opt._refresh_cached_state_dict()  # before a save, as the checkpointer does
        dcp.save({"optimizer": opt}, checkpoint_id=str(root / "save"))
        # The optimizers' own state, not the container's cache of it
        live = _full(OptimizersContainer.state_dict(opt))
        assert live["state.layers.0.attention.wo.weight.momentum_buffer"].abs().sum() > 0

        resumed_model = _llama(config, sharded=True)
        resumed_model.load_state_dict(model.state_dict())
        resumed = config.optim.optimizer.build(model_parts=[resumed_model])
        resumed.init_cache_state_dict()
        dcp.load({"optimizer": resumed}, checkpoint_id=str(root / "save"))
        loaded = _full(OptimizersContainer.state_dict(resumed))
        saved = _full(opt.state_dict())  # what the save wrote
        assert live.keys() == loaded.keys() == saved.keys()
        for key in live:
            assert torch.equal(live[key], saved[key]), key
            assert torch.equal(live[key], loaded[key]), key

        for m, o in ((model, opt), (resumed_model, resumed)):
            _grads(m, seed=3)
            o.step()
        for (name, a), b in zip(model.named_parameters(), resumed_model.parameters()):
            assert torch.equal(a.full_tensor(), b.full_tensor()), name
    finally:
        dist.destroy_process_group()


def test_muon_gives_every_head_of_a_fused_projection_an_update_of_one_size(tmp_path):
    store = f"file://{tmp_path / 'store'}"
    dist.init_process_group("gloo", init_method=store, rank=0, world_size=1)
    try:
        config = _config("--optimizer=muon", "--lr=0.01")
        model = _llama(config, sharded=True)
        opt = config.optim.optimizer.build(model_parts=[model])
        qkv = model.layers["0"].attention.qkv_linear
        wqkv, head_dim = qkv.wqkv.weight, qkv.head_dim
        before = wqkv.full_tensor().clone()
        _grads(model, seed=0)
        # Heads whose gradients are 1x to 48x apart, as a real model's query, key and
        # value parts differ. As one matrix, the small ones got the small updates.
        heads = wqkv.shape[0] // head_dim
        scale = torch.arange(1.0, heads + 1).repeat_interleave(head_dim)[:, None]
        wqkv.grad = distribute_tensor(
            wqkv.grad.full_tensor() * scale, wqkv.device_mesh, wqkv.placements
        )
        opt.step()
        lr, decay = 0.01, opt.optimizers[0].param_groups[0]["weight_decay"]
        update = before * (1 - lr * decay) - wqkv.full_tensor()
        rms = update.view(heads, head_dim, -1).pow(2).mean((1, 2)).sqrt() / lr
        # match_rms_adamw scales each head's orthogonal update to about 0.2
        assert rms.max() / rms.min() < 1.1 and 0.15 < rms.mean() < 0.25, rms
    finally:
        dist.destroy_process_group()


def test_muon_state_survives_a_save_and_a_resume_on_two_ranks(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    procs = [ctx.Process(target=_save_resume_main, args=(r, tmp_path)) for r in (0, 1)]
    for p in procs:
        p.start()
    try:
        for p in procs:
            p.join(300)
        assert [p.exitcode for p in procs] == [0, 0]  # None: a rank hung
    finally:
        for p in procs:
            p.kill()


def test_a_diloco_inner_loop_steps_muon_and_syncs(tmp_path):
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1)
    server = None
    try:
        config = _config("--optimizer=muon")
        global_model = _llama(config, sharded=False)
        start = {n: p.detach().clone() for n, p in global_model.named_parameters()}
        outer = optim.SGD(global_model.parameters(), lr=0.7, momentum=0.9, nesterov=True)
        server = AsyncDiLoCoServer(global_model, outer, port=0)
        island = _llama(config, sharded=True)
        inner = config.optim.optimizer.build(model_parts=[island])
        # replica_pg as the fault-tolerant trainer passes it, at one rank too; the fp32
        # wire, so the island holds the server's model to the bit. Two syncs: Muon steps
        # on the weights the first one wrote, which it refuses if their storage moved.
        with AsyncDiLoCo(
            server.address(), island, inner, sync_every=2,
            replica_pg=dist.group.WORLD, wire_bf16=False,
        ):  # fmt: skip
            for step in range(4):
                _grads(island, seed=step)
                inner.step()
                inner.zero_grad()
        # The server applied the island's Muon pseudo-gradient, and the island took the
        # new global model.
        moved = [n for n, p in global_model.named_parameters() if not torch.equal(p, start[n])]
        assert "layers.0.attention.wo.weight" in moved and "tok_embeddings.weight" in moved
        for name, p in island.named_parameters():
            torch.testing.assert_close(p.full_tensor(), global_model.state_dict()[name])
    finally:
        if server is not None:
            server.shutdown()
        dist.destroy_process_group()
