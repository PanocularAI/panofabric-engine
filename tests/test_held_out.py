"""The held-out loss (panoengine.train.held_out): the global model swapped in for the
pass, on a tiny model and on two ranks with sharded weights, the held-out set read once
and split across ranks, and the one number a pass logs."""

import contextlib
import dataclasses
import json
import logging
import socket
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import create_autospec

import pytest
import torch
from torch import nn
from torchft.local_sgd import DiLoCo
from torchft.manager import Manager
from torchft.work import _DummyWork

from torchtitan.components.data.types import TokenizedTrainingMicrobatch
from torchtitan.components.loss import IGNORE_INDEX

from panoengine.decentralized.async_diloco import AsyncDiLoCo, AsyncDiLoCoServer
from panoengine.train.held_out import (
    HeldOutValidator,
    _holds_global,
    _Sequences,
    _share,
    global_model,
)
from panoengine.train.metrics import StdoutJsonLogger


def _model() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 4))


def _step(model: nn.Module, opt: torch.optim.Optimizer) -> None:
    opt.zero_grad()
    model(torch.ones(2, 4)).pow(2).sum().backward()
    opt.step()


def _values(model: nn.Module) -> list[torch.Tensor]:
    return [p.detach().clone() for p in model.parameters()]


def _manager():
    manager = create_autospec(Manager)
    manager._use_async_quorum = False
    manager._rank0_synchronization_only = False
    manager.errored.return_value = None
    manager.should_commit.return_value = True
    manager.allreduce.side_effect = lambda t, should_quantize=False: _DummyWork(t)
    return manager


def _assert_swapped(model, sync, global_values) -> None:
    own = _values(model)
    with global_model(sync):
        for p, value in zip(model.parameters(), global_values):
            torch.testing.assert_close(p.detach(), value)
    for p, value in zip(model.parameters(), own):
        assert torch.equal(p.detach(), value)  # its own weights again, exactly


def test_diloco_scores_every_fragments_global_copy_then_trains_on_its_own():
    """Streaming DiLoCo, two fragments: past a sync, the island trains its own weights
    on, and the pass sees each fragment as it last synced."""
    model = _model()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    fragments = [model[0], model[2]]
    outer = [torch.optim.SGD(f.parameters(), lr=0.7) for f in fragments]
    manager = _manager()
    manager.current_step.return_value = 0
    with DiLoCo(manager, fragments, opt, outer, sync_every=4) as diloco:
        for _ in range(3):  # step 2 syncs fragment 0, step 3 trains on past it
            _step(model, opt)
        assert manager.should_commit.call_count == 1
        global_values = [
            f.original_parameters[name]
            for f in diloco._fragments
            for name, _ in f._model_fragment.named_parameters()
        ]
        assert any(not torch.equal(p.detach(), g) for p, g in zip(model.parameters(), global_values))
        _assert_swapped(model, diloco, global_values)


def test_heloco_scores_the_model_the_island_last_pulled():
    server_model = _model()
    server = AsyncDiLoCoServer(server_model, torch.optim.SGD(server_model.parameters(), lr=0.7), port=0)
    try:
        model = _model()
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        with AsyncDiLoCo(server.address(), model, opt, sync_every=100) as client:
            pulled = _values(model)
            assert _holds_global(client)  # just adopted: nothing to swap in
            _step(model, opt)  # local training, no sync yet
            assert not _holds_global(client)
            _assert_swapped(model, client, pulled)
    finally:
        server.shutdown()


def test_a_run_that_does_not_synchronize_scores_its_model_as_it_is():
    model = _model()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    _step(model, opt)
    _assert_swapped(model, None, _values(model))


def _sequence(i: int, tokens: int = 4) -> TokenizedTrainingMicrobatch:
    """One held-out sequence, its tokens all ``i``."""
    ids = torch.full((1, tokens), i)
    return TokenizedTrainingMicrobatch(
        input=ids, labels=ids.clone(), positions=torch.arange(tokens)[None],
        padding_mask=torch.zeros(1, tokens, dtype=torch.bool),
        loss_token_counts=torch.tensor([tokens]), routing_token_counts=torch.tensor([tokens]),
    )


@dataclasses.dataclass
class _Loader:
    """A held-out set of ``n`` sequences, standing in for a loader config."""

    n: int
    repeat: bool = True
    max_num_documents: int | None = 4
    builds: int = 0

    def build(self, **kwargs):
        assert (kwargs["dp_world_size"], kwargs["dp_rank"]) == (1, 0)  # all of it, everywhere
        assert kwargs["num_tokens_per_microbatch"] == kwargs["max_context_length"]
        self.builds += 1
        return _Sequences(_sequence(i) for i in range(self.n))


def _context(pp: bool = False, dp: int = 1, rank: int = 0):
    mesh = SimpleNamespace(size=lambda: dp, get_local_rank=lambda: rank)
    return SimpleNamespace(
        pp_enabled=pp, dp_enabled=dp > 1, get_mesh=lambda name: mesh,
        get_optional_mesh=lambda name: None, activate_spmd=contextlib.nullcontext,
    )


def _validator(*, pp: bool = False, dp: int = 1, rank: int = 0, n: int = 1000,
               semi_sync: str | None = "diloco", seq_len: int = 2048):
    processor = SimpleNamespace(loggers=[StdoutJsonLogger(StdoutJsonLogger.Config())])
    return HeldOutValidator(
        HeldOutValidator.Config(freq=10, semi_sync=semi_sync, dataloader=_Loader(n)),
        parallelism=SimpleNamespace(num_pp_microbatches=4),
        parallelism_context=_context(pp, dp, rank),
        dp_world_size=8, dp_rank=3, tokenizer=None, loss_fn=None,
        metrics_processor=processor, seq_len=seq_len, num_tokens_per_microbatch=8 * seq_len,
    )


def _scored(batch) -> list[int]:
    """The sequences a share scores, by index; blanks score nothing."""
    return [int(s.input[0, 0]) for s in batch if int(s.loss_token_counts.sum())]


def test_the_held_out_set_is_read_once_at_start_whatever_the_runs_batch():
    """2^18 tokens one sequence at a time, whatever the run's own microbatch, read
    when the trainer is built; a pass reads them from memory."""
    v = _validator()
    assert (v.dp_world_size, v.dp_rank, v.num_tokens_per_microbatch) == (1, 0, 2048)
    assert _scored(v.dl_config.build()) == list(range(128))
    assert v.dl_config.build() == v.dl_config.build()  # every pass, the same sequences
    assert v.config.steps == -1  # the parent's pass reads the share to its end


@pytest.mark.parametrize("n, dp, pp", [(128, 1, False), (128, 8, False), (10, 3, False),
                                       (10, 2, True), (1, 4, True)])
def test_each_rank_scores_its_share_and_every_sequence_once(n, dp, pp):
    shares = [_validator(n=n, dp=dp, rank=r, pp=pp).dl_config.build() for r in range(dp)]
    assert sorted(i for share in shares for i in _scored(share)) == list(range(n))
    group = 4 if pp else 1
    assert len({len(share) for share in shares}) == 1  # the same steps on every rank
    assert len(shares[0]) % group == 0


def test_a_blank_scores_nothing():
    blank = _share([_sequence(7)], 2, 1, 1)[0]
    assert (blank.labels == IGNORE_INDEX).all() and int(blank.loss_token_counts.sum()) == 0


def test_a_held_out_set_without_a_full_sequence_stops_the_run_at_start():
    with pytest.raises(ValueError, match="holds no full sequence of 2048 tokens"):
        _validator(n=0)


class _Missing(_Loader):
    def build(self, **kwargs):
        raise FileNotFoundError("/data/val")


def test_a_held_out_set_that_cannot_be_read_stops_the_run_at_start():
    with pytest.raises(FileNotFoundError, match="/data/val"):
        HeldOutValidator(
            HeldOutValidator.Config(freq=10, dataloader=_Missing(1)),
            parallelism=SimpleNamespace(num_pp_microbatches=1), parallelism_context=_context(),
            dp_world_size=1, dp_rank=0, tokenizer=None, loss_fn=None,
            metrics_processor=SimpleNamespace(loggers=[]), seq_len=8,
            num_tokens_per_microbatch=8,
        )


class _Broken(nn.Linear):
    def preprocess_inputs(self, *args, **kwargs):
        raise RuntimeError("out of memory")


@pytest.fixture
def _on_cpu(monkeypatch):
    from torchtitan.tools import utils

    monkeypatch.setattr(utils, "device_type", "cpu")


def test_a_score_that_fails_is_skipped_and_training_goes_on(caplog, _on_cpu):
    v = _validator(semi_sync=None)
    model = _Broken(4, 4)
    own = _values(model)
    with caplog.at_level(logging.ERROR):
        v.validate([model], step=20)  # does not raise
    assert "the held-out score at step 20 failed; training goes on" in caplog.text
    assert "out of memory" in caplog.text
    assert model.training and all(torch.equal(a, b) for a, b in zip(_values(model), own))


@pytest.mark.parametrize("method, hook", [("diloco", None), ("heloco", None), ("heloco", "diloco")])
def test_a_synchronizing_run_without_its_global_model_stops_at_start(method, hook):
    """Scoring the island's own weights as the global model would mislead."""
    v = _validator(semi_sync=method)
    model = _model()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    if hook == "diloco":
        DiLoCo(_manager(), [model], opt, [torch.optim.SGD(model.parameters(), lr=0.7)],
               sync_every=4).__enter__()
    with pytest.raises(RuntimeError, match=f"held-out loss of a {method} run"):
        v.find_global_model(opt)


def test_local_sgd_and_a_run_without_sync_score_the_model_as_it_is():
    for method in ("local_sgd", None):
        v = _validator(semi_sync=method)
        v.find_global_model(torch.optim.SGD(_model().parameters(), lr=0.1))
        assert v._sync is None


def test_a_run_without_decentralized_sync_needs_no_torchft():
    """The trainer's config, and so an export, imports the sync classes only when the
    run synchronizes: here torchft is not installed."""
    code = "import sys; sys.modules['torchft'] = None; import panoengine.train.config"
    subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)


def test_a_score_lands_every_freq_steps_and_not_at_step_one():
    v = _validator()
    assert [s for s in range(1, 31) if v.should_validate(s)] == [10, 20, 30]


@pytest.mark.parametrize("semi_sync, metric", [("diloco", "held_out_loss_global"),
                                               (None, "held_out_loss")])
def test_a_pass_logs_one_pfmetrics_number_under_its_models_name(caplog, semi_sync, metric):
    v = _validator(semi_sync=semi_sync)
    with caplog.at_level(logging.INFO):
        v.metrics_processor.reset()
        v.metrics_processor.ntokens_since_last_log += 100
        v.metrics_processor.log_validation(loss=2.5, step=20, extra_metrics={"x": 1.0})
    line = next(r.getMessage() for r in caplog.records if "PFMETRICS" in r.getMessage())
    assert json.loads(line.split("PFMETRICS ", 1)[1]) == {metric: 2.5, "step": 20}


# Two gloo CPU ranks, every parameter a DTensor sharded over both: the multi-rank paths
# (sharded swaps, the lead's broadcast, the score added up over the ranks). The harness
# is the decentralized tests' own.
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

from panoengine.decentralized.tests.async_diloco_test import (
    _drive_windows,
    _init_replica_dist,
    _replica_base_model,
    _shard_params_,
)


def _spawn(fn, *args) -> None:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    torch.multiprocessing.spawn(fn, args=(port, *args), nprocs=2, join=True)


def _locals(model: nn.Module) -> list[torch.Tensor]:
    return [p.to_local().clone() for p in model.parameters()]


def _assert_sharded_swap(model, sync, global_values) -> None:
    own = _locals(model)
    with global_model(sync):
        for p, value in zip(model.parameters(), global_values):
            assert torch.equal(p.to_local(), value)
    assert all(torch.equal(a, b) for a, b in zip(_locals(model), own))


def _diloco_child(rank: int, port: int) -> None:
    _init_replica_dist(rank, port)
    try:
        model = _model()
        _shard_params_(model)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        fragments = [model[0], model[2]]
        outer = [torch.optim.SGD(f.parameters(), lr=0.7) for f in fragments]
        manager = _manager()
        manager.current_step.return_value = 0
        with DiLoCo(manager, fragments, opt, outer, sync_every=4) as diloco:
            _drive_windows(model, opt, windows=1, sync_every=3)  # fragment 0 syncs at 2
            assert manager.should_commit.call_count == 1
            global_values = [
                f.original_parameters[name]
                for f in diloco._fragments
                for name, _ in f._model_fragment.named_parameters()
            ]
            assert any(not torch.equal(a, b) for a, b in zip(_locals(model), global_values))
            _assert_sharded_swap(model, diloco, global_values)
    finally:
        dist.destroy_process_group()


def test_diloco_swaps_each_ranks_shard_of_the_global_model():
    _spawn(_diloco_child)


def _heloco_child(rank: int, port: int, address: str) -> None:
    _init_replica_dist(rank, port)
    try:
        model = _replica_base_model()  # 5 rows over 2 ranks: uneven shards
        _shard_params_(model)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        with AsyncDiLoCo(address, model, opt, sync_every=100, replica_pg=dist.group.WORLD) as client:
            pulled = _locals(model)
            assert _holds_global(client)  # just adopted: no broadcast needed
            _drive_windows(model, opt, windows=1, sync_every=1)  # a local step
            assert not _holds_global(client)
            _assert_sharded_swap(model, client, pulled)  # the lead's copy, broadcast
    finally:
        dist.destroy_process_group()


def test_heloco_broadcasts_the_leads_global_model_to_every_ranks_shard():
    server_model = _replica_base_model()
    server = AsyncDiLoCoServer(
        server_model, torch.optim.SGD(server_model.parameters(), lr=0.5), port=0
    )
    try:
        _spawn(_heloco_child, server.address())
    finally:
        server.shutdown()


class _Tiny(nn.Module):
    """A language model small enough to score on a CPU."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.embed, self.out = nn.Embedding(1024, 8), nn.Linear(8, 1024)

    def preprocess_inputs(self, input_dict, **kwargs):
        return input_dict["input"], input_dict["labels"], {}, None

    def forward(self, inputs):
        return self.out(self.embed(inputs))


def _summed_loss(predictions, labels):
    loss = nn.functional.cross_entropy(
        predictions.flatten(0, 1), labels.flatten(), reduction="sum", ignore_index=IGNORE_INDEX
    )
    return loss, {}


def _score(context, rank: int = 0) -> float:
    logged: list[dict] = []
    validator = HeldOutValidator(
        HeldOutValidator.Config(freq=10, dataloader=_Loader(5)),
        parallelism=SimpleNamespace(num_pp_microbatches=1), parallelism_context=context,
        dp_world_size=2, dp_rank=rank, tokenizer=None, loss_fn=_summed_loss,
        metrics_processor=SimpleNamespace(
            loggers=[SimpleNamespace(log=lambda metrics, step: logged.append(metrics))]
        ),
        seq_len=4, num_tokens_per_microbatch=8,
    )
    validator.validate([_Tiny()], step=10)
    (metrics,) = logged
    return metrics["held_out_loss"]


def _split_score_child(rank: int, port: int) -> None:
    from torchtitan.tools import utils

    utils.device_type = "cpu"
    _init_replica_dist(rank, port)
    try:
        mesh = init_device_mesh("cpu", (2,))
        two = SimpleNamespace(
            pp_enabled=False, dp_enabled=True, get_mesh=lambda name: mesh,
            get_optional_mesh=lambda name: mesh, activate_spmd=contextlib.nullcontext,
        )
        # 5 sequences: 3 on rank 0, 2 and a blank on rank 1, one sum over both.
        torch.testing.assert_close(_score(two, rank), _score(_context()))
    finally:
        dist.destroy_process_group()


def test_two_ranks_split_the_sequences_and_score_what_one_rank_scores():
    _spawn(_split_score_child)
