"""The held-out loss (panoengine.train.held_out): the global model swapped in for the
pass, on a tiny model, and the one number a pass logs."""

import json
import logging
from types import SimpleNamespace
from unittest.mock import create_autospec

import pytest
import torch
from torch import nn
from torchft.local_sgd import DiLoCo
from torchft.manager import Manager
from torchft.work import _DummyWork

from panoengine.decentralized.async_diloco import AsyncDiLoCo, AsyncDiLoCoServer
from panoengine.train.held_out import HeldOutValidator, global_model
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


def _assert_swapped(model, opt, global_values) -> None:
    own = _values(model)
    with global_model(opt):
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
        _assert_swapped(model, opt, global_values)


def test_heloco_scores_the_model_the_island_last_pulled():
    server_model = _model()
    server = AsyncDiLoCoServer(server_model, torch.optim.SGD(server_model.parameters(), lr=0.7), port=0)
    try:
        model = _model()
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        with AsyncDiLoCo(server.address(), model, opt, sync_every=100):
            pulled = _values(model)
            _step(model, opt)  # local training, no sync yet
            _assert_swapped(model, opt, pulled)
    finally:
        server.shutdown()


def test_a_run_that_does_not_synchronize_scores_its_model_as_it_is():
    model = _model()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    _step(model, opt)
    _assert_swapped(model, opt, _values(model))


def _validator(*, pp: bool, metric: str = "held_out_loss_global"):
    processor = SimpleNamespace(loggers=[StdoutJsonLogger(StdoutJsonLogger.Config())])
    return HeldOutValidator(
        HeldOutValidator.Config(freq=10, metric=metric),
        parallelism=SimpleNamespace(num_pp_microbatches=4),
        parallelism_context=SimpleNamespace(pp_enabled=pp),
        dp_world_size=8, dp_rank=3, tokenizer=None, loss_fn=None,
        metrics_processor=processor, seq_len=2048, num_tokens_per_microbatch=8 * 2048,
    )


@pytest.mark.parametrize("pp, steps", [(False, 128), (True, 32)])
def test_every_rank_reads_the_same_tokens_once(pp, steps):
    """2^18 tokens one sequence at a time, whatever the run's own microbatch: the whole
    set on every rank, and a shorter set read once rather than again."""
    v = _validator(pp=pp)
    assert (v.dp_world_size, v.dp_rank, v.num_tokens_per_microbatch) == (1, 0, 2048)
    assert v.config.steps == steps
    assert v.dl_config.repeat is False


def test_a_score_lands_every_freq_steps_and_not_at_step_one():
    v = _validator(pp=False)
    assert [s for s in range(1, 31) if v.should_validate(s)] == [10, 20, 30]


def test_a_pass_logs_one_pfmetrics_number_under_its_models_name(caplog):
    v = _validator(pp=False)
    with caplog.at_level(logging.INFO):
        v.metrics_processor.reset()
        v.metrics_processor.ntokens_since_last_log += 100
        v.metrics_processor.log_validation(loss=2.5, step=20, extra_metrics={"x": 1.0})
    line = next(r.getMessage() for r in caplog.records if "PFMETRICS" in r.getMessage())
    assert json.loads(line.split("PFMETRICS ", 1)[1]) == {"held_out_loss_global": 2.5, "step": 20}
