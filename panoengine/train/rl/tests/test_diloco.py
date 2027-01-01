# Copyright (c) Panocular AI.
#
# DiLoCoRLReplica / DiLoCoManagerTrainer: the pieces that don't need a real
# torchft Manager or Lighthouse to exercise.

import asyncio
import inspect
from types import SimpleNamespace

import torch
from torch import nn

from panoengine.train.rl import actors
from panoengine.train.rl.actors import DiLoCoManagerTrainer
from panoengine.train.rl.replicas import DiLoCoRLReplica


def _ep(fn):
    """A Monarch-endpoint stand-in: exposes .call(...)."""
    return SimpleNamespace(call=fn)


def test_window_sync_reports_manager_step_info():
    replica = object.__new__(DiLoCoRLReplica)
    replica._get_rank_0_value = lambda x: x

    async def diloco_step_info():
        return {"current_step": 3, "num_participants": 2}

    replica.trainer = SimpleNamespace(
        all_ranks=SimpleNamespace(diloco_step_info=_ep(diloco_step_info))
    )

    detail = asyncio.run(replica._window_sync(t0=0.0))
    assert detail == "diloco_step=3 participants=2"


def test_close_swallows_diloco_teardown_errors(monkeypatch):
    """A failed torchft Manager shutdown must not prevent the base RLTrainer
    cleanup (actor/mesh teardown) from running."""
    from panoengine.train.rl.controller import RLTrainer

    base_close_called = []

    async def fake_base_close(self):
        base_close_called.append(True)

    monkeypatch.setattr(RLTrainer, "close", fake_base_close)

    replica = object.__new__(DiLoCoRLReplica)
    replica.config = SimpleNamespace(replica_id=0)

    async def close_diloco():
        raise RuntimeError("manager shutdown failed")

    replica.trainer = SimpleNamespace(
        all_ranks=SimpleNamespace(close_diloco=_ep(close_diloco))
    )

    asyncio.run(replica.close())
    assert base_close_called == [True]


def test_diloco_state_dict_round_trip():
    """The Manager's recovery path (a replica that falls behind after a
    failed all-reduce) restores exactly the model + inner-optimizer state
    _diloco_state_dict captured -- not a full trainer checkpoint."""
    actor = object.__new__(DiLoCoManagerTrainer)
    model = nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    actor.engine = SimpleNamespace(
        model_parts=[model],
        optim=SimpleNamespace(optimizers=SimpleNamespace(optimizers=[optimizer])),
    )

    # Take a step so the optimizer has real momentum state to round-trip.
    actor.model(torch.randn(1, 2)).sum().backward()
    optimizer.step()
    snapshot = actor._diloco_state_dict()
    assert set(snapshot) == {"model", "inner_optim"}

    # Diverge, then restore from the snapshot.
    with torch.no_grad():
        actor.model.weight.fill_(0.0)
    actor._diloco_load_state_dict(snapshot)

    assert torch.equal(actor.model.state_dict()["weight"], snapshot["model"]["weight"])
    assert optimizer.state_dict()["state"][0]["momentum_buffer"] is not None


def test_replica_passes_max_retries_to_its_trainer(monkeypatch):
    from panoengine.train.rl.controller import RLTrainer

    async def fake_base_setup(self):
        pass

    monkeypatch.setattr(RLTrainer, "setup_async", fake_base_setup)
    sent = {}

    async def setup_diloco(**kwargs):
        sent.update(kwargs)

    replica = object.__new__(DiLoCoRLReplica)
    replica.config = SimpleNamespace(
        lighthouse_address="hub:29510", replica_id=1, num_replicas=2, sync_every=4,
        outer_lr=0.7, outer_momentum=0.9, max_retries=3,
    )
    replica.trainer = SimpleNamespace(all_ranks=SimpleNamespace(setup_diloco=_ep(setup_diloco)))

    asyncio.run(replica.setup_async())
    assert sent["max_retries"] == 3


def test_setup_diloco_hands_max_retries_to_the_manager(monkeypatch):
    """torchft's Manager raises once that many syncs fail in a row; unset, it
    retries forever and replicas that never sync train on regardless."""
    built = {}

    def manager(**kwargs):
        built.update(kwargs)
        return SimpleNamespace()

    monkeypatch.setattr(actors, "Manager", manager)
    monkeypatch.setattr(actors, "DiLoCo", lambda *a, **kw: SimpleNamespace(__enter__=lambda: None))
    monkeypatch.setattr(actors, "ProcessGroupGloo", lambda **kw: None)
    monkeypatch.setattr(actors, "HTTPTransport", lambda **kw: None)
    monkeypatch.setattr(actors.dist, "TCPStore", lambda **kw: SimpleNamespace(port=1))
    actor = object.__new__(DiLoCoManagerTrainer)
    model = nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    actor.engine = SimpleNamespace(
        model_parts=[model],
        optim=SimpleNamespace(optimizers=SimpleNamespace(optimizers=[optimizer])),
        device=torch.device("cpu"),
    )

    setup = inspect.unwrap(DiLoCoManagerTrainer.__dict__["setup_diloco"]._method)
    asyncio.run(
        setup(actor, lighthouse_address="hub:29510", replica_id=0, num_replicas=2,
              sync_every=4, max_retries=3)
    )
    assert built["max_retries"] == 3
