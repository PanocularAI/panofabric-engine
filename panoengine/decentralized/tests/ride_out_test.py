# Copyright (c) Panocular AI.
#
# Riding out stalls: pushes weighted by the tokens behind them. Outer SGD lr=1
# on a model that starts at zero, so every server value below is exact in fp32.

import torch
from torch import optim

from panoengine.decentralized.async_diloco import AsyncDiLoCo
from panoengine.decentralized.tests.rejoin_test import _model, _server, _value


def _worker(server, **kwargs) -> AsyncDiLoCo:
    """A worker in its context (initial pull done) whose every step is a window."""
    model = _model()
    worker = AsyncDiLoCo(
        server.address(), model, optim.SGD(model.parameters(), lr=1.0),
        sync_every=1, wire_bf16=False, **kwargs,
    )
    return worker.__enter__()


def _train(worker: AsyncDiLoCo, v: float) -> None:
    """One window that moves every parameter by -v: the push is v, weighted."""
    opt = worker._inner_optimizer
    opt.zero_grad()
    for p in worker._model.parameters():
        p.grad = torch.full_like(p, v)
    opt.step()


def _leave(*workers: AsyncDiLoCo) -> None:
    for w in workers:
        w.__exit__(None, None, None)


# --------------------------------------------------------------------------- #
# Weighting by tokens                                                          #
# --------------------------------------------------------------------------- #


def test_pushes_are_weighted_by_their_tokens_against_the_mean():
    """A trains 3 tokens a window, B 1. A worker weighs a push by its tokens
    over the mean in its last reply (none yet: 1), so once both counts are in
    (mean 2) A's windows count 1.5 and B's 0.5: A's count three times B's."""
    server = _server()
    a, b = _worker(server, tokens_per_step=3), _worker(server, tokens_per_step=1)
    try:
        seen = []
        for w in (a, b, a, b, a):
            _train(w, 1.0)
            seen.append(_value(server))
        # a: no mean yet -> 1; b: none in its reply yet -> 1; a: mean of {3} -> 1;
        # b: mean of {3, 1} = 2 -> 0.5; a: 3 / 2 -> 1.5.
        assert seen == [-1.0, -2.0, -3.0, -3.5, -5.0]
    finally:
        _leave(a, b)
        server.shutdown()


def test_a_worker_without_a_count_weighs_one_and_stays_out_of_the_mean():
    """An older worker says no tokens: its pushes weigh 1, and the mean is the
    newer worker's alone, so that one weighs 1 too."""
    server = _server()
    new, old = _worker(server, tokens_per_step=3), _worker(server)
    try:
        for w in (new, old, new, old):
            _train(w, 1.0)
        assert _value(server) == -4.0
        assert old._reply["tokens_ref"] == 3.0
    finally:
        _leave(new, old)
        server.shutdown()


def test_a_server_that_gives_no_mean_gets_unweighted_pushes():
    """An older server sends no ``tokens_ref``: a newer worker weighs 1."""
    server = _server()
    real = server._handle_sync

    def older_server(*args, **kwargs):
        reply, flat = real(*args, **kwargs)
        reply.pop("tokens_ref", None)
        return reply, flat

    server._handle_sync = older_server
    a, b = _worker(server, tokens_per_step=3), _worker(server, tokens_per_step=1)
    try:
        for w in (a, b, a, b, a):
            _train(w, 1.0)
        assert _value(server) == -5.0
    finally:
        _leave(a, b)
        server.shutdown()


def test_weighted_pushes_a_restart_lost_land_once_with_their_weight(tmp_path):
    """A's windows after the save (weights 1 and 1.5) are lost by the restart
    and sent again as they were weighted, with the refused ones; B's refused
    window keeps its 0.5. Every window lands exactly once at its weight."""
    path = str(tmp_path / "s.pt")
    server = _server(path)
    a, b = _worker(server, tokens_per_step=3), _worker(server, tokens_per_step=1)
    try:
        _train(a, 1.0)  # weight 1 (no mean yet)
        _train(b, 3.0)  # weight 1 (none in b's reply yet); the mean is now 2
        server.save_checkpoint(path)
        _train(a, 9.0)  # weight 3/3: lost by the restart
        _train(a, 27.0)  # weight 3/2: lost by the restart
        server.shutdown()
        server = _server(path)
        for w in (a, b):
            w._server_address = server.address()
        _train(b, 81.0)  # 81 x 0.5, refused, then sent again as one push
        _train(a, 243.0)  # 243 x 1.5 + the 9 and 40.5 it lost
        assert _value(server) == -(1 + 3 + 9 + 27 * 1.5 + 81 * 0.5 + 243 * 1.5)
    finally:
        _leave(a, b)
        server.shutdown()
