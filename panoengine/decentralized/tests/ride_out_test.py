# Copyright (c) Panocular AI.
#
# Riding out stalls: pushes weighted by the tokens behind them, the adaptive
# grace window (per fragment, never waiting for a worker that left), and
# training on below min_replicas for a set time. Outer SGD lr=1 on a model that
# starts at zero, so every server value below is exact in fp32.

import threading
import time
import urllib.request

import pytest
import torch
from torch import optim

from panoengine.decentralized.async_diloco import (
    AsyncDiLoCo,
    AsyncDiLoCoServer,
    _GraceBatch,
)
from panoengine.decentralized.parameter_server import HeLoCoRLClient, param_metadata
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


def _hit(server, path: str, worker_id: str) -> None:
    base = server.address().rsplit("/", 1)[0]
    with urllib.request.urlopen(f"{base}{path}?worker_id={worker_id}", timeout=5):
        pass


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


# --------------------------------------------------------------------------- #
# The adaptive grace window                                                    #
# --------------------------------------------------------------------------- #


def _batch(opened: float, *workers: str) -> _GraceBatch:
    return _GraceBatch(
        grads_list=[], speeds=[], pushes=[(w, 1) for w in workers], opened=opened
    )


@pytest.mark.parametrize(
    "last, gap, finished, expected",
    [
        (-0.7, 1.0, False, 0.5),  # due in 0.3 s: that, plus a tenth of 2 s
        (2.5, 3.0, False, 0.0),  # due in 5.5 s, past the 2 s window: no wait
        (-1.5, 1.0, False, 0.2),  # 0.5 s late, within its gap: the shortest wait
        (-3.5, 1.0, False, 0.0),  # late by more than its gap: not waited for
        (-0.7, None, False, 2.0),  # pushed once only, gap unknown: the whole window
        (-0.7, 1.0, True, 0.0),  # finished: never waited for
    ],
)
def test_the_grace_window_follows_the_missing_workers_own_gap(last, gap, finished, expected):
    """The batch was opened by ``w1`` at t=10; ``w2`` last pushed this fragment
    at 10+``last`` after a gap of ``gap``, so it is due at 10+last+gap."""
    model = _model()
    server = AsyncDiLoCoServer(
        model, optim.SGD(model.parameters(), lr=1.0), port=0, grace_period=2.0
    )
    try:
        server._arrivals = {("w1", 0): (10.0, 1.0), ("w2", 0): (10.0 + last, gap)}
        if finished:
            server._finished.add("w2")
        with server._lock:
            assert server._grace_wait_locked(_batch(10.0, "w1"), 0) == pytest.approx(expected)
    finally:
        server.shutdown()


def test_the_grace_window_is_fixed_while_no_worker_is_known_by_name():
    """Older workers send no id: the server cannot tell who is missing."""
    model = _model()
    server = AsyncDiLoCoServer(
        model, optim.SGD(model.parameters(), lr=1.0), port=0, grace_period=2.0
    )
    try:
        with server._lock:
            assert server._grace_wait_locked(_batch(10.0), 0) == 2.0
    finally:
        server.shutdown()


def _fragment_clients(server, n: int, **kwargs) -> list:
    names, shapes, dtypes = param_metadata(_model())
    clients = [
        HeLoCoRLClient(server.address(), names, shapes, dtypes, num_fragments=2,
                       wire_bf16=False, **kwargs)
        for _ in range(n)
    ]
    for c in clients:
        _hit(server, "/heartbeat", c._worker_id)
        c.pull()
    return clients


def _push_all(clients, fragment: int, offset: float = 0.05) -> list:
    """Each client pushes ``fragment`` (moved by -1), ``offset`` s apart."""
    out = [None] * len(clients)

    def push(i, c):
        local = {n: c._global_params[n] - 1.0 for n in c.frag_names(fragment)}
        c.push(local, fragment=fragment)
        out[i] = c.revision

    threads = [threading.Thread(target=push, args=(i, c)) for i, c in enumerate(clients)]
    for t in threads:
        t.start()
        time.sleep(offset)
    for t in threads:
        t.join(timeout=30)
    return out


@pytest.mark.parametrize("fragment", [0, 1])
def test_fragment_pushes_batch_and_close_once_every_worker_pushed(fragment):
    """Grace batching with fragments: both workers' pushes of one fragment are
    one batch (the same revision back), and the batch closes as soon as the
    second arrives, far inside the 5 s window."""
    model = _model()
    server = AsyncDiLoCoServer(
        model, optim.SGD(model.parameters(), lr=1.0), port=0,
        num_fragments=2, grace_period=5.0,
    )
    try:
        clients = _fragment_clients(server, 2)
        started = time.monotonic()
        revisions = _push_all(clients, fragment)
        assert time.monotonic() - started < 2.0
        assert revisions == [2, 2]
        names = clients[0].frag_names(fragment)
        assert _value(server, clients[0], fragment) == -2.0
        assert all(
            float(server._params_by_name[n].detach().abs().max()) == 0.0
            for n in server._param_names if n not in names
        )
    finally:
        server.shutdown()


def test_a_grace_batch_stops_waiting_for_a_worker_that_leaves():
    """The second worker has not pushed yet, so the batch would wait the whole
    10 s for it; it finishes mid-wait and the batch closes at once."""
    model = _model()
    server = AsyncDiLoCoServer(
        model, optim.SGD(model.parameters(), lr=1.0), port=0,
        num_fragments=2, grace_period=10.0,
    )
    try:
        first, second = _fragment_clients(server, 2)
        threading.Timer(0.3, _hit, (server, "/done", second._worker_id)).start()
        started = time.monotonic()
        assert _push_all([first], 0) == [1]
        assert time.monotonic() - started < 3.0
    finally:
        server.shutdown()


def test_int8_fragment_pushes_go_through_a_grace_batch():
    """A grace batch reads a push whole: an int8 fragment push carries one
    scale per parameter of its fragment, not of the model."""
    model = _model()
    server = AsyncDiLoCoServer(
        model, optim.SGD(model.parameters(), lr=1.0), port=0,
        num_fragments=2, grace_period=0.5, should_quantize=True,
    )
    try:
        (client,) = _fragment_clients(server, 1, should_quantize=True)
        assert _push_all([client], 1) == [1]
        assert _value(server, client, 1) == pytest.approx(-1.0)
    finally:
        server.shutdown()


# --------------------------------------------------------------------------- #
# Training on below min_replicas                                               #
# --------------------------------------------------------------------------- #


def _below_min_worker(server, counts, **kwargs) -> AsyncDiLoCo:
    """A worker needing 2 whose cohort probes answer ``counts`` in turn (the
    first one at startup); -1 is a probe that failed."""
    model = _model()
    worker = AsyncDiLoCo(
        server.address(), model, optim.SGD(model.parameters(), lr=1.0),
        sync_every=1, wire_bf16=False, min_replicas=2, **kwargs,
    )
    answers = iter(counts)
    worker._cohort_count = lambda: next(answers)
    return worker.__enter__()


@pytest.mark.parametrize("from_env", [False, True])
def test_training_goes_on_below_min_replicas_for_the_set_time(from_env, monkeypatch):
    server = _server()
    if from_env:
        monkeypatch.setenv("PF_TRAIN_BELOW_MIN_S", "60")
    kwargs = {} if from_env else {"train_below_min_s": 60.0}
    worker = _below_min_worker(server, [2, 1, 1, -1, 1], **kwargs)
    try:
        started = time.monotonic()
        for _ in range(4):
            _train(worker, 1.0)
        assert time.monotonic() - started < 5.0  # no boundary waited
        assert server.status()["applied_pushes"] == 4
    finally:
        _leave(worker)
        server.shutdown()


def test_a_worker_coming_back_ends_the_count():
    """Below at one boundary, back at the next: the next drop counts afresh."""
    server = _server()
    worker = _below_min_worker(server, [2, 1, 2, 1], train_below_min_s=0.3)
    try:
        _train(worker, 1.0)  # below: the count starts
        time.sleep(0.4)
        _train(worker, 1.0)  # back
        _train(worker, 1.0)  # below again, the count starts over
        assert server.status()["applied_pushes"] == 3
    finally:
        _leave(worker)
        server.shutdown()


def test_training_stops_with_the_reason_once_the_set_time_is_over():
    server = _server()
    worker = _below_min_worker(server, [2, 1, 1], train_below_min_s=0.3)
    try:
        _train(worker, 1.0)
        time.sleep(0.4)
        with pytest.raises(TimeoutError, match="did not come back.*train_below_min_s"):
            _train(worker, 1.0)
        assert server.status()["applied_pushes"] == 1
    finally:
        server.shutdown()
