# Copyright (c) Panocular AI.
#
# Many small fragments: a worker sends one every sync_every / num_fragments
# steps, in turn, each an equal share of a model of equal layers; it takes the
# merged fragment back fragment_sync_delay steps after the send, and weighs
# every fragment's push by its tokens. The restart oracles run with eight
# fragments in rejoin_test and sparse_push_test. Outer SGD lr=1 on a model that
# starts at zero, so every server value below is exact.

import json
import logging

import pytest
import torch
from torch import nn, optim

from panoengine.decentralized.async_diloco import (
    AsyncDiLoCo,
    AsyncDiLoCoServer,
    _fragment_sync_delay,
)
from panoengine.decentralized.tests.rejoin_test import _server, _value
from panoengine.decentralized.tests.ride_out_test import _leave, _train, _worker


def test_many_fragments_send_one_equal_share_every_window(caplog):
    """Eight fragments of a model of eight equal layers, sixteen steps a
    round: a send every two steps, the fragments in turn, each the same bytes."""
    layers = lambda: nn.Sequential(*[nn.Linear(64, 64, bias=False) for _ in range(8)])
    model = layers()
    server = AsyncDiLoCoServer(
        model, optim.SGD(model.parameters(), lr=1.0), port=0, num_fragments=8
    )
    local = layers()
    worker = AsyncDiLoCo(
        server.address(), local, optim.SGD(local.parameters(), lr=0.1),
        sync_every=16, num_fragments=8, wire_bf16=False,
    )
    sends, in_flight = [], None
    try:
        with caplog.at_level(logging.INFO, "panoengine.decentralized.async_diloco"):
            with worker:
                for step in range(1, 33):
                    _train(worker, 1.0)
                    if worker._inflight is not in_flight:
                        in_flight = worker._inflight
                        sends.append((step, in_flight.fragment))
    finally:
        server.shutdown()
    assert sends == [(2 * (k + 1), k % 8) for k in range(16)]
    rows = [
        json.loads(r.getMessage().split(" ", 1)[1])
        for r in caplog.records
        if r.getMessage().startswith("PFMETRICS")
    ]
    pushes = [r for r in rows if "comm/fragment" in r]
    assert len(pushes) == 16
    sizes = [r["comm/bytes_up"] for r in pushes]  # 16 KiB a layer, and its header
    assert min(sizes) > 64 * 64 * 4 and max(sizes) - min(sizes) < 8


@pytest.mark.parametrize("delay, back", [(0, 4), (1, 1), (3, 3), (4, 4)])
def test_a_fragment_comes_back_the_set_steps_after_its_send(delay, back):
    """Two fragments, eight steps a round: fragment 0 is sent at the fourth
    step and taken back ``delay`` steps later, or at the next send (0)."""
    server = _server(num_fragments=2)
    worker = _worker(server, sync_every=8, num_fragments=2, fragment_sync_delay=delay)
    try:
        for _ in range(4):
            _train(worker, 1.0)
        assert worker._inflight.fragment == 0
        steps = 0
        while worker._baseline_revision == 0:
            _train(worker, 1.0)
            steps += 1
        assert steps == back
    finally:
        _leave(worker)
        server.shutdown()


@pytest.mark.parametrize(
    "delay, num_fragments",
    [(5, 2), (-1, 2), (1.5, 2), (1, 1)],  # past the window, below 0, a fraction, one fragment
)
def test_a_delay_the_window_cannot_hold_is_refused(delay, num_fragments):
    with pytest.raises(ValueError, match="fragment_sync_delay"):
        _fragment_sync_delay(delay, 8, num_fragments)


def test_the_delay_is_read_from_the_environment(monkeypatch):
    monkeypatch.setenv("PF_FRAGMENT_SYNC_DELAY", "3")
    assert _fragment_sync_delay(None, 8, 2) == 3
    monkeypatch.setenv("PF_FRAGMENT_SYNC_DELAY", "soon")  # not a number: the default
    assert _fragment_sync_delay(None, 8, 2) == 0


def test_every_fragment_is_weighted_by_its_tokens():
    """ride_out_test's weighting with eight fragments: A trains 3 tokens a
    step and pushes 1, B trains 1 and pushes 4, fragment after fragment. Each
    one's first push weighs 1; A's second too (the mean holds only A's 3);
    from then on A's weigh 1.5 and B's 0.5."""
    server = _server(num_fragments=8)
    a = _worker(server, sync_every=8, num_fragments=8, tokens_per_step=3)
    b = _worker(server, sync_every=8, num_fragments=8, tokens_per_step=1)
    try:
        for f in range(8):
            for w, v in ((a, 1.0), (b, 4.0)):
                grads = torch.full((w._frag_numels[f],), v)
                w._push_roundtrip(0.0, grads, f, tokens=w._window_tokens())
        moved = [_value(server, a, f) for f in range(8)]
        assert moved == [-5.0, -3.0] + [-3.5] * 6
    finally:
        _leave(a, b)
        server.shutdown()


def test_a_window_shorter_than_the_delay_is_said_once(caplog):
    """The server's window advice (DyLU) can make a fragment's window shorter
    than the delay; the fragment then comes back at the next send. Said once."""
    server = _server(num_fragments=2)
    worker = _worker(server, sync_every=8, num_fragments=2, fragment_sync_delay=3)
    try:
        with caplog.at_level(logging.WARNING, "panoengine.decentralized.async_diloco"):
            worker._apply_dylu(6)  # a window of 3: still fits
            worker._apply_dylu(4)
            worker._apply_dylu(8)
            worker._apply_dylu(2)
        said = [r.getMessage() for r in caplog.records if "fragment_sync_delay" in r.getMessage()]
        assert len(said) == 1 and "2 steps per fragment" in said[0]
    finally:
        _leave(worker)
        server.shutdown()
