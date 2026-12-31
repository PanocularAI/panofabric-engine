# Copyright (c) Panocular AI
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""The staged exchange: one parameter-server push/pull split over several
connections must move exactly the bytes one connection moves."""

import copy
import urllib.error
import urllib.request
from unittest.mock import patch

import pytest
import torch
from torch import nn, optim

from panoengine.decentralized.async_diloco import (
    AsyncDiLoCo,
    AsyncDiLoCoServer,
    hub_connections,
)


def _model() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 64))


def _exchange(connections: int, wire_bf16: bool):
    """Initial pull, one push/pull, and what the server holds after."""
    model = _model()
    server = AsyncDiLoCoServer(model, optim.SGD(model.parameters(), lr=0.1), port=0)
    try:
        worker = copy.deepcopy(model)
        numel = sum(p.numel() for p in worker.parameters())
        with AsyncDiLoCo(
            server.address(), worker, optim.SGD(worker.parameters(), lr=0.1),
            sync_every=1, connections=connections, wire_bf16=wire_bf16,
        ) as ad:
            flat, _, revision, applied = ad._session_roundtrip(
                1.0, 1.0, torch.linspace(-1.0, 1.0, numel)
            )
        held = {k: v.clone() for k, v in model.state_dict().items()}
        return flat, revision, applied, held, len(server._uploads) + len(server._replies)
    finally:
        server.shutdown()


@pytest.mark.parametrize("wire_bf16", [False, True])
def test_staged_exchange_is_bitwise_identical_to_one_connection(wire_bf16):
    one = _exchange(1, wire_bf16)
    eight = _exchange(8, wire_bf16)
    assert torch.equal(one[0], eight[0])
    assert one[1:3] == eight[1:3] == (1, True)
    assert all(torch.equal(one[3][k], eight[3][k]) for k in one[3])
    assert eight[4] == 0, "a finished exchange leaves nothing staged on the server"


def test_busy_server_keeps_the_staged_body_for_the_retry():
    model = _model()
    server = AsyncDiLoCoServer(model, optim.SGD(model.parameters(), lr=0.1), port=0)
    real_urlopen = urllib.request.urlopen
    methods: list[str] = []

    def busy_once(request, *args, **kwargs):
        method = request.get_method() if isinstance(request, urllib.request.Request) else "GET"
        methods.append(method)
        if method == "POST" and methods.count("POST") == 1:
            raise urllib.error.HTTPError(
                server.address(), 503, "busy", {"Retry-After": "0"}, None)
        return real_urlopen(request, *args, **kwargs)

    try:
        worker = copy.deepcopy(model)
        numel = sum(p.numel() for p in worker.parameters())
        with AsyncDiLoCo(
            server.address(), worker, optim.SGD(worker.parameters(), lr=0.1),
            sync_every=1, connections=4, wire_bf16=False,
        ) as ad, patch("urllib.request.urlopen", side_effect=busy_once):
            _, _, revision, applied = ad._session_roundtrip(1.0, 1.0, torch.zeros(numel))
    finally:
        server.shutdown()
    assert (revision, applied) == (1, True)
    assert methods.count("PUT") == 4, "the body goes up once, not once per attempt"
    assert methods.count("POST") == 2


def test_hub_connections_defaults_to_one():
    assert hub_connections({}) == 1
    assert hub_connections({"PF_HUB_CONNECTIONS": "6"}) == 6
