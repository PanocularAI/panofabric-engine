"""Comm metrics say whether an exchange's push was merged: a pull, or a push the
server refused, is a row too."""
import json
import logging
import re

import torch
from torch import nn, optim

from panoengine.decentralized.async_diloco import AsyncDiLoCo, AsyncDiLoCoServer


def _applied(caplog) -> list:
    rows = [json.loads(re.search(r"PFMETRICS (\{.*\})", r.getMessage()).group(1))
            for r in caplog.records if "PFMETRICS" in r.getMessage()]
    return [row["comm/applied"] for row in rows]


def test_only_a_merged_push_reports_applied(caplog):
    model = nn.Linear(4, 4)
    server = AsyncDiLoCoServer(model, optim.SGD(model.parameters(), lr=0.1), port=0)
    worker_model = nn.Linear(4, 4)
    grads = torch.full((sum(p.numel() for p in worker_model.parameters()),), 0.1)
    try:
        with caplog.at_level(logging.INFO, "panoengine.decentralized.async_diloco"):
            with AsyncDiLoCo(server.address(), worker_model,
                             optim.SGD(worker_model.parameters(), lr=0.0),
                             sync_every=100) as worker:      # the first pull
                worker._session_roundtrip(1, 1.0, grads)     # merged
                worker._session_roundtrip(0, 1.0, None)      # a pull-only resync
                # A baseline ahead of the server (it restored an older save): refused.
                worker._baseline_revision = server._revision + 5
                worker._session_roundtrip(1, 1.0, grads)
    finally:
        server.shutdown()
    assert _applied(caplog) == [0, 1, 0, 0]
