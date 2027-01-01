"""Comm metrics: the exchange must report real bytes and wall time."""
import json, logging, re

import pytest

from panoengine.decentralized.async_diloco import AsyncDiLoCo
from panoengine.decentralized.tests.rejoin_test import _server
from panoengine.decentralized.tests.ride_out_test import _leave, _train, _worker

def test_emit_comm_metrics_shape(caplog):
    w = AsyncDiLoCo.__new__(AsyncDiLoCo)
    w._inner_steps = 500
    w._exchange_count = 0
    w._comm_seconds_total = 0.0
    w._comm_bytes_up_total = 0
    w._comm_bytes_down_total = 0
    with caplog.at_level(logging.INFO):
        w._emit_comm_metrics(2.0, 600_000_000, 1_200_000_000, None)
        w._inner_steps = 1000
        w._emit_comm_metrics(3.0, 600_000_000, 1_200_000_000, None)
    lines = [r.getMessage() for r in caplog.records if "PFMETRICS" in r.getMessage()]
    assert len(lines) == 2
    first = json.loads(re.search(r"PFMETRICS (\{.*\})", lines[0]).group(1))
    assert first["step"] == 500 and first["comm/exchange"] == 1
    assert first["comm/bytes_total"] == 1_800_000_000
    assert abs(first["comm/mbps"] - 1_800_000_000 * 8 / 2.0 / 1e6) < 1
    second = json.loads(re.search(r"PFMETRICS (\{.*\})", lines[1]).group(1))
    assert second["step"] == 1000
    assert second["comm/seconds_cumulative"] == 5.0        # accumulates
    assert second["comm/gb_cumulative"] == 3.6             # 2 x 1.8 GB


def _rows(caplog):
    return [json.loads(re.search(r"PFMETRICS (\{.*\})", r.getMessage()).group(1))
            for r in caplog.records if "PFMETRICS" in r.getMessage()]


@pytest.mark.parametrize("num_fragments", [1, 4])
def test_an_exchange_is_labelled_with_the_steps_trained_when_it_ended(num_fragments, caplog):
    """The first pull is step 0. A whole-model sync ends at its own step; a
    fragment's exchange ends after its send and by its take, the next send."""
    server = _server(num_fragments=num_fragments)
    with caplog.at_level(logging.INFO, "panoengine.decentralized.async_diloco"):
        worker = _worker(server, sync_every=8, num_fragments=num_fragments)
        try:
            for _ in range(32):
                _train(worker, 1.0)
        finally:
            _leave(worker)
            server.shutdown()
    rows = _rows(caplog)
    window = 8 // num_fragments
    assert rows[0]["step"] == 0
    for k, row in enumerate(rows[1:], start=1):
        assert k * window <= row["step"] <= (k + 1) * window, (k, row["step"])
    if num_fragments == 1:
        assert [r["step"] for r in rows] == [0, 8, 16, 24, 32]
