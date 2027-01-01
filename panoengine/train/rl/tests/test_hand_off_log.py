# Copyright (c) Panocular AI.
"""The weight hand-off's log line: how long it took, and over what."""

import asyncio
import logging
from types import SimpleNamespace

from panoengine.train.rl.controller import RLTrainer, hand_off_transport


def test_hand_off_transport_names_the_rdma_devices(tmp_path):
    (tmp_path / "mlx5_0").mkdir()
    (tmp_path / "mlx5_1").mkdir()
    config = SimpleNamespace(backend="nixl")
    assert hand_off_transport(config, rdma_devices=tmp_path, env={}) == (
        "nixl (RDMA devices present on this host: mlx5_0, mlx5_1; "
        "the transport UCX picked is not reported)")


def test_hand_off_transport_without_rdma(tmp_path):
    config = SimpleNamespace(backend="nixl")
    assert hand_off_transport(
        config, rdma_devices=tmp_path / "absent", env={"UCX_TLS": "tcp"}
    ) == ("nixl (RDMA devices present on this host: none; UCX_TLS=tcp; "
          "the transport UCX picked is not reported)")
    assert hand_off_transport(None) == "TorchStore"


def test_pull_logs_the_whole_hand_off(caplog):
    async def call_one(version):
        pulled.append(version)

    pulled = []
    trainer = RLTrainer.__new__(RLTrainer)
    trainer.config = SimpleNamespace(model_state_dict_transport=None)
    trainer.generator_router = SimpleNamespace(
        pull_model_state_dict=SimpleNamespace(call_one=call_one))
    with caplog.at_level(logging.INFO, logger="panoengine.train.rl.controller"):
        asyncio.run(trainer._pull_weights(3, 0.25))
    assert pulled == [3]
    assert "weight hand-off v3: trainer stage 0.25s" in caplog.text
    assert "over TorchStore" in caplog.text
