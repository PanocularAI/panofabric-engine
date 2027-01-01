# Copyright (c) Panocular AI.
"""The node check before training (panoengine/preflight.py), with nvidia-smi, NCCL's log
and the InfiniBand ports faked; the all-reduce's measure on a 1-process gloo group."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

from panoengine import preflight
from panoengine.preflight import (
    Result,
    active_ib_ports,
    gpu_error,
    measure,
    nccl_network,
    network_error,
    parse_gpus,
    torchrun_argv,
)

HEALTHY = "0, GPU-aaa, 0, No, No, [N/A]\n1, GPU-bbb, 0, No, No, [N/A]\n"


def test_parse_gpus_reads_counters():
    gpus = parse_gpus("0, GPU-aaa, 2, Yes, No, [N/A]\n1, GPU-bbb, [N/A], No, Yes, No\n")
    assert [(g.index, g.uuid, g.ecc_uncorrected, g.remap_pending, g.remap_failed,
             g.retired_pending) for g in gpus] == [
        (0, "GPU-aaa", 2, True, False, None),
        (1, "GPU-bbb", None, False, True, False),
    ]


def test_parse_gpus_skips_lines_that_are_no_row():
    assert [g.index for g in parse_gpus("WARNING: infoROM is corrupted\n" + HEALTHY)] == [0, 1]


@pytest.mark.parametrize(("text", "expected", "error"), [
    (HEALTHY, 2, None),
    (HEALTHY, 1, None),
    (HEALTHY, 4, "nvidia-smi shows 2 GPUs; the island needs 4 on each node"),
    ("0, GPU-a, 0, No, No, No\n1, GPU-b, 3, No, No, No\n", 2,
     "GPU 1: 3 uncorrectable ECC errors since the driver loaded"),
    ("0, GPU-a, 0, No, Yes, No\n", 1, "GPU 0: a memory row remapping failed"),
    ("0, GPU-a, 0, Yes, No, No\n", 1,
     "GPU 0: memory waits for a GPU reset to remap or retire bad rows"),
    # only the GPUs the trainer takes count
    ("0, GPU-a, 0, No, No, No\n1, GPU-b, 3, No, No, No\n", 1, None),
])
def test_gpu_error(text, expected, error):
    assert gpu_error(parse_gpus(text), expected) == error


def _port(root: Path, device: str, port: int, state: str, layer: str) -> None:
    d = root / device / "ports" / str(port)
    d.mkdir(parents=True)
    (d / "state").write_text(f"{state}\n")
    (d / "link_layer").write_text(f"{layer}\n")


def test_active_ib_ports_counts_active_infiniband_only(tmp_path):
    _port(tmp_path, "mlx5_0", 1, "4: ACTIVE", "InfiniBand")
    _port(tmp_path, "mlx5_1", 1, "1: DOWN", "InfiniBand")
    _port(tmp_path, "mlx5_2", 1, "4: ACTIVE", "Ethernet")
    assert active_ib_ports(tmp_path) == ["mlx5_0:1"]
    assert active_ib_ports(tmp_path / "missing") == []


def test_nccl_network_reads_nccls_own_line():
    logs = ["host:1:1 [0] NCCL INFO NET/IB : No device found.\n"
            "host:1:1 [0] NCCL INFO Using network Socket\n",
            "host:1:2 [1] NCCL INFO Using network Socket\n"]
    assert nccl_network(logs) == "Socket"
    assert nccl_network(["x NCCL INFO Using network AWS Libfabric\n"]) == "AWS Libfabric"
    assert nccl_network(["nothing here\n"]) is None


@pytest.mark.parametrize(("network", "ports", "nnodes", "refused"), [
    ("Socket", ["mlx5_0:1"], 2, True),
    ("IB", ["mlx5_0:1"], 2, False),
    ("Socket", [], 2, False),             # no InfiniBand: TCP is all there is
    ("Socket", ["mlx5_0:1"], 1, False),   # one node: NCCL never crosses the network
    (None, ["mlx5_0:1"], 2, False),       # NCCL said nothing: no proof either way
])
def test_network_error(network, ports, nnodes, refused):
    assert (network_error(network, ports, nnodes, {}) is not None) is refused


def test_network_error_names_the_ports():
    error = network_error("Socket", ["mlx5_0:1", "mlx5_1:1"], 2, {"NCCL_IB_DISABLE": "0"})
    assert error.startswith("NCCL fell back to TCP although the node has InfiniBand "
                            "(mlx5_0:1, mlx5_1:1). Training across nodes")


@pytest.mark.parametrize(("env", "setting"), [
    ({"NCCL_IB_DISABLE": "1"}, "NCCL_IB_DISABLE"),
    ({"NCCL_NET": "Socket"}, "NCCL_NET"),
    ({"NCCL_NET": "socket"}, "NCCL_NET"),
])
def test_tcp_chosen_on_purpose_passes_with_a_note(tmp_path, monkeypatch, env, setting):
    _port(tmp_path, "mlx5_0", 1, "4: ACTIVE", "InfiniBand")
    monkeypatch.setattr(preflight, "read_gpus", lambda env: parse_gpus(HEALTHY))

    def on_tcp(env, ngpu, nnodes, work, result):
        result.network = "Socket"

    monkeypatch.setattr(preflight, "run_allreduce", on_tcp)
    result = preflight.check({"NNODES": "2", **env}, ib_root=tmp_path)
    assert result.ok
    assert result.notes == [
        f"NCCL uses TCP although the node has InfiniBand: {setting} asks for it"]


def test_torchrun_argv_takes_run_train_rendezvous(tmp_path):
    env = {"MASTER_ADDR": "10.0.0.1", "MASTER_PORT": "29900", "ISHOST": "true",
           "LOCAL_ADDR": "10.0.0.2"}
    argv = torchrun_argv(env, 8, 2, tmp_path)
    assert argv[1:4] == ["-m", "torch.distributed.run", "--nproc_per_node=8"]
    assert "--rdzv_endpoint=10.0.0.1:29900" in argv
    assert f"--rdzv-conf=is_host=true,join_timeout={preflight.JOIN_TIMEOUT_S}" in argv
    assert "--local_addr=10.0.0.2" in argv
    assert argv[-4:] == ["-m", "panoengine.preflight", "--allreduce", str(tmp_path)]
    assert "--standalone" in torchrun_argv({}, 1, 1, tmp_path)


def test_measure_checks_the_sum_on_a_one_process_group():
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        assert measure(dist, torch.device("cpu"), elems=1024, iters=2) is None
    finally:
        dist.destroy_process_group()


def test_result_line_is_one_json_line():
    line = Result(node="n1").fail("gpu", "GPU 0: lost").line()
    marker, _, body = line.partition(" ")
    assert marker == "PFPREFLIGHT" and "\n" not in line
    assert json.loads(body) | {"seconds": 0.0} == {
        "node": "n1", "ok": False, "failed": "gpu", "error": "GPU 0: lost", "gpus": None,
        "busbw_gbps": None, "network": None, "notes": [], "seconds": 0.0}


def _fake_smi(tmp_path: Path, out: str, code: int = 0) -> dict[str, str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    smi = bin_dir / "nvidia-smi"
    smi.write_text(f"#!/bin/sh\nprintf '%s' '{out}'\nexit {code}\n")
    smi.chmod(0o755)
    return {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "NGPU": "2",
            "SLURMD_NODENAME": "gpu-7"}


def _run(env: dict[str, str]) -> tuple[int, dict]:
    done = subprocess.run([sys.executable, "-m", "panoengine.preflight"], env=env,
                          capture_output=True, text=True, timeout=60, check=False)
    line = next(x for x in done.stdout.splitlines() if x.startswith("PFPREFLIGHT "))
    return done.returncode, json.loads(line.partition(" ")[2])


def test_main_refuses_a_node_with_ecc_errors(tmp_path):
    code, result = _run(_fake_smi(tmp_path, "0, GPU-a, 0, No, No, No\n1, GPU-b, 2, No, No, No\n"))
    assert code == 1
    assert result["node"] == "gpu-7" and result["gpus"] == 2
    assert (result["failed"], result["error"]) == (
        "gpu", "GPU 1: 2 uncorrectable ECC errors since the driver loaded")


def test_main_refuses_a_node_whose_nvidia_smi_fails_naming_the_line_that_is_no_row(tmp_path):
    code, result = _run(_fake_smi(tmp_path, "0, GPU-a, 0, No, No, No\nUnable to determine the "
                                            "device handle for GPU 0000:41:00.0: GPU is lost",
                                  code=15))
    assert code == 1
    assert (result["failed"], result["error"]) == (
        "gpu", "nvidia-smi failed: Unable to determine the device handle for GPU "
               "0000:41:00.0: GPU is lost")


def test_run_allreduce_names_the_workers_error_and_nccls_network(tmp_path, monkeypatch):
    script = ("import pathlib, sys; "
              f"pathlib.Path({str(tmp_path)!r}, 'nccl.h.1.log').write_text("
              "'h:1:1 [0] NCCL INFO Using network Socket\\n'); "
              "print('[rank0]: torch.distributed.DistBackendError: NCCL error: unhandled'); "
              "print('torch.distributed.elastic.multiprocessing.errors.ChildFailedError: '); "
              "sys.exit(1)")
    monkeypatch.setattr(preflight, "torchrun_argv", lambda *a: [sys.executable, "-c", script])
    result = Result(node="n1")
    error = preflight.run_allreduce({}, 2, 1, tmp_path, result)
    assert error == ("the NCCL all-reduce across the island's 2 GPUs failed: "
                     "NCCL error: unhandled (DistBackendError)")
    assert result.network == "Socket"


def test_run_allreduce_asks_torchrun_to_stop_before_it_kills_it(tmp_path, monkeypatch):
    """torchrun stops its workers on SIGTERM: it gets that first, and SIGKILL only when
    it does not stop in time."""
    asked = tmp_path / "asked"
    script = ("import pathlib, signal, time; "
              f"signal.signal(signal.SIGTERM, lambda *a: pathlib.Path({str(asked)!r}).touch()); "
              "time.sleep(60)")
    monkeypatch.setattr(preflight, "torchrun_argv", lambda *a: [sys.executable, "-c", script])
    monkeypatch.setattr(preflight, "ALLREDUCE_TIMEOUT_S", 2)
    monkeypatch.setattr(preflight, "STOP_TIMEOUT_S", 1)
    error = preflight.run_allreduce({}, 2, 1, tmp_path, Result(node="n1"))
    assert error == "the NCCL all-reduce across the island's 2 GPUs did not finish within 2 s"
    assert asked.exists()
