# Copyright (c) Panocular AI.
#
# A training node's check before its trainer starts. Run it on every node of an island,
# before run_train.sh (or the RL entrypoint), with the env run_train.sh takes:
#
#   NGPU=8 NNODES=2 MASTER_ADDR=10.0.0.1 MASTER_PORT=29900 LOCAL_ADDR=10.0.0.2 \
#   ISHOST=false python -m panoengine.preflight
#
# MASTER_PORT should be a port of the check's own, not the trainer's: a node that
# finishes first and starts its trainer must not find the check still listening there.
# NNODES=1 (the default) needs none of the addresses. NGPU defaults to the GPUs
# nvidia-smi lists.
#
# It prints one line, and exits 1 when a check failed:
#
#   PFPREFLIGHT {"node": "gpu-3", "ok": false, "failed": "gpu",
#                "error": "GPU 3: 2 uncorrectable ECC errors since the driver loaded",
#                "gpus": 8, "busbw_gbps": null, "network": null, "notes": [],
#                "seconds": 1.2}
#
# The checks, in order; the first that fails ends it.
#   gpu        The GPUs nvidia-smi lists (those CUDA_VISIBLE_DEVICES names): at least
#              NGPU, and none of the first NGPU with a fault by the serving replicas'
#              rule (panoengine.serve.gpu_health.verdict: lost, uncorrectable ECC
#              errors, a pending or failed row remap, pages pending retirement).
#              nvidia-smi reports no XID events, so those are not checked. A node
#              without nvidia-smi (an AMD node) skips this, with a note.
#   allreduce  A short NCCL all-reduce across every GPU of the island (torchrun, one
#              process per GPU, the same rendezvous as the trainer's), its sum checked
#              and its bus bandwidth reported. No floor: a healthy island reaches a few
#              GB/s over TCP and hundreds over NVLink, so any floor refuses good ones.
#   network    On an island of several nodes, a node with an active InfiniBand port
#              must have NCCL use it. NCCL's own log names the network it picked;
#              "Socket" there means training would cross nodes over TCP. One node
#              trains the same either way, so it only gets a note. Only InfiniBand
#              ports count: an Ethernet NIC that also shows as an RDMA device (RoCE,
#              a cloud's accelerated networking) is often not meant for NCCL. TCP
#              chosen on purpose (NCCL_IB_DISABLE=1 or NCCL_NET=Socket, say on a node
#              whose InfiniBand is for storage only) passes, with a note.
#              Skipped, with a note, on a node without nvidia-smi.

from __future__ import annotations

import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal

from panoengine.serve.gpu_health import GpuReading, own_indices, verdict

MARKER = "PFPREFLIGHT"
Check = Literal["gpu", "allreduce", "network"]

SMI_TIMEOUT_S = 30.0
# How long the nodes of an island wait for each other at the check's rendezvous. They
# start it at once (it is the first thing their job does), so this is slack.
JOIN_TIMEOUT_S = 120
COLLECTIVE_TIMEOUT_S = 60
ALLREDUCE_TIMEOUT_S = JOIN_TIMEOUT_S + 2 * COLLECTIVE_TIMEOUT_S
# torchrun gives its workers 30 s to stop after it is asked to stop.
STOP_TIMEOUT_S = 35
# 64 MiB of float32: seconds over a slow TCP link, enough to tell NVLink from PCIe.
ALLREDUCE_ELEMS = 16 * 2**20
ALLREDUCE_ITERS = 5

_SMI_FIELDS = (
    "index",
    "uuid",
    "ecc.errors.uncorrected.volatile.total",
    "remapped_rows.pending",
    "remapped_rows.failure",
    "retired_pages.pending",
)
IB_ROOT = Path("/sys/class/infiniband")
# NCCL's line at INFO level for the network it picked: "IB", "Socket", "AWS Libfabric".
_NETWORK = re.compile(r"NCCL INFO Using network (\S.*?)\s*$", re.MULTILINE)
# The last line of an error a worker printed (after torchrun's "[rank0]:" prefix).
_ERROR_LINE = re.compile(
    r"^(?:\[[^\]]*\]:?\s*)*(?:\w+\.)*(\w*(?:Error|Exception))\b:?\s*(.*)$")
# torchrun's own error, which only says that a worker failed.
_ONLY_REPORTS = "ChildFailedError"


class GpuCheckError(Exception):
    """nvidia-smi is there but could not read this node's GPUs."""


@dataclass
class Result:
    """The check's outcome on one node, as the PFPREFLIGHT line carries it."""

    node: str
    ok: bool = True
    failed: Check | None = None
    error: str | None = None
    gpus: int | None = None   # how many nvidia-smi lists; None without nvidia-smi
    busbw_gbps: float | None = None   # the all-reduce's bus bandwidth, GB/s
    network: str | None = None   # what NCCL picked, by its own log
    notes: list[str] = field(default_factory=list)
    seconds: float = 0.0

    def fail(self, check: Check, error: str) -> Result:
        self.ok, self.failed, self.error = False, check, error
        return self

    def line(self) -> str:
        return f"{MARKER} {json.dumps(asdict(self))}"


def parse_gpus(text: str) -> list[GpuReading]:
    """nvidia-smi's CSV answer to the _SMI_FIELDS query. A line that is not a row (a
    warning) is skipped: a GPU that shows no row fails the count instead."""
    return [row for line in text.splitlines() if (row := _row(line)) is not None]


def _row(line: str) -> GpuReading | None:
    cells = [c.strip() for c in line.split(",")]
    if len(cells) != len(_SMI_FIELDS) or not cells[0].isdigit():
        return None
    index, uuid, ecc, pending, failed, retired = cells
    return GpuReading(
        int(index), uuid=uuid, lost="GPU is lost" in line,
        ecc_uncorrected=int(ecc) if ecc.isdigit() else None,
        remap_pending=_yes(pending), remap_failed=_yes(failed),
        retired_pending=_yes(retired),
    )


def _yes(cell: str) -> bool | None:
    return {"Yes": True, "No": False}.get(cell)


def read_gpus(env: Mapping[str, str]) -> list[GpuReading] | None:
    """This node's GPUs as nvidia-smi reads them; None when it has no nvidia-smi."""
    query = ["nvidia-smi", f"--query-gpu={','.join(_SMI_FIELDS)}",
             "--format=csv,noheader,nounits"]
    try:
        done = subprocess.run(query, capture_output=True, text=True, timeout=SMI_TIMEOUT_S,
                              check=False)
    except FileNotFoundError:
        return None
    except subprocess.TimeoutExpired as e:
        raise GpuCheckError(f"nvidia-smi did not answer within {SMI_TIMEOUT_S:.0f} s") from e
    if done.returncode != 0:
        # One bad GPU fails it while the others still print their rows: name the line
        # that is no row.
        said = next((line.strip() for line in [*done.stdout.splitlines(),
                                               *done.stderr.splitlines()]
                     if line.strip() and _row(line) is None), None)
        raise GpuCheckError(f"nvidia-smi failed: {said[:300]}" if said
                            else f"nvidia-smi failed (exit {done.returncode})")
    rows = parse_gpus(done.stdout)
    mine = own_indices(len(rows), env.get("CUDA_VISIBLE_DEVICES"),
                       lambda: [r.uuid for r in rows])
    return [rows[i] for i in mine]


def gpu_error(gpus: list[GpuReading], expected: int) -> str | None:
    """What is wrong with this node's GPUs for a trainer of `expected` of them."""
    if len(gpus) < expected:
        return f"nvidia-smi shows {len(gpus)} GPUs; the island needs {expected} on each node"
    fault = verdict(gpus[:expected], throttled_s=0.0)
    return None if fault is None else fault.detail


def active_ib_ports(root: Path = IB_ROOT) -> list[str]:
    """`<device>:<port>` for each InfiniBand port of this node whose state is ACTIVE."""
    found = []
    for port in sorted(root.glob("*/ports/*")):
        try:
            state = (port / "state").read_text().rpartition(":")[2].strip()
            layer = (port / "link_layer").read_text().strip()
        except OSError:   # a port that can't be read is no port NCCL can use either
            continue
        if state.startswith("ACTIVE") and layer == "InfiniBand":
            found.append(f"{port.parent.parent.name}:{port.name}")
    return found


def nccl_network(logs: Iterable[str]) -> str | None:
    """The network NCCL picked, from its INFO logs; None when none says."""
    return next((m.group(1) for log in logs if (m := _NETWORK.search(log))), None)


def tcp_setting(env: Mapping[str, str]) -> str | None:
    """The setting in `env` that asks NCCL for TCP on purpose, or None."""
    if env.get("NCCL_IB_DISABLE", "0") not in ("", "0"):
        return "NCCL_IB_DISABLE"
    if env.get("NCCL_NET", "").strip().lower() == "socket":
        return "NCCL_NET"
    return None


def network_error(network: str | None, ports: list[str], nnodes: int,
                  env: Mapping[str, str]) -> str | None:
    """Why an island of `nnodes` must not train on this node with NCCL's `network`,
    given its active InfiniBand `ports`; None when it may (TCP asked for in `env` too)."""
    if nnodes < 2 or not ports or network != "Socket" or tcp_setting(env):
        return None
    return (f"NCCL fell back to TCP although the node has InfiniBand ({', '.join(ports)}). "
            "Training across nodes would run over TCP: the engine image may lack the "
            "InfiniBand libraries, or the container may not see /dev/infiniband")


def torchrun_argv(env: Mapping[str, str], ngpu: int, nnodes: int, out: Path) -> list[str]:
    """The torchrun command of the all-reduce: run_train.sh's rendezvous, the check's id."""
    argv = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={ngpu}"]
    if nnodes == 1:
        argv.append("--standalone")
    else:
        argv += [f"--nnodes={nnodes}", "--rdzv_backend=c10d", "--rdzv_id=preflight",
                 f"--rdzv_endpoint={env['MASTER_ADDR']}:{env['MASTER_PORT']}",
                 f"--rdzv-conf=is_host={env.get('ISHOST', 'false')},"
                 f"join_timeout={JOIN_TIMEOUT_S}"]
        if env.get("LOCAL_ADDR"):
            argv.append(f"--local_addr={env['LOCAL_ADDR']}")
    return [*argv, "-m", "panoengine.preflight", "--allreduce", str(out)]


def run_allreduce(env: Mapping[str, str], ngpu: int, nnodes: int, work: Path,
                  result: Result) -> str | None:
    """Run the all-reduce of the island, noting its bandwidth and NCCL's network on
    `result`; the error that ended it, or None."""
    child = {**env, "NCCL_DEBUG": "INFO", "NCCL_DEBUG_SUBSYS": "INIT,NET",
             "NCCL_DEBUG_FILE": str(work / "nccl.%h.%p.log"), "PYTHONUNBUFFERED": "1"}
    log = work / "torchrun.log"
    with log.open("wb") as out, subprocess.Popen(
            torchrun_argv(env, ngpu, nnodes, work), env=child, stdout=out,
            stderr=subprocess.STDOUT, start_new_session=True) as proc:
        try:
            code = proc.wait(timeout=ALLREDUCE_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            # Its workers run in sessions of their own, out of reach of a signal to
            # torchrun's group: only torchrun stops them, which it does on SIGTERM.
            proc.terminate()
            try:
                proc.wait(timeout=STOP_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
            code = None
    result.network = nccl_network(p.read_text(errors="replace")
                                  for p in sorted(work.glob("nccl.*.log")))
    if code == 0:
        result.busbw_gbps = json.loads((work / "result.json").read_text())["busbw_gbps"]
        return None
    said = log.read_text(errors="replace").splitlines()
    sys.stderr.write("\n".join(["[preflight] the all-reduce's output, last lines:",
                                *said[-30:], ""]))
    what = f"the NCCL all-reduce across the island's {ngpu * nnodes} GPUs"
    if code is None:
        return f"{what} did not finish within {ALLREDUCE_TIMEOUT_S} s"
    m = next((m for line in reversed(said)
              if (m := _ERROR_LINE.match(line)) and _ONLY_REPORTS not in line), None)
    if m is None:
        return f"{what} failed (exit {code})"
    name, message = m.groups()   # never "Name: message", which reads as a traceback's
    return f"{what} failed: {message[:300]} ({name})" if message else f"{what} failed ({name})"


def measure(dist: Any, device: Any, *, elems: int = ALLREDUCE_ELEMS,
            iters: int = ALLREDUCE_ITERS) -> float | None:
    """The bus bandwidth (GB/s) of an all-reduce of `elems` float32 across the default
    group, after a check of its sum and one warm-up; None for a group of one (no bus).
    Raises RuntimeError when the sum is wrong."""
    import torch

    n, rank = dist.get_world_size(), dist.get_rank()
    probe = torch.full((1,), float(rank + 1), device=device)
    dist.all_reduce(probe)
    if probe.item() != n * (n + 1) / 2:
        raise RuntimeError(f"the all-reduce summed to {probe.item()}, not {n * (n + 1) // 2}")
    x = torch.ones(elems, device=device)
    dist.all_reduce(x)
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    sync()
    start = time.perf_counter()
    for _ in range(iters):
        dist.all_reduce(x)
    sync()
    took = (time.perf_counter() - start) / iters
    return None if n == 1 else round(elems * 4 / took * 2 * (n - 1) / n / 1e9, 2)


def _worker(out: Path) -> None:
    """One process of the all-reduce, under torchrun: local rank 0 writes the result."""
    import torch
    import torch.distributed as dist

    local = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device,
                            timeout=timedelta(seconds=COLLECTIVE_TIMEOUT_S))
    try:
        busbw = measure(dist, device)
    finally:
        dist.destroy_process_group()
    if local == 0:
        (out / "result.json").write_text(json.dumps({"busbw_gbps": busbw}))


def check(env: Mapping[str, str], *, ib_root: Path = IB_ROOT) -> Result:
    """Run the checks on this node (see the module comment)."""
    result = Result(node=env.get("SLURMD_NODENAME") or socket.gethostname())
    nnodes = int(env.get("NNODES") or 1)
    try:
        gpus = read_gpus(env)
    except GpuCheckError as e:
        return result.fail("gpu", str(e))
    if gpus is None:
        result.notes.append("no nvidia-smi on this node: GPU counters and InfiniBand not checked")
    else:
        result.gpus = len(gpus)
    ngpu = int(env.get("NGPU") or result.gpus or 1)
    if gpus is not None and (error := gpu_error(gpus, ngpu)):
        return result.fail("gpu", error)
    with tempfile.TemporaryDirectory(prefix="pf-preflight-") as work:
        if error := run_allreduce(env, ngpu, nnodes, Path(work), result):
            return result.fail("allreduce", error)
    if gpus is None:
        return result
    ports = active_ib_ports(ib_root)
    if error := network_error(result.network, ports, nnodes, env):
        return result.fail("network", error)
    if ports and result.network == "Socket":
        setting = tcp_setting(env)
        result.notes.append("NCCL uses TCP although the node has InfiniBand: "
                            + (f"{setting} asks for it" if setting
                               else "fine on one node, refused on an island of several"))
    return result


def main() -> int:
    if sys.argv[1:2] == ["--allreduce"]:
        _worker(Path(sys.argv[2]))
        return 0
    start = time.monotonic()
    result = check(os.environ)
    result.seconds = round(time.monotonic() - start, 1)
    sys.stdout.write(result.line() + "\n")   # one write: nothing lands inside the line
    sys.stdout.flush()
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main())
