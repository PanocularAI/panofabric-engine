# Copyright (c) Panocular AI.
"""Give a vLLM replica a disk tier under its host-memory KV cache, held to a size cap.

    python -m panoengine.serve.kv_disk --path /mnt/nvme --size-gib 200 -- \\
        python -m vllm.entrypoints.openai.api_server --kv-offloading-size 64 ...

vLLM's tiered offloading (TieringOffloadingSpec) spills the host-memory tier that
--kv-offloading-size sets up into a directory of block files, one file per block, and
never deletes one. This makes a fresh private directory under --path (mode 0700, one
per replica, never shared), forks a pruner that holds the block files to --size-gib,
then execs the command after `--` in its own place, with the --kv-transfer-config that
puts that directory under the host tier.

Every pass, once the directory holds more than 90% of the cap, the pruner deletes the
block files used least recently until it holds 90% of the cap and has room for as much as
the replica wrote since the last pass (never pruning below half the cap): it stays under
the cap while one pass's writes come to less than half of it. A pass starts every
--interval seconds, or later on a directory so large that scanning it would otherwise
take more than a tenth of the time. A deleted block is a cache miss, recomputed: vLLM
looks a block up by its file, and a block that cannot be read back fails its promotion
and counts as a miss (kv_load_failure_policy recompute covers a failed load further on).
When the replica has exited, the pruner removes the directory; nothing does after a
SIGKILL of both.

It refuses a --path on an overlay filesystem, a container's own writable layer: block
files there are written and read slowly enough to stall the requests behind them. Mount
a host directory on local NVMe there instead.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import sys
import tempfile
import time

LOW_WATER = 0.9  # prune past this share of the cap, to at most it
FLOOR = 0.5  # never prune below this share of the cap to make room for writes
_OFFLOAD_FLAG = "--kv-offloading-size"


def filesystem_type(path: str, mountinfo: str = "/proc/self/mountinfo") -> str:
    """The type of the filesystem `path` is on (it need not exist yet), from the mount
    whose mount point is its longest prefix; the last listed wins a tie (over-mounted)."""
    target = os.path.realpath(path)
    best, kind = "", ""
    with open(mountinfo) as f:
        for line in f:
            left, _, right = line.partition(" - ")
            point = left.split()[4].replace("\\040", " ")
            inside = target == point or target.startswith(point.rstrip("/") + "/")
            if inside and len(point) >= len(best):
                best, kind = point, right.split()[0]
    return kind


def transfer_config(root: str) -> str:
    """vLLM's --kv-transfer-config for a disk tier in `root` under the host tier. vLLM
    adds the connector and the host tier's size from --kv-offloading-size to it."""
    return json.dumps({
        "kv_connector_extra_config": {
            "spec_name": "TieringOffloadingSpec",
            "secondary_tiers": [{"type": "fs", "root_dir": root}],
        },
        # a block that cannot be read back (pruned between lookup and load) is
        # recomputed instead of failing its request
        "kv_load_failure_policy": "recompute",
    })


def prune(root: str, cap_bytes: int, last_left: int | None = None) -> int:
    """Once the files under `root` take more than LOW_WATER of `cap_bytes` of disk,
    delete the block files (*.bin) used least recently until they take at most that,
    and at most the cap less what they grew by since the last prune left `last_left`
    bytes (room for as much again), but not below FLOOR of the cap. Files being written
    count but stay, as do directories and vLLM's config.json. Returns the bytes left.

    Recency is a file's last access, or its last write where that is later. Under
    relatime (Linux's default) an access is recorded once per write and then daily, so
    this deletes the blocks least recently written or first read after their write;
    under noatime, the blocks least recently written.
    """
    # ponytail: rescans the whole tree each call; exact LRU without the rescan needs
    # the tier's own access events, which vLLM does not publish.
    total, blocks = 0, []
    for top, _dirs, names in os.walk(root):
        for name in names:
            path = os.path.join(top, name)
            try:
                st = os.stat(path)
            except FileNotFoundError:  # a temp file renamed into place meanwhile
                continue
            used = st.st_blocks * 512  # disk taken, as du counts it
            total += used
            if name.endswith(".bin"):
                blocks.append((max(st.st_atime, st.st_mtime), used, path))
    if total <= cap_bytes * LOW_WATER:
        return total
    grown = 0 if last_left is None else max(0, total - last_left)
    keep = max(cap_bytes * FLOOR, min(cap_bytes * LOW_WATER, cap_bytes - grown))
    for _recency, used, path in sorted(blocks):
        if total <= keep:
            break
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        total -= used
    return total


def _prune_until_orphaned(root: str, cap_bytes: int, parent: int, interval: float) -> None:
    """The pruner: holds `root` to `cap_bytes` while `parent` (the replica, once it has
    exec'd) lives, then removes `root`. Never returns. It ignores the signals a stop
    sends a whole process group, so it outlives the replica to clean up after it."""
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, signal.SIG_IGN)
    left = None
    try:
        while os.getppid() == parent:
            start = time.monotonic()
            try:
                left = prune(root, cap_bytes, left)
            except OSError as e:
                print(f"kv_disk: pruning {root} failed: {e}", file=sys.stderr, flush=True)
            time.sleep(max(interval, 10 * (time.monotonic() - start)))  # scan <= 10% of the time
        shutil.rmtree(root, ignore_errors=True)
    finally:
        os._exit(0)


def parse(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    """The options before `--` and the command after it. Raises SystemExit with a
    message on a missing command or one without vLLM's host tier."""
    if "--" not in argv or argv.index("--") == len(argv) - 1:
        raise SystemExit("usage: python -m panoengine.serve.kv_disk --path DIR "
                         "--size-gib N -- <vllm command>")
    split = argv.index("--")
    parser = argparse.ArgumentParser(prog="python -m panoengine.serve.kv_disk")
    parser.add_argument("--path", required=True, help="host directory on local NVMe")
    parser.add_argument("--size-gib", type=float, required=True)
    parser.add_argument("--interval", type=float, default=1.0,
                        help="seconds between prunes, at least")
    args = parser.parse_args(argv[:split])
    if not args.size_gib > 0:
        raise SystemExit("kv_disk: --size-gib must be above 0")
    command = argv[split + 1:]
    if not any(a == _OFFLOAD_FLAG or a.startswith(_OFFLOAD_FLAG + "=") for a in command):
        raise SystemExit(f"kv_disk: the disk tier sits under the host tier; the command "
                         f"needs {_OFFLOAD_FLAG}")
    return args, command


def main(argv: list[str] | None = None) -> None:
    """Set up the disk tier (see the module docstring) and exec the replica."""
    args, command = parse(sys.argv[1:] if argv is None else argv)
    os.makedirs(args.path, exist_ok=True)
    if filesystem_type(args.path) == "overlay":
        raise SystemExit(f"kv_disk: {args.path} is on the container's own filesystem "
                         "(overlay); mount a host directory on local NVMe there")
    root = tempfile.mkdtemp(prefix="pf-kv-", dir=args.path)  # mode 0700
    parent = os.getpid()
    if os.fork() == 0:
        _prune_until_orphaned(root, int(args.size_gib * (1 << 30)), parent, args.interval)
    os.execvp(command[0], [*command, "--kv-transfer-config", transfer_config(root)])


if __name__ == "__main__":
    main()
