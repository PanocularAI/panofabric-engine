# Copyright (c) Panocular AI.
#
# The disk tier wrapper: its vLLM flag, the pruner's size cap, and the private
# directory it makes, prunes and removes around a real fork + exec.

import json
import os
import stat
import subprocess
import sys
import time

import pytest

from panoengine.serve.kv_disk import (
    LOW_WATER,
    filesystem_type,
    parse,
    prune,
    transfer_config,
)

KIB = 1 << 10


def _block(path, kib, when):
    """A block file of `kib` KiB, last written and read at `when`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(os.urandom(kib * KIB))
    os.utime(path, (when, when))
    return path


def _used(root):
    return sum(p.stat().st_blocks * 512 for p in root.rglob("*") if p.is_file())


def test_prune_deletes_least_recent_blocks_down_to_low_water(tmp_path):
    now = time.time()
    blocks = [
        _block(tmp_path / "m_r0" / f"{i:03x}" / "aa_g0" / f"{i}.bin", 64, now - 100 + i)
        for i in range(10)
    ]
    config = tmp_path / "m_config.json"
    config.write_text("{}")
    os.utime(config, (now - 1000, now - 1000))  # older than every block: kept anyway
    partial = tmp_path / "m_r0" / "000" / "aa_g0" / "9.bin.tmp.1"  # being written
    partial.write_bytes(os.urandom(64 * KIB))
    cap = _used(tmp_path) - 1  # just over the cap

    left = prune(str(tmp_path), cap)

    assert left == _used(tmp_path) <= cap * LOW_WATER
    assert config.exists() and partial.exists()
    kept = [b.exists() for b in blocks]
    assert False in kept and kept == sorted(
        kept
    )  # every deleted block is older than every kept one
    assert prune(str(tmp_path), cap) == left  # under the cap: nothing more


@pytest.mark.parametrize(("grown_blocks", "left_blocks"), [(0, 9), (3, 7), (8, 5)])
def test_prune_leaves_room_for_what_was_written_since_the_last_prune(
    tmp_path, grown_blocks, left_blocks
):
    """Room under the cap for as much as one interval wrote, though never below half the
    cap: a burst does not empty the cache."""
    now = time.time()
    for i in range(10):
        _block(tmp_path / f"{i}.bin", 64, now - 100 + i)
    block = _used(tmp_path) // 10
    cap = 10 * block  # the files take all of it, past LOW_WATER: a prune is due

    left = prune(str(tmp_path), cap, last_left=(10 - grown_blocks) * block)

    assert left == left_blocks * block
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        f"{i}.bin" for i in range(10 - left_blocks, 10)
    ]


def test_prune_counts_a_read_after_the_write_as_use(tmp_path):
    now = time.time()
    read_back = _block(tmp_path / "a.bin", 64, now - 100)
    os.utime(read_back, (now - 1, now - 100))  # written first, read since
    written_later = _block(tmp_path / "b.bin", 64, now - 50)

    prune(str(tmp_path), 100 * KIB)

    assert read_back.exists() and not written_later.exists()


def test_filesystem_type_takes_the_longest_mount_point(tmp_path):
    mountinfo = tmp_path / "mountinfo"
    mountinfo.write_text(
        "1 0 0:1 / / rw - overlay overlay rw\n"
        "2 1 259:1 /pf /mnt/kv rw - xfs /dev/nvme0n1 rw\n"
        "3 1 0:2 / /mnt/kv\\040b rw - tmpfs tmpfs rw\n"
    )
    assert filesystem_type("/mnt/kv/pf-kv-x", str(mountinfo)) == "xfs"
    assert filesystem_type("/mnt/kv", str(mountinfo)) == "xfs"
    assert filesystem_type("/mnt/kv b/x", str(mountinfo)) == "tmpfs"
    assert filesystem_type("/mnt/kvx", str(mountinfo)) == "overlay"
    assert filesystem_type("/tmp/kv", str(mountinfo)) == "overlay"


def test_transfer_config_puts_the_directory_under_the_host_tier():
    config = json.loads(transfer_config("/mnt/kv/pf-kv-1"))
    extra = config["kv_connector_extra_config"]
    assert extra["spec_name"] == "TieringOffloadingSpec"
    assert extra["secondary_tiers"] == [{"type": "fs", "root_dir": "/mnt/kv/pf-kv-1"}]
    assert config["kv_load_failure_policy"] == "recompute"
    assert "kv_connector" not in config  # vLLM sets it from --kv-offloading-size


@pytest.mark.parametrize(
    "argv",
    [
        ["--path", "/x", "--size-gib", "1"],  # no command
        ["--path", "/x", "--size-gib", "1", "--", "vllm", "serve"],  # no host tier
        ["--path", "/x", "--size-gib", "0", "--", "vllm", "--kv-offloading-size", "8"],
    ],
)
def test_parse_refuses(argv):
    with pytest.raises(SystemExit):
        parse(argv)


def test_parse_takes_the_offload_flag_in_either_form():
    args, command = parse(
        ["--path", "/x", "--size-gib", "2", "--", "v", "--kv-offloading-size=8"]
    )
    assert (args.path, args.size_gib, command) == (
        "/x",
        2.0,
        ["v", "--kv-offloading-size=8"],
    )


# Stands in for vLLM: records its argv and the directory's mode, writes 3 MiB of
# blocks into the disk tier, and exits once the pruner has deleted some.
_REPLICA = """
import json, os, sys, time
config = json.loads(sys.argv[sys.argv.index("--kv-transfer-config") + 1])
root = config["kv_connector_extra_config"]["secondary_tiers"][0]["root_dir"]
for i in range(3):
    with open(os.path.join(root, f"{i}.bin"), "wb") as f:
        f.write(os.urandom(1 << 20))
    os.utime(os.path.join(root, f"{i}.bin"), (i, i))
deadline = time.time() + 10
while len(os.listdir(root)) == 3 and time.time() < deadline:
    time.sleep(0.05)
json.dump({"argv": sys.argv, "root": root, "mode": os.stat(root).st_mode,
           "left": sorted(os.listdir(root))}, open(os.environ["OUT"], "w"))
"""


def test_wrapper_prunes_beside_the_replica_and_removes_its_directory(tmp_path):
    if filesystem_type(str(tmp_path)) == "overlay":
        pytest.skip(
            "the wrapper refuses an overlay directory (run outside a container)"
        )
    out, where = tmp_path / "out.json", tmp_path / "kv"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "panoengine.serve.kv_disk",
            "--path",
            str(where),
            "--size-gib",
            str(2.5 / 1024),
            "--interval",
            "0.05",
            "--",
            sys.executable,
            "-c",
            _REPLICA,
            "--kv-offloading-size",
            "1",
        ],
        env={**os.environ, "OUT": str(out)},
        check=True,
        timeout=30,
    )
    seen = json.loads(out.read_text())
    assert os.path.dirname(seen["root"]) == str(where)
    assert stat.S_IMODE(seen["mode"]) == 0o700
    assert seen["argv"][-2] == "--kv-transfer-config"
    assert seen["left"] in (["1.bin", "2.bin"], ["2.bin"])  # the oldest went first
    deadline = time.time() + 10
    while os.path.exists(seen["root"]) and time.time() < deadline:
        time.sleep(0.05)
    assert not os.path.exists(seen["root"])  # removed once the replica exited
    assert where.exists()  # the host's own directory stays
