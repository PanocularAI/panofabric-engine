"""Copy a dataset from the workspace's bucket onto this node before training starts.

The control plane runs this once per node, ahead of the trainer::

    PF_DATA_REMOTE=<rclone remote of the dataset's folder> PF_DATA_HASH=<hex>
    python -m panoengine.data_fetch DEST [--cache DIR]

The folder holds ``manifest.json`` and the files under ``files/``. The manifest is
trusted only once its file list hashes to ``PF_DATA_HASH``, the hash the run pinned at
submit. Then exactly the files it lists are copied (anything else in the folder never
reaches the node), each checked against its size and sha256.

The files end up in ``DEST/files``. With ``--cache``, they are kept in
``CACHE/<hash>``, which outlives the job (a Slurm cluster's shared disk, a node's
host cache), and ``DEST`` is a symlink to it: a second run there copies nothing. The
copy is made in a temporary folder renamed into place last, so a folder that is there
was checked in full, and two nodes fetching onto one shared disk keep one copy.

ponytail: nothing is ever evicted from the cache; add an LRU sweep by atime when disks
fill up.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import sys
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

from panoengine.bucket import MANIFEST, Rclone

# One rclone call per batch: keys fetched from the control plane are fixed for a call
# (bucket.Rclone), so no call may outlast them.
BATCH_BYTES = 4 << 30
BATCH_FILES = 2000
# A temporary copy older than this was cut off (its node lost, or killed): removed. One
# still under way on another node is younger.
STALE_S = 2 * 86400.0
_SEGMENT = re.compile(r"[A-Za-z0-9._-]+")

Row = tuple[str, int, str]  # path under files/, size, sha256


class DataError(Exception):
    """The dataset could not be copied or failed its checks; the message says why."""


def dataset_hash(rows: Sequence[Sequence]) -> str:
    """The hash naming a dataset: sha256 of its sorted (path, size, sha256) rows as
    compact ASCII JSON. The control plane computes the same."""
    body = json.dumps(sorted([p, s, h] for p, s, h in rows), separators=(",", ":"),
                      ensure_ascii=True)  # fmt: skip
    return hashlib.sha256(body.encode()).hexdigest()


def _rows(manifest: dict, want: str) -> list[Row]:
    rows = [(str(p), int(s), str(h)) for p, s, h in manifest.get("files", [])]
    if not rows or dataset_hash(rows) != want:
        raise DataError(f"the dataset's manifest does not match its hash {want[:12]}")
    for path, _, _ in rows:  # hashed, so the control plane's own checks held; still
        parts = path.split("/")
        if len(path) > 512 or any(p in (".", "..") or not _SEGMENT.fullmatch(p) for p in parts):
            raise DataError(f"the dataset lists an unsafe path: {path!r}")
    return rows


def _batches(rows: list[Row]) -> Iterator[list[Row]]:
    batch: list[Row] = []
    size = 0
    for row in rows:
        if batch and (size + row[1] > BATCH_BYTES or len(batch) >= BATCH_FILES):
            yield batch
            batch, size = [], 0
        batch.append(row)
        size += row[1]
    if batch:
        yield batch


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def fetch(rclone: Rclone, want: str, target: Path) -> bool:
    """Copy the dataset into ``target`` (``target/files``) unless it is there already.
    True when it was copied."""
    if target.is_dir():
        return False
    manifest = rclone.read_json(MANIFEST)
    rows = _rows(manifest, want)
    target.parent.mkdir(parents=True, exist_ok=True)
    _sweep(target.parent)
    need = sum(size for _, size, _ in rows)
    free = shutil.disk_usage(target.parent).free
    if need > free:
        raise DataError(
            f"the dataset needs {need / 2**30:.1f} GiB and {target.parent} has "
            f"{free / 2**30:.1f} GiB free"
        )
    tmp = Path(tempfile.mkdtemp(prefix=f".fetch-{want[:16]}-", dir=target.parent))
    try:
        done = 0
        for batch in _batches(rows):
            rclone.get_files("files", [path for path, _, _ in batch], tmp / "files")
            done += sum(size for _, size, _ in batch)
            print(f"[data_fetch] copied {done / 2**30:.1f} of {need / 2**30:.1f} GiB", flush=True)
        for path, size, sha in rows:
            f = tmp / "files" / path
            if not f.is_file() or f.stat().st_size != size or _sha256(f) != sha:
                raise DataError(f"{path} in the bucket is not the file the dataset was pushed with")
        (tmp / MANIFEST).write_text(json.dumps(manifest))
        # mkdtemp makes the folder its owner's alone; a cache shared by several accounts
        # (a Slurm cluster's) must be readable by the next run's, as any new folder is.
        umask = os.umask(0)
        os.umask(umask)
        tmp.chmod(0o777 & ~umask)
        try:
            tmp.rename(target)
        except OSError:
            if not target.is_dir():  # else another node or run got there first
                raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return True


def _sweep(cache: Path) -> None:
    for old in cache.glob(".fetch-*"):
        try:
            if time.time() - old.stat().st_mtime > STALE_S:
                shutil.rmtree(old, ignore_errors=True)
        except OSError:
            pass  # another node removed it first


def _link(dest: Path, target: Path) -> None:
    """Point ``dest`` at ``target``. Every node of an island runs this, and on a shared
    working directory they race: a new link is renamed over the old one, never deleted
    first, so a node never sees no link or fails on another node's."""
    if dest.exists() and not dest.is_symlink():
        raise DataError(f"{dest} exists and is not a link to the dataset cache")
    if dest.is_symlink() and dest.resolve() == target.resolve():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".link-{dest.name}-{os.getpid()}-{id(target)}"
    tmp.unlink(missing_ok=True)
    tmp.symlink_to(target, target_is_directory=True)
    os.replace(tmp, dest)


def main(argv: Sequence[str] | None = None, env: Mapping[str, str] = os.environ) -> int:
    p = argparse.ArgumentParser(prog="python -m panoengine.data_fetch")
    p.add_argument("dest", help="where the trainer reads it: DEST/files")
    p.add_argument("--cache", help="keep it in CACHE/<hash> and link DEST to it")
    args = p.parse_args(argv)
    want = env.get("PF_DATA_HASH", "")
    try:
        if not re.fullmatch(r"[0-9a-f]{64}", want) or not env.get("PF_DATA_REMOTE"):
            raise DataError("PF_DATA_REMOTE and PF_DATA_HASH (64 hex digits) must be set")
        dest = Path(args.dest)
        target = Path(args.cache) / want if args.cache else dest
        copied = fetch(Rclone(env["PF_DATA_REMOTE"], env=env), want, target)
        if args.cache:
            _link(dest, target)
    except Exception as e:  # noqa: BLE001  one line for the run's log, then exit 1
        print(f"[data_fetch] FAILED: {e}", file=sys.stderr, flush=True)
        return 1
    print(f"[data_fetch] {want[:12]} -> {target} ({'copied' if copied else 'cached'})", flush=True)
    return 0


if __name__ == "__main__":
    # A cancel sends SIGTERM: end through fetch's cleanup, so no partial copy is left.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    sys.exit(main())
