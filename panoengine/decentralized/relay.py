# Copyright (c) Panocular AI.
#
# Checkpoint distribution for the async-inference swarm: in three pieces 
# that share one module because they share one wire format:
#
#   - Sharding: split a *serialized checkpoint* into size-balanced byte
#     pieces with a SHA-256-per-shard manifest, so a relay tier can
#     store/stream them independently and a fetcher can verify each piece
#     before reassembling. Unrelated to model/optimizer sharding (FSDP/TP) --
#     operates on a plain CPU state dict, after it's already been gathered
#     full (e.g. into a BackgroundPublisher's host buffers).
#   - RelayServer: a CDN-like CPU relay node sitting between one trainer and
#     many inference workers, so the trainer never serves every worker's
#     weight pulls itself and workers never need the trainer's address
#     directly. Stores shards in files -- /dev/shm when RAM has room, else
#     disk -- with manifests in memory, and keeps only the last
#     ``retain_last`` versions (matching the paper).
#   - RelayClient: the publisher/fetcher counterpart. Tracks a per-relay
#     success_rate/bandwidth EMA and picks a relay *probabilistically
#     weighted by success_rate x bandwidth* rather than always the fastest --
#     the paper's exact rule, which keeps one flaky-but-occasionally-fast
#     relay from permanently starving the others.
#   - BackgroundPublisher: the trainer-side upload, run on a thread so
#     training pauses only for the device->host copy. After the first version
#     it publishes most versions as a lossless patch on the one before
#     (weight_patch), with a full copy every few versions.
#   - Site relays: a RelayServer with an ``upstream`` relay pulls each shard
#     from it once, on the first request, and streams it to every fetcher on
#     its site while the bytes still arrive (site_relay). Fetchers keep taking
#     manifests from the hub relay, so the bytes of a site relay are checked
#     against the hub's checksums, and fall back to the hub when it fails.
#
# Needs torch (state-dict tensors) but never the torchtitan training stack or
# vLLM, so the standalone relay-server process stays CPU-only, like heloco's
# parameter server (parameter_server.py). Run one relay node per box with:
#   python -m panoengine.decentralized.relay --port 8765

import argparse
import asyncio
import contextlib
import dataclasses
import hashlib
import hmac
import json
import logging
import math
import os
import random
import re
import shutil
import signal
import socket
import tempfile
import threading
import time
import weakref
from dataclasses import dataclass, field
from pathlib import Path

import aiohttp
import numpy as np
import torch
from aiohttp import web

from panoengine.decentralized import weight_patch
from panoengine.decentralized.async_diloco import _byte_ranges, hub_connections
from panoengine.decentralized.wire_format import (
    FORMAT_HEAD,
    WireFormatError,
    check_format,
)

logger = logging.getLogger(__name__)

_EMA_ALPHA = 0.3
_RELAY_KEY = web.AppKey("relay")
_UPLOAD_CHUNK = 4 << 20
# Site cache (RelayClient.site_cache_dir): how often a fetcher re-checks shards
# another fetcher is downloading, how often a downloader refreshes its claim, and
# how long an unrefreshed claim is trusted before another fetcher takes it over.
_SITE_POLL_S = 2.0
_SITE_HEARTBEAT_S = 10.0
_SITE_CLAIM_STALE_S = 120.0
# A site cache dir: "v" for a full copy, "p" for a patch, the version, a content tag.
_SITE_DIR = re.compile(r"[vp](\d+)-[0-9a-f]{12}")
# Site relays: how often one tells its upstream relay where it is, and how long the
# upstream names it to fetchers without hearing from it.
_SITE_REGISTER_S = 30.0
_SITE_TTL_S = 90.0
# How long a fetcher leaves its site relay alone after it failed (gone, unreachable,
# or bytes that do not check out), taking every shard from the hub relay meanwhile.
_SITE_RELAY_BACKOFF_S = 300.0
_RELAY_URL = re.compile(r"https?://[^\s/]{1,255}")
#: Where a site relay and the fetchers of its run read the token it asks for: a site
#: relay listens on a machine others can reach, the hub relay only behind the run's link.
RELAY_TOKEN_ENV = "ASYNC_INFERENCE_RELAY_TOKEN"


# --------------------------------------------------------------------- #
# Sharding: checkpoint <-> verified byte shards.
# --------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class CheckpointManifest:
    """Describes one published checkpoint version: enough for a fetcher to
    know how many shards to ask for and verify each one it receives.

    A full copy's shards hold the weights (SHARD_FORMAT). A patch's shards hold
    what changed since version ``base`` (PATCH_FORMAT), and ``digest`` is
    weight_patch.digest of the patched weights, so a fetcher checks the weights
    it assembled and not only the bytes it downloaded. A publisher that sends
    patches also gives a full copy's digest: fetchers keep only such a version
    as the base for the patches to come. A full copy may carry
    ``patch``, the same version as a patch, whose shards follow its own on the
    relay from ``first_shard`` on: a fetcher that holds the version before
    then never downloads the full copy."""

    version: int
    num_shards: int
    shard_checksums: list[str] = field(default_factory=list)
    shard_sizes: list[int] = field(default_factory=list)
    base: int | None = None
    digest: str = ""
    first_shard: int = 0
    patch: "CheckpointManifest | None" = None

    def all_shards(self) -> int:
        """How many shards the relay holds for this version."""
        return self.num_shards + (self.patch.num_shards if self.patch else 0)

    def to_json(self) -> dict:
        return {
            "version": self.version,
            "num_shards": self.num_shards,
            "shard_checksums": self.shard_checksums,
            "shard_sizes": self.shard_sizes,
            # Always there, null on a full copy: a publisher reads a manifest
            # without it as a relay that predates patches (takes_patches_on).
            "base": self.base,
            "digest": self.digest,
            "first_shard": self.first_shard,
            "patch": self.patch.to_json() if self.patch else None,
        }

    @classmethod
    def from_json(cls, data: dict) -> "CheckpointManifest":
        """Raises ValueError unless ``data`` describes ``num_shards`` shards."""
        try:
            manifest = cls(
                version=int(data["version"]),
                num_shards=int(data["num_shards"]),
                shard_checksums=[str(c) for c in data["shard_checksums"]],
                shard_sizes=[int(n) for n in data["shard_sizes"]],
                base=None if data.get("base") is None else int(data["base"]),
                digest=str(data.get("digest", "")),
                first_shard=int(data.get("first_shard", 0)),
                patch=cls.from_json(data["patch"]) if data.get("patch") else None,
            )
        except (KeyError, TypeError, OverflowError, RecursionError) as exc:
            raise ValueError(f"not a checkpoint manifest: {exc!r}") from exc
        if not (manifest.num_shards == len(manifest.shard_checksums)
                == len(manifest.shard_sizes)):
            raise ValueError("a checkpoint manifest lists one checksum and size per shard")
        if manifest.base is not None and not manifest.digest:
            raise ValueError("a patch's manifest gives the digest of the weights it makes")
        if manifest.patch is not None and (
                manifest.base is not None or manifest.patch.base is None
                or manifest.patch.first_shard != manifest.num_shards):
            raise ValueError("only a full copy carries a patch, and its shards follow")
        return manifest


def _partition_names(sizes: dict[str, int], num_shards: int) -> list[list[str]]:
    """Greedy size-balanced bin-packing of names into num_shards groups by their
    byte ``sizes``: sort descending, always add to the currently lightest bin.
    Deterministic given a deterministic dict iteration order."""
    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    names = sorted(sizes, key=sizes.__getitem__, reverse=True)
    bins: list[list[str]] = [[] for _ in range(num_shards)]
    bin_bytes = [0] * num_shards
    for name in names:
        idx = min(range(num_shards), key=lambda i: bin_bytes[i])
        bins[idx].append(name)
        bin_bytes[idx] += sizes[name]
    return bins


#: A shard is a JSON line, {"format": SHARD_FORMAT, "tensors": [[name, dtype, shape],
#: ...]}, then the tensors' raw bytes in that order.
SHARD_FORMAT = "panoengine-checkpoint/1"
_SHARD_DTYPES = {
    str(dtype).removeprefix("torch."): dtype
    for dtype in (
        torch.float64, torch.float32, torch.float16, torch.bfloat16, torch.complex64,
        torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8, torch.bool,
    )
}


def _encode_shard(
    entries: list[tuple[str, torch.Tensor]], fmt: str = SHARD_FORMAT
) -> memoryview:
    """One shard of named tensors in format ``fmt``, each tensor copied once. Raises
    ValueError for a dtype a shard cannot hold. torch copies without holding the
    interpreter lock, so the trainer or server this runs beside goes on meanwhile."""
    names = [[n, str(t.dtype).removeprefix("torch."), t.shape] for n, t in entries]
    if unknown := {dtype for _, dtype, _ in names} - _SHARD_DTYPES.keys():
        raise ValueError(f"a checkpoint shard cannot hold {', '.join(sorted(unknown))}")
    head = (json.dumps({"format": fmt, "tensors": names}) + "\n").encode()
    shard = torch.empty(len(head) + sum(t.nbytes for _, t in entries), dtype=torch.uint8)
    shard[: len(head)] = torch.frombuffer(bytearray(head), dtype=torch.uint8)
    offset = len(head)
    for _, t in entries:
        if t.nbytes:
            raw = t.detach().contiguous().view(-1).view(torch.uint8)
            shard[offset : offset + t.nbytes].copy_(raw)
            offset += t.nbytes
    return shard.numpy().data


def _decode_shard(data: bytes) -> dict[str, torch.Tensor]:
    """The tensors of a checkpoint shard, by name (see _decode_entries)."""
    return dict(_decode_entries(data, SHARD_FORMAT))


def _decode_entries(data: bytes, fmt: str) -> list[tuple[str, torch.Tensor]]:
    """The named tensors of a shard in format ``fmt``, in order, each checked against
    the bytes that are there before it is allocated. Raises WireFormatError for
    another format, ValueError for a shard that does not hold what its first line
    says."""
    check_format(data, fmt)
    head = re.match(rb"[^\n]*\n", data)
    if head is None:
        raise ValueError("a shard that ends in its first line")
    offset = head.end()
    tensors: list[tuple[str, torch.Tensor]] = []
    try:
        specs = [
            (str(name), _SHARD_DTYPES[dtype], [int(n) for n in shape])
            for name, dtype, shape in json.loads(head[0])["tensors"]
        ]
    except (ValueError, KeyError, TypeError, RecursionError, OverflowError) as exc:
        raise ValueError(f"a shard whose first line does not list tensors: {exc!r}") from exc
    for name, dtype, shape in specs:
        if not all(0 <= n < 2**63 for n in shape):
            raise ValueError(f"shard tensor {name!r} has the shape {shape}")
        nbytes = dtype.itemsize * math.prod(shape)
        if nbytes > len(data) - offset:
            raise ValueError(f"shard tensor {name!r} needs {nbytes} bytes, "
                             f"{len(data) - offset} are left")
        raw = torch.empty(nbytes, dtype=torch.uint8)
        np.copyto(raw.numpy(), np.frombuffer(data, np.uint8, nbytes, offset))
        tensors.append((name, raw.view(dtype).view(shape)))
        offset += nbytes
    if offset != len(data):
        raise ValueError(f"{len(data) - offset} bytes after the shard's last tensor")
    return tensors


def shard_state_dict(
    state_dict: dict[str, torch.Tensor], num_shards: int
) -> list[memoryview]:
    """Split a full CPU state dict into ``num_shards`` size-balanced shards,
    each holding its assigned parameters in SHARD_FORMAT. A shard may be empty
    (fewer params than shards): valid, and reassembles to nothing."""
    sizes = {name: t.nbytes for name, t in state_dict.items()}
    return [
        _encode_shard([(name, state_dict[name]) for name in names])
        for names in _partition_names(sizes, num_shards)
    ]


#: A patch shard is a shard in this format whose tensors come in pairs under a
#: weight's name: the positions that changed, then their new values (weight_patch).
PATCH_FORMAT = "panoengine-patch/1"


def shard_patch(patch: weight_patch.Patch, num_shards: int) -> list[memoryview]:
    """Split a patch into ``num_shards`` size-balanced PATCH_FORMAT shards."""
    sizes = {name: where.nbytes + values.nbytes for name, (where, values) in patch.items()}
    return [
        _encode_shard([(name, t) for name in names for t in patch[name]], PATCH_FORMAT)
        for names in _partition_names(sizes, num_shards)
    ]


def _decode_patch(data: bytes) -> weight_patch.Patch:
    entries = _decode_entries(data, PATCH_FORMAT)
    pairs = list(zip(entries[::2], entries[1::2]))
    if len(entries) % 2 or any(where[0] != values[0] for where, values in pairs):
        raise ValueError("a patch shard lists each weight's positions, then its values")
    return {name: (where, values) for (name, where), (_, values) in pairs}


def build_manifest(
    version: int, shard_bytes: list[bytes], *, base: int | None = None, digest: str = "",
    first_shard: int = 0,
) -> CheckpointManifest:
    """Compute the SHA-256 checksum + size of each shard for a manifest a
    fetcher can verify against before trusting the reassembled state dict.
    ``base``, ``digest`` and ``first_shard`` describe a patch (CheckpointManifest)."""
    checksums = [hashlib.sha256(b).hexdigest() for b in shard_bytes]
    sizes = [len(b) for b in shard_bytes]
    return CheckpointManifest(
        version=version,
        num_shards=len(shard_bytes),
        shard_checksums=checksums,
        shard_sizes=sizes,
        base=base,
        digest=digest,
        first_shard=first_shard,
    )


class ShardIntegrityError(RuntimeError):
    """A fetched shard's checksum didn't match the manifest -- corrupted in
    transit or from a misbehaving/stale relay. Caller should retry a
    different relay rather than trust the payload."""


def verify_shard(shard_idx: int, data: bytes, manifest: CheckpointManifest) -> None:
    if shard_idx < 0 or shard_idx >= manifest.num_shards:
        raise ShardIntegrityError(
            f"shard index {shard_idx} out of range for manifest with "
            f"{manifest.num_shards} shards"
        )
    checksum = hashlib.sha256(data).hexdigest()
    expected = manifest.shard_checksums[shard_idx]
    if checksum != expected:
        raise ShardIntegrityError(
            f"shard {shard_idx} checksum mismatch (version={manifest.version}): "
            f"got {checksum}, expected {expected}"
        )


def reassemble_state_dict(
    shard_bytes: list[bytes], manifest: CheckpointManifest, *, consume: bool = False
) -> dict[str, torch.Tensor]:
    """Verify every shard against the manifest, then merge into one state
    dict. Raises ShardIntegrityError on the first checksum mismatch or a
    shard-count mismatch, and WireFormatError on a shard in another format --
    never returns a partially-trusted result.

    ``consume`` drops each shard's bytes from the list as soon as they are
    loaded, so the peak is the state dict plus ONE shard instead of both in
    full."""
    if len(shard_bytes) != manifest.num_shards:
        raise ShardIntegrityError(
            f"expected {manifest.num_shards} shards, got {len(shard_bytes)}"
        )
    merged: dict[str, torch.Tensor] = {}
    for idx in range(len(shard_bytes)):
        data = shard_bytes[idx]
        if consume:
            shard_bytes[idx] = None
        verify_shard(idx, data, manifest)
        merged.update(_decode_shard(data))
        del data
    return merged


def patch_state_dict(
    state: dict[str, torch.Tensor], shard_bytes: list[bytes], manifest: CheckpointManifest
) -> None:
    """Apply patch version ``manifest`` to ``state``, the weights of
    ``manifest.base``, in place. Raises ShardIntegrityError when a shard fails
    its checksum, or the patch does not fit ``state`` or does not make the
    weights that were published (``state`` is then half-written);
    WireFormatError for a shard in another format."""
    if len(shard_bytes) != manifest.num_shards:
        raise ShardIntegrityError(
            f"expected {manifest.num_shards} shards, got {len(shard_bytes)}"
        )
    patch: weight_patch.Patch = {}
    for idx, data in enumerate(shard_bytes):
        verify_shard(idx, data, manifest)
        patch.update(_decode_patch(data))
    try:
        weight_patch.apply(state, patch)
    except (ValueError, IndexError) as exc:
        raise ShardIntegrityError(f"version {manifest.version}: {exc}") from exc
    if weight_patch.digest(state) != manifest.digest:
        raise ShardIntegrityError(
            f"version {manifest.version} patched onto version {manifest.base} "
            "is not the weights that were published"
        )


# --------------------------------------------------------------------- #
# RelayServer: one relay node.
# --------------------------------------------------------------------- #


_RAM_SPOOL = Path("/dev/shm")
#: A version is spooled in RAM only while RAM has this many times its size
#: free, so the retained versions never squeeze the host or its cgroup.
_RAM_HEADROOM = 4
#: A version some fetcher touched (manifest or shard) this recently is still
#: being downloaded, so eviction spares it beyond ``retain_last``.
_IN_USE_S = 300.0


def _ram_room() -> int:
    """Bytes a RAM-backed spool may take: the least of the tmpfs's free space,
    the host's available memory, and the headroom under every memory limit on
    this process's cgroup (tmpfs pages count against them). 0 when there is no
    /dev/shm or those limits can't be read, so the spool goes to disk."""
    try:
        room = [shutil.disk_usage(_RAM_SPOOL).free]
        with open("/proc/meminfo") as f:
            room += [int(line.split()[1]) * 1024 for line in f
                     if line.startswith("MemAvailable:")]
        room += _cgroup_headroom()
    except (OSError, ValueError):
        return 0
    return min(room)


def _cgroup_headroom(proc_cgroup: Path = Path("/proc/self/cgroup"),
                     root: Path = Path("/sys/fs/cgroup")) -> list[int]:
    """The headroom under each memory limit on this process's cgroup and the ones
    above it (none without a limit), from cgroup v2 or v1's memory controller. A
    Slurm job sees the host's tree, where its limit sits deep below the root.
    Raises ValueError when the process has no memory cgroup to read."""
    for line in proc_cgroup.read_text().splitlines():
        _, controllers, path = line.split(":", 2)
        if controllers == "":
            base, cap_file, used_file = root, "memory.max", "memory.current"
        elif "memory" in controllers.split(","):  # listed before v2's line on a hybrid
            base, cap_file, used_file = (
                root / "memory", "memory.limit_in_bytes", "memory.usage_in_bytes")
        else:
            continue
        own = Path(path.lstrip("/"))
        if not (base / own).is_dir():
            # A container without a cgroup namespace of its own: its cgroup is the root.
            own = Path(".")
        room = []
        for d in (base / p for p in (own, *own.parents)):
            if (d / cap_file).exists() and (cap := (d / cap_file).read_text().strip()) != "max":
                room.append(int(cap) - int((d / used_file).read_text()))
        return room
    raise ValueError("no memory cgroup for this process")


def _sweep_dead_spools(base: Path) -> None:
    """Remove spools left by relays that died without cleanup (SIGKILL, OOM):
    one in RAM pins up to ``retain_last`` checkpoints of memory until reboot.
    Judges only spools this host's relays wrote (``.owner`` = "host pid"), so
    a relay in another PID namespace sharing the dir is never touched."""
    host = socket.gethostname()
    for spool in base.glob("pf-relay-*"):
        try:
            owner_host, pid = (spool / ".owner").read_text().split()
            os.kill(int(pid), 0)
        except ProcessLookupError:
            if owner_host == host:
                shutil.rmtree(spool, ignore_errors=True)
        except (OSError, ValueError):
            pass  # alive under another user, or not a spool of ours


class RelayServer:
    """Shard/manifest store for one relay node: shards in files, manifests in
    memory.

    Files, not Python memory, because the store holds whole checkpoints: ~18 GB
    per version for a 9B model in bf16, ``retain_last`` versions of them. The
    in-memory store this replaced grew to 13.3 GB on a 16 GB hub and was
    OOM-killed mid-publish (run 817f7f419fab); the trainer only saw "Server
    disconnected". Uploads stream into a temp file renamed into place, so a
    shard is visible only once complete; downloads go out with sendfile.

    ``spool_dir=None`` picks per version: RAM (/dev/shm) when it has room
    (see ``_RAM_HEADROOM``), else a temp dir on disk -- both private and
    removed with the server. RAM matters on a big hub: on the dev box's root
    disk the trainer's upload ran at ~115 MB/s (164 s per 18 GB publish,
    longer than a 68 s window, so 2 of 3 publishes were skipped; run
    a8acf96f4daa) against ~1.5 GB/s into /dev/shm. A small hub can't fit
    the versions in RAM and keeps the disk. An explicit ``spool_dir`` holds
    every version.

    With ``upstream`` it is a site relay: it takes no publishes and holds what
    its fetchers asked for, each shard pulled from ``upstream`` once and streamed
    to every request for it while it lands (_Pull), checked against the
    upstream's checksum before it is kept.

    Any relay also tells fetchers where their site's relay is (/site_relay), once
    that relay registered with the run's ``token``. A site relay asks it of every
    request; the hub relay only of a site relay registering.

    Not thread-safe by locking (aiohttp's default single-threaded event loop
    serializes handler bodies between awaits, which is enough here since
    nothing awaits mid-mutation) but IS safe under normal aiohttp concurrency
    for that reason.
    """

    def __init__(
        self, retain_last: int = 5, spool_dir: str | None = None, *,
        upstream: str | None = None, token: str = "",
    ):
        self.retain_last = retain_last
        self.spool_dir = Path(spool_dir) if spool_dir is not None else None
        if self.spool_dir is not None:
            self.spool_dir.mkdir(parents=True, exist_ok=True)
        self.upstream = upstream.rstrip("/") if upstream else None
        self.token = token
        self._roots: dict[Path, Path] = {}  # base -> this server's private spool
        self._dirs: dict[int, Path] = {}
        self._landed: dict[int, set[int]] = {}
        self._manifests: dict[int, CheckpointManifest] = {}
        self._touched: dict[int, float] = {}  # version -> last fetcher access
        self._pulls: dict[tuple[int, int], _Pull] = {}  # (version, shard) landing now
        self._sites: dict[str, tuple[str, float]] = {}  # site -> (its relay, last heard)
        self._session: aiohttp.ClientSession | None = None

    def _private_root(self, base: Path) -> Path:
        if base not in self._roots:
            _sweep_dead_spools(base)
            root = Path(tempfile.mkdtemp(prefix="pf-relay-", dir=base))
            (root / ".owner").write_text(f"{socket.gethostname()} {os.getpid()}")
            weakref.finalize(self, shutil.rmtree, root, True)
            self._roots[base] = root
        return self._roots[base]

    def _spool_root(self, nbytes: int) -> Path:
        if self.spool_dir is not None:
            return self.spool_dir
        if _ram_room() >= _RAM_HEADROOM * nbytes:
            return self._private_root(_RAM_SPOOL)
        return self._private_root(Path(tempfile.gettempdir()))

    def _version_dir(self, version: int) -> Path:
        return self._dirs[version]

    def latest_version(self) -> int | None:
        """The newest version whose shards have ALL landed. A publish posts its
        manifest before its shards, so the newest manifest can name shards still
        in flight (or never coming: a trainer that exits mid-publish); a fetcher
        handed it gets 404s and re-downloads the shards that did land on every
        retry."""
        complete = [v for v in self._manifests if self.complete_manifest(v)]
        return max(complete) if complete else None

    def latest_full_version(self) -> int | None:
        """The newest complete full copy: what a fetcher that predates patches
        is offered, and where every newer patch's chain starts."""
        full = [v for v, m in self._manifests.items()
                if m.base is None and self.complete_manifest(v)]
        return max(full, default=None)

    def complete_manifest(self, version: int) -> CheckpointManifest | None:
        """``version``'s manifest once all its shards have landed, else None."""
        m = self._manifests.get(version)
        return m if m is not None and len(self._landed.get(version, ())) == m.all_shards() else None

    def touch(self, version: int) -> None:
        """Note a fetcher reading ``version``, which keeps it from eviction."""
        self._touched[version] = time.monotonic()

    def _evict_old(self) -> None:
        if len(self._manifests) <= self.retain_last:
            return
        keep = set(sorted(self._manifests, reverse=True)[: self.retain_last])
        now = time.monotonic()
        keep |= {v for v, t in self._touched.items() if now - t < _IN_USE_S}
        # A patch is useless without every version back to its full copy.
        full = self.latest_full_version()
        if full is not None and any(
                m.base is not None and v > full for v, m in self._manifests.items()):
            keep |= {v for v in self._manifests if v >= full}
        for version in list(self._manifests):
            if version not in keep:
                self._drop(version)

    def _drop(self, version: int) -> None:
        self._manifests.pop(version, None)
        self._landed.pop(version, None)
        self._touched.pop(version, None)
        # A pull still landing for it fails when it ends (_fill); no new request joins it.
        for key in [k for k in self._pulls if k[0] == version]:
            del self._pulls[key]
        # A download already streaming one of these files keeps its
        # open fd, so unlinking never cuts a transfer short.
        if (vdir := self._dirs.pop(version, None)) is not None:
            shutil.rmtree(vdir, ignore_errors=True)

    def publish_manifest(self, version: int, manifest: CheckpointManifest) -> None:
        self._manifests[version] = manifest
        self._landed.setdefault(version, set())
        # Evict first: the versions it frees count toward this one's room.
        self._evict_old()
        if version in self._manifests and version not in self._dirs:
            nbytes = sum(manifest.shard_sizes) + sum(manifest.patch.shard_sizes
                                                     if manifest.patch else ())
            root = self._spool_root(nbytes)
            self._dirs[version] = root / str(version)
            self._dirs[version].mkdir(exist_ok=True)
            logger.info("spooling v%d (%.2f GB) in %s", version, nbytes / 1e9, root)

    def new_shard_file(self, version: int, idx: int) -> Path:
        """A temp file in ``version``'s spool dir to stream shard ``idx`` into;
        publish_shard_file then commits it."""
        if version not in self._manifests:
            raise KeyError(f"no manifest published for version {version}")
        fd, tmp = tempfile.mkstemp(dir=self._version_dir(version),
                                   prefix=f".{idx}.", suffix=".part")
        os.close(fd)
        return Path(tmp)

    def publish_shard_file(self, version: int, idx: int, tmp: Path) -> None:
        """Commit a fully written temp file as shard ``idx`` of ``version``."""
        if version not in self._manifests:  # evicted while it uploaded
            tmp.unlink(missing_ok=True)
            raise KeyError(f"no manifest published for version {version}")
        os.replace(tmp, self._version_dir(version) / str(idx))
        self._landed[version].add(idx)

    def publish_shard(self, version: int, idx: int, data: bytes) -> None:
        tmp = self.new_shard_file(version, idx)
        tmp.write_bytes(data)
        self.publish_shard_file(version, idx, tmp)

    def get_manifest(self, version: int) -> CheckpointManifest | None:
        return self._manifests.get(version)

    def shard_path(self, version: int, idx: int) -> Path | None:
        if idx not in self._landed.get(version, ()):
            return None
        return self._version_dir(version) / str(idx)

    def get_shard(self, version: int, idx: int) -> bytes | None:
        path = self.shard_path(version, idx)
        return path.read_bytes() if path is not None else None

    def app(self) -> web.Application:
        # client_max_size=0 disables aiohttp's default 1MB body cap: a
        # checkpoint shard is state_dict_bytes / num_shards, routinely
        # hundreds of MB to low GBs -- far past the default even for the
        # smallest model this swarm supports. Relay workers are already
        # trusted (no TOPLOC-style admission check), so an unbounded body
        # size adds no new trust assumption.
        app = web.Application(
            client_max_size=0,
            middlewares=[_check_token] if self.upstream is not None and self.token else [])
        app[_RELAY_KEY] = self
        sites = [web.post("/site_relay", _handle_register_site),
                 web.get("/site_relay", _handle_site_relay)]
        if self.upstream is not None:
            app.on_cleanup.append(self._close_session)
            app.add_routes([
                *sites,
                web.get("/manifest/{version}", _handle_mirror_manifest),
                web.get("/shard/{version}/{idx}", _handle_mirror_shard),
            ])
            return app
        app.add_routes(
            [
                *sites,
                web.post("/publish/{version}/manifest", _handle_publish_manifest),
                web.post("/publish/{version}/shard/{idx}", _handle_publish_shard),
                web.get("/manifest/latest", _handle_manifest_latest),
                web.get("/manifest/{version}", _handle_manifest_version),
                web.get("/shard/{version}/{idx}", _handle_get_shard),
            ]
        )
        return app

    # ----------------------------------------------------------------- #
    # Site relay: pull from the upstream relay, stream while it lands.
    # ----------------------------------------------------------------- #

    def register_site(self, site: str, url: str) -> None:
        if self._sites.get(site, ("",))[0] != url:
            logger.info("site relay for %s at %s", site, url)
        self._sites[site] = (url, time.monotonic())

    def site_relay(self, site: str) -> str | None:
        """Where ``site``'s relay is, while it keeps saying so (register_site)."""
        url, heard = self._sites.get(site, ("", -math.inf))
        return url if time.monotonic() - heard <= _SITE_TTL_S else None

    def _client(self) -> aiohttp.ClientSession:
        if self._session is None:  # made in the server's loop, on first use
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=120),
                headers={"Authorization": f"Bearer {self.token}"} if self.token else None)
        return self._session

    async def _close_session(self, _app: web.Application) -> None:
        if self._session is not None:
            await self._session.close()

    async def upstream_manifest(self, which: str) -> CheckpointManifest:
        """``which`` ("latest" or a version) as the upstream relay has it, kept so this
        relay can pull its shards. A version the upstream now holds with other content
        (published again under the same number) replaces the one kept. Raises
        aiohttp.ClientError when the upstream does not answer with one."""
        async with self._client().get(f"{self.upstream}/manifest/{which}",
                                      params={"patches": "1"}) as resp:
            resp.raise_for_status()
            data = await resp.json()
        try:
            manifest = CheckpointManifest.from_json(data)
        except ValueError as exc:
            raise aiohttp.ClientPayloadError(f"upstream manifest: {exc}") from exc
        if self._manifests.get(manifest.version) != manifest:
            self._drop(manifest.version)
            self.publish_manifest(manifest.version, manifest)
        # The one kept, which a pull of its shards holds on to (_fill).
        return self._manifests.get(manifest.version, manifest)

    async def pull(self, version: int, idx: int, checksum: str = "") -> "_Pull | None":
        """Shard ``idx`` of ``version`` landing from the upstream relay, or None once
        it has landed (shard_path). ``checksum``: the one the fetcher holds, so a
        version kept from an earlier publish is asked for again. Raises LookupError
        when the upstream holds no such shard, aiohttp.ClientError when it fails."""
        manifest = self._manifests.get(version)
        spec = _shard_spec(manifest, idx) if manifest is not None else None
        if spec is None or checksum not in ("", spec[1]):
            manifest = await self.upstream_manifest(str(version))
            spec = _shard_spec(manifest, idx)
        if spec is None or checksum not in ("", spec[1]):
            raise LookupError(f"the upstream relay has no shard {idx} of version {version} "
                              "with that checksum")
        if self.shard_path(version, idx) is not None:
            return None
        if (pull := self._pulls.get((version, idx))) is None:
            # Split as a fetcher splits its download from the hub (RelayClient._fetch_shards),
            # so a long path to the hub is no slower through the site relay.
            shards = manifest.num_shards if idx < manifest.num_shards else manifest.patch.num_shards
            pull = _Pull(self.new_shard_file(version, idx), spec[0],
                         _byte_ranges(spec[0], -(-hub_connections() // shards)))
            self._pulls[version, idx] = pull
            pull.task = asyncio.ensure_future(self._fill(version, idx, manifest, spec[1], pull))
        return pull

    async def _fill(
        self, version: int, idx: int, manifest: CheckpointManifest, checksum: str, pull: "_Pull"
    ) -> None:
        """Download ``pull`` from the upstream relay, all its ranges at once, and keep
        it once it checks out."""
        try:
            fd = os.open(pull.path, os.O_WRONLY)
            try:
                # No cancelling the rest when one range fails: a write of theirs may be
                # in a thread, which the fd must outlive. They fail soon too, or end.
                ends = await asyncio.gather(
                    *(self._pull_range(version, idx, pull, part, fd)
                      for part in range(len(pull.ranges))),
                    return_exceptions=True)
            finally:
                os.close(fd)
            if failed := [e for e in ends if e is not None]:
                raise failed[0]
            if pull.got != pull.size or await asyncio.to_thread(_sha256_of, pull.path) != checksum:
                raise ShardIntegrityError(f"{pull.got} bytes that fail its checksum")
            if self._manifests.get(version) is not manifest:
                raise KeyError("its version was dropped or published again meanwhile")
            self.publish_shard_file(version, idx, pull.path)
            state = "landed"
        except (aiohttp.ClientError, asyncio.TimeoutError, ShardIntegrityError, KeyError,
                OSError) as exc:
            logger.warning("site relay: v%d shard %d from %s: %s",
                           version, idx, self.upstream, exc)
            pull.path.unlink(missing_ok=True)
            state = "failed"
        # Before anything awaits: a request now finds the shard landed, or pulls it anew.
        if self._pulls.get((version, idx)) is pull:
            del self._pulls[version, idx]
        await pull.end(state)

    async def _pull_range(
        self, version: int, idx: int, pull: "_Pull", part: int, fd: int
    ) -> None:
        start, end = pull.ranges[part]
        whole = (start, end) == (0, pull.size)
        headers = None if whole else {"Range": f"bytes={start}-{end - 1}"}
        async with self._client().get(
                f"{self.upstream}/shard/{version}/{idx}", headers=headers) as resp:
            if resp.status != (200 if whole else 206):
                raise aiohttp.ClientResponseError(
                    resp.request_info, resp.history, status=resp.status, message=resp.reason)
            pos = start
            async for chunk in resp.content.iter_chunked(_UPLOAD_CHUNK):
                if pos + len(chunk) > end:
                    raise ShardIntegrityError("more bytes than its manifest says")
                # A thread, as uploads do: a slow disk must not stall the loop.
                await asyncio.to_thread(os.pwrite, fd, chunk, pos)
                pos += len(chunk)
                await pull.grew(part, len(chunk))

    async def keep_registered(self, site: str, url: str) -> None:
        """Tell the upstream relay, again and again, that this relay serves ``site``
        at ``url``. Runs until cancelled."""
        while True:
            try:
                async with self._client().post(f"{self.upstream}/site_relay",
                                               json={"site": site, "url": url}) as resp:
                    resp.raise_for_status()
            except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                logger.warning("site relay: %s did not take its address: %s", self.upstream, exc)
            await asyncio.sleep(_SITE_REGISTER_S)


def _shard_spec(manifest: CheckpointManifest, idx: int) -> tuple[int, str] | None:
    """Relay shard ``idx``'s size and checksum, the patch's that follow a full copy's
    included; None when the version has no such shard."""
    parts = [manifest, *([manifest.patch] if manifest.patch else [])]
    sizes = [n for part in parts for n in part.shard_sizes]
    checksums = [c for part in parts for c in part.shard_checksums]
    return (sizes[idx], checksums[idx]) if 0 <= idx < len(sizes) else None


def _sha256_of(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class _Pull:
    """A shard a site relay is downloading from its upstream, in ``ranges`` at once.
    Every request for it streams from the file as it grows from the start, so a
    fetcher has the bytes moments after the relay does, not after the whole shard."""

    def __init__(self, path: Path, size: int, ranges: list[tuple[int, int]]):
        self.path = path
        self.size = size
        self.ranges = ranges
        self._landed = [0] * len(ranges)  # bytes written of each range
        self.got = 0  # bytes written from the start with no gap
        self.state = "pulling"  # then "landed" or "failed"
        self.task: asyncio.Future | None = None
        self._moved = asyncio.Condition()

    async def grew(self, part: int, nbytes: int) -> None:
        async with self._moved:
            self._landed[part] += nbytes
            self.got = next((a + n for (a, b), n in zip(self.ranges, self._landed)
                             if a + n < b), self.size)
            self._moved.notify_all()

    async def end(self, state: str) -> None:
        async with self._moved:
            self.state = state
            self._moved.notify_all()

    async def stream(self, request: web.Request) -> web.StreamResponse:
        """The response to ``request``: the whole shard, or the byte range it asks for.
        Cut short when the download fails, so the fetcher tries elsewhere."""
        try:
            wanted = request.http_range
        except ValueError:
            wanted = slice(-1, None)
        start = wanted.start or 0
        stop = self.size if wanted.stop is None else wanted.stop
        if not 0 <= start <= stop <= self.size:
            return web.Response(status=416, text=f"the shard has {self.size} bytes")
        # Opened before anything awaits: the file is renamed when it lands, and an
        # open file follows it.
        with open(self.path, "rb") as f:
            ranged = "Range" in request.headers
            resp = web.StreamResponse(status=206 if ranged else 200)
            resp.content_length = stop - start
            if ranged:
                resp.headers["Content-Range"] = f"bytes {start}-{stop - 1}/{self.size}"
            await resp.prepare(request)
            pos = start
            while pos < stop:
                async with self._moved:
                    await self._moved.wait_for(
                        lambda: self.got > pos or self.state != "pulling")
                if self.state == "failed":
                    # Cut short: the fetcher gets too few bytes and tries elsewhere.
                    if request.transport is not None:
                        request.transport.close()
                    return resp
                f.seek(pos)
                data = await asyncio.to_thread(
                    f.read, min(self.got, stop, pos + _UPLOAD_CHUNK) - pos)
                await resp.write(data)
                pos += len(data)
            await resp.write_eof()
        return resp


async def _handle_publish_manifest(request: web.Request) -> web.Response:
    relay: RelayServer = request.app[_RELAY_KEY]
    version = int(request.match_info["version"])
    try:
        manifest = CheckpointManifest.from_json(await request.json())
    except ValueError as exc:
        return web.Response(status=400, text=str(exc))
    relay.publish_manifest(version, manifest)
    return web.Response(status=204)


async def _handle_publish_shard(request: web.Request) -> web.Response:
    relay: RelayServer = request.app[_RELAY_KEY]
    version = int(request.match_info["version"])
    idx = int(request.match_info["idx"])
    try:
        head = await request.content.readexactly(FORMAT_HEAD)
    except asyncio.IncompleteReadError as exc:
        head = exc.partial  # a shard without tensors
    manifest = relay.get_manifest(version)
    full = manifest is None or (manifest.base is None and idx < manifest.num_shards)
    fmt = SHARD_FORMAT if full else PATCH_FORMAT
    try:
        check_format(head, fmt)
    except WireFormatError as exc:
        logger.warning("refused v%d shard %d: %s", version, idx, exc)
        # In the reason too: it is what a publisher's own error shows.
        return web.Response(status=415, reason=str(exc), text=str(exc))
    try:
        tmp = relay.new_shard_file(version, idx)
    except KeyError as exc:
        return web.Response(status=404, text=str(exc))
    # Streamed to disk, never buffered whole: one shard of a 9B checkpoint is
    # ~4.5 GB. Writes go to a thread so a slow disk never stalls the loop that
    # is also serving downloads.
    t0, size = time.perf_counter(), len(head)
    try:
        with open(tmp, "wb") as f:
            f.write(head)
            async for chunk in request.content.iter_chunked(_UPLOAD_CHUNK):
                await asyncio.to_thread(f.write, chunk)
                size += len(chunk)
        relay.publish_shard_file(version, idx, tmp)
    except KeyError as exc:
        return web.Response(status=404, text=str(exc))
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    dt = time.perf_counter() - t0
    logger.info("stored v%d shard %d: %.2f GB in %.1fs (%.0f MB/s)",
                version, idx, size / 1e9, dt, size / 1e6 / max(dt, 1e-9))
    return web.Response(status=204)


async def _handle_manifest_latest(request: web.Request) -> web.Response:
    relay: RelayServer = request.app[_RELAY_KEY]
    # A fetcher that predates patches cannot apply them: it gets full copies.
    version = (relay.latest_version() if "patches" in request.query
               else relay.latest_full_version())
    if version is None:
        return web.Response(status=404, text="no checkpoint published yet")
    relay.touch(version)
    return web.json_response(relay.get_manifest(version).to_json())


async def _handle_manifest_version(request: web.Request) -> web.Response:
    """A retained, complete version's manifest: how a fetcher confirms that a
    version its site already started is this run's and still on the relay."""
    relay: RelayServer = request.app[_RELAY_KEY]
    version = int(request.match_info["version"])
    manifest = relay.complete_manifest(version)
    if manifest is None:
        return web.Response(status=404, text=f"no complete version {version}")
    relay.touch(version)
    return web.json_response(manifest.to_json())


async def _handle_get_shard(request: web.Request) -> web.Response:
    relay: RelayServer = request.app[_RELAY_KEY]
    version = int(request.match_info["version"])
    idx = int(request.match_info["idx"])
    path = relay.shard_path(version, idx)
    if path is None:
        return web.Response(status=404, text=f"no shard {idx} for version {version}")
    relay.touch(version)
    # sendfile straight from the spool: no multi-GB copy through Python.
    # Returned unprepared: aiohttp prepares it, and a FileResponse prepared
    # here first asserts on that second prepare. Download rates are logged by
    # the fetching RelayClient instead.
    return web.FileResponse(path)


def _carries(request: web.Request, token: str) -> bool:
    """Whether ``request`` carries ``token`` as its bearer; never an empty one."""
    given = request.headers.get("Authorization", "").encode()
    return bool(token) and hmac.compare_digest(given, f"Bearer {token}".encode())


@web.middleware
async def _check_token(request: web.Request, handler) -> web.StreamResponse:
    if not _carries(request, request.app[_RELAY_KEY].token):
        return web.Response(status=401, text="this relay takes requests from its run only")
    return await handler(request)


async def _handle_register_site(request: web.Request) -> web.Response:
    """A site relay says where it is (RelayServer.keep_registered), with its run's
    token: fetchers are sent where it says."""
    relay: RelayServer = request.app[_RELAY_KEY]
    if not _carries(request, relay.token):
        return web.Response(status=401, text="a site relay registers with its run's token")
    try:
        body = await request.json()
        site, url = str(body["site"]), str(body["url"])
    except (ValueError, KeyError, TypeError) as exc:
        return web.Response(status=400, text=f"expected a site and a url: {exc!r}")
    if not site or len(site) > 255 or not _RELAY_URL.fullmatch(url):
        return web.Response(status=400, text="expected a site and an http(s)://host:port url")
    relay.register_site(site, url)
    return web.Response(status=204)


async def _handle_site_relay(request: web.Request) -> web.Response:
    relay: RelayServer = request.app[_RELAY_KEY]
    url = relay.site_relay(request.query.get("site", ""))
    if url is None:
        return web.Response(status=404, text="no relay for that site")
    return web.json_response({"url": url})


async def _handle_mirror_manifest(request: web.Request) -> web.Response:
    relay: RelayServer = request.app[_RELAY_KEY]
    try:
        manifest = await relay.upstream_manifest(request.match_info["version"])
    except aiohttp.ClientResponseError as exc:
        return web.Response(status=exc.status, text=exc.message)
    except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
        return web.Response(status=502, text=f"the upstream relay failed: {exc!r}")
    relay.touch(manifest.version)
    return web.json_response(manifest.to_json())


async def _handle_mirror_shard(request: web.Request) -> web.StreamResponse:
    relay: RelayServer = request.app[_RELAY_KEY]
    version = int(request.match_info["version"])
    idx = int(request.match_info["idx"])
    try:
        pull = await relay.pull(version, idx, request.query.get("sha256", ""))
    except LookupError as exc:
        return web.Response(status=404, text=str(exc))
    except aiohttp.ClientResponseError as exc:
        return web.Response(status=exc.status, text=exc.message)
    except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
        return web.Response(status=502, text=f"the upstream relay failed: {exc!r}")
    relay.touch(version)
    if pull is None:
        return web.FileResponse(relay.shard_path(version, idx))
    return await pull.stream(request)


async def run_relay_server(
    host: str = "0.0.0.0", port: int = 8765, retain_last: int = 5,
    spool_dir: str | None = None, token: str = "",
):
    """Start a relay server; returns the ``web.AppRunner`` (caller keeps it
    alive and calls ``.cleanup()`` to stop). ``token``: the one its run's site
    relays register with; none takes no site relays."""
    relay = RelayServer(retain_last=retain_last, spool_dir=spool_dir, token=token)
    runner = web.AppRunner(relay.app())
    await runner.setup()
    await web.TCPSite(runner, host, port).start()
    logger.info(
        "relay server listening on %s:%d (retain_last=%d, spool_dir=%s)",
        host, port, retain_last,
        relay.spool_dir or "auto: /dev/shm when it fits, else disk",
    )
    return runner


@contextlib.asynccontextmanager
async def site_relay(upstream: str, site: str, host: str, token: str):
    """Run a relay for ``site`` that pulls from ``upstream`` while the context lasts,
    listening on every interface on a free port and registered with ``upstream``,
    which tells the site's fetchers to reach it at ``host``. Yields its URL. Raises
    ValueError without the run's ``token``, which it asks of every request."""
    if not token:
        raise ValueError("a site relay listens where anyone on its network can reach it: "
                         "it needs its run's token")
    relay = RelayServer(upstream=upstream, token=token)
    runner = web.AppRunner(relay.app())
    await runner.setup()
    try:
        await web.TCPSite(runner, "0.0.0.0", 0).start()
        url = f"http://{f'[{host}]' if ':' in host else host}:{runner.addresses[0][1]}"
        registering = asyncio.ensure_future(relay.keep_registered(site, url))
        logger.info("site relay for %s at %s, pulling from %s", site, url, upstream)
        try:
            yield url
        finally:
            registering.cancel()
            await asyncio.gather(registering, return_exceptions=True)
    finally:
        await runner.cleanup()


# --------------------------------------------------------------------- #
# RelayClient: publisher/fetcher side.
# --------------------------------------------------------------------- #


class RelayClient:
    """Publishes to / fetches from a tier of relay servers.

    Tracks a per-relay ``success_rate``/``bandwidth`` EMA (optimistic init so
    untried relays get a fair first shot) and selects relays probabilistically
    weighted by ``success_rate * bandwidth`` -- SHARDCAST's exact rule.
    ``rng`` is injectable for deterministic tests.
    """

    def __init__(
        self,
        relay_urls: list[str],
        *,
        rng: random.Random | None = None,
        timeout_s: float = 30.0,
        stall_timeout_s: float = 120.0,
        site_cache_dir: str | None = None,
        connections: int | None = None,
        site: str = "",
        token: str = "",
    ):
        """``site``: where this fetcher runs, as its launcher names it. When a relay
        for it registered with a relay this client fetches from (site_relay), the
        shards come from that site relay, and from the relay itself once the site
        relay fails; manifests always come from the relay. ``token``: the bearer
        token the site relay asks for.

        ``site_cache_dir``: a directory shared with the other fetchers on this
        site (a cluster's shared filesystem). Fetchers then split each version's
        shards between them -- every shard crosses the link to the relay ONCE per
        site -- and read the rest from there (_fetch_shards_via_site). Four
        generators behind one Slurm login node pulled 4 x 18 GB per 9B version
        through its ~1 Gbps link: ~10 min a version. None: download directly.

        ``connections``: how many requests a direct fetch keeps in flight, over
        whole shards or byte ranges of them (_fetch_shards); None reads
        ``$PF_HUB_CONNECTIONS`` (default 1, one shard after another).

        A fetcher keeps the weights it last assembled, as the base the next
        patches apply to, when their publisher sends patches: one more copy of
        the weights in host memory."""
        if not relay_urls:
            raise ValueError("relay_urls must be non-empty")
        self.relay_urls = list(relay_urls)
        self._held: tuple[int, dict[str, torch.Tensor]] | None = None
        self._connections = hub_connections() if connections is None else connections
        self._site_cache = Path(site_cache_dir) if site_cache_dir else None
        self._site = site
        self._headers = {"Authorization": f"Bearer {token}"} if token else None
        self._site_relay_after = 0.0  # monotonic time to try the site relay again
        self._rng = rng or random.Random()
        # A checkpoint transfer is multi-GB, so `total` is the wrong bound: it
        # caps the whole manifest+shards exchange regardless of progress. At
        # Qwen3-4B (~8.8 GB bf16 across 4 shards) a 30 s total made publishing
        # arithmetically impossible -- run a033803b3539 logged 26 consecutive
        # `publish of checkpoint v1 failed ()` (an empty str(), i.e.
        # asyncio.TimeoutError), with shards 0-2 landing and shard 3 always
        # 404, so no worker ever assembled a checkpoint and generation never
        # started. 0.6B (~1.2 GB) fit inside 30 s, which is why it took a 4B
        # run to surface.
        #
        # Bound the things that indicate a BROKEN relay instead: connecting,
        # and going quiet mid-transfer. A slow-but-progressing upload now
        # finishes rather than being killed on a stopwatch.
        self._transfer_timeout = aiohttp.ClientTimeout(
            total=None,
            sock_connect=timeout_s,
            sock_read=stall_timeout_s,
        )
        self._success_rate = {url: 1.0 for url in self.relay_urls}
        self._bandwidth = {
            url: 1.0 for url in self.relay_urls
        }  # arbitrary units, EMA of bytes/sec

    def stats(self, url: str) -> tuple[float, float]:
        return self._success_rate[url], self._bandwidth[url]

    def _weighted_choice(self, candidates: list[str]) -> str:
        weights = [self._success_rate[u] * self._bandwidth[u] for u in candidates]
        if sum(weights) <= 0:
            return self._rng.choice(candidates)
        return self._rng.choices(candidates, weights=weights, k=1)[0]

    def select_relay(self) -> str:
        return self._weighted_choice(self.relay_urls)

    def _record_success(self, url: str, num_bytes: int, elapsed_s: float) -> None:
        # .get: a site relay is not one of relay_urls.
        self._success_rate[url] = (
            _EMA_ALPHA + (1 - _EMA_ALPHA) * self._success_rate.get(url, 1.0)
        )
        if elapsed_s > 0:
            observed_bw = num_bytes / elapsed_s
            self._bandwidth[url] = (
                _EMA_ALPHA * observed_bw + (1 - _EMA_ALPHA) * self._bandwidth.get(url, 1.0)
            )

    def _record_failure(self, url: str) -> None:
        self._success_rate[url] = (1 - _EMA_ALPHA) * self._success_rate.get(url, 1.0)

    async def publish(
        self,
        version: int,
        shard_bytes: list[bytes],
        manifest: CheckpointManifest,
        *,
        relays: list[str] | None = None,
    ) -> None:
        """Upload the manifest + every shard to every target relay (default:
        the whole configured tier), so any fetcher can reach any of them. Raises
        WireFormatError when a relay takes another shard format."""
        targets = relays if relays is not None else self.relay_urls
        total_bytes = sum(len(d) for d in shard_bytes)
        async with aiohttp.ClientSession(
            timeout=self._transfer_timeout
        ) as session:
            for url in targets:
                t0 = time.perf_counter()
                async with session.post(
                    f"{url}/publish/{version}/manifest", json=manifest.to_json()
                ) as resp:
                    resp.raise_for_status()
                for idx, data in enumerate(shard_bytes):
                    async with session.post(
                        f"{url}/publish/{version}/shard/{idx}", data=data
                    ) as resp:
                        if resp.status == 415:
                            raise WireFormatError(await resp.text())
                        resp.raise_for_status()
                # Measured, because we could not explain the failure without it:
                # the run that exposed the `total` timeout showed ~8.9 Gbps on
                # the hub link, at which 8.8 GB should take ~8 s, yet 30 s was
                # never enough. Log the real rate so the next slow publish is a
                # number instead of a guess.
                dt = time.perf_counter() - t0
                logger.info(
                    "published %s to %s: %d shards, %.2f GB in %.1fs (%.0f MB/s)",
                    _label(manifest), url, len(shard_bytes), total_bytes / 1e9, dt,
                    total_bytes / 1e6 / max(dt, 1e-9),
                )

    async def takes_patches_on(self, version: int) -> bool:
        """Whether every relay holds ``version`` complete and takes patches on it:
        a relay that predates patches lists no "base" in its manifests."""
        async with aiohttp.ClientSession(timeout=self._transfer_timeout) as session:
            for url in self.relay_urls:
                try:
                    async with session.get(f"{url}/manifest/{version}") as resp:
                        if resp.status != 200 or "base" not in await resp.json():
                            return False
                except (aiohttp.ClientError, asyncio.TimeoutError, ValueError):
                    return False
        return True

    async def _fetch_manifest(
        self, session: aiohttp.ClientSession, url: str, min_version: int
    ) -> CheckpointManifest | None:
        try:
            # An older relay ignores the query and offers its newest full copy.
            async with session.get(f"{url}/manifest/latest",
                                   params={"patches": "1"}) as resp:
                if resp.status == 404:
                    return None
                resp.raise_for_status()
                data = await resp.json()
        except (aiohttp.ClientError, asyncio.TimeoutError):
            # TimeoutError too: aiohttp raises plain asyncio.TimeoutError (not
            # a ClientError) on a slow relay; treat it as this relay failing.
            self._record_failure(url)
            return None
        manifest = CheckpointManifest.from_json(data)
        return manifest if manifest.version > min_version else None

    async def _fetch_shards(
        self, session: aiohttp.ClientSession, url: str, manifest: CheckpointManifest
    ) -> list[bytearray] | None:
        """Every shard of ``manifest``, ``connections`` requests at a time: whole
        shards, or byte ranges of each when there are fewer shards than
        connections. The manifest's checksums vouch for the reassembled bytes.
        Bytes land straight in their shard; the first failure cancels the rest.
        A site relay gets whole shards only: it streams a shard from its start as
        it lands, so a range further in would wait with no bytes until then. It
        splits its own download from the hub instead (RelayServer.pull)."""
        shards = [bytearray(n) for n in manifest.shard_sizes]
        per_shard = (-(-self._connections // max(1, manifest.num_shards))
                     if url in self.relay_urls else 1)
        gate = asyncio.Semaphore(self._connections)

        async def fetch(idx: int, start: int, end: int) -> None:
            whole = (start, end) == (0, len(shards[idx]))
            headers = None if whole else {"Range": f"bytes={start}-{end - 1}"}
            async with gate, session.get(
                f"{url}/shard/{manifest.version}/{manifest.first_shard + idx}",
                headers=headers, params={"sha256": manifest.shard_checksums[idx]},
            ) as resp:
                if resp.status != (200 if whole else 206):
                    raise aiohttp.ClientResponseError(
                        resp.request_info, resp.history, status=resp.status)
                view, got = memoryview(shards[idx])[start:end], 0
                async for chunk in resp.content.iter_any():
                    if got + len(chunk) <= view.nbytes:
                        view[got : got + len(chunk)] = chunk
                    got += len(chunk)
            if got != view.nbytes:
                raise aiohttp.ClientPayloadError(
                    f"shard {idx}: {got} of {view.nbytes} bytes")

        t0 = time.monotonic()
        tasks = [
            asyncio.ensure_future(fetch(idx, start, end))
            for idx, size in enumerate(manifest.shard_sizes)
            for start, end in _byte_ranges(size, per_shard)
        ]
        try:
            await asyncio.gather(*tasks)
        except (aiohttp.ClientError, asyncio.TimeoutError):
            self._record_failure(url)
            return None
        finally:
            # A failed range must not leave the others downloading behind the
            # next relay's attempt.
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        total_bytes = sum(manifest.shard_sizes)
        dt = time.monotonic() - t0
        self._record_success(url, total_bytes, dt)
        logger.info(
            "fetched %s from %s: %d shards, %.2f GB in %.1fs (%.0f MB/s)",
            _label(manifest), url, manifest.num_shards, total_bytes / 1e9, dt,
            total_bytes / 1e6 / max(dt, 1e-9),
        )
        return shards

    # ----------------------------------------------------------------- #
    # Site cache: split each version's shards across a site's fetchers.
    # ----------------------------------------------------------------- #

    def _site_version_dir(self, url: str, manifest: CheckpointManifest) -> Path:
        # Keyed by the manifest's checksums, not just the version: versions restart
        # at 1 every run, and a standing hub reuses its URL across runs.
        relay = hashlib.sha256(url.encode()).hexdigest()[:12]
        tag = hashlib.sha256("|".join(manifest.shard_checksums).encode()).hexdigest()[:12]
        # "p" for a patch: a fetcher from before patches looks for "v" dirs only.
        kind = "v" if manifest.base is None else "p"
        return self._site_cache / relay / f"{kind}{manifest.version}-{tag}"

    @staticmethod
    async def _read_cached_shard(
        path: Path, idx: int, manifest: CheckpointManifest
    ) -> bytes | None:
        """A complete shard another fetcher left, verified; a bad one is removed so
        it gets downloaded again."""
        try:
            data = await asyncio.to_thread(path.read_bytes)
        except FileNotFoundError:
            return None
        try:
            await asyncio.to_thread(verify_shard, idx, data, manifest)
        except ShardIntegrityError:
            logger.warning("site cache: %s fails its checksum; re-fetching", path)
            path.unlink(missing_ok=True)
            return None
        return data

    @staticmethod
    def _try_claim(claim: Path) -> bool:
        # O_EXCL create, not flock: flock is not dependable on BeeGFS.
        try:
            fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            return False
        except FileNotFoundError:
            # A fetcher (an older one, say) pruned the version's dir mid-walk: bring
            # it back; the next pass claims the shard in it.
            claim.parent.mkdir(parents=True, exist_ok=True)
            return False
        os.write(fd, f"{os.uname().nodename}:{os.getpid()}".encode())
        os.close(fd)
        return True

    @staticmethod
    def _steal_if_stale(claim: Path, final: Path) -> None:
        """Drop a claim whose holder stopped refreshing it (killed mid-download)."""
        try:
            age = time.time() - claim.stat().st_mtime
        except FileNotFoundError:
            return
        if age > _SITE_CLAIM_STALE_S and not final.exists():
            logger.warning("site cache: claim %s idle %.0fs; taking the shard over",
                           claim, age)
            claim.unlink(missing_ok=True)

    async def _download_to_site(
        self, session: aiohttp.ClientSession, url: str, manifest: CheckpointManifest,
        idx: int, final: Path, claim: Path,
    ) -> bytearray | None:
        """Download a claimed shard into the site cache: streamed to a temp file,
        verified, renamed into place -- so the cache never holds a bad shard."""
        tmp = final.with_name(f".{idx}.{os.getpid()}.part")
        buf = bytearray()
        beat = time.monotonic()
        try:
            # Opened right after the claim, while its dir is sure to be there.
            with open(tmp, "wb") as f:
                async with session.get(
                        f"{url}/shard/{manifest.version}/{manifest.first_shard + idx}",
                        params={"sha256": manifest.shard_checksums[idx]}) as resp:
                    if resp.status != 200:
                        return None
                    async for chunk in resp.content.iter_chunked(_UPLOAD_CHUNK):
                        buf += chunk
                        await asyncio.to_thread(f.write, chunk)
                        if time.monotonic() - beat > _SITE_HEARTBEAT_S:
                            with contextlib.suppress(FileNotFoundError):  # dir pruned
                                os.utime(claim, None)
                            beat = time.monotonic()
            await asyncio.to_thread(verify_shard, idx, buf, manifest)
            # The dir can be pruned meanwhile: the shard is then not cached, but
            # its bytes are verified and still good for this fetch.
            with contextlib.suppress(FileNotFoundError):
                os.replace(tmp, final)
            return buf
        except (aiohttp.ClientError, asyncio.TimeoutError, ShardIntegrityError, OSError):
            return None
        finally:
            tmp.unlink(missing_ok=True)
            claim.unlink(missing_ok=True)

    async def _site_joinable_manifest(
        self, session: aiohttp.ClientSession, url: str, min_version: int
    ) -> CheckpointManifest | None:
        """The newest version newer than ``min_version`` that this site's other
        fetchers already started (or finished), so a site settles on ONE version
        per round and splits its download, instead of each fetcher taking the
        relay's latest at whatever moment it happens to be ready.

        A candidate is confirmed with the relay by version AND content tag:
        version numbers restart every run, and the site cache can still hold a
        previous run's dirs under the same relay URL."""
        root = self._site_cache / hashlib.sha256(url.encode()).hexdigest()[:12]
        try:
            names = [d.name for d in root.iterdir()]
        except OSError:
            return None
        found = sorted(((int(m[1]), n) for n in names
                        if (m := _SITE_DIR.fullmatch(n))
                        and int(m[1]) > min_version), reverse=True)
        for version, name in found:
            try:
                manifest = await self._version_manifest(session, url, version)
            except (aiohttp.ClientError, asyncio.TimeoutError):
                return None
            parts = (manifest, manifest.patch) if manifest is not None else ()
            if any(part and self._site_version_dir(url, part).name == name
                   for part in parts):
                return manifest
        return None

    @staticmethod
    async def _version_manifest(
        session: aiohttp.ClientSession, url: str, version: int
    ) -> CheckpointManifest | None:
        """``version``'s manifest while the relay holds it complete, else None."""
        async with session.get(f"{url}/manifest/{version}") as resp:
            if resp.status != 200:
                return None
            return CheckpointManifest.from_json(await resp.json())

    @staticmethod
    def _prune_site_cache(current: Path) -> None:
        """Called once ``current`` holds a full-copy version (as the full copy or as
        the patch sent with it), from which every new chain starts. Like the relay,
        keep that version and every newer one: other fetchers may still walk the
        patches after it. Of the older dirs keep the newest (a slower fetcher may
        still be reading it) and drop the rest. Versions restart at 1 every run,
        so a newer version in a dir older than ``current`` is another run's."""

        def version(d: Path) -> int:
            m = _SITE_DIR.fullmatch(d.name)
            return int(m[1]) if m else -1

        newest = version(current)
        since = current.stat().st_mtime
        older = sorted((d for d in current.parent.iterdir()
                        if d.is_dir() and version(d) != newest
                        and not (version(d) > newest and d.stat().st_mtime >= since)),
                       key=lambda d: d.stat().st_mtime, reverse=True)
        for old in older[1:]:
            shutil.rmtree(old, ignore_errors=True)

    async def _fetch_shards_via_site(
        self, session: aiohttp.ClientSession, url: str, manifest: CheckpointManifest,
        source: str,
    ) -> list[bytes] | None:
        """Every fetcher on the site walks the shards: it reads the ones already in
        the cache, downloads the ones it can claim, and waits for the ones another
        fetcher holds. Fetchers that start together each claim a different shard,
        so the relay link carries each shard once instead of once per fetcher.
        ``url``'s cache holds them; they download from ``source``."""
        vdir = self._site_version_dir(url, manifest)
        vdir.mkdir(parents=True, exist_ok=True)
        shards: dict[int, bytes] = {}
        downloaded: list[int] = []
        downloaded_bytes = 0
        t0 = time.monotonic()
        while len(shards) < manifest.num_shards:
            progressed = False
            for idx in range(manifest.num_shards):
                if idx in shards:
                    continue
                final, claim = vdir / str(idx), vdir / f".claim-{idx}"
                data = await self._read_cached_shard(final, idx, manifest)
                if data is None and self._try_claim(claim):
                    if final.exists():   # finished between our read and our claim
                        claim.unlink(missing_ok=True)
                        continue
                    data = await self._download_to_site(
                        session, source, manifest, idx, final, claim)
                    if data is None:
                        self._record_failure(source)
                        return None
                    downloaded.append(idx)
                    downloaded_bytes += len(data)
                elif data is None:
                    self._steal_if_stale(claim, final)
                    continue
                shards[idx] = data
                progressed = True
            if not progressed:
                await asyncio.sleep(_SITE_POLL_S)
        dt = time.monotonic() - t0
        if downloaded_bytes:
            self._record_success(source, downloaded_bytes, dt)
        total = sum(len(d) for d in shards.values())
        logger.info(
            "fetched %s via site cache: downloaded shards %s from %s "
            "(%.2f GB), read %d from the cache; %.2f GB in %.1fs",
            _label(manifest), downloaded, source, downloaded_bytes / 1e9,
            manifest.num_shards - len(downloaded), total / 1e9, dt,
        )
        # Not after a patch: the newest full copy and every dir after it stay anyway.
        if manifest.base is None or manifest.first_shard:
            try:
                self._prune_site_cache(vdir)
            except OSError:
                pass
        return [shards[i] for i in range(manifest.num_shards)]

    async def latest_version(self) -> int:
        """The newest complete version any relay serves (0 when none, or none
        reachable) -- read from the manifests alone, nothing downloaded."""
        best = 0
        async with aiohttp.ClientSession(timeout=self._transfer_timeout) as session:
            for url in self.relay_urls:
                manifest = await self._fetch_manifest(session, url, 0)
                if manifest is not None:
                    best = max(best, manifest.version)
        return best

    async def fetch_latest(self, min_version: int = 0) -> tuple[int, dict] | None:
        """Try relays (probabilistically ordered, without replacement) for a
        checkpoint newer than ``min_version``, verifying checksums; a
        connection error or checksum mismatch decays that relay's
        success_rate and moves to the next. Returns ``(version, state_dict)``
        or ``None`` if no relay has anything newer / every attempt failed. Raises
        WireFormatError when the publisher writes another shard format.

        A patch version is reached from the weights this client holds through
        every patch in between, or from the newest full copy (_assemble). The
        returned tensors stay this client's and change in place at its next
        fetch: a caller copies what it keeps past that. One fetch at a time."""
        remaining = list(self.relay_urls)
        async with aiohttp.ClientSession(
            timeout=self._transfer_timeout, headers=self._headers
        ) as session:
            while remaining:
                url = self._weighted_choice(remaining)
                remaining.remove(url)

                manifest = None
                if self._site_cache is not None:
                    manifest = await self._site_joinable_manifest(
                        session, url, min_version)
                if manifest is None:
                    manifest = await self._fetch_manifest(session, url, min_version)
                if manifest is None:
                    continue
                try:
                    state_dict = await self._assemble(session, url, manifest)
                except ShardIntegrityError as exc:
                    logger.warning(
                        "relay %s served a corrupted version %d (%s); "
                        "trying another relay",
                        url,
                        manifest.version,
                        exc,
                    )
                    self._record_failure(url)
                    continue
                if state_dict is None:
                    continue
                return manifest.version, dict(state_dict)
        return None

    async def _assemble(
        self, session: aiohttp.ClientSession, url: str, target: CheckpointManifest
    ) -> dict[str, torch.Tensor] | None:
        """The weights of ``target``, which this client then holds. None when a
        download fails or a version on the way is gone from the relay. Raises
        ShardIntegrityError for a version that does not check out."""
        chain = await self._chain(session, url, target)
        if chain is None:
            return None
        state_dict = None if chain[0].base is None else self._held[1]
        if state_dict is None:
            self._held = None  # never two full copies in memory at once
        for manifest in chain:
            shard_bytes, source = await self._shards(session, url, manifest)
            if shard_bytes is None:
                return None
            try:
                if manifest.base is None:
                    # A thread: a site relay may share this loop, and every stream it
                    # serves would stop while a whole version is checked and decoded.
                    state_dict = await asyncio.to_thread(
                        reassemble_state_dict, shard_bytes, manifest, consume=True)
                else:
                    self._held = None  # held again once the patched weights check out
                    t0 = time.monotonic()
                    await asyncio.to_thread(
                        patch_state_dict, state_dict, shard_bytes, manifest)
                    logger.info("applied and checked %s in %.1fs",
                                _label(manifest), time.monotonic() - t0)
            except ShardIntegrityError:
                if source == url:
                    raise
                # The site relay's bytes, not the relay's: the next fetch skips it.
                self._site_relay_failed(source)
                return None
            # No digest: its publisher sends no patches, so holding it only costs memory.
            self._held = (manifest.version, state_dict) if manifest.digest else None
        return state_dict

    async def _shards(
        self, session: aiohttp.ClientSession, url: str, manifest: CheckpointManifest
    ) -> tuple[list[bytes] | None, str]:
        """``manifest``'s shards, and the relay they came from: this client's site
        relay when it has one, else (or when that one fails) ``url``."""
        site = await self._site_relay(session, url)
        if site is not None:
            shards = await self._shards_from(session, url, manifest, site)
            if shards is not None:
                return shards, site
            self._site_relay_failed(site)
        return await self._shards_from(session, url, manifest, url), url

    async def _shards_from(
        self, session: aiohttp.ClientSession, url: str, manifest: CheckpointManifest,
        source: str,
    ) -> list[bytes] | None:
        if self._site_cache is not None:
            return await self._fetch_shards_via_site(session, url, manifest, source)
        return await self._fetch_shards(session, source, manifest)

    async def _site_relay(self, session: aiohttp.ClientSession, url: str) -> str | None:
        """The relay ``url`` names for this client's site; None without one, or for a
        while after it failed."""
        if not self._site or time.monotonic() < self._site_relay_after:
            return None
        try:
            async with session.get(f"{url}/site_relay", params={"site": self._site}) as resp:
                if resp.status != 200:  # none, or a relay from before site relays
                    return None
                return str((await resp.json())["url"])
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError, KeyError, TypeError):
            return None

    def _site_relay_failed(self, site: str) -> None:
        logger.warning("site relay %s failed; fetching from the hub relay for %.0fs",
                       site, _SITE_RELAY_BACKOFF_S)
        self._site_relay_after = time.monotonic() + _SITE_RELAY_BACKOFF_S

    async def _chain(
        self, session: aiohttp.ClientSession, url: str, target: CheckpointManifest
    ) -> list[CheckpointManifest] | None:
        """What to fetch to reach ``target``, oldest first: the patches back to the
        version this client holds, unless a full copy on the way plus the patches
        after it costs less. None when the relay no longer holds either."""
        held = self._held[0] if self._held is not None else None
        best: list[CheckpointManifest] | None = None
        patches: list[CheckpointManifest] = []  # newest first
        manifest = target
        while True:
            if manifest.base is None and (
                    best is None or _size(manifest, *patches) < _size(*best)):
                best = [manifest, *patches[::-1]]
            patch = manifest if manifest.base is not None else manifest.patch
            if patch is None or (best is not None and (
                    held is None or patch.base < held
                    or _size(patch, *patches) >= _size(*best))):
                return best
            patches.append(patch)
            if patch.base == held:
                return patches[::-1]
            try:
                manifest = await self._version_manifest(session, url, patch.base)
            except (aiohttp.ClientError, asyncio.TimeoutError):
                manifest = None
            if manifest is None:
                if best is None:
                    logger.warning("relay %s no longer holds version %d, which version "
                                   "%d patches", url, patch.base, patch.version)
                    self._record_failure(url)
                return best


def _size(*parts: CheckpointManifest) -> int:
    return sum(sum(part.shard_sizes) for part in parts)


def _label(manifest: CheckpointManifest) -> str:
    if manifest.base is None:
        return f"checkpoint v{manifest.version}"
    return f"checkpoint v{manifest.version} (a patch on v{manifest.base})"


# --------------------------------------------------------------------- #
# BackgroundPublisher: the trainer-side upload, off the training path.
# --------------------------------------------------------------------- #


class BackgroundPublisher:
    """Publishes a trainer's weights to the relay tier from a background
    thread, so training pauses only for the device->host copy.

    ``stage()`` copies each tensor into a host buffer allocated once and then
    reused -- pinned when CUDA is up. Measured on an H200: 53 GB/s into reused
    pinned buffers against ~4 GB/s into fresh pageable memory, i.e. ~0.35 s
    instead of ~4.6 s for a 9B bf16 checkpoint. ``start()`` then shards,
    hashes and uploads them on a thread, in the trainer process itself: the
    weights never cross to the controller.

    One upload at a time, because the buffers are reused: callers must not
    ``stage()`` while ``busy()``. Outcomes (success or the exception text) are
    collected for ``take_reports()``, never raised on the thread.

    A version goes out as a lossless patch on the last upload that succeeded
    (weight_patch) when every relay holds that one and takes patches, and the
    patch is smaller than the weights. Otherwise, and at least every
    ``full_copy_every`` versions, it goes out as a full copy, with the patch
    alongside when there is one: a fetcher that keeps up only ever downloads
    patches, one that starts late at most ``full_copy_every - 1`` of them after
    a full copy, and one that predates patches still gets every full copy. The
    base is kept by swapping the staging buffers with it, one more copy of the
    weights in host memory (none when ``full_copy_every`` is 1)."""

    def __init__(self):
        self._buffers: dict[str, torch.Tensor] = {}
        self._base: dict[str, torch.Tensor] = {}
        self._base_version = 0
        self._patches_since_full = 0
        self._staged: list[str] = []
        self._thread: threading.Thread | None = None
        self._reports: list[dict] = []
        self._lock = threading.Lock()

    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def stage(self, name: str, tensor: torch.Tensor) -> None:
        if self.busy():
            raise RuntimeError("stage() while the previous upload still reads the buffers")
        dst = self._buffers.get(name)
        if dst is None or dst.shape != tensor.shape or dst.dtype != tensor.dtype:
            dst = self._buffers[name] = torch.empty(
                tensor.shape, dtype=tensor.dtype, pin_memory=torch.cuda.is_available()
            )
        dst.copy_(tensor, non_blocking=dst.is_pinned())
        self._staged.append(name)

    def start(
        self, version: int, relay_urls: list[str], num_shards: int, full_copy_every: int
    ) -> None:
        if torch.cuda.is_available():
            torch.cuda.current_stream().synchronize()  # the non-blocking copies landed
        state = {name: self._buffers[name] for name in self._staged}
        self._staged = []
        self._thread = threading.Thread(
            target=self._upload,
            args=(version, state, relay_urls, num_shards, full_copy_every),
            name=f"relay-publish-v{version}", daemon=True,
        )
        self._thread.start()

    def _upload(self, version, state, relay_urls, num_shards, full_copy_every) -> None:
        t0 = time.perf_counter()
        try:
            report = asyncio.run(self._publish(
                version, state, RelayClient(relay_urls), num_shards, full_copy_every))
            report["seconds"] = time.perf_counter() - t0
        except Exception as exc:  # reported to the controller, not lost on the thread
            report = {"version": version, "error": f"{type(exc).__name__}: {exc}"}
        with self._lock:
            self._reports.append(report)

    async def _publish(
        self, version: int, state: dict[str, torch.Tensor], client: RelayClient,
        num_shards: int, full_copy_every: int,
    ) -> dict:
        full_bytes = sum(t.nbytes for t in state.values())
        patch = None
        if self._base_version and await client.takes_patches_on(self._base_version):
            patch = weight_patch.diff(self._base, state)
            if patch is not None and weight_patch.nbytes(patch) >= full_bytes:
                patch = None
        full = patch is None or self._patches_since_full >= full_copy_every - 1
        digest = weight_patch.digest(state) if full_copy_every > 1 else ""
        if patch is not None:
            patch_shards = shard_patch(patch, num_shards)
        if not full:
            shards = patch_shards
            manifest = build_manifest(version, shards, base=self._base_version, digest=digest)
        else:
            shards = shard_state_dict(state, num_shards)
            manifest = build_manifest(version, shards, digest=digest)
            if patch is not None:  # so a fetcher that kept up downloads only the patch
                manifest = dataclasses.replace(manifest, patch=build_manifest(
                    version, patch_shards, base=self._base_version, digest=digest,
                    first_shard=len(shards)))
                shards += patch_shards
        await client.publish(version, shards, manifest)
        report = {"version": version, "kind": "full" if full else "patch",
                  "num_shards": len(shards), "bytes": sum(len(b) for b in shards),
                  "full_bytes": full_bytes}
        if patch is not None:
            report["base"] = self._base_version
            report["patch_bytes"] = sum(len(b) for b in patch_shards)
            report["changed"] = weight_patch.num_changed(patch) / max(
                1, sum(t.numel() for t in state.values()))
        self._patches_since_full = 0 if full else self._patches_since_full + 1
        if full_copy_every > 1:
            self._buffers, self._base = self._base, state
            self._base_version = version
        return report

    def take_reports(self) -> list[dict]:
        with self._lock:
            reports, self._reports = self._reports, []
        return reports

    def join(self) -> None:
        if self._thread is not None:
            self._thread.join()


# --------------------------------------------------------------------- #
# Standalone relay-node entrypoint.
# --------------------------------------------------------------------- #


async def _serve(host: str, port: int, retain_last: int,
                 spool_dir: str | None) -> None:
    runner = await run_relay_server(host=host, port=port, retain_last=retain_last,
                                    spool_dir=spool_dir,
                                    token=os.environ.get(RELAY_TOKEN_ENV, ""))
    print(f"ASYNC_INFERENCE_RELAY_ADDR=http://{host}:{port}", flush=True)
    # A job cancel SIGTERMs us; die through the normal exit so the spool's
    # finalizers run (default SIGTERM skips them and leaked a 34 GB spool).
    asyncio.get_running_loop().add_signal_handler(
        signal.SIGTERM, asyncio.current_task().cancel
    )
    logger.info("relay server serving; ctrl-c to stop")
    try:
        while True:
            await asyncio.sleep(3600)
    except asyncio.CancelledError:
        pass
    finally:
        await runner.cleanup()


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="async-inference relay server")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--retain_last",
        type=int,
        default=5,
        help="checkpoint versions kept before eviction (SHARDCAST's number)",
    )
    parser.add_argument(
        "--spool_dir",
        type=str,
        default=None,
        help="where shards are stored (needs retain_last x checkpoint size); "
        "default: per version, /dev/shm when RAM has room, else a temp dir on "
        "disk, removed on exit",
    )
    args = parser.parse_args()

    try:
        asyncio.run(_serve(args.host, args.port, args.retain_last, args.spool_dir))
    except KeyboardInterrupt:
        logger.info("relay server shutting down")


if __name__ == "__main__":
    main()
