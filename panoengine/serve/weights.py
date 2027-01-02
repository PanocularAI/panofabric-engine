# Copyright (c) Panocular AI.
#
# Streamed, integrity-verified weight fetch.
#
# Downloads a manifest of files by ranged HTTP chunks with bounded concurrency
# (the ZML-style technique), sha256-verifying every file before it is moved
# into place — a partial or corrupt write can never masquerade as a complete
# checkpoint (the failure mode of interrupted hub downloads: a disk-full or
# dropped connection surfaces as an integrity error, not a poisoned cache).
# Resume: complete verified files are skipped on retry; incomplete temp files
# are restarted from zero (chunk-level resume isn't worth the bookkeeping at
# our file sizes).
#
# The manifest format is the sharder's pipeline.json stage entry
# ({filename: sha256}) so a stage island fetches exactly its own shard —
# private artifacts ride the same relay URLs the RL weight path uses.
#
# A fleet replica also shares the model files it serves with the replicas of its
# fleet that start after it, over its own port (WeightsShare, answered by the key
# guard in upstream_guard.py), and a replica that starts fetches its model from one
# of them before the Hub (`--peers`, from_peers): inside a site that is a LAN copy
# instead of a download. What it takes is checked against the Hub, not the peer: the
# sha256 the Hub lists for each weight file (kept in LFS), the git blob id it lists for
# each small file (config, tokenizer, code), both read from the Hub by the replica that
# starts. A file the Hub does not list is not taken.

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import time
import urllib.request
from collections.abc import Awaitable, Callable, Mapping, MutableMapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import quote

logger = logging.getLogger(__name__)

_CHUNK = 8 << 20          # 8 MiB ranged reads
_DEFAULT_WORKERS = 4


class IntegrityError(Exception):
    """Downloaded bytes do not match the manifest's sha256."""


def sha256_file(path: Path) -> str:
    """Chunked file digest — weight shards are multi-GB; never read_bytes()."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _open(req: urllib.request.Request | str, timeout: float,
          opener: urllib.request.OpenerDirector | None):
    """urlopen, through `opener` when given (a peer's: see _peer_opener)."""
    if opener is None:
        return urllib.request.urlopen(req, timeout=timeout)
    return opener.open(req, timeout=timeout)


def _content_length(url: str, timeout: float,
                    opener: urllib.request.OpenerDirector | None = None) -> int | None:
    req = urllib.request.Request(url, method="HEAD")
    with _open(req, timeout, opener) as resp:
        cl = resp.headers.get("Content-Length")
        accept_ranges = resp.headers.get("Accept-Ranges", "")
    return int(cl) if cl and "bytes" in accept_ranges else None


def _fetch_range(url: str, start: int, end: int, timeout: float,
                 opener: urllib.request.OpenerDirector | None = None) -> bytes:
    req = urllib.request.Request(url)
    req.add_header("Range", f"bytes={start}-{end - 1}")
    with _open(req, timeout, opener) as resp:
        return resp.read()


def fetch_file(url: str, dest: Path, sha256: str, *,
               workers: int = _DEFAULT_WORKERS, timeout: float = 60.0,
               opener: urllib.request.OpenerDirector | None = None) -> Path:
    """Download url -> dest, verifying sha256. Already-verified files are
    skipped (resume). Writes to dest.part and renames only after the digest
    matches, so dest existing implies dest is good."""
    dest = Path(dest)
    if dest.exists():
        if sha256_file(dest) == sha256:
            return dest                       # verified resume hit
        dest.unlink()                         # stale/corrupt: refetch

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    total = _content_length(url, timeout, opener)
    h = hashlib.sha256()
    with open(tmp, "wb") as f:
        if total is None:
            # server doesn't do ranges: single stream
            with _open(url, timeout, opener) as resp:
                for chunk in iter(lambda: resp.read(_CHUNK), b""):
                    h.update(chunk)
                    f.write(chunk)
        else:
            spans = [(s, min(s + _CHUNK, total))
                     for s in range(0, total, _CHUNK)]
            with ThreadPoolExecutor(max_workers=workers) as pool:
                # ordered iteration keeps the hash sequential while the
                # ranged reads themselves overlap
                for data in pool.map(
                        lambda sp: _fetch_range(url, sp[0], sp[1], timeout, opener),
                        spans):
                    h.update(data)
                    f.write(data)
    if h.hexdigest() != sha256:
        tmp.unlink()
        raise IntegrityError(
            f"{url}: sha256 mismatch (got {h.hexdigest()[:12]}…, "
            f"manifest says {sha256[:12]}…)")
    tmp.rename(dest)
    return dest


def _get_json(url: str, timeout: float = 30.0,
              opener: urllib.request.OpenerDirector | None = None):
    with _open(url, timeout, opener) as resp:
        return json.load(resp)


def fetch_stage(manifest_url: str, stage: int, dest_dir: Path) -> Path:
    """Verified fetch of one pipeline stage's checkpoint dir from a
    published manifest tree: <manifest_url>/pipeline.json (the sharder's
    manifest) names per-file sha256s for each stage."""
    manifest = _get_json(f"{manifest_url.rstrip('/')}/pipeline.json")
    entry = manifest["stages"][stage]
    fetch_manifest(f"{manifest_url.rstrip('/')}/stage{stage}",
                   entry["files_sha256"], dest_dir)
    return Path(dest_dir)


def fetch_model_dir(manifest_url: str, dest: Path) -> Path:
    """Verified fetch of a full model dir: <manifest_url>/manifest.json maps
    filename -> sha256 (same shape as a sharder stage's files_sha256)."""
    fetch_manifest(manifest_url, _get_json(
        f"{manifest_url.rstrip('/')}/manifest.json"), dest)
    return dest


def fetch_manifest(base_url: str, files_sha256: dict[str, str],
                   dest_dir: Path, *, workers: int = _DEFAULT_WORKERS,
                   opener: urllib.request.OpenerDirector | None = None) -> list[Path]:
    """Fetch every manifest file under base_url into dest_dir, verified. ValueError
    for a manifest that is not {relative path: sha256}: nothing lands outside
    dest_dir."""
    if not isinstance(files_sha256, dict) or not all(
            isinstance(n, str) and isinstance(d, str) and _inside(n)
            for n, d in files_sha256.items()):
        raise ValueError("the manifest must map relative file paths to sha256 digests")
    out = []
    for name, digest in files_sha256.items():
        out.append(fetch_file(f"{base_url.rstrip('/')}/{quote(name)}",
                              Path(dest_dir) / name, digest,
                              workers=workers, opener=opener))
    return out


def _inside(name: str) -> bool:
    """Whether `name` is a path that stays under the directory it is joined to."""
    path = PurePosixPath(name)
    return bool(name) and not path.is_absolute() and ".." not in path.parts \
        and "\\" not in name


# ---------------------------------------------------------------- peers
# What a fleet replica answers, with the upstream key only (upstream_guard.py):
# GET SHARE_PATH/, the list of the files in its copy (no file has an empty name), and
# GET SHARE_PATH/<file>. It hashes nothing: a replica that starts checks each file it
# takes against the hashes the Hub lists for it (hub_files), never the peer's word.
SHARE_PATH = "/panoengine/weights"
# Where a replica's copy is: a directory (one it fetched from a peer, set by
# from_peers), else the Hub model and revision it serves, in the local Hub cache.
WEIGHTS_DIR_ENV = "PANOFABRIC_WEIGHTS_DIR"
WEIGHTS_MODEL_ENV = "PANOFABRIC_WEIGHTS_MODEL"
WEIGHTS_REVISION_ENV = "PANOFABRIC_WEIGHTS_REVISION"
# How long a replica that starts waits for the Hub's file list or a peer's answer: one
# on its site answers at once, and one that has gone away must not hold the start up.
PEER_TIMEOUT_S = 10.0
# The files one replica streams at once: beyond that a replica that starts is told
# 503 and asks its next source, so a replica that serves is never drained by copies.
MAX_SENDS = 2
# The largest file the Hub keeps in git rather than LFS, read whole: a peer that sends
# more fails the file's check anyway.
_GIT_FILE_MAX = 64 << 20

Scope = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[MutableMapping[str, Any]]]
Send = Callable[[MutableMapping[str, Any]], Awaitable[None]]


def hub_copy(model: str, revision: str | None) -> Path | None:
    """The local Hub cache's copy of `model` at `revision`, or None: it has none."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        return Path(snapshot_download(model, revision=revision, local_files_only=True))
    except LocalEntryNotFoundError:
        return None


def shared_copy(env: Mapping[str, str]) -> Path | None:
    """The copy a replica with `env` shares, or None: it has none to share."""
    if folder := env.get(WEIGHTS_DIR_ENV):
        return Path(folder)
    model = env.get(WEIGHTS_MODEL_ENV)
    return hub_copy(model, env.get(WEIGHTS_REVISION_ENV) or None) if model else None


@dataclass(frozen=True)
class HubFiles:
    """A Hub repo's files at one commit, by the hashes the Hub lists for them: the
    sha256 of each file kept in LFS (the weights), the git blob id of the rest."""

    commit: str
    sha256: dict[str, str]
    git_oid: dict[str, str]


def hub_files(model: str, revision: str | None) -> HubFiles:
    """What the Hub lists for `model` at `revision` (its commit, and each file's hash)."""
    from huggingface_hub import HfApi

    info = HfApi().model_info(model, revision=revision, files_metadata=True,
                              timeout=PEER_TIMEOUT_S)
    siblings = info.siblings or []
    return HubFiles(str(info.sha),
                    {s.rfilename: s.lfs.sha256 for s in siblings if s.lfs},
                    {s.rfilename: s.blob_id for s in siblings if not s.lfs and s.blob_id})


def git_oid(data: bytes) -> str:
    """The git blob id of `data`: what the Hub lists for a file it keeps in git."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()  # noqa: S324 - git's id


class WeightsShare:
    """A replica's answers to GET and HEAD under SHARE_PATH (the key already checked):
    the list of the files in its copy, and each of them, streamed, MAX_SENDS at most at
    once (503 beyond). 404 when the replica has no copy, or for a name not in it."""

    def __init__(self, env: Mapping[str, str] = os.environ) -> None:
        self._env = env
        self._root: Path | None = None
        self._sending = 0

    def _copy(self) -> Path | None:
        if self._root is None and (root := shared_copy(self._env)) and root.is_dir():
            self._root = root
        return self._root

    @staticmethod
    def wants(scope: Scope) -> bool:
        return (scope["type"] == "http" and scope.get("method") in ("GET", "HEAD")
                and str(scope.get("path", "")).startswith(SHARE_PATH + "/"))

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        name, head = scope["path"][len(SHARE_PATH) + 1:], scope["method"] == "HEAD"
        root = self._copy()
        if root is not None and not name:
            files = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
            await _send(send, 200, json.dumps(files).encode(), head=head)
            return
        if root is None or not _inside(name) or not (root / name).is_file():
            await _send(send, 404, b'{"error": "no such file"}', head=head)
            return
        if head:
            await send(_file_start(root / name))
            await send({"type": "http.response.body", "body": b""})
            return
        if self._sending >= MAX_SENDS:
            await _send(send, 503, b'{"error": "busy sending files"}', head=False)
            return
        self._sending += 1
        try:
            await _stream(root / name, receive, send)
        finally:
            self._sending -= 1


def _file_start(path: Path) -> MutableMapping[str, Any]:
    return {"type": "http.response.start", "status": 200, "headers": [
        (b"content-type", b"application/octet-stream"),
        (b"content-length", str(path.stat().st_size).encode())]}


async def _stream(path: Path, receive: Receive, send: Send) -> None:
    """`path` as the answer, read no further once the client has gone."""
    gone = asyncio.Event()

    async def watch() -> None:
        while (await receive())["type"] != "http.disconnect":
            pass
        gone.set()

    watcher = asyncio.create_task(watch())
    try:
        await send(_file_start(path))
        loop = asyncio.get_running_loop()
        with open(path, "rb") as f:
            while not gone.is_set() and (
                    chunk := await loop.run_in_executor(None, f.read, _CHUNK)):
                await send({"type": "http.response.body", "body": chunk, "more_body": True})
        await send({"type": "http.response.body", "body": b""})
    finally:
        watcher.cancel()


async def _send(send: Send, status: int, body: bytes, *, head: bool) -> None:
    """A JSON answer (its headers only, for a HEAD)."""
    await send({"type": "http.response.start", "status": status, "headers": [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode())]})
    await send({"type": "http.response.body", "body": b"" if head else body})


def _peer_opener(env: Mapping[str, str]) -> urllib.request.OpenerDirector:
    """An opener for the fleet's replicas: the upstream key on every request, their
    CA when they serve TLS (as the gateway checks them), no proxy and no redirect, so
    the key goes to the replica asked and nowhere else."""
    handlers: list[urllib.request.BaseHandler] = [urllib.request.ProxyHandler({}),
                                                  _NoRedirect()]
    from panoengine.serve.gateway.tls import UPSTREAM_CA_ENV, upstream_context
    if ca := env.get(UPSTREAM_CA_ENV):
        handlers.append(urllib.request.HTTPSHandler(context=upstream_context(ca)))
    opener = urllib.request.build_opener(*handlers)
    if key := env.get("VLLM_API_KEY"):
        opener.addheaders = [("Authorization", f"Bearer {key}")]
    return opener


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):   # a redirect is an HTTPError
        return None


def _value(args: list[str], flag: str) -> str | None:
    return args[args.index(flag) + 1] if flag in args[:-1] else None


def _without(args: list[str], *flags: str) -> list[str]:
    out, skip = [], False
    for arg in args:
        if skip:
            skip = False
        elif arg in flags:
            skip = True
        else:
            out.append(arg)
    return out


def from_peers(peers: list[str], dest: Path, vllm_args: list[str]) -> list[str]:
    """`vllm_args` (with `--model <Hub repo>`) serving a copy of that model taken from
    the first of `peers` (base URLs of live replicas of the same fleet) that gives it,
    into `dest`/<commit>, each file checked against the hash the Hub lists for it;
    unchanged, for vLLM to fetch the model itself, when the local Hub cache holds it
    already, the Hub gives no hashes, or no peer gives the model."""
    model, revision = _value(vllm_args, "--model"), _value(vllm_args, "--revision")
    if model is None or hub_copy(model, revision) is not None:
        return vllm_args
    try:
        hub = hub_files(model, revision)
    except Exception as e:  # noqa: BLE001 - whatever failed, vLLM fetches from the Hub
        logger.warning("no file hashes from the Hub for %s (%s): fetching it from there",
                       model, e)
        return vllm_args
    dest = dest / hub.commit   # one directory a commit: never a file of another one
    opener = _peer_opener(os.environ)
    for peer in peers:
        start = time.monotonic()
        try:
            _copy_from(peer.rstrip("/") + SHARE_PATH, hub, dest, opener)
        except (OSError, ValueError, IntegrityError) as e:   # URLError is an OSError
            logger.warning("weights from %s failed (%s): trying the next source", peer, e)
            continue
        # Warnings show without vLLM configuring this logger.
        logger.warning("weights of %s from %s in %.1f s", model, peer, time.monotonic() - start)
        os.environ[WEIGHTS_DIR_ENV] = str(dest)   # shared in turn (WeightsShare)
        named = [] if "--served-model-name" in vllm_args else ["--served-model-name", model]
        return ["--model", str(dest), *named, *_without(vllm_args, "--model", "--revision")]
    return vllm_args


def _copy_from(base: str, hub: HubFiles, dest: Path,
               opener: urllib.request.OpenerDirector) -> None:
    """The files a peer at `base` lists that the Hub lists too, into `dest`, each checked
    against the Hub's hash. ValueError when it lists none of them."""
    names = _get_json(base + "/", PEER_TIMEOUT_S, opener)
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise ValueError("the peer's file list is not a list of paths")
    if not any(n in hub.sha256 or n in hub.git_oid for n in names):
        raise ValueError("the peer holds none of the model's files")
    fetch_manifest(base, {n: hub.sha256[n] for n in names if n in hub.sha256}, dest,
                   opener=opener)
    for name in (n for n in names if n in hub.git_oid and _inside(n)):
        _fetch_git_file(f"{base}/{quote(name)}", dest / name, hub.git_oid[name], opener)


def _fetch_git_file(url: str, dest: Path, oid: str,
                    opener: urllib.request.OpenerDirector) -> None:
    """A small file the Hub keeps in git, into `dest` once its git blob id is `oid`."""
    if dest.exists() and git_oid(dest.read_bytes()) == oid:
        return
    with _open(url, PEER_TIMEOUT_S, opener) as resp:
        data = resp.read(_GIT_FILE_MAX + 1)
    if git_oid(data) != oid:
        raise IntegrityError(f"{url}: not the file the Hub lists (git blob {oid[:12]}…)")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(data)
    tmp.rename(dest)


def main() -> None:
    """Fetch-then-serve wrapper for PLAIN inference islands: verified manifest
    download into a local dir, then vLLM's OpenAI server on it, run in this
    process with its image formats narrowed (vllm_server.run_api_server; signals
    and teardown reach vLLM directly, and the control plane sees ONE process
    either way). Splice stages have their own path
    (engine_stage --manifest-url / --ensure-from); this covers ordinary
    serving runs whose weights come from a relay/private artifact store
    instead of the HF hub:

        python -m panoengine.serve.weights \\
            --manifest-url http://relay/models/qwen3-0.6b --dest /data/w \\
            -- --port 8800 --max-model-len 8192 ...     (vllm serve args)

    With `--peers` instead, a fleet replica takes its Hub model from a live replica
    of its fleet when one gives it (from_peers, into /data/w/<commit>, each file checked
    against the Hub's hash), else from the Hub as usual:

        python -m panoengine.serve.weights \\
            --peers https://10.0.0.5:8801,https://10.0.0.6:8802 --dest /data/w \\
            -- --model Qwen/Qwen3-0.6B --port 8803 ...

    A `--chat-template` naming a template the engine ships is resolved, as
    panoengine.serve.vllm_server does.
    """
    import argparse

    p = argparse.ArgumentParser(
        description="verified-fetch wrapper around the vLLM OpenAI server")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest-url")
    source.add_argument("--peers", help="comma-separated base URLs of live replicas of "
                        "the same fleet (the server args then name --model)")
    p.add_argument("--dest", required=True,
                   help="local dir the verified weights land in")
    p.add_argument("vllm_args", nargs=argparse.REMAINDER,
                   help="args after `--` go to vllm.entrypoints.openai."
                        "api_server verbatim (do NOT pass --model with --manifest-url)")
    args = p.parse_args()

    from .vllm_server import resolve_chat_template, run_api_server

    vllm_args = [a for a in args.vllm_args if a != "--"]
    if args.peers is not None:
        peers = [u for u in args.peers.split(",") if u]
        run_api_server(resolve_chat_template(from_peers(peers, Path(args.dest), vllm_args)))
        return
    model_dir = fetch_model_dir(args.manifest_url, Path(args.dest))
    if "--model" in vllm_args:
        raise SystemExit("--model is set by the wrapper (the fetched dir)")
    run_api_server(["--model", str(model_dir), *resolve_chat_template(vllm_args)])


if __name__ == "__main__":
    main()
