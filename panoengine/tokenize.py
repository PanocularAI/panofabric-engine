"""Turn a raw-text dataset into token files the trainer reads by position.

The control plane runs this as a CPU job, after ``data_fetch`` copied the input::

    python -m panoengine.tokenize SRC OUT --tokenizer REPO --revision COMMIT [--push]

SRC is a fetched dataset (``SRC/manifest.json``, ``SRC/files``). Its documents are read
in the manifest's path order, rows in file order: JSON Lines (``.jsonl``/``.json``,
optionally ``.gz``) and Parquet, the text in one field (``--field``, default ``text``,
as the trainer reads it). Other files (a README) are skipped and listed in the index.
Each document becomes exactly the ids the trainer gets for it from raw text: torchtitan's
``HuggingFaceTokenizer.encode`` with BOS and EOS, as ``TextProcessor`` calls it.

``OUT/files`` gets ``tokens-00000.bin``, ``tokens-00001.bin``, ... (little-endian uint32,
no header, ``--shard-tokens`` tokens each but the last; documents run on across shard
ends) and ``index.json``. The same input and tokenizer files give the same bytes, so the
same dataset hash, whatever ``--workers`` is.

With ``--push`` the files become a dataset through the control plane, as
``panofabric data push`` does: ``PF_DATASET_JOB_URL`` (the job's URL) and
``PF_DATASET_JOB_TOKEN`` (the job's token) let it record the files, get one-hour upload
links and finish. The bucket's keys never reach this node for writing.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import multiprocessing
import os
import shutil
import sys
import urllib.error
import urllib.request
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from panoengine.bucket import MANIFEST
from panoengine.data_fetch import DataError, Row, dataset_hash

FORMAT = 1
SHARD_TOKENS = 100_000_000
INDEX = "index.json"
# What the tokenizer is downloaded as (and hashed into the index): every file the
# trainer's tokenizer may read, nothing else.
TOKENIZER_FILES = ["tokenizer*", "*.model", "special_tokens_map.json", "vocab*", "merges.txt"]
_CHUNK = 256  # documents per worker call
_UPLOAD_BATCH = 8  # files per upload-link request: a 400 MB shard each, well inside the hour
_PREFIX = "[tokenize]"
# Each worker imports torch with the tokenizer (~0.5 GB resident).
# ponytail: a fixed cap, not one from the node's memory; pass --workers to go higher.
_MAX_WORKERS = 16


# ------------------------------------------------------------------ documents


def _paths(src: Path) -> list[str]:
    """The input's file paths, in the manifest's (sorted) order."""
    try:
        manifest = json.loads((src / MANIFEST).read_text())
    except (OSError, ValueError) as e:
        raise DataError(f"{src} is not a fetched dataset: {e}") from None
    return sorted(str(p) for p, _, _ in manifest.get("files", []))


def _kind(path: str) -> str | None:
    name = path.lower()
    if name.endswith(".parquet"):
        return "parquet"
    if name.removesuffix(".gz").endswith((".jsonl", ".json")):
        return "jsonl"
    return None


def _text(row: Any, field: str, where: str) -> str:
    text = row.get(field) if isinstance(row, dict) else None
    if not isinstance(text, str):
        raise DataError(f"{where}: no text in field {field!r}")
    return text


def documents(files: Path, paths: Sequence[str], field: str) -> Iterator[str]:
    """Every document's text, file by file in `paths` order, rows in file order."""
    for p in paths:
        if _kind(p) == "parquet":
            import pyarrow.parquet as pq

            pf = pq.ParquetFile(files / p)
            if field not in pf.schema_arrow.names:
                raise DataError(f"{p}: no column {field!r}")
            n = 0
            for batch in pf.iter_batches(columns=[field], batch_size=1024):
                for text in batch.column(0).to_pylist():
                    n += 1
                    yield _text({field: text}, field, f"{p} row {n}")
            continue
        opener = gzip.open if p.lower().endswith(".gz") else open
        with opener(files / p, "rt", encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    raise DataError(f"{p} line {n}: not JSON Lines") from None
                yield _text(row, field, f"{p} line {n}")


# ------------------------------------------------------------------ encoding

_TOKENIZER: Any = None


def load_tokenizer(path: str) -> Any:
    from torchtitan.components.tokenizer import HuggingFaceTokenizer

    return HuggingFaceTokenizer(tokenizer_path=path)


def _start_worker(path: str) -> None:
    global _TOKENIZER
    _TOKENIZER = load_tokenizer(path)


def _encode(texts: list[str]) -> bytes:
    import numpy as np

    ids = [i for t in texts for i in _TOKENIZER.encode(t, add_bos=True, add_eos=True)]
    return np.asarray(ids, dtype="<u4").tobytes()


def _chunks(items: Iterator[str], n: int) -> Iterator[list[str]]:
    chunk: list[str] = []
    for item in items:
        chunk.append(item)
        if len(chunk) == n:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def _encoded(tokenizer: str, chunks: Iterator[list[str]], workers: int) -> Iterator[bytes]:
    """Each chunk's tokens, in chunk order. With workers, at most 4 per worker in
    flight: a large input never sits in memory."""
    if workers <= 1:
        _start_worker(tokenizer)
        yield from map(_encode, chunks)
        return
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(workers, initializer=_start_worker, initargs=(tokenizer,)) as pool:
        flight: deque = deque()
        for chunk in chunks:
            flight.append(pool.apply_async(_encode, (chunk,)))
            if len(flight) >= 4 * workers:
                yield flight.popleft().get()
        while flight:
            yield flight.popleft().get()


class _Shards:
    """Writes the token stream into files of exactly `per` tokens (the last shorter)."""

    def __init__(self, out: Path, per: int) -> None:
        self._out, self._per = out, per
        self.shards: list[dict] = []
        self._file: Any = None

    def write(self, data: bytes) -> None:
        view = memoryview(data)
        while view:
            if self._file is None or self.shards[-1]["tokens"] == self._per:
                self._open()
            room = (self._per - self.shards[-1]["tokens"]) * 4
            part, view = view[:room], view[room:]
            self._file.write(part)
            self._sha.update(part)
            self.shards[-1]["tokens"] += len(part) // 4

    def _open(self) -> None:
        self._seal()
        name = f"tokens-{len(self.shards):05d}.bin"
        # Held open across write() calls; _seal closes it.
        self._file = open(self._out / name, "wb")  # noqa: SIM115
        self._sha = hashlib.sha256()
        self.shards.append({"path": name, "tokens": 0})

    def _seal(self) -> None:
        if self._file is not None:
            self._file.close()
            self.shards[-1]["sha256"] = self._sha.hexdigest()
            self._file = None

    def close(self) -> list[dict]:
        self._seal()
        return self.shards


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def tokenize(
    src: Path,
    out: Path,
    *,
    tokenizer: str,
    tokenizer_meta: Mapping[str, Any],
    field: str = "text",
    shard_tokens: int = SHARD_TOKENS,
    workers: int = 1,
) -> list[Row]:
    """Write `out/files` from the fetched dataset `src`; return its rows."""
    paths = _paths(src)
    data = [p for p in paths if _kind(p)]
    if not data:
        raise DataError("the dataset has no JSON Lines or Parquet files to tokenize")
    files = out / "files"
    shutil.rmtree(files, ignore_errors=True)
    files.mkdir(parents=True)
    tok = load_tokenizer(tokenizer)
    counted = _Counted(documents(src / "files", data, field))
    shards = _Shards(files, shard_tokens)
    for block in _encoded(tokenizer, _chunks(counted, _CHUNK), workers):
        shards.write(block)
    written = shards.close()
    if not written:
        raise DataError("the dataset's files hold no documents")
    index = {
        "format": FORMAT,
        "dtype": "uint32",
        "byteorder": "little",
        "documents": counted.n,
        "tokens": sum(s["tokens"] for s in written),
        "shard_tokens": shard_tokens,
        "shards": [{"path": s["path"], "tokens": s["tokens"]} for s in written],
        "bos_id": tok.bos_id,
        "eos_id": tok.eos_id,
        "vocab_size": tok.get_vocab_size(),
        "tokenizer": dict(tokenizer_meta),
        "source": {
            "hash": _source_hash(src),
            "field": field,
            "skipped": [p for p in paths if not _kind(p)],
        },
    }
    body = json.dumps(index, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    (files / INDEX).write_text(body)
    rows: list[Row] = [(s["path"], s["tokens"] * 4, s["sha256"]) for s in written]
    rows.append((INDEX, len(body), hashlib.sha256(body.encode()).hexdigest()))
    return rows


class _Counted:
    """Passes documents through, counting them."""

    def __init__(self, it: Iterator[str]) -> None:
        self._it, self.n = it, 0

    def __iter__(self) -> Iterator[str]:
        for doc in self._it:
            self.n += 1
            yield doc


def _source_hash(src: Path) -> str:
    return str(json.loads((src / MANIFEST).read_text()).get("hash", ""))


def tokenizer_files(path: Path) -> dict[str, str]:
    """sha256 of each tokenizer file in `path`: what a trainer's tokenizer is checked
    against before it reads these tokens."""
    import fnmatch

    return {
        f.name: _sha256(f)
        for f in sorted(path.iterdir())
        if f.is_file() and any(fnmatch.fnmatch(f.name, p) for p in TOKENIZER_FILES)
    }


def check_tokenizer(tokens: Path, assets: Path) -> None:
    """Refuse to train on the token files in `tokens` with the tokenizer in `assets`
    unless it is the one they were made with: each tokenizer file both have must match.
    Ids from another tokenizer train the model on the wrong tokens, silently."""
    made = json.loads((tokens / INDEX).read_text())["tokenizer"]
    have = tokenizer_files(assets) if assets.is_dir() else {}
    both = sorted(made["files"].keys() & have.keys())
    differ = [name for name in both if made["files"][name] != have[name]]
    if both and not differ:
        return
    what = f"differs in {', '.join(differ)}" if differ else "has none of its files"
    made_with = made.get("repo") or "a local tokenizer"
    if made.get("revision"):
        made_with += f" at {made['revision'][:12]}"
    raise DataError(
        f"the token files in {tokens} were made with {made_with}; the model's tokenizer "
        f"in {assets} {what}. Tokenize the dataset again with this model's tokenizer"
    )


def fetch_tokenizer(repo: str, revision: str, dest: Path) -> Path:
    """The tokenizer files of `repo` at `revision` (a commit), downloaded into `dest`.
    HF_TOKEN in the environment reads a gated repo."""
    from huggingface_hub import snapshot_download

    try:
        return Path(
            snapshot_download(repo_id=repo, revision=revision, cache_dir=str(dest),
                              allow_patterns=TOKENIZER_FILES)
        )  # fmt: skip
    except Exception as e:  # noqa: BLE001  the Hub's errors span requests/httpx/hub types
        raise DataError(f"the tokenizer {repo} at {revision} could not be downloaded: {e}") from None


# ------------------------------------------------------------------ push


class _Job:
    """The control plane's routes for this job's dataset, under its URL."""

    def __init__(self, url: str, token: str) -> None:
        self._url, self._token = url.rstrip("/"), token

    def call(self, path: str, body: dict) -> dict:
        req = urllib.request.Request(
            f"{self._url}/{path}",
            data=json.dumps(body).encode(),
            method="POST",
            headers={"Authorization": f"Bearer {self._token}",
                     "Content-Type": "application/json"},
        )  # fmt: skip
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:300]
            raise DataError(f"the control plane refused {path} (HTTP {e.code}): {detail}") from None
        except OSError as e:
            raise DataError(f"the control plane could not be reached for {path}: {e}") from None


def _put(url: str, path: Path) -> None:
    size = path.stat().st_size
    with open(path, "rb") as f:
        req = urllib.request.Request(url, data=f, method="PUT",
                                     headers={"Content-Length": str(size)})  # fmt: skip
        try:
            with urllib.request.urlopen(req, timeout=600):
                pass
        except urllib.error.HTTPError as e:
            raise DataError(f"uploading {path.name} failed (HTTP {e.code})") from None
        except OSError as e:
            raise DataError(f"uploading {path.name} failed: {e}") from None


def push(rows: Sequence[Row], files: Path, job: _Job) -> str:
    """Upload `files` as the dataset `rows` describe; return its hash."""
    hex_ = dataset_hash(rows)
    listed = [{"path": p, "size": s, "sha256": h} for p, s, h in rows]
    pending = job.call("push", {"hash": hex_, "files": listed}).get("pending", [])
    for i in range(0, len(pending), _UPLOAD_BATCH):
        batch = pending[i : i + _UPLOAD_BATCH]
        links = job.call("uploads", {"hash": hex_, "paths": batch})["links"]
        for p in batch:
            _put(links[p], files / p)
    job.call("finish", {"hash": hex_})
    return hex_


# ------------------------------------------------------------------ main


def main(argv: Sequence[str] | None = None, env: Mapping[str, str] = os.environ) -> int:
    ap = argparse.ArgumentParser(prog="python -m panoengine.tokenize")
    ap.add_argument("src", type=Path, help="the fetched raw-text dataset")
    ap.add_argument("out", type=Path, help="where the token files are written")
    ap.add_argument("--tokenizer", required=True, help="a tokenizer folder, or a Hub repo")
    ap.add_argument("--revision", help="the Hub repo's commit")
    ap.add_argument("--field", default="text")
    ap.add_argument("--shard-tokens", type=int, default=SHARD_TOKENS)
    ap.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, _MAX_WORKERS))
    ap.add_argument("--push", action="store_true")
    args = ap.parse_args(argv)
    try:
        local = Path(args.tokenizer)
        if local.is_dir():
            path, meta = local, {"repo": None, "revision": None}
        else:
            if not args.revision:
                raise DataError("--revision (a commit) is needed with a Hub repo")
            path = fetch_tokenizer(args.tokenizer, args.revision, args.out / "tokenizer")
            meta = {"repo": args.tokenizer, "revision": args.revision}
        meta["files"] = tokenizer_files(path)
        rows = tokenize(
            args.src, args.out, tokenizer=str(path), tokenizer_meta=meta,
            field=args.field, shard_tokens=args.shard_tokens, workers=args.workers,
        )  # fmt: skip
        hex_ = dataset_hash(rows)
        tokens = sum(s for p, s, _ in rows if p != INDEX) // 4
        print(f"{_PREFIX} {tokens} tokens in {len(rows) - 1} files -> sha256:{hex_}",
              file=sys.stderr)  # fmt: skip
        if args.push:
            url, token = env.get("PF_DATASET_JOB_URL"), env.get("PF_DATASET_JOB_TOKEN")
            if not url or not token:
                raise DataError("PF_DATASET_JOB_URL and PF_DATASET_JOB_TOKEN must be set")
            push(rows, args.out / "files", _Job(url, token))
            print(f"{_PREFIX} uploaded sha256:{hex_}", file=sys.stderr)
    except (DataError, OSError, ValueError) as e:  # ValueError: undecodable or bad input
        print(f"{_PREFIX} FAILED: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
