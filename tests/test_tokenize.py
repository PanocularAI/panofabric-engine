"""Token files hold exactly what the trainer would encode from the raw text, the same
input always gives the same bytes, and a push goes through the job's control-plane
routes."""

from __future__ import annotations

import gzip
import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

from panoengine import tokenize
from panoengine.data_fetch import DataError, dataset_hash

WORDS = ["the", "cat", "sat", "on", "mat", "a", "dog", "ran"]
DOCS = {
    "a.jsonl": ["the cat sat", "on the mat"],
    "b/c.jsonl.gz": ["a dog ran", "the dog sat on a cat"],
}


@pytest.fixture
def tok_dir(tmp_path):
    """A tiny word-level tokenizer with BOS/EOS, laid out like a Hub tokenizer."""
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2, **{w: i + 3 for i, w in enumerate(WORDS)}}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    d = tmp_path / "tok"
    d.mkdir()
    tok.save(str(d / "tokenizer.json"))
    (d / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<s>", "eos_token": "</s>"}))
    (d / "config.json").write_text("{}")  # not a tokenizer file: not hashed
    return d


def _fetched(root: Path, docs=DOCS, extra: dict[str, bytes] | None = None) -> Path:
    """A dataset as data_fetch leaves it: files/ and manifest.json."""
    files = root / "files"
    blobs = dict(extra or {})
    for path, texts in docs.items():
        body = "".join(json.dumps({"text": t, "id": i}) + "\n" for i, t in enumerate(texts))
        blobs[path] = gzip.compress(body.encode(), mtime=0) if path.endswith(".gz") else body.encode()
    for path, data in blobs.items():
        (files / path).parent.mkdir(parents=True, exist_ok=True)
        (files / path).write_bytes(data)
    rows = sorted([p, len(b), hashlib.sha256(b).hexdigest()] for p, b in blobs.items())
    (root / "manifest.json").write_text(
        json.dumps({"format": 1, "hash": f"sha256:{dataset_hash(rows)}", "files": rows})
    )
    return root


def _run(src, out, tok_dir, **kw):
    meta = {"repo": None, "revision": None, "files": tokenize.tokenizer_files(tok_dir)}
    return tokenize.tokenize(src, out, tokenizer=str(tok_dir), tokenizer_meta=meta, **kw)


def _stream(out: Path) -> list[int]:
    index = json.loads((out / "files" / "index.json").read_text())
    parts = [np.fromfile(out / "files" / s["path"], dtype="<u4") for s in index["shards"]]
    return [int(i) for i in np.concatenate(parts)]


def test_the_tokens_are_what_the_trainer_encodes_from_the_text(tmp_path, tok_dir):
    src = _fetched(tmp_path / "src", extra={"README.md": b"# about"})
    _run(src, tmp_path / "out", tok_dir)
    trainer = tokenize.load_tokenizer(str(tok_dir))
    texts = DOCS["a.jsonl"] + DOCS["b/c.jsonl.gz"]  # manifest (path) order
    want = [i for t in texts for i in trainer.encode(t, add_bos=True, add_eos=True)]
    assert _stream(tmp_path / "out") == want
    # BOS and EOS around every document, as TextProcessor encodes it.
    assert want[:5] == [1, 3, 4, 5, 2]
    index = json.loads((tmp_path / "out" / "files" / "index.json").read_text())
    assert index["documents"] == 4 and index["tokens"] == len(want)
    assert (index["bos_id"], index["eos_id"], index["dtype"]) == (1, 2, "uint32")
    assert index["source"]["skipped"] == ["README.md"]
    assert index["source"]["hash"] == json.loads((src / "manifest.json").read_text())["hash"]
    assert sorted(index["tokenizer"]["files"]) == ["tokenizer.json", "tokenizer_config.json"]


def test_the_same_input_gives_the_same_dataset_whatever_the_workers(tmp_path, tok_dir, monkeypatch):
    # One document per worker call and more calls than may be in flight, so a pool
    # that handed results back out of order would show.
    monkeypatch.setattr(tokenize, "_CHUNK", 1)
    docs = {"a.jsonl": [" ".join(WORDS[: 1 + i % 8]) for i in range(40)]}
    src = _fetched(tmp_path / "src", docs=docs)
    one = _run(src, tmp_path / "o1", tok_dir, workers=1, shard_tokens=7)
    two = _run(src, tmp_path / "o2", tok_dir, workers=3, shard_tokens=7)
    assert one == two
    body = (tmp_path / "o1" / "files" / "index.json").read_text()
    # Canonical: sorted keys, no spaces, nothing about the machine or the time.
    assert body == json.dumps(json.loads(body), sort_keys=True, separators=(",", ":"))


def test_shards_are_cut_by_token_count_alone(tmp_path, tok_dir):
    src = _fetched(tmp_path / "src")
    rows = _run(src, tmp_path / "out", tok_dir, shard_tokens=5)
    index = json.loads((tmp_path / "out" / "files" / "index.json").read_text())
    counts = [s["tokens"] for s in index["shards"]]
    assert all(c == 5 for c in counts[:-1]) and 0 < counts[-1] <= 5
    assert sum(counts) == index["tokens"]
    assert {p for p, _, _ in rows} == {s["path"] for s in index["shards"]} | {"index.json"}
    for p, size, sha in rows:
        data = (tmp_path / "out" / "files" / p).read_bytes()
        assert (len(data), hashlib.sha256(data).hexdigest()) == (size, sha)


def test_parquet_reads_the_same_field(tmp_path, tok_dir):
    import pyarrow as pa
    import pyarrow.parquet as pq

    src = tmp_path / "src"
    (src / "files").mkdir(parents=True)
    pq.write_table(pa.table({"text": ["the cat sat", "a dog ran"]}), src / "files" / "p.parquet")
    data = (src / "files" / "p.parquet").read_bytes()
    rows = [["p.parquet", len(data), hashlib.sha256(data).hexdigest()]]
    (src / "manifest.json").write_text(json.dumps({"hash": "sha256:x", "files": rows}))
    _run(src, tmp_path / "out", tok_dir)
    assert _stream(tmp_path / "out") == [1, 3, 4, 5, 2, 1, 8, 9, 10, 2]


def test_a_row_without_text_names_its_line(tmp_path, tok_dir):
    src = _fetched(tmp_path / "src", docs={"a.jsonl": ["the cat"]})
    with open(src / "files" / "a.jsonl", "a") as f:
        f.write(json.dumps({"body": "no text here"}) + "\n")
    with pytest.raises(DataError, match=r"a.jsonl line 2: no text in field 'text'"):
        _run(src, tmp_path / "out", tok_dir)


def test_a_dataset_with_nothing_to_tokenize_is_refused(tmp_path, tok_dir):
    src = _fetched(tmp_path / "src", docs={}, extra={"README.md": b"# about"})
    with pytest.raises(DataError, match="no JSON Lines or Parquet"):
        _run(src, tmp_path / "out", tok_dir)


class _ControlPlane(BaseHTTPRequestHandler):
    """The job's routes (push, uploads, finish) and the bucket's PUT links, in one."""

    calls: ClassVar[list] = []
    stored: ClassVar[dict] = {}
    have: ClassVar[set] = set()

    def log_message(self, *a):
        pass

    def _json(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        route = self.path.rsplit("/", 1)[1]
        self.calls.append((route, self.headers["Authorization"], body))
        if route == "push":
            self._json({"pending": [f["path"] for f in body["files"] if f["path"] not in self.have]})
        elif route == "uploads":
            host = f"http://127.0.0.1:{self.server.server_port}"
            self._json({"links": {p: f"{host}/bucket/{p}?sig=1" for p in body["paths"]}})
        else:
            self._json({"status": "ready"})

    def do_PUT(self):
        path = self.path.split("?")[0].removeprefix("/bucket/")
        self.stored[path] = self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.end_headers()


@pytest.fixture
def control_plane():
    _ControlPlane.calls, _ControlPlane.stored, _ControlPlane.have = [], {}, set()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _ControlPlane)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/v1/datasets/jobs/dj_1", _ControlPlane
    srv.shutdown()


def test_a_push_records_uploads_and_finishes_through_the_job(tmp_path, tok_dir, control_plane):
    url, cp = control_plane
    src = _fetched(tmp_path / "src")
    rows = _run(src, tmp_path / "out", tok_dir, shard_tokens=5)
    hex_ = tokenize.push(rows, tmp_path / "out" / "files", tokenize._Job(url, "job-token"))
    assert hex_ == dataset_hash(rows)
    assert cp.calls[0][0] == "push" and cp.calls[-1][0] == "finish"
    assert {c[1] for c in cp.calls} == {"Bearer job-token"}
    assert cp.calls[0][2]["hash"] == hex_
    assert cp.stored == {p: (tmp_path / "out" / "files" / p).read_bytes() for p, _, _ in rows}
    # Pushed again with everything there: nothing is uploaded.
    cp.calls, cp.stored, cp.have = [], {}, {p for p, _, _ in rows}
    tokenize.push(rows, tmp_path / "out" / "files", tokenize._Job(url, "job-token"))
    assert [c[0] for c in cp.calls] == ["push", "finish"] and cp.stored == {}


def test_main_writes_pushes_and_says_so_in_one_line(tmp_path, tok_dir, control_plane, capsys):
    url, cp = control_plane
    src = _fetched(tmp_path / "src")
    env = {"PF_DATASET_JOB_URL": url, "PF_DATASET_JOB_TOKEN": "t"}
    argv = [str(src), str(tmp_path / "out"), "--tokenizer", str(tok_dir), "--push", "--workers", "1"]
    assert tokenize.main(argv, env) == 0
    err = capsys.readouterr().err
    assert "[tokenize] uploaded sha256:" in err and cp.calls[-1][0] == "finish"
    assert tokenize.main([str(tmp_path / "nope"), str(tmp_path / "o2"), "--tokenizer", str(tok_dir)]) == 1
    assert capsys.readouterr().err.startswith("[tokenize] FAILED: ")
    assert tokenize.main([str(src), str(tmp_path / "o3"), "--tokenizer", "org/repo"]) == 1
    assert "--revision" in capsys.readouterr().err


def test_a_trainer_with_another_tokenizer_is_refused(tmp_path, tok_dir):
    meta = {"repo": "org/tok", "revision": "c" * 40, "files": tokenize.tokenizer_files(tok_dir)}
    src, out = _fetched(tmp_path / "src"), tmp_path / "out"
    tokenize.tokenize(src, out, tokenizer=str(tok_dir), tokenizer_meta=meta)
    tokens = out / "files"
    tokenize.check_tokenizer(tokens, tok_dir)  # the same tokenizer
    (tok_dir / "vocab.json").write_text("{}")  # a file the tokens were not made with
    tokenize.check_tokenizer(tokens, tok_dir)
    (tok_dir / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<s>"}))
    with pytest.raises(DataError, match=r"org/tok at cccccccccccc.*differs in tokenizer_config\.json"):
        tokenize.check_tokenizer(tokens, tok_dir)
    with pytest.raises(DataError, match="has none of its files"):
        tokenize.check_tokenizer(tokens, tmp_path / "no-model")


def test_tokens_made_with_a_local_tokenizer_are_refused_by_name(tmp_path, tok_dir):
    meta = {"repo": None, "revision": None, "files": tokenize.tokenizer_files(tok_dir)}
    src, out = _fetched(tmp_path / "src"), tmp_path / "out"
    tokenize.tokenize(src, out, tokenizer=str(tok_dir), tokenizer_meta=meta)
    with pytest.raises(DataError, match="made with a local tokenizer; .* has none of its files"):
        tokenize.check_tokenizer(out / "files", tmp_path / "no-model")
