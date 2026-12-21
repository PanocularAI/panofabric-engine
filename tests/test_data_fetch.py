"""A dataset reaches the node exactly as it was pushed: the manifest must hash to the
pinned hash, only the files it lists are copied, each is checked, and a copy that is
there is reused."""

from __future__ import annotations

import hashlib
import json
import os
import time

import pytest
from test_bucket_keys import _s3_server
from test_save_upload import RCLONE, needs_rclone

from panoengine import bucket, data_fetch
from panoengine.data_fetch import DataError, dataset_hash, fetch

FILES = {"train/a.bin": b"aaaa" * 1000, "train/b.bin": b"bb", "readme.txt": b"hi"}


def test_the_hash_matches_the_control_plane_byte_for_byte():
    rows = [["a.txt", 10, "a" * 64], ["b/2.bin", 2, "b" * 64]]
    # The control plane's tests pin the same vector.
    assert dataset_hash(rows) == "c3c0685808e74f5c3ca1d66ebd0fc42340279268227b78d6ef7aed9f4b939bae"
    assert dataset_hash(rows[::-1]) == dataset_hash(rows)


def _push(bucket_dir, files=FILES):
    """The dataset as `panofabric data push` leaves it in the bucket; its hash."""
    rows = sorted([p, len(b), hashlib.sha256(b).hexdigest()] for p, b in files.items())
    want = dataset_hash(rows)
    root = bucket_dir / "ws" / "datasets" / want
    for path, data in files.items():
        (root / "files" / path).parent.mkdir(parents=True, exist_ok=True)
        (root / "files" / path).write_bytes(data)
    (root / "manifest.json").write_text(json.dumps({"format": 1, "hash": f"sha256:{want}", "files": rows}))
    return want, root


@pytest.fixture
def s3(tmp_path, monkeypatch):
    monkeypatch.setenv("RCLONE_CONFIG_PFSTORE_ACCESS_KEY_ID", "AKIDTEST")
    monkeypatch.setenv("RCLONE_CONFIG_PFSTORE_SECRET_ACCESS_KEY", "short-lived-secret")
    with _s3_server(tmp_path, monkeypatch, no_listing=True) as bucket_dir:  # 403 for missing
        yield bucket_dir


def _rclone(want):
    return bucket.Rclone(f"pfstore:pfbucket/ws/datasets/{want}", binary=RCLONE, env=os.environ)


@needs_rclone
def test_a_dataset_is_copied_checked_and_reused(s3, tmp_path, monkeypatch):
    want, _ = _push(s3)
    target = tmp_path / "cache" / want
    assert fetch(_rclone(want), want, target) is True
    for path, data in FILES.items():
        assert (target / "files" / path).read_bytes() == data
    assert json.loads((target / "manifest.json").read_text())["hash"] == f"sha256:{want}"
    assert [p.name for p in target.parent.iterdir()] == [want]  # no temp folder left
    monkeypatch.setattr(bucket.Rclone, "_run", lambda *a, **k: pytest.fail("no download"))
    assert fetch(_rclone(want), want, target) is False


@needs_rclone
def test_only_the_files_the_manifest_lists_are_copied(s3, tmp_path):
    want, root = _push(s3)
    (root / "files" / "planted.bin").write_bytes(b"not in the dataset")
    target = tmp_path / want
    fetch(_rclone(want), want, target)
    assert sorted(str(p.relative_to(target / "files")) for p in (target / "files").rglob("*") if p.is_file()) == sorted(FILES)


@needs_rclone
def test_a_file_changed_after_the_push_is_refused(s3, tmp_path):
    want, root = _push(s3)
    (root / "files" / "train" / "b.bin").write_bytes(b"BB")  # same size, other bytes
    target = tmp_path / want
    with pytest.raises(DataError, match="train/b.bin"):
        fetch(_rclone(want), want, target)
    assert not target.exists()
    assert list(tmp_path.glob(".fetch-*")) == []


@needs_rclone
def test_a_manifest_that_does_not_hash_to_the_pin_is_refused(s3, tmp_path):
    want, root = _push(s3)
    manifest = json.loads((root / "manifest.json").read_text())
    manifest["files"][0][1] += 1
    (root / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(DataError, match="does not match"):
        fetch(_rclone(want), want, tmp_path / want)


@needs_rclone
def test_files_are_fetched_in_batches(s3, tmp_path, monkeypatch):
    want, _ = _push(s3)
    monkeypatch.setattr(data_fetch, "BATCH_FILES", 1)
    calls = []
    real = bucket.Rclone.get_files
    monkeypatch.setattr(bucket.Rclone, "get_files", lambda self, rel, names, local: (calls.append(names), real(self, rel, names, local)))
    fetch(_rclone(want), want, tmp_path / want)
    assert sorted(calls) == [[p] for p in sorted(FILES)]


@needs_rclone
def test_two_fetchers_on_one_disk_keep_one_copy(s3, tmp_path, monkeypatch):
    want, _ = _push(s3)
    target = tmp_path / want
    real = bucket.Rclone.get_files
    raced = []

    def get_files(self, rel, names, local):
        if not raced:  # another node finishes first, while this one copies
            raced.append(True)
            assert fetch(_rclone(want), want, target) is True
        real(self, rel, names, local)

    monkeypatch.setattr(bucket.Rclone, "get_files", get_files)
    assert fetch(_rclone(want), want, target) is True
    assert (target / "files" / "readme.txt").read_bytes() == b"hi"
    assert list(tmp_path.glob(".fetch-*")) == []


def test_a_disk_too_small_is_refused_before_copying(tmp_path, monkeypatch):
    rows = sorted([p, len(b), hashlib.sha256(b).hexdigest()] for p, b in FILES.items())
    want = dataset_hash(rows)

    class _Bucket:
        def read_json(self, rel):
            return {"files": rows}

        def get_files(self, *a):
            pytest.fail("must not copy")

    monkeypatch.setattr(data_fetch.shutil, "disk_usage", lambda p: type("U", (), {"free": 10})())
    with pytest.raises(DataError, match="GiB free"):
        fetch(_Bucket(), want, tmp_path / want)


def test_a_copy_cut_off_long_ago_is_removed_and_one_under_way_is_kept(tmp_path, monkeypatch):
    rows = sorted([p, len(b), hashlib.sha256(b).hexdigest()] for p, b in FILES.items())
    want = dataset_hash(rows)
    old, recent = tmp_path / ".fetch-dead-x1", tmp_path / ".fetch-live-x2"
    for d in (old, recent):
        (d / "files").mkdir(parents=True)
    stale = time.time() - data_fetch.STALE_S - 60
    os.utime(old, (stale, stale))

    class _Bucket:
        def read_json(self, rel):
            return {"files": rows}

    monkeypatch.setattr(data_fetch.shutil, "disk_usage", lambda p: type("U", (), {"free": 10})())
    with pytest.raises(DataError):
        fetch(_Bucket(), want, tmp_path / want)
    assert not old.exists() and recent.is_dir()


@needs_rclone
def test_main_links_the_cache_and_says_what_it_did(s3, tmp_path, monkeypatch, capsys):
    want, _ = _push(s3)
    monkeypatch.setenv("PATH", f"{os.path.dirname(RCLONE)}:{os.environ['PATH']}")
    env = {**os.environ, "PF_DATA_REMOTE": f"pfstore:pfbucket/ws/datasets/{want}", "PF_DATA_HASH": want}
    dest, cache = tmp_path / "work" / "pf-datasets" / want, tmp_path / "cache"
    assert data_fetch.main([str(dest), "--cache", str(cache)], env) == 0
    assert dest.is_symlink() and dest.resolve() == (cache / want).resolve()
    assert (dest / "files" / "readme.txt").read_bytes() == b"hi"
    assert "(copied)" in capsys.readouterr().out
    assert data_fetch.main([str(dest), "--cache", str(cache)], env) == 0  # the next run
    assert "(cached)" in capsys.readouterr().out


def test_the_cache_is_readable_by_other_accounts(s3, tmp_path, monkeypatch):
    want, _ = _push(s3)
    old = os.umask(0o022)
    try:
        fetch(_rclone(want), want, tmp_path / want)
    finally:
        os.umask(old)
    assert (tmp_path / want).stat().st_mode & 0o777 == 0o755


def test_a_link_another_node_made_is_kept_or_replaced_never_refused(tmp_path):
    target, other = tmp_path / "cache" / "h", tmp_path / "cache" / "old"
    target.mkdir(parents=True)
    other.mkdir()
    dest = tmp_path / "work" / "pf-datasets" / "h"
    data_fetch._link(dest, target)
    data_fetch._link(dest, target)  # a second node, same link: kept
    assert dest.resolve() == target.resolve()
    dest.unlink()
    dest.symlink_to(other)  # a stale one: replaced in place
    data_fetch._link(dest, target)
    assert dest.resolve() == target.resolve()
    assert [p.name for p in dest.parent.iterdir()] == ["h"]


def test_main_fails_in_one_line(tmp_path, capsys):
    assert data_fetch.main([str(tmp_path / "d")], {"PF_DATA_HASH": "nope"}) == 1
    err = capsys.readouterr().err
    assert err.startswith("[data_fetch] FAILED:") and err.count("\n") == 1
