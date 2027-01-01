# Copyright (c) Panocular AI.
#
# HeLoCoRLClient against a real localhost AsyncDiLoCoServer (the HTTP /sync
# protocol end to end), the applied=False re-baseline path (stubbed wire),
# and build_server's outer-method dispatch.

import os
import urllib.error
import urllib.request
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import panoengine.decentralized.parameter_server as server_mod
from panoengine.decentralized.parameter_server import HeLoCoRLClient
from panoengine.decentralized.parameter_server import build_server, param_metadata


@pytest.mark.parametrize("should_quantize", [False, True])
def test_real_server_roundtrip(should_quantize):
    """End-to-end over the real HTTP /sync protocol: pull adopts the server's
    weights; push applies the outer step and returns the updated global.
    With plain SGD(lr=1) the outer step theta - 1.0 * (theta - theta_local)
    lands exactly on theta_local, so the expected result is exact (up to int8
    quantization error on the uploaded pseudo-gradient when quantizing)."""
    from panoengine.decentralized.async_diloco import AsyncDiLoCoServer

    torch.manual_seed(0)
    model = nn.Linear(4, 3)  # fp32 CPU
    server = AsyncDiLoCoServer(
        model,
        torch.optim.SGD(model.parameters(), lr=1.0),
        port=0,
        should_quantize=should_quantize,
    )
    try:
        names, shapes, dtypes = param_metadata(model)
        assert names == [n for n, _ in model.named_parameters()]
        # Reported as the server's storage dtype regardless of model dtype.
        assert all(dt is torch.float32 for dt in dtypes.values())
        client = HeLoCoRLClient(
            server.address(),
            names,
            shapes,
            dtypes,
            should_quantize=should_quantize,
            sync_timeout=10.0,
        )

        pulled = client.pull()
        for name, p in model.named_parameters():
            assert torch.equal(pulled[name], p.detach())

        local = {name: p.detach() + 0.25 for name, p in model.named_parameters()}
        pushed = client.push(local, speed=1.0)
        for name in names:
            # Quantization error bound: scale/2 = max|Delta|/254 per block;
            # Delta is uniformly 0.25 here so the bound is tiny but not zero.
            tol = 0.0 if not should_quantize else 0.25 / 254 + 1e-7
            assert torch.allclose(pushed[name], local[name], atol=tol, rtol=0)
        assert client._baseline_revision == 1
    finally:
        server.shutdown()


def test_fragment_roundtrip_matches_whole_model():
    """Fragment-wise sync end to end: rotating fragment pushes against a
    fragmented server land bitwise where one whole-model push against a P=1
    twin lands (per-parameter outer math — see torchft's fragment tests),
    and each push only carries/returns its own fragment's names."""
    from panoengine.decentralized.async_diloco import AsyncDiLoCoServer

    def make(num_fragments):
        torch.manual_seed(0)
        model = nn.Linear(4, 3)  # 2 params -> P=2 puts weight/bias apart
        server = AsyncDiLoCoServer(
            model,
            torch.optim.SGD(model.parameters(), lr=1.0),
            port=0,
            num_fragments=num_fragments,
        )
        names, shapes, dtypes = param_metadata(model)
        client = HeLoCoRLClient(
            server.address(), names, shapes, dtypes,
            sync_timeout=10.0, num_fragments=num_fragments,
        )
        return model, server, client, names

    model1, server1, client1, names = make(1)
    model2, server2, client2, _ = make(2)
    try:
        client1.pull()
        client2.pull()
        local = {n: p.detach() + 0.25 for n, p in model1.named_parameters()}
        whole = client1.push(local, speed=1.0)
        merged = {}
        for frag in range(2):
            frag_names = client2.frag_names(frag)
            part = client2.push(
                {n: local[n] for n in frag_names}, speed=1.0, fragment=frag
            )
            assert sorted(part) == sorted(frag_names)
            merged.update(part)
        assert sorted(merged) == sorted(names)
        for name in names:
            assert torch.equal(merged[name], whole[name]), name
        assert server2.status()["revision"] == 2
        assert client2._baseline_revision == 2
    finally:
        server1.shutdown()
        server2.shutdown()


def test_push_rejected_by_server_rebaselines():
    """applied=False (stale baseline, e.g. server checkpoint restore) from an
    older server: the push is dropped but the response is still adopted as a
    re-baseline."""
    client = HeLoCoRLClient(
        "http://fake/sync",
        ["w", "b"],
        {"w": torch.Size([2]), "b": torch.Size([1])},
        {"w": torch.float32, "b": torch.float32},
    )
    client._global_params["w"].copy_(torch.tensor([1.0, 2.0]))
    # Replace the parent's HTTP roundtrip with a canned rejection response.
    client._session_roundtrip = lambda flag, speed, flat_grads, fragment=None, **_: (
        torch.tensor([9.0, 9.0, 9.0]),
        0,
        42,
        False,
    )

    got = client.push({"w": torch.zeros(2), "b": torch.zeros(1)})

    assert torch.equal(got["w"], torch.tensor([9.0, 9.0]))
    assert client._baseline_revision == 42


def test_build_server_selects_outer_method(monkeypatch):
    class _StubServer:
        def __init__(self, model, outer, **kwargs):
            self.model, self.outer, self.kwargs = model, outer, kwargs

    class _StubServer2(_StubServer):
        pass

    monkeypatch.setattr(server_mod, "HeLoCoServer", _StubServer)
    monkeypatch.setattr(server_mod, "AsyncDiLoCoServer", _StubServer2)

    model = nn.Linear(2, 2)
    heloco = build_server(model, outer_method="heloco", should_quantize=True)
    assert type(heloco) is _StubServer
    assert type(heloco.outer).__name__ == "HeLoCoOptimizer"
    assert heloco.kwargs["should_quantize"] is True

    diloco = build_server(nn.Linear(2, 2), outer_method="diloco")
    assert type(diloco) is _StubServer2
    assert type(diloco.outer).__name__ == "DelayedNesterovOptimizer"

    with pytest.raises(ValueError, match="unknown outer_method"):
        build_server(nn.Linear(2, 2), outer_method="bogus")


@pytest.mark.parametrize("host", ["127.0.0.1", "0.0.0.0", ""])
def test_the_parameter_server_listens_on_the_host_it_is_given(monkeypatch, host):
    """--host 127.0.0.1 is reachable on that address alone (127.0.0.2 stands for the
    machine's other addresses); without --host it listens on all of them."""
    started = {}

    def build(model, **kwargs):
        started["server"] = build_server(model, **kwargs)
        raise KeyboardInterrupt  # up: leave main() here

    replica = SimpleNamespace(model=None, hf_assets_path="")
    monkeypatch.setattr("panoengine.train.cli.EngineConfigLoader.load", lambda self, a: replica)
    monkeypatch.setattr(server_mod, "build_global_model", lambda *a: nn.Linear(2, 2))
    monkeypatch.setattr(server_mod, "build_server", build)
    argv = ["ps", "--config", "x", "--port", "0", *(["--host", host] if host else [])]
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(KeyboardInterrupt):
        server_mod.main()
    server = started["server"]
    try:
        for address in ("127.0.0.1", "127.0.0.2"):
            url = f"http://{address}:{server._port()}/status"
            if host == "127.0.0.1" and address != host:
                with pytest.raises(urllib.error.URLError, match="refused"):
                    urllib.request.urlopen(url, timeout=5)
            else:
                assert urllib.request.urlopen(url, timeout=5).status == 200
    finally:
        server.shutdown()


def test_a_restarted_server_resumes_from_its_checkpoint(tmp_path):
    """--checkpoint_path: the server saves as it commits, and a server started on
    the same path comes back at the saved revision with the saved weights."""
    from panoengine.decentralized.tests.async_diloco_test import _make_model, push_pull

    path = str(tmp_path / "ps" / "server.ckpt")  # the folder is made on first save
    model = _make_model()
    server = build_server(model, checkpoint_path=path, checkpoint_every=1)
    push_pull(server.address(), model, grad_value=1.0)
    server.wait_for_checkpoint()
    assert os.path.exists(path)
    saved = {n: p.detach().clone() for n, p in server._model.named_parameters()}

    again = build_server(_make_model(), checkpoint_path=path)
    assert again._revision == 1
    for n, p in again._model.named_parameters():
        torch.testing.assert_close(p.data, saved[n])


def test_the_global_model_keeps_its_complex_rope_cache(monkeypatch):
    """torchtitan refuses to recast a buffer, so the server casts parameters only."""
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.models.llama3 import build_model_config

    monkeypatch.setattr(server_mod, "HeLoCoServer", lambda model, outer, **kw: model)
    config = build_model_config("debugmodel", parallelism=ParallelismConfig())
    model = server_mod.build_global_model(config, "")
    for p in model.parameters():
        p.data = p.data.bfloat16()
    model = build_server(model, outer_method="heloco")
    assert {p.dtype for p in model.parameters()} == {torch.float32}
    assert torch.complex64 in {b.dtype for b in model.buffers()}


def _rclone():
    import shutil
    import sys
    from pathlib import Path

    beside = Path(sys.executable).with_name("rclone")
    return os.environ.get("PF_TEST_RCLONE") or shutil.which("rclone") or (
        str(beside) if beside.exists() else None
    )


@pytest.mark.skipif(_rclone() is None, reason="rclone is not installed")
def test_a_server_s_saves_go_to_the_bucket_newest_two_kept(tmp_path):
    """PF_CKPT_DEST=s3: each periodic save is uploaded as ps/rev-<R>/ (server.pt, then
    manifest.json) on the save's own thread; the bucket keeps the newest 2."""
    import json

    from panoengine.decentralized.tests.async_diloco_test import _make_model, push_pull

    bucket = tmp_path / "bucket"
    env = {"PF_CKPT_DEST": "s3", "PF_CKPT_REMOTE": str(bucket)}
    model = _make_model()
    server = build_server(model, checkpoint_path=str(tmp_path / "server.pt"), checkpoint_every=1)
    rows = []
    settings = server_mod.install_ps_from_env(server, env)
    assert settings is not None
    server.on_checkpoint.rclone.binary = _rclone()
    server.on_checkpoint.report = lambda **f: rows.append(f)
    for _ in range(3):
        push_pull(server.address(), model, grad_value=1.0)
        server.wait_for_checkpoint()
    assert sorted(p.name for p in (bucket / "ps").iterdir()) == ["rev-2", "rev-3"]
    assert sorted(p.name for p in (bucket / "ps" / "rev-3").iterdir()) == [
        "manifest.json", "server.pt",
    ]  # fmt: skip
    manifest = json.loads((bucket / "ps" / "rev-3" / "manifest.json").read_text())
    size = (bucket / "ps" / "rev-3" / "server.pt").stat().st_size
    assert manifest["revision"] == 3 and manifest["total_bytes"] == size
    assert [(r["source"], r["step"], r["status"]) for r in rows] == [
        ("ps", 1, "ready"), ("ps", 2, "ready"), ("ps", 3, "ready"),
    ]  # fmt: skip


def test_a_failed_server_upload_is_reported_and_the_server_goes_on(tmp_path):
    from panoengine.bucket import UploadError

    class Broken:
        def put(self, *a):
            raise UploadError("the bucket said no")

    rows = []
    (tmp_path / "server.pt").write_bytes(b"x")
    upload = server_mod.PsUpload(Broken(), report=lambda **f: rows.append(f))
    upload(str(tmp_path / "server.pt"), 4)
    assert rows == [{"source": "ps", "step": 4, "status": "failed", "error": "the bucket said no"}]


def test_an_upload_still_running_at_shutdown_is_stopped():
    from types import SimpleNamespace

    from panoengine.bucket import SaveSettings

    class Rclone:
        killed = False

        def kill(self):
            self.killed = True

    rclone = Rclone()
    server = SimpleNamespace(
        on_checkpoint=server_mod.PsUpload(rclone),
        wait_for_checkpoint=lambda timeout: None,
        checkpoint_final=lambda: None,
    )
    server_mod._drain(server, SaveSettings("s3", "r:b", 0.1))
    assert rclone.killed


def test_a_folder_destination_keeps_no_server_state():
    assert server_mod.install_ps_from_env(object(), {"PF_CKPT_DEST": "file"}) is None
    assert server_mod.install_ps_from_env(object(), {}) is None


_STOPPING_SERVER = """
import signal, sys, time
from panoengine.decentralized import parameter_server as ps
from panoengine.decentralized.tests.async_diloco_test import _make_model, push_pull

root, slow_rclone = sys.argv[1], sys.argv[2]
model = _make_model()
server = ps.build_server(model, checkpoint_path=root + "/server.pt", checkpoint_every=1)
saves = ps.install_ps_from_env(server, {"PF_CKPT_DEST": "s3", "PF_CKPT_REMOTE": root + "/bucket"})
server.on_checkpoint.rclone.binary = slow_rclone
signal.signal(signal.SIGTERM, ps._interrupt)
push_pull(server.address(), model, grad_value=1.0)  # starts a save and its slow upload
try:
    print("READY", flush=True)  # inside: the TERM can come before the next line
    while True:
        time.sleep(3600)
except KeyboardInterrupt:
    pass
ps._drain(server, saves)  # as main() does
print("DONE", flush=True)
"""


@pytest.mark.parametrize("bucket", [True, False])
def test_shutdown_saves_the_revisions_since_the_last_save(tmp_path, bucket):
    """Saves every 3 revisions, 4 committed: the drain at shutdown saves revision 4,
    the run's last state, and a server restarted on the path comes back there. Also
    with no bucket: an export of the run's model is made from that save."""
    from panoengine.bucket import SaveSettings
    from panoengine.decentralized.tests.async_diloco_test import _make_model, push_pull

    settings = SaveSettings("s3", "r:b", 30.0) if bucket else None

    path = str(tmp_path / "server.pt")
    model = _make_model()
    server = build_server(model, checkpoint_path=path, checkpoint_every=3)
    saved = []
    server.on_checkpoint = lambda p, revision: saved.append(revision)
    for _ in range(4):
        push_pull(server.address(), model, grad_value=1.0)
        server.wait_for_checkpoint()
    assert saved == [3]
    server_mod._drain(server, settings)
    assert saved == [3, 4]
    server_mod._drain(server, settings)  # nothing new: no save
    assert saved == [3, 4]
    assert build_server(_make_model(), checkpoint_path=path)._revision == 4


@pytest.mark.skipif(_rclone() is None, reason="rclone is not installed")
def test_sigterm_waits_for_the_save_being_uploaded(tmp_path):
    """Teardown sends SIGTERM (twice, here) while a save is uploading: the server
    finishes the upload before it exits."""
    import signal
    import subprocess
    import sys
    import time

    slow = tmp_path / "slow-rclone"
    slow.write_text(f'#!/bin/sh\nsleep 1\nexec {_rclone()} "$@"\n')
    slow.chmod(0o755)
    proc = subprocess.Popen(
        [sys.executable, "-c", _STOPPING_SERVER, str(tmp_path), str(slow)],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout.readline().strip() == "READY"
        proc.send_signal(signal.SIGTERM)
        time.sleep(0.3)
        proc.send_signal(signal.SIGTERM)
        out, _ = proc.communicate(timeout=120)
    finally:
        proc.kill()
    assert proc.returncode == 0 and "DONE" in out
    assert (tmp_path / "bucket" / "ps" / "rev-1" / "manifest.json").exists()
