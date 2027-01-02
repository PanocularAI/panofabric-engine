# Copyright (c) Panocular AI.
#
# A fleet replica sharing its model files (the key guard's /panoengine/weights routes,
# weights.WeightsShare), and a starting replica taking its model from a live one before
# the Hub, each file checked against the Hub's hashes (weights.from_peers): raw ASGI
# calls for the routes, a real loopback server for the fetch.

from __future__ import annotations

import asyncio
import hashlib
import json
import socket
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from panoengine.serve import vllm_server, weights
from panoengine.serve.upstream_guard import UpstreamKeyGuard
from panoengine.serve.weights import (
    WEIGHTS_DIR_ENV,
    WEIGHTS_MODEL_ENV,
    HubFiles,
    from_peers,
    git_oid,
)

KEY = "fleet-upstream-key"
FILES = {"config.json": b'{"model_type": "qwen3"}', "model.safetensors": b"w" * 100_000,
         "sub/tokenizer.json": b"{}"}
ARGS = ["--model", "org/model", "--revision", "abc123", "--port", "8801"]
# What the Hub lists for FILES: the weights in LFS, the rest in git.
HUB = HubFiles("c0ffee", {"model.safetensors": hashlib.sha256(FILES["model.safetensors"])
                          .hexdigest()},
               {n: git_oid(d) for n, d in FILES.items() if n != "model.safetensors"})


@pytest.fixture
def copy(tmp_path, monkeypatch) -> Path:
    """A replica with the upstream key whose copy of its model is a directory."""
    root = tmp_path / "copy"
    for name, data in FILES.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(data)
    monkeypatch.setenv("VLLM_API_KEY", KEY)
    monkeypatch.setenv(WEIGHTS_DIR_ENV, str(root))
    return root


def _guard() -> UpstreamKeyGuard:
    async def app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"vllm"})

    return UpstreamKeyGuard(app)


def _scope(path: str, *, key: str | None = KEY, method: str = "GET") -> dict:
    headers = [] if key is None else [(b"authorization", f"Bearer {key}".encode())]
    return {"type": "http", "method": method, "path": path, "headers": headers}


async def _no_disconnect():
    """A client's receive once its request is in: nothing more until it goes."""
    await asyncio.Event().wait()


def _once(guard, path: str, **kw):
    """(status, headers, body) of one request through `guard`."""
    sent: list[dict] = []
    receive = _no_disconnect

    async def send(message):
        sent.append(message)

    asyncio.run(guard(_scope(path, **kw), receive, send))
    body = b"".join(m.get("body", b"") for m in sent[1:])
    return sent[0]["status"], dict(sent[0]["headers"]), body


def test_a_replica_lists_the_files_of_its_copy(copy):
    status, _, body = _once(_guard(), "/panoengine/weights/")
    assert (status, json.loads(body)) == (200, sorted(FILES))


def test_a_replica_shares_each_file_of_its_copy(copy):
    guard = _guard()
    status, headers, body = _once(guard, "/panoengine/weights/sub/tokenizer.json")
    assert (status, body) == (200, b"{}")
    status, headers, body = _once(guard, "/panoengine/weights/model.safetensors", method="HEAD")
    assert (status, headers[b"content-length"], body) == (200, b"100000", b"")


@pytest.mark.parametrize("name", ["other.bin", "../copy/config.json", "sub"])
def test_a_name_not_in_the_copy_is_not_found(copy, name):
    assert _once(_guard(), f"/panoengine/weights/{name}")[0] == 404


def test_a_replica_sending_its_most_files_answers_503(copy):
    """A replica that starts while MAX_SENDS others copy asks its next source."""
    guard, release, receive = _guard(), asyncio.Event(), _no_disconnect

    async def scenario():
        started: list[int] = []

        async def held(message):   # a slow reader: holds its first chunk
            if message.get("more_body"):
                started.append(1)
                await release.wait()

        copies = [asyncio.create_task(guard(_scope("/panoengine/weights/config.json"),
                                            receive, held))
                  for _ in range(weights.MAX_SENDS)]
        while len(started) < weights.MAX_SENDS:
            await asyncio.sleep(0)
        sent: list[dict] = []

        async def send(message):
            sent.append(message)

        await guard(_scope("/panoengine/weights/config.json"), receive, send)
        release.set()
        await asyncio.gather(*copies)
        await guard(_scope("/panoengine/weights/config.json"), receive, send)
        return [m["status"] for m in sent if "status" in m]

    assert asyncio.run(scenario()) == [503, 200]


def test_a_client_that_goes_stops_the_copy(copy, monkeypatch):
    monkeypatch.setattr(weights, "_CHUNK", 1000)   # 100 chunks for the weights file
    chunks: list[bytes] = []

    async def receive():
        return {"type": "http.disconnect"}

    async def send(message):
        chunks.append(message.get("body", b""))
        await asyncio.sleep(0)

    asyncio.run(_guard()(_scope("/panoengine/weights/model.safetensors"), receive, send))
    assert len(chunks) < 10


def test_sharing_needs_the_upstream_key(copy):
    guard = _guard()
    assert _once(guard, "/panoengine/weights/", key=None)[0] == 401
    assert _once(guard, "/panoengine/weights/config.json", key="wrong")[0] == 401


def test_a_replica_without_a_copy_shares_nothing(copy, monkeypatch):
    monkeypatch.delenv(WEIGHTS_DIR_ENV)
    monkeypatch.delenv(WEIGHTS_MODEL_ENV, raising=False)
    assert _once(_guard(), "/panoengine/weights/")[0] == 404


def test_without_the_guard_key_the_routes_reach_the_app(copy, monkeypatch):
    monkeypatch.delenv("VLLM_API_KEY")
    assert _once(_guard(), "/panoengine/weights/", key=None)[2] == b"vllm"


# ------------------------------------------------------------ the fetch
@pytest.fixture
def peer(copy):
    """The copy's replica, served on loopback: its base URL."""
    uvicorn = pytest.importorskip("uvicorn")
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        port = sk.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(_guard(), host="127.0.0.1", port=port,
                                           log_level="error", lifespan="off"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.01)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(5)


@pytest.fixture
def no_hub_copy(monkeypatch):
    monkeypatch.setattr(weights, "hub_copy", lambda model, revision: None)
    monkeypatch.setattr(weights, "hub_files", lambda model, revision: HUB)


def _files(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*")
            if p.is_file()}


def test_a_starting_replica_serves_a_copy_from_a_live_one(peer, no_hub_copy, tmp_path):
    dest = tmp_path / "fetched"
    args = from_peers(["http://127.0.0.1:9", peer], dest, ARGS)   # the first one is down
    assert args == ["--model", str(dest / "c0ffee"), "--served-model-name", "org/model",
                    "--port", "8801"]
    assert _files(dest / "c0ffee") == FILES
    assert weights.os.environ[WEIGHTS_DIR_ENV] == str(dest / "c0ffee")   # shared in turn


def test_a_served_name_given_is_kept(peer, no_hub_copy, tmp_path):
    args = from_peers([peer], tmp_path / "fetched", [*ARGS, "--served-model-name", "chat"])
    assert args.count("--served-model-name") == 1 and args[-1] == "chat"


@pytest.mark.parametrize("name", ["model.safetensors", "config.json"])
def test_a_file_not_as_the_hub_lists_it_is_refused(copy, peer, no_hub_copy, tmp_path, name):
    """A corrupt or swapped file on the live replica: vLLM fetches the model instead."""
    (copy / name).write_bytes(b"swapped")
    dest = tmp_path / "fetched"
    assert from_peers([peer], dest, ARGS) == ARGS
    assert name not in _files(dest / "c0ffee")


def test_a_file_the_hub_does_not_list_is_not_taken(copy, peer, no_hub_copy, tmp_path):
    (copy / "extra.py").write_bytes(b"import os")
    from_peers([peer], tmp_path / "fetched", ARGS)
    assert _files(tmp_path / "fetched" / "c0ffee") == FILES


def test_without_the_hubs_hashes_no_peer_is_asked(monkeypatch, tmp_path):
    def offline(model, revision):
        raise OSError("no route to the Hub")

    monkeypatch.setattr(weights, "hub_copy", lambda model, revision: None)
    monkeypatch.setattr(weights, "hub_files", offline)
    monkeypatch.setattr(weights, "_copy_from", lambda *a: pytest.fail("asked"))
    assert from_peers(["http://127.0.0.1:9"], tmp_path / "fetched", ARGS) == ARGS


def test_with_no_peer_giving_the_model_vllm_fetches_it(peer, no_hub_copy, tmp_path,
                                                       monkeypatch):
    monkeypatch.setenv("VLLM_API_KEY", "not-the-fleet-key")   # every peer refuses it
    assert from_peers([peer, "http://127.0.0.1:9"], tmp_path / "fetched", ARGS) == ARGS


def test_a_model_in_the_local_hub_cache_asks_no_peer(monkeypatch, tmp_path):
    monkeypatch.setattr(weights, "hub_copy", lambda model, revision: tmp_path)
    monkeypatch.setattr(weights, "hub_files", lambda *a: pytest.fail("asked"))
    assert from_peers(["http://127.0.0.1:9"], tmp_path / "fetched", ARGS) == ARGS


def test_the_hub_lists_the_weights_by_sha256_and_the_rest_by_git_blob(monkeypatch):
    from huggingface_hub import HfApi
    from huggingface_hub.hf_api import BlobLfsInfo, RepoSibling

    siblings = [RepoSibling("model.safetensors", 9, "b1", BlobLfsInfo(9, "5" * 64, 130)),
                RepoSibling("config.json", 2, "b2")]
    monkeypatch.setattr(HfApi, "model_info",
                        lambda self, *a, **kw: SimpleNamespace(sha="c0ffee", siblings=siblings))
    assert weights.hub_files("org/model", None) == HubFiles(
        "c0ffee", {"model.safetensors": "5" * 64}, {"config.json": "b2"})


def test_a_git_blob_id_is_gits_own():
    assert git_oid(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"


@pytest.mark.parametrize("name", ["../outside", "/etc/passwd", "a/../../b", ""])
def test_a_manifest_reaching_outside_its_directory_is_refused(tmp_path, name):
    with pytest.raises(ValueError):
        weights.fetch_manifest("http://127.0.0.1:9", {name: "0" * 64}, tmp_path)


def test_the_wrapper_runs_the_server_on_what_the_peers_gave(monkeypatch, tmp_path):
    runs: list[list[str]] = []
    monkeypatch.setattr(weights, "from_peers",
                        lambda peers, dest, args: [f"from:{','.join(peers)}", *args])
    monkeypatch.setattr(vllm_server, "run_api_server", runs.append)
    monkeypatch.setattr(sys, "argv", ["weights", "--peers", "http://a:1,http://b:2",
                                      "--dest", str(tmp_path), "--", *ARGS])
    weights.main()
    assert runs == [["from:http://a:1,http://b:2", *ARGS]]
