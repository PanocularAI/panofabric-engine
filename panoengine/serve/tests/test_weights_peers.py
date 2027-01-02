# Copyright (c) Panocular AI.
#
# A fleet replica sharing its model files (the key guard's /panoengine/weights routes,
# weights.WeightsShare), and a starting replica taking its model from a live one before
# the Hub (weights.from_peers): raw ASGI calls for the routes, a real loopback server
# for the fetch.

from __future__ import annotations

import asyncio
import hashlib
import json
import socket
import sys
import threading
import time
from pathlib import Path

import pytest

from panoengine.serve import vllm_server, weights
from panoengine.serve.upstream_guard import UpstreamKeyGuard
from panoengine.serve.weights import WEIGHTS_DIR_ENV, WEIGHTS_MODEL_ENV, from_peers

KEY = "fleet-upstream-key"
FILES = {"config.json": b'{"model_type": "qwen3"}', "model.safetensors": b"w" * 100_000,
         "sub/tokenizer.json": b"{}"}
ARGS = ["--model", "org/model", "--revision", "abc123", "--port", "8801"]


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


def _once(guard, path: str, *, key: str | None = KEY, method: str = "GET"):
    """(status, headers, body) of one request through `guard`."""
    headers = [] if key is None else [(b"authorization", f"Bearer {key}".encode())]
    sent: list[dict] = []

    async def receive():
        return {"type": "http.request", "body": b""}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": method, "path": path, "headers": headers}
    asyncio.run(guard(scope, receive, send))
    body = b"".join(m.get("body", b"") for m in sent[1:])
    return sent[0]["status"], dict(sent[0]["headers"]), body


def _get(guard, path: str, **kw):
    """_once, asked again while the copy is still being hashed (503)."""
    deadline = time.monotonic() + 10
    while (answer := _once(guard, path, **kw))[0] == 503 and time.monotonic() < deadline:
        time.sleep(0.01)
    return answer


def test_a_replica_shares_the_manifest_of_its_copy(copy):
    status, _, body = _get(_guard(), "/panoengine/weights/manifest.json")
    assert status == 200
    assert json.loads(body) == {n: hashlib.sha256(d).hexdigest() for n, d in FILES.items()}


def test_a_replica_shares_each_file_its_manifest_lists(copy):
    guard = _guard()
    status, headers, body = _get(guard, "/panoengine/weights/sub/tokenizer.json")
    assert (status, body) == (200, b"{}")
    status, headers, body = _get(guard, "/panoengine/weights/model.safetensors", method="HEAD")
    assert (status, headers[b"content-length"], body) == (200, b"100000", b"")


@pytest.mark.parametrize("name", ["other.bin", "../copy/config.json", "sub"])
def test_a_name_the_manifest_does_not_list_is_not_found(copy, name):
    assert _get(_guard(), f"/panoengine/weights/{name}")[0] == 404


def test_a_copy_still_being_hashed_answers_503(copy, monkeypatch):
    hashed = threading.Event()

    def slow_manifest(root):
        hashed.wait(10)
        return {}

    monkeypatch.setattr(weights, "manifest_of", slow_manifest)
    guard = _guard()
    assert _once(guard, "/panoengine/weights/manifest.json")[0] == 503
    hashed.set()
    assert _get(guard, "/panoengine/weights/manifest.json")[:3:2] == (200, b"{}")


def test_sharing_needs_the_upstream_key(copy):
    guard = _guard()
    assert _get(guard, "/panoengine/weights/manifest.json", key=None)[0] == 401
    assert _get(guard, "/panoengine/weights/config.json", key="wrong")[0] == 401


def test_a_replica_without_a_copy_shares_nothing(copy, monkeypatch):
    monkeypatch.delenv(WEIGHTS_DIR_ENV)
    monkeypatch.delenv(WEIGHTS_MODEL_ENV, raising=False)
    assert _get(_guard(), "/panoengine/weights/manifest.json")[0] == 404


def test_without_the_guard_key_the_routes_reach_the_app(copy, monkeypatch):
    monkeypatch.delenv("VLLM_API_KEY")
    assert _get(_guard(), "/panoengine/weights/manifest.json", key=None)[2] == b"vllm"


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


def test_a_starting_replica_serves_a_copy_from_a_live_one(peer, no_hub_copy, tmp_path):
    dest = tmp_path / "fetched"
    args = from_peers(["http://127.0.0.1:9", peer], dest, ARGS)   # the first one is down
    assert args == ["--model", str(dest), "--served-model-name", "org/model",
                    "--port", "8801"]
    assert {p.relative_to(dest).as_posix(): p.read_bytes()
            for p in dest.rglob("*") if p.is_file()} == FILES
    assert weights.os.environ[WEIGHTS_DIR_ENV] == str(dest)   # it shares the copy in turn


def test_a_served_name_given_is_kept(peer, no_hub_copy, tmp_path):
    args = from_peers([peer], tmp_path / "fetched", [*ARGS, "--served-model-name", "chat"])
    assert args.count("--served-model-name") == 1 and args[-1] == "chat"


def test_with_no_peer_giving_the_model_vllm_fetches_it(peer, no_hub_copy, tmp_path,
                                                       monkeypatch):
    monkeypatch.setenv("VLLM_API_KEY", "not-the-fleet-key")   # every peer refuses it
    assert from_peers([peer, "http://127.0.0.1:9"], tmp_path / "fetched", ARGS) == ARGS


def test_a_model_in_the_local_hub_cache_asks_no_peer(monkeypatch, tmp_path):
    monkeypatch.setattr(weights, "hub_copy", lambda model, revision: tmp_path)
    monkeypatch.setattr(weights, "fetch_model_dir", lambda *a, **kw: pytest.fail("asked"))
    assert from_peers(["http://127.0.0.1:9"], tmp_path / "fetched", ARGS) == ARGS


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
