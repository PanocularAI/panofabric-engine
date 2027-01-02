# Copyright (c) Panocular AI.
#
# A replica's build identity (serve/identity.py): what it says of its files, engine,
# template and settings, and its route.

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from panoengine.serve.identity import (
    ROUTE,
    IdentityRoute,
    flag,
    identity,
    identity_report,
)

CONFIG = {"architectures": ["Qwen3ForCausalLM"]}


def _snapshot(root: Path, blobs: dict[str, bytes], *, commit: str = "c0ffee") -> Path:
    """A Hub cache snapshot: each file a link to a blob named by its (made-up) hash."""
    repo = root / "models--org--model"
    (repo / "blobs").mkdir(parents=True)
    snap = repo / "snapshots" / commit
    snap.mkdir(parents=True)
    for name, data in blobs.items():
        blob = repo / "blobs" / f"hash-of-{name}-{len(data)}"
        blob.write_bytes(data)
        (snap / name).symlink_to(Path("../../blobs") / blob.name)
    return snap


def _folder(root: Path, files: dict[str, bytes]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (root / name).write_bytes(data)
    return root


def test_flag_reads_both_spellings_and_the_last_one_wins():
    argv = ["--model", "a", "--dtype=half", "--model=b", "-q", "fp8"]
    assert (flag(argv, "--model"), flag(argv, "--dtype"), flag(argv, "--quantization", "-q")) == (
        "b", "half", "fp8")
    assert flag(argv, "--revision") is None


def test_a_cached_model_is_named_by_the_hubs_hashes_and_its_commit(tmp_path):
    snap = _snapshot(tmp_path, {"model.safetensors": b"w" * 10, "config.json": b"{}",
                                "chat_template.jinja": b"{{ messages }}"})
    found = identity(["--model", str(snap), "--kv-cache-dtype", "fp8"])
    assert found["revision"] == "c0ffee"
    assert found["weights"] is not None and len(found["weights"]) == 64
    assert found["template"] is not None
    assert (found["quantization"], found["dtype"], found["kv_cache_dtype"]) == (
        None, "auto", "fp8")
    assert "engine" not in found and found["speculative"] is None
    # a file swapped in the cache is another blob, so another fingerprint
    other = _snapshot(tmp_path / "2", {"model.safetensors": b"x" * 11, "config.json": b"{}",
                                       "chat_template.jinja": b"{{ messages }}"})
    assert identity(["--model", str(other)])["weights"] != found["weights"]


def test_a_folder_of_weights_tells_another_file_from_the_same(tmp_path):
    q8 = {"model.safetensors": b"8" * 4096, "config.json": json.dumps(CONFIG).encode()}
    a = identity(["--model", str(_folder(tmp_path / "a", q8))])
    same = identity(["--model", str(_folder(tmp_path / "b", q8))])
    q4_files = {**q8, "model.safetensors": b"4" * 2048}
    q4 = identity(["--model", str(_folder(tmp_path / "c", q4_files))])
    assert a["weights"] == same["weights"] != q4["weights"]
    assert a["revision"] is None


def test_quantization_comes_from_the_flag_then_the_config_then_a_gguf_file(tmp_path):
    config = {**CONFIG, "quantization_config": {"quant_method": "fp8"}}
    folder = _folder(tmp_path / "m", {"config.json": json.dumps(config).encode(),
                                      "model.safetensors": b"w"})
    assert identity(["--model", str(folder)])["quantization"] == "fp8"
    assert identity(["--model", str(folder), "--quantization", "awq"])["quantization"] == "awq"
    gguf = tmp_path / "model-Q4_K_M.gguf"
    gguf.write_bytes(b"GGUF")
    assert identity(["--model", str(gguf)])["quantization"] == "gguf"


@pytest.mark.parametrize(("config", "reported"), [
    ({"quant_method": "gptq", "bits": 4}, "gptq 4-bit"),
    ({"quant_method": "compressed-tensors",
      "config_groups": {"group_0": {"weights": {"num_bits": 8}}}}, "compressed-tensors 8-bit"),
    ({"quant_method": "fp8"}, "fp8"),
])
def test_quantization_names_the_weight_bits_where_the_config_does(tmp_path, config, reported):
    """A 4-bit compressed-tensors file and an 8-bit one name the same method: the bits
    tell them apart."""
    folder = _folder(tmp_path / "m", {
        "config.json": json.dumps({**CONFIG, "quantization_config": config}).encode(),
        "model.safetensors": b"w"})
    assert identity(["--model", str(folder)])["quantization"] == reported


@pytest.mark.parametrize("name", ["generation_config.json", "tokenizer.json"])
def test_the_fingerprint_covers_the_generation_config_and_tokenizer(tmp_path, name):
    files = {"model.safetensors": b"w", "config.json": b"{}", name: b"{}"}
    a = identity(["--model", str(_folder(tmp_path / "a", files))])["weights"]
    b = identity(["--model", str(_folder(tmp_path / "b", {**files, name: b"{ }"}))])["weights"]
    assert a != b


def test_an_inline_template_longer_than_a_path_may_be_is_the_template(tmp_path):
    long = "{{ messages }}" * 1000
    assert identity(["--model", str(tmp_path), "--chat-template", long])["template"] is not None


def test_the_template_is_the_flags_else_the_tokenizer_configs(tmp_path):
    tok = {"chat_template": "{{ a }}"}
    folder = _folder(tmp_path / "m", {"tokenizer_config.json": json.dumps(tok).encode(),
                                      "model.safetensors": b"w"})
    own = identity(["--model", str(folder)])["template"]
    file = tmp_path / "tool.jinja"
    file.write_text("{{ b }}")
    given = identity(["--model", str(folder), "--chat-template", str(file)])["template"]
    assert own is not None and given is not None and own != given


def test_a_model_this_machine_does_not_hold_has_no_fingerprint(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    found = identity(["--model", str(tmp_path / "nowhere")])
    assert (found["weights"], found["template"], found["quantization"]) == (None, None, None)


def _asgi(route: IdentityRoute, path: str) -> tuple[int, bytes]:
    sent: list[dict] = []

    async def receive():
        return {"type": "http.request", "body": b""}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": "GET", "path": path, "headers": []}
    asyncio.run(route(scope, receive, send))
    return sent[0]["status"], b"".join(m.get("body", b"") for m in sent[1:])


def test_the_route_answers_the_identity_and_passes_everything_else(tmp_path, monkeypatch):
    snap = _snapshot(tmp_path, {"model.safetensors": b"w", "config.json": b"{}"})
    monkeypatch.setattr("sys.argv", ["api_server.py", "--model", str(snap)])

    async def app(scope, receive, send):
        await send({"type": "http.response.start", "status": 204, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    route = IdentityRoute(app)
    status, body = _asgi(route, ROUTE)
    assert status == 200 and json.loads(body)["revision"] == "c0ffee"
    assert _asgi(route, "/v1/models")[0] == 204


@pytest.mark.parametrize("body", [b"[]", b"not json", b"{" + b" " * 20_000 + b"}"])
def test_a_report_that_is_no_small_object_is_empty(body):
    assert identity_report(body) == {}


def test_a_report_keeps_only_short_string_fields():
    body = json.dumps({"weights": "ab", "engine": None, "n": 3, "long": "x" * 300}).encode()
    assert identity_report(body) == {"weights": "ab", "engine": None}
