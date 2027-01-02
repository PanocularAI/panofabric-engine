# Copyright (c) Panocular AI.
#
# A replica's build identity: what makes its answers what they are, read back from the
# running server, so the control plane can tell two builds of one model apart and catch a
# replica whose files changed under the same name. ASGI middleware for the replica's vLLM
# server:
#
#   python -m vllm.entrypoints.openai.api_server ... \
#       --middleware panoengine.serve.identity.IdentityRoute
#
# adds GET /panoengine/identity, which answers 200 with
#   {"weights": <sha256 over the weight, config, generation config and tokenizer files> | null,
#    "revision": <the commit the files come from> | null,
#    "vllm": <vLLM's version> | null, "template": <sha256 of the chat template> | null,
#    "quantization": <method, and its weight bits where the config says> | null,
#    "dtype": <--dtype>, "kv_cache_dtype": <...>,
#    "speculative": <--speculative-config as given> | null}
# Listed before the key guard, the route asks for the key like every other. The gateway
# reads it each time a replica comes up and reports it in /gateway/health.
#
# Only what can change an answer is in it. Not the engine's own code: in the replica's
# process it guards requests (the key guard, the hang watch, the GPU health route, image
# type narrowing) or caches them (the disk tier under the KV cache) and never picks a
# token; the one part of it that shapes an answer, the chat template it ships, is
# `template`. So a replica on a newer engine build with the same vLLM, files and settings
# reports the same identity.
#
# Files: a file in the Hub's cache is a link to a blob named by the Hub's own hash of
# it (sha256 for a large file), so nothing is read. Any other file (a folder of weights, a
# verified download) counts by its size and the sha256 of its first MiB, which tells
# another file (a 4-bit one for an 8-bit one) from the same without reading gigabytes.
# shortcut: a file rewritten past its first MiB at the same size reads as the same; hash
# whole files if that ever matters.
#
# `quantization` is --quantization, else the method in the model's config.json, else
# "gguf" for a GGUF file, with the weight bits the config's quantization_config names
# ("gptq 4-bit"; compressed-tensors names them per group): null is a model served as its
# maker published it, unquantized.
# The identity is worked out once, at the first request (the model is loaded by then).

from __future__ import annotations

import asyncio
import hashlib
import importlib.metadata
import json
import sys
from collections.abc import Awaitable, Callable, MutableMapping
from pathlib import Path
from typing import Any

ROUTE = "/panoengine/identity"
_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".gguf", ".pt", ".pth")
# The other files that decide an answer: the model's settings, its default sampling and
# its tokenizer.
_MODEL_FILES = frozenset({
    "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
    "tokenizer.model", "vocab.json", "merges.txt", "special_tokens_map.json"})
_HEAD_BYTES = 1 << 20
# The most a gateway reads of an identity, and keeps of its fields.
REPORT_LIMIT = 16 * 1024
_MAX_FIELDS = 32

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]


def flag(argv: list[str], *names: str) -> str | None:
    """The value of the last of `names` in vLLM's `argv` (`--name value` or `--name=value`)."""
    found = None
    for i, arg in enumerate(argv):
        name, eq, value = arg.partition("=")
        if name in names:
            found = value if eq else (argv[i + 1] if i + 1 < len(argv) else None)
    return found


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def model_path(model: str, revision: str | None) -> Path | None:
    """Where `model` (vLLM's --model: a folder, a file, or a Hub repo) is on this machine;
    None for a repo the Hub's cache does not hold."""
    path = Path(model)
    if path.exists():
        return path
    try:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(model, revision=revision, local_files_only=True))
    except (ImportError, OSError, ValueError):
        return None


def _file_hash(path: Path) -> str:
    """The Hub's hash of a cached file (its blob's name), else its size and first MiB's."""
    real = path.resolve()
    if path.is_symlink() and real.parent.name == "blobs":
        return real.name
    with open(real, "rb") as f:
        head = f.read(_HEAD_BYTES)
    return f"{real.stat().st_size}:{_sha256(head)}"


def weights_fingerprint(path: Path) -> str | None:
    """One sha256 over the weight files and _MODEL_FILES at `path`: a folder's top level,
    as vLLM loads it, or one file. None when it holds none or they cannot be read."""
    files = [path] if path.is_file() else [
        f for f in path.iterdir()
        if f.is_file() and (f.suffix in _WEIGHT_SUFFIXES or f.name in _MODEL_FILES)]
    try:
        lines = sorted(f"{f.name} {_file_hash(f)}" for f in files)
    except OSError:
        return None
    return _sha256("\n".join(lines).encode()) if lines else None


def _read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def template_hash(given: str | None, path: Path | None) -> str | None:
    """The sha256 of the chat template the server uses: --chat-template (a file, or the
    template itself), else the model's chat_template.jinja or its tokenizer config's."""
    text = None
    if given is not None:
        try:
            is_file = Path(given).is_file()
        except OSError:  # longer than a path may be (ENAMETOOLONG): the template itself
            is_file = False
        text = Path(given).read_text() if is_file else given
    elif path is not None and path.is_dir():
        jinja = path / "chat_template.jinja"
        if jinja.is_file():
            text = jinja.read_text()
        elif (kept := _read_json(path / "tokenizer_config.json").get("chat_template")) is not None:
            text = json.dumps(kept, sort_keys=True)
    return _sha256(text.encode()) if text is not None else None


def _bits(config: dict) -> object:
    """The weight bits a quantization_config names: its `bits` (GPTQ, AWQ), else its first
    group's `weights.num_bits` (compressed-tensors); None when it names none."""
    if "bits" in config:
        return config["bits"]
    groups = config.get("config_groups")
    for group in groups.values() if isinstance(groups, dict) else ():
        weights = group.get("weights") if isinstance(group, dict) else None
        if isinstance(weights, dict) and "num_bits" in weights:
            return weights["num_bits"]
    return None


def quantization(given: str | None, path: Path | None) -> str | None:
    """See the module comment."""
    found = _read_json(path / "config.json").get("quantization_config") \
        if path is not None and path.is_dir() else None
    config = found if isinstance(found, dict) else {}
    gguf = path is not None and path.is_file() and path.suffix == ".gguf"
    method = given or config.get("quant_method") or ("gguf" if gguf else None)
    if method is None:
        return None
    bits = _bits(config)
    return f"{method} {bits}-bit" if isinstance(bits, int) and not isinstance(bits, bool) \
        else str(method)


def _vllm_version() -> str | None:
    try:
        return importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        return None


def identity(argv: list[str]) -> dict[str, str | None]:
    """The identity of the server vLLM's `argv` starts (see the module comment)."""
    model, revision = flag(argv, "--model"), flag(argv, "--revision")
    path = model_path(model, revision) if model else None
    cached = path is not None and path.parent.name == "snapshots"
    return {
        "weights": weights_fingerprint(path) if path is not None else None,
        "revision": path.name if cached else revision,
        "vllm": _vllm_version(),
        "template": template_hash(flag(argv, "--chat-template"), path),
        "quantization": quantization(flag(argv, "--quantization", "-q"), path),
        "dtype": flag(argv, "--dtype") or "auto",
        "kv_cache_dtype": flag(argv, "--kv-cache-dtype") or "auto",
        "speculative": flag(argv, "--speculative-config"),
    }


class IdentityRoute:
    """See the module comment. vLLM builds it as `IdentityRoute(app)`; the server's own
    arguments are this process's (the engine's launchers run vLLM in it)."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        self._body: bytes | None = None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("path") != ROUTE or scope.get("method") != "GET":
            await self.app(scope, receive, send)
            return
        if self._body is None:
            found = await asyncio.to_thread(identity, sys.argv[1:])
            self._body = json.dumps(found).encode()
        await send({"type": "http.response.start", "status": 200,
                    "headers": [(b"content-type", b"application/json"),
                                (b"content-length", str(len(self._body)).encode())]})
        await send({"type": "http.response.body", "body": self._body})


def identity_report(body: bytes) -> dict[str, str | None]:
    """A replica's identity as a gateway passes it on, read at the trust boundary: short
    string (or null) fields of a JSON object; {} for a body that is not one."""
    if len(body) > REPORT_LIMIT:
        return {}
    try:
        found = json.loads(body)
    except (ValueError, RecursionError):
        return {}
    if not isinstance(found, dict):
        return {}
    kept = [(k, v) for k, v in found.items()
            if isinstance(k, str) and len(k) <= 64
            and (v is None or isinstance(v, str) and len(v) <= 256)]
    return dict(kept[:_MAX_FIELDS])
