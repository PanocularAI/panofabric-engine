"""Serving-format checkpoint export: a training checkpoint as a model directory vLLM loads.

A run's checkpoints are torchtitan DCP saves (sharded, full training state). Serving
needs Hugging Face safetensors plus the base repo's ``config.json`` and tokenizer, which
the trainer never writes. Two ways in, one result:

* **In the trainer** (``install``): after a checkpoint save, the trainer writes the
  model's weights again in HF format through its own checkpointer (``to_hf``, every rank
  writing its shards), so nothing is reloaded and no rank sits out a collective. The
  control plane turns it on per run through the environment (it reaches pretrain and RL
  trainers alike, whose CLIs differ)::

      PF_EXPORT_POLICY=final|every_save   PF_EXPORT_DIR=<dir>   [PF_EXPORT_HUB_REPO=<name>]

* **From a save on disk** (``python -m panoengine.train.export``): rebuilds the preset's
  model on CPU, loads the DCP step into it and writes the same directory. The control
  plane runs it to export a step after the fact.

Either way the directory is finished the same way (base config and tokenizer copied in,
optionally pushed to a private Hugging Face repo), and the outcome is ONE stdout line
the control plane parses, as it does PFMETRICS::

    PFCHECKPOINT {"step": 6, "status": "ready", "path": "/abs/step-6", "size_bytes": ...}
"""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import os
import shutil
import sys
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

logger = logging.getLogger(__name__)

POLICIES = ("final", "every_save")
# The base-repo files a served directory needs besides the weights: the same list the
# control plane fetches as a repo's tokenizer + config (spec/engine.py
# HF_TOKENIZER_PATTERNS).
BASE_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer*",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "*.model",
)
# Exported weights are bf16 whatever the preset's export_dtype says: the models trained
# here are bf16 checkpoints, and fp16 can overflow their activations.
EXPORT_DTYPE = "bfloat16"

Emit = Callable[..., None]


def _cause(e: BaseException) -> str:
    """An error as the user reads it: its message. The control plane hides anything
    shaped like a traceback (``SomeError: ...``), and the messages raised here are
    written to be shown."""
    return str(e) or type(e).__name__


def emit(step: int, status: Literal["exporting", "ready", "failed"], **fields: object) -> None:
    """Print the PFCHECKPOINT line the control plane records the export from."""
    print("PFCHECKPOINT " + json.dumps({"step": step, "status": status, **fields}), flush=True)


@dataclass(frozen=True)
class ExportSettings:
    """What the control plane asked for. ``hub_repo`` is a repo NAME; the export appends
    ``-step<N>`` and creates it under the token owner's account."""

    policy: Literal["final", "every_save"]
    out_root: Path
    hub_repo: str | None = None

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> ExportSettings | None:
        """The run's export settings, or None when it exports nothing."""
        policy = env.get("PF_EXPORT_POLICY", "none")
        if policy == "none":
            return None
        if policy not in POLICIES:
            raise ValueError(f"PF_EXPORT_POLICY={policy!r}: expected one of none, {POLICIES}")
        return cls(policy, Path(env["PF_EXPORT_DIR"]), env.get("PF_EXPORT_HUB_REPO") or None)


class HubClient(Protocol):
    """Where an exported directory is published (a private Hugging Face repo)."""

    def upload(self, folder: Path, name: str) -> str:
        """Create the private repo ``name`` under the token's account if needed, upload
        ``folder`` and return ``<owner>/<name>@<commit>``."""
        ...


class HfHub:
    """``HubClient`` on huggingface_hub, authenticated by ``HF_TOKEN``. A missing or
    read-only token fails the upload (so the checkpoint), never the trainer's start."""

    def __init__(self, token: str | None) -> None:
        self._token = token

    def upload(self, folder: Path, name: str) -> str:
        if not self._token:
            raise PermissionError(
                "no Hugging Face token reached the training machine: add one with write "
                "access in Settings to export checkpoints to Hugging Face"
            )
        from huggingface_hub import HfApi

        api = HfApi(token=self._token)
        me = api.whoami()
        if me.get("auth", {}).get("accessToken", {}).get("role") == "read":
            raise PermissionError(
                "the workspace's Hugging Face token is read-only; exporting a checkpoint "
                "needs a token with write access"
            )
        repo = f"{me['name']}/{name}"
        api.create_repo(repo, private=True, exist_ok=True)
        info = api.upload_folder(
            folder_path=str(folder), repo_id=repo, commit_message="PanoFabric checkpoint export"
        )
        return f"{repo}@{info.oid}"


def finish_dir(out: Path, hf_assets: Path) -> int:
    """Make ``out`` (HF weights just written) a servable model directory: copy in the
    base repo's config and tokenizer, drop the writer's ``sharded/`` staging copy, and
    return the directory's size in bytes."""
    shutil.rmtree(out / "sharded", ignore_errors=True)  # consolidated already
    copied = [f for pattern in BASE_FILES for f in hf_assets.glob(pattern) if f.is_file()]
    if not any(f.name == "config.json" for f in copied):
        raise FileNotFoundError(
            f"{hf_assets} has no config.json, so the export is not servable: the run "
            "needs a base Hugging Face model (model.init_from or model.hf_model)"
        )
    for f in copied:
        shutil.copy2(f, out / f.name)
    return sum(f.stat().st_size for f in out.iterdir() if f.is_file())


def _cast(state_dict: dict) -> dict:
    import torch

    dtype = getattr(torch, EXPORT_DTYPE)
    return {
        k: v.to(dtype) if isinstance(v, torch.Tensor) and v.is_floating_point() else v
        for k, v in state_dict.items()
    }


def _is_rank0() -> bool:
    import torch.distributed as dist

    return not dist.is_initialized() or dist.get_rank() == 0


class ServingExport:
    """Exports a trainer's saves per ``settings`` (see the module docstring).

    Rank 0 reports and publishes; every rank writes its shards. A failed export is
    reported on its checkpoint and never stops training. Hub uploads run on one
    background thread so a slow upload doesn't stall rank 0 past the other ranks'
    collective timeouts; the last step waits for them, so the trainer never exits
    before its exports are published."""

    def __init__(
        self,
        settings: ExportSettings,
        *,
        hf_assets: Path,
        hub: HubClient | None = None,
        report: Emit = emit,
    ) -> None:
        self.settings = settings
        self.hf_assets = hf_assets
        self.hub = hub
        self.report = report
        self._uploads = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pf-export")
        self._pending: list[Future] = []

    def install(self, engine) -> None:
        """Wrap ``engine.save_checkpoint`` (torchtitan's TrainingEngine) so the saves the
        policy names are exported right after they are written."""
        save = engine.save_checkpoint

        def save_then_export(*, last_step: bool = False) -> bool:
            saved = save(last_step=last_step)
            if saved and (last_step or self.settings.policy == "every_save"):
                self.export(engine.checkpointer, engine.num_completed_steps)
            if last_step:
                self.wait()
            return saved

        engine.save_checkpoint = save_then_export

    def export(self, checkpointer, step: int) -> None:
        """Write ``step``'s HF directory from the live model through ``checkpointer``."""
        from torchtitan.components.checkpointer import MODEL, AsyncMode

        out = self.settings.out_root.resolve() / f"step-{step}"
        rank0 = _is_rank0()
        if rank0:
            self.report(step, "exporting")
        try:
            state = _cast(checkpointer.states[MODEL].state_dict())
            checkpointer.dcp_save(
                state, checkpoint_id=str(out), async_mode=AsyncMode.DISABLED, to_hf=True
            )
            if rank0:
                self._publish(step, out)
        except Exception as e:  # noqa: BLE001  boundary: an export failure is the checkpoint's, not the run's
            logger.exception("checkpoint export of step %d failed", step)
            if rank0:
                self.report(step, "failed", error=_cause(e))

    def _publish(self, step: int, out: Path) -> None:
        size = finish_dir(out, self.hf_assets)
        if self.hub is None:
            self.report(step, "ready", path=str(out), size_bytes=size)
            return
        self._pending.append(self._uploads.submit(self._upload, step, out, size))

    def _upload(self, step: int, out: Path, size: int) -> None:
        assert self.settings.hub_repo is not None  # a hub is only built with a repo name
        try:
            ref = self.hub.upload(out, f"{self.settings.hub_repo}-step{step}")
        except Exception as e:  # noqa: BLE001  thread boundary: reported on the checkpoint
            logger.exception("publishing the step %d export failed", step)
            self.report(step, "failed", error=_cause(e))
            return
        self.report(step, "ready", path=str(out), size_bytes=size, hub=ref)

    def wait(self) -> None:
        """Block until every hub upload started so far has finished."""
        for f in self._pending:
            f.result()
        self._pending.clear()


def install_from_env(engine, hf_assets_path: str | None, env: Mapping[str, str] = os.environ):
    """Turn on the export the control plane asked for, if any. Returns the exporter."""
    settings = ExportSettings.from_env(env)
    if settings is None:
        return None
    if getattr(engine, "checkpointer", None) is None:
        raise ValueError("PF_EXPORT_POLICY needs checkpointing on (--enable_checkpoint)")
    hub = HfHub(env.get("HF_TOKEN")) if settings.hub_repo else None
    exporter = ServingExport(settings, hf_assets=Path(hf_assets_path or "."), hub=hub)
    exporter.install(engine)
    return exporter


# ---------------------------------------------------------------- from a save on disk


def saved_steps(folder: Path) -> list[int]:
    """The steps saved COMPLETELY under ``folder`` (DCP writes .metadata last)."""
    return sorted(
        int(d.name.removeprefix("step-"))
        for d in folder.glob("step-*")
        if d.name.removeprefix("step-").isdigit() and (d / ".metadata").exists()
    )


def export_from_dcp(step_dir: Path, out: Path, model_config, hf_assets: Path) -> int:
    """Load ``step_dir``'s model weights into ``model_config``'s model (built on CPU) and
    write ``out`` as a servable directory. Returns its size in bytes."""
    import torch
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint import HuggingFaceStorageWriter
    from torchtitan.components.checkpointer import ModelWrapper

    with torch.device("cpu"):
        model = model_config.build()
    adapter_cls = type(model).state_dict_adapter_cls
    if adapter_cls is None:
        raise ValueError(f"{type(model).__name__} has no Hugging Face state-dict adapter")
    adapter = adapter_cls(model_config, str(hf_assets))
    state = ModelWrapper(model)._get_state_dict()
    with torch.inference_mode():
        dcp.load(state, checkpoint_id=str(step_dir))
        hf_state = _cast(adapter.to_hf(state))
        out.mkdir(parents=True, exist_ok=True)
        dcp.save(
            hf_state,
            storage_writer=HuggingFaceStorageWriter(
                path=str(out),
                save_distributed=True,
                fqn_to_index_mapping=adapter.fqn_to_index_mapping,
                enable_consolidation=True,
            ),
        )
    return finish_dir(out, hf_assets)


def _parse(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m panoengine.train.export", description=__doc__)
    p.add_argument("--module", required=True, help="the run's recipe package (models.qwen3)")
    p.add_argument("--config", required=True, help="the run's preset (qwen3_0_6b)")
    p.add_argument(
        "--checkpoint_folder", required=True, help="the run's --checkpointer.folder"
    )
    p.add_argument("--step", type=int, help="the save to export (default: the latest)")
    p.add_argument("--out_root", required=True, type=Path, help="exports land in <out_root>/step-N")
    p.add_argument("--hf_assets_path", help="the base repo's files (default: the preset's)")
    p.add_argument("--hub_repo", help="also publish to this private Hugging Face repo name")
    return p.parse_args(argv)


def main(argv: list[str] | None = None, *, report: Emit = emit) -> int:
    """CLI entry point; the outcome is the PFCHECKPOINT line, the exit code says ok."""
    args = _parse(sys.argv[1:] if argv is None else argv)
    step = args.step if args.step is not None else -1
    try:
        cfg = getattr(importlib.import_module(f"{args.module}.config_registry"), args.config)()
        folder = Path(cfg.dump_folder) / args.checkpoint_folder
        saved = saved_steps(folder)
        if not saved:
            raise FileNotFoundError(f"no completed checkpoint save under {folder}")
        if step < 0:
            step = saved[-1]
        elif step not in saved:
            raise FileNotFoundError(f"step {step} was not saved (saved steps: {saved})")
        report(step, "exporting")
        hf_assets = Path(args.hf_assets_path or cfg.hf_assets_path)
        out = (args.out_root / f"step-{step}").resolve()
        size = export_from_dcp(folder / f"step-{step}", out, cfg.model, hf_assets)
        ref = HfHub(os.environ.get("HF_TOKEN")).upload(out, f"{args.hub_repo}-step{step}") if (
            args.hub_repo
        ) else None
    except Exception as e:  # noqa: BLE001  CLI boundary: the outcome line carries the cause
        if step < 0:  # no step to report it on: the caller reads stderr and the exit code
            print(_cause(e), file=sys.stderr)
        else:
            report(step, "failed", error=_cause(e))
        return 1
    report(step, "ready", path=str(out), size_bytes=size, **({"hub": ref} if ref else {}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
