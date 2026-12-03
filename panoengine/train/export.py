"""Serving-format checkpoint export: a training checkpoint as a model directory vLLM loads.

A run's checkpoints are torchtitan DCP saves (sharded, full training state). Serving
needs Hugging Face safetensors plus the base repo's ``config.json`` and tokenizer, which
the trainer never writes. Two ways in, one result:

* **In the trainer** (``install``): after a checkpoint save, the trainer writes the
  model's weights again in HF format through its own checkpointer (``to_hf``, every rank
  writing its shards), so nothing is reloaded and no rank sits out a collective. The
  control plane turns it on per run through the environment (it reaches pretrain and RL
  trainers alike, whose CLIs differ)::

      PF_EXPORT_POLICY=final|every_save   PF_EXPORT_DIR=<dir>
      [PF_EXPORT_HUB_REPO=<repo name>]    [PF_EXPORT_KEEP=<n, default 2>]

* **From a save on disk** (``python -m panoengine.train.export ... -- <trainer args>``):
  rebuilds the run's own model (its trainer arguments, parsed as the trainer parses
  them) on CPU, loads the DCP step into it and writes the same directory. The control
  plane runs it to export a step after the fact.

Either way the directory is finished the same way (base config and tokenizer copied in)
and either published to the run's ONE private Hugging Face repo, one commit per step
(the local copy then goes), or kept on disk, the latest ``PF_EXPORT_KEEP`` of them.
Each outcome is ONE stdout line the control plane parses, as it does PFMETRICS::

    PFCHECKPOINT {"step": 6, "status": "ready", "path": "/abs/step-6", "size_bytes": ...}

Statuses: ``exporting``, ``ready`` (with ``path``, and ``hub`` = ``owner/repo@commit``
when published), ``failed`` (with ``error``), ``removed`` (a kept-on-disk export
dropped to bound the disk).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import threading
import time
from collections.abc import Callable, Mapping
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
# How long the trainer waits at its end for Hub uploads still running. Past it the job
# exits anyway (the upload threads are daemons) and the checkpoint is reported failed.
UPLOAD_WAIT_S = 1800.0

Status = Literal["exporting", "ready", "failed", "removed"]
Emit = Callable[..., None]


def _cause(e: BaseException) -> str:
    """An error as the user reads it: its message. The control plane hides anything
    shaped like a traceback (``SomeError: ...``), and the messages raised here are
    written to be shown."""
    return str(e) or type(e).__name__


def emit(step: int, status: Status, **fields: object) -> None:
    """Print the PFCHECKPOINT line the control plane records the export from."""
    print("PFCHECKPOINT " + json.dumps({"step": step, "status": status, **fields}), flush=True)


@dataclass(frozen=True)
class ExportSettings:
    """What the control plane asked for. ``hub_repo`` is the run's repo NAME, created
    private under the token owner's account; each exported step is one commit to it.
    ``keep`` bounds the exports kept on disk when they are not published."""

    policy: Literal["final", "every_save"]
    out_root: Path
    hub_repo: str | None = None
    keep: int = 2

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> ExportSettings | None:
        """The run's export settings, or None when it exports nothing."""
        policy = env.get("PF_EXPORT_POLICY", "none")
        if policy == "none":
            return None
        if policy not in POLICIES:
            raise ValueError(f"PF_EXPORT_POLICY={policy!r}: expected one of none, {POLICIES}")
        keep = int(env.get("PF_EXPORT_KEEP", "2"))
        if keep < 1:
            raise ValueError(f"PF_EXPORT_KEEP={keep}: keep at least one export")
        return cls(
            policy, Path(env["PF_EXPORT_DIR"]), env.get("PF_EXPORT_HUB_REPO") or None, keep
        )


class HubClient(Protocol):
    """Where an exported directory is published (a private Hugging Face repo)."""

    def upload(self, folder: Path, repo: str, *, message: str) -> str:
        """Create the private repo ``repo`` under the token's account if needed, commit
        ``folder`` to it and return ``<owner>/<repo>@<commit>``."""
        ...


class HfHub:
    """``HubClient`` on huggingface_hub, authenticated by ``HF_TOKEN``. A missing or
    read-only token fails the upload (so the checkpoint), never the trainer's start."""

    def __init__(self, token: str | None) -> None:
        self._token = token

    def upload(self, folder: Path, repo: str, *, message: str) -> str:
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
        repo_id = f"{me['name']}/{repo}"
        api.create_repo(repo_id, private=True, exist_ok=True)
        info = api.upload_folder(folder_path=str(folder), repo_id=repo_id, commit_message=message)
        return f"{repo_id}@{info.oid}"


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


def _step_of(d: Path) -> int | None:
    tail = d.name.removeprefix("step-")
    return int(tail) if d.name.startswith("step-") and tail.isdigit() else None


def prune(out_root: Path, keep: int) -> list[int]:
    """Delete all but the latest ``keep`` exported steps under ``out_root``; returns the
    steps removed."""
    steps = sorted(s for d in out_root.glob("step-*") if (s := _step_of(d)) is not None)
    gone = steps[:-keep]
    for s in gone:
        shutil.rmtree(out_root / f"step-{s}", ignore_errors=True)
    return gone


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


class Publisher:
    """Rank 0's half of an export: finish the directory, then publish it (Hub, then the
    local copy goes) or keep it (the latest ``keep`` on disk), reporting each outcome.

    Hub uploads run one at a time on daemon threads, so a slow upload neither stalls
    rank 0 past the other ranks' collective timeouts nor keeps the job alive: ``wait``
    gives them a bounded time at the end and reports the ones still going."""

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
        self._uploads: list[tuple[int, threading.Thread]] = []

    def publish(self, step: int, out: Path) -> None:
        size = finish_dir(out, self.hf_assets)
        if self.hub is None:
            self.report(step, "ready", path=str(out), size_bytes=size)
            for gone in prune(self.settings.out_root.resolve(), self.settings.keep):
                self.report(gone, "removed")
            return
        prior = self._uploads[-1][1] if self._uploads else None
        thread = threading.Thread(
            target=self._upload, args=(step, out, size, prior), daemon=True, name="pf-upload"
        )
        self._uploads.append((step, thread))
        thread.start()

    def _upload(self, step: int, out: Path, size: int, prior: threading.Thread | None) -> None:
        if prior is not None:
            prior.join()  # one commit at a time, in step order
        assert self.hub is not None and self.settings.hub_repo is not None
        try:
            ref = self.hub.upload(out, self.settings.hub_repo, message=f"step {step}")
        except Exception as e:  # noqa: BLE001  thread boundary: reported on the checkpoint
            logger.exception("publishing the step %d export failed", step)
            self.report(step, "failed", error=_cause(e))
            return
        self.report(step, "ready", path=str(out), size_bytes=size, hub=ref)
        shutil.rmtree(out, ignore_errors=True)  # the Hub holds it now

    def wait(self, timeout: float = UPLOAD_WAIT_S) -> None:
        """Give the uploads started so far ``timeout`` seconds in all; report the ones
        still running as failed (their daemon threads die with the process)."""
        deadline = time.monotonic() + timeout
        for step, thread in self._uploads:
            thread.join(max(0.0, deadline - time.monotonic()))
            if thread.is_alive():
                self.report(
                    step, "failed", error=f"the upload did not finish within {timeout:.0f}s"
                )
        self._uploads.clear()


class ServingExport:
    """Exports a trainer's saves per ``settings`` (see the module docstring).

    Every rank writes its shards; rank 0 publishes (``Publisher``). A failed export is
    reported on its checkpoint and never stops training. ``finish`` exports the final
    state when the last step's save never happened (the data ran out first)."""

    def __init__(self, settings: ExportSettings, publisher: Publisher) -> None:
        self.settings = settings
        self.publisher = publisher
        self._exported: int | None = None

    def install(self, engine) -> None:
        """Wrap ``engine.save_checkpoint`` (torchtitan's TrainingEngine) so the saves the
        policy names are exported right after they are written."""
        save = engine.save_checkpoint

        def save_then_export(*, last_step: bool = False) -> bool:
            saved = save(last_step=last_step)
            if saved and (last_step or self.settings.policy == "every_save"):
                self.export(engine.checkpointer, engine.num_completed_steps)
            if last_step:
                self.publisher.wait()
            return saved

        engine.save_checkpoint = save_then_export

    def finish(self, engine, *, wait_s: float = UPLOAD_WAIT_S) -> None:
        """After training: export the state it ended on if that wasn't exported yet,
        then give the uploads still running ``wait_s`` seconds."""
        step = engine.num_completed_steps
        if step > 0 and step != self._exported:
            self.export(engine.checkpointer, step)
        self.publisher.wait(wait_s)

    def stop_early(self, engine, reason: str, *, wait_s: float = UPLOAD_WAIT_S) -> None:
        """Training stopped before its end (``reason``, shown to the user): the state it
        stopped on is not exported, which its step's checkpoint says; the uploads
        already started get ``wait_s`` seconds."""
        if _is_rank0():
            self.publisher.report(engine.num_completed_steps, "failed", error=reason)
        self.publisher.wait(wait_s)

    def export(self, checkpointer, step: int) -> None:
        """Write ``step``'s HF directory from the live model through ``checkpointer``."""
        from torchtitan.components.checkpointer import MODEL, AsyncMode

        self._exported = step
        out = self.settings.out_root.resolve() / f"step-{step}"
        rank0 = _is_rank0()
        if rank0:
            self.publisher.report(step, "exporting")
        try:
            state = _cast(checkpointer.states[MODEL].state_dict())
            # Ends in a barrier on every rank (the HF writer's consolidation), so rank 0
            # finishes the directory only once every shard is in it.
            checkpointer.dcp_save(
                state, checkpoint_id=str(out), async_mode=AsyncMode.DISABLED, to_hf=True
            )
            if rank0:
                self.publisher.publish(step, out)
        except Exception as e:  # noqa: BLE001  boundary: an export failure is the checkpoint's, not the run's
            logger.exception("checkpoint export of step %d failed", step)
            if rank0:
                self.publisher.report(step, "failed", error=_cause(e))


def install_from_env(
    engine, hf_assets_path: str | None, env: Mapping[str, str] = os.environ
) -> ServingExport | None:
    """Turn on the export the control plane asked for, if any. Returns the exporter."""
    settings = ExportSettings.from_env(env)
    if settings is None:
        return None
    if getattr(engine, "checkpointer", None) is None:
        raise ValueError("PF_EXPORT_POLICY needs checkpointing on (--enable_checkpoint)")
    hub = HfHub(env.get("HF_TOKEN")) if settings.hub_repo else None
    publisher = Publisher(settings, hf_assets=Path(hf_assets_path or "."), hub=hub)
    exporter = ServingExport(settings, publisher)
    exporter.install(engine)
    return exporter


# ---------------------------------------------------------------- from a save on disk


def saved_steps(folder: Path) -> list[int]:
    """The steps saved COMPLETELY under ``folder`` (DCP writes .metadata last)."""
    return sorted(
        s
        for d in folder.glob("step-*")
        if (s := _step_of(d)) is not None and (d / ".metadata").exists()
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


def trainer_config(trainer_args: list[str]):
    """The run's trainer config from its own arguments (``--module M --config C`` and
    every flag the control plane gave the trainer), as the trainer itself resolves it:
    the model, dump folder, checkpoint folder and assets are the run's, not the preset's
    defaults."""
    from torchtitan.config import ConfigManager

    from panoengine.train.config import apply_cli_knobs

    return apply_cli_knobs(ConfigManager().parse_args(trainer_args))


def _parse(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    cut = argv.index("--") if "--" in argv else len(argv)
    own, trainer = argv[:cut], argv[cut + 1 :]
    p = argparse.ArgumentParser(
        prog="python -m panoengine.train.export",
        usage="%(prog)s --out_root DIR [--step N] [--hub_repo NAME] -- <the trainer's args>",
    )
    p.add_argument("--step", type=int, help="the save to export (default: the latest)")
    p.add_argument("--out_root", required=True, type=Path, help="exports land in <out_root>/step-N")
    p.add_argument("--hub_repo", help="also commit it to this private Hugging Face repo")
    args = p.parse_args(own)
    if not trainer:
        p.error("pass the run's trainer arguments after --")
    return args, trainer


def main(argv: list[str] | None = None, *, report: Emit = emit) -> int:
    """CLI entry point; the outcome is the PFCHECKPOINT line, the exit code says ok."""
    args, trainer_args = _parse(sys.argv[1:] if argv is None else argv)
    step = args.step if args.step is not None else -1
    try:
        cfg = trainer_config(trainer_args)
        if cfg.checkpointer is None:
            raise ValueError("the run did not save checkpoints (--enable_checkpoint is off)")
        folder = Path(cfg.dump_folder) / cfg.checkpointer.folder
        saved = saved_steps(folder)
        if not saved:
            raise FileNotFoundError(f"no completed checkpoint save under {folder}")
        if step < 0:
            step = saved[-1]
        elif step not in saved:
            raise FileNotFoundError(f"step {step} was not saved (saved steps: {saved})")
        report(step, "exporting")
        out = (args.out_root / f"step-{step}").resolve()
        size = export_from_dcp(folder / f"step-{step}", out, cfg.model, Path(cfg.hf_assets_path))
        ref = None
        if args.hub_repo:
            hub = HfHub(os.environ.get("HF_TOKEN"))
            ref = hub.upload(out, args.hub_repo, message=f"step {step}")
            shutil.rmtree(out, ignore_errors=True)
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
