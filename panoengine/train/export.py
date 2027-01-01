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
      [PF_EXPORT_BASE_MODEL=<the base model's Hugging Face repo id, which an adapter names>]

* **From a save on disk** (``python -m panoengine.train.export ... -- <trainer args>``):
  rebuilds the run's own model (its trainer arguments, parsed as the trainer parses
  them) on CPU, loads the DCP step into it and writes the same directory. The control
  plane runs it to export a step after the fact. With ``--from_ps`` the arguments after
  ``--`` are a HeLoCo parameter server's own: the run's model is the server's global
  model, so its save (``--checkpoint_path``, ``server.pt``) is exported, and the step
  reported is the save's revision.

A LoRA fine-tune (a model with ``lora_a``/``lora_b`` adapters) is exported as a PEFT
LoRA adapter instead: ``adapter_config.json`` and ``adapter_model.safetensors`` under
the base model's Hugging Face module names, which vLLM and Hugging Face peft load on
the base model's own weights (``peft_adapter``).

Either way the directory is written under a temporary name in the export root and
finished the same way (base config and tokenizer copied in, not into an adapter: its
base model brings its own), then either published to
the run's ONE private Hugging Face repo, one commit per step (the local copy then goes,
also when the upload fails: the save it came from can be exported again), or moved to
``step-N`` and kept on disk, the latest ``PF_EXPORT_KEEP`` of them. So a ``step-N``
directory is always a complete export, and a failed one leaves nothing behind. Weights
holding NaN/Inf are never exported.

Each outcome is ONE stdout line the control plane parses, as it does PFMETRICS::

    PFCHECKPOINT {"step": 6, "status": "ready", "path": "/abs/step-6", "size_bytes": ...}

Statuses: ``exporting``, ``ready`` (with ``path`` when kept on disk, ``hub`` =
``owner/repo@commit`` when published, and ``"kind": "adapter"`` for a LoRA adapter),
``failed`` (with ``error``), ``removed`` (a kept-on-disk export dropped to bound the
disk).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Literal, Protocol

logger = logging.getLogger(__name__)

POLICIES = ("final", "every_save")
# The base-repo files a served directory needs besides the weights: the same list the
# control plane fetches as a repo's tokenizer + config.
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
# Free space an export needs, in multiples of the model's size in EXPORT_DTYPE: the
# writer's per-rank shards (``sharded/``) and the merged files coexist until it ends.
ROOM_FACTOR = 2
# The timeout of an export's own collectives. The ranks wait in them while rank 0 alone
# merges the whole model's files.
# ponytail: a fixed bound, ample for a ~100B model (~200 GB in bf16) on ~50 MB/s
# storage; derive it from the model size if larger exports run past it.
GROUP_TIMEOUT = timedelta(hours=3)
NON_FINITE = "the weights contain NaN/Inf values, so this step was not exported"
# A model's output head and input embeddings by their Hugging Face names, and the head
# by the HF backend's (its model holds the Hugging Face one as ``model``).
HF_HEAD, HF_EMBED = "lm_head.weight", "model.embed_tokens.weight"
_BACKEND_HEAD = "model." + HF_HEAD
# A LoRA model's adapter parameters, and the files of the PEFT adapter it is exported as.
LORA_A, LORA_B = ".lora_a.weight", ".lora_b.weight"
ADAPTER_CONFIG = "adapter_config.json"
ADAPTER_WEIGHTS = "adapter_model.safetensors"
# What PEFT names the model it wraps, in front of each Hugging Face module name.
PEFT_PREFIX = "base_model.model."

Status = Literal["exporting", "ready", "failed", "removed"]
Emit = Callable[..., None]


def _cause(e: BaseException) -> str:
    """An error as the user reads it: its message. The control plane hides anything
    shaped like a traceback (``SomeError: ...``), and the messages raised here are
    written to be shown. A distributed checkpoint's failure (whose text IS a
    traceback) reads as the lowest failing rank's own error."""
    failures = getattr(e, "failures", None)  # torch's CheckpointException
    if isinstance(failures, dict) and failures:
        e = failures[min(failures)][0]
    return str(e) or type(e).__name__


def emit(step: int, status: Status, **fields: object) -> None:
    """Print the PFCHECKPOINT line the control plane records the export from, in ONE
    write: other threads log to stdout too, and must not land inside it."""
    line = "PFCHECKPOINT " + json.dumps({"step": step, "status": status, **fields})
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


@dataclass(frozen=True)
class ExportSettings:
    """What the control plane asked for. ``hub_repo`` is the run's repo NAME, created
    private under the token owner's account; each exported step is one commit to it.
    ``keep`` bounds the exports kept on disk when they are not published.
    ``base_model`` is the Hugging Face repo id an adapter export names as its base."""

    policy: Literal["final", "every_save"]
    out_root: Path
    hub_repo: str | None = None
    keep: int = 2
    base_model: str | None = None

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
            policy,
            Path(env["PF_EXPORT_DIR"]),
            env.get("PF_EXPORT_HUB_REPO") or None,
            keep,
            env.get("PF_EXPORT_BASE_MODEL") or None,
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


def _dir_size(d: Path) -> int:
    return sum(f.stat().st_size for f in d.iterdir() if f.is_file())


def _kind(d: Path) -> dict[str, str]:
    """The ``kind`` a ready report carries for the export in ``d``: only an adapter says."""
    return {"kind": "adapter"} if (d / ADAPTER_CONFIG).is_file() else {}


def finish_dir(out: Path, hf_assets: Path, base_model: str | None = None) -> int:
    """Make ``out`` (HF weights just written) a servable model directory: copy in the
    base repo's config and tokenizer, drop the writer's ``sharded/`` staging copy, and
    return the directory's size in bytes. A PEFT adapter gets no copies: it is served on
    its base model, whose own config and tokenizer come with it. Its config names
    ``base_model`` when given, which peft's ``AutoPeftModel`` and the Hub read."""
    shutil.rmtree(out / "sharded", ignore_errors=True)  # consolidated already
    if _kind(out):
        if base_model:
            config = json.loads((out / ADAPTER_CONFIG).read_text())
            config["base_model_name_or_path"] = base_model
            (out / ADAPTER_CONFIG).write_text(json.dumps(config, indent=2) + "\n")
        return _dir_size(out)
    copied = [f for pattern in BASE_FILES for f in hf_assets.glob(pattern) if f.is_file()]
    if not any(f.name == "config.json" for f in copied):
        raise FileNotFoundError(
            f"{hf_assets} has no config.json, so the export is not servable: the run "
            "needs a base Hugging Face model (model.init_from or model.hf_model)"
        )
    for f in copied:
        shutil.copy2(f, out / f.name)
    _untie(out)
    return _dir_size(out)


def _untie(out: Path) -> None:
    """Untie the copied config when it ties the output head to the input embeddings
    but the weights hold a head of their own (``_with_head``): a server reading
    ``tie_word_embeddings`` would serve the embeddings in its place."""
    from safetensors import safe_open

    path = out / "config.json"
    config = json.loads(path.read_text())
    if not config.get("tie_word_embeddings"):
        return
    names: set[str] = set()
    for weights in out.glob("*.safetensors"):
        with safe_open(weights, "pt") as f:
            names.update(f.keys())
    if HF_HEAD in names:
        path.unlink()  # the copy keeps the base file's mode, which may be read-only
        path.write_text(json.dumps({**config, "tie_word_embeddings": False}, indent=2) + "\n")


def _step_of(d: Path) -> int | None:
    tail = d.name.removeprefix("step-")
    return int(tail) if d.name.startswith("step-") and tail.isdigit() else None


def prune(out_root: Path, keep: int, *, latest: int) -> list[int]:
    """Bound the exports kept under ``out_root``: the ``keep`` newest by step stay, and
    so does step ``latest`` (the one just written, however old); an export newer than
    it is never removed (an older step exported on demand must not push out a newer
    one, which an endpoint may be serving). Returns the steps removed. Only finished
    exports (``step-N``) count; one still being written does not."""
    steps = sorted(s for d in out_root.glob("step-*") if (s := _step_of(d)) is not None)
    gone = [s for s in steps[:-keep] if s < latest]
    for s in gone:
        shutil.rmtree(out_root / f"step-{s}", ignore_errors=True)
    return gone


def _place(tmp: Path, final: Path) -> Path:
    """Move a finished export into place in one rename. If a complete export of the
    step got there first (an after-the-fact export racing the trainer's), it stands
    and ``tmp`` goes: both hold the same save's weights."""
    try:
        tmp.rename(final)
    except OSError:
        if not final.is_dir():
            raise
        shutil.rmtree(tmp, ignore_errors=True)
    return final


def _cast(state_dict: dict) -> dict:
    """``state_dict`` with its floating tensors in EXPORT_DTYPE. Raises ValueError when
    one holds NaN/Inf (a diverged step): those weights must not be served."""
    import torch
    from torch.distributed.tensor import DTensor

    dtype = getattr(torch, EXPORT_DTYPE)
    out = {}
    for k, v in state_dict.items():
        if isinstance(v, torch.Tensor) and v.is_floating_point():
            v = v.to(dtype)
            # This rank's own shard, no collective: the ranks agree afterwards.
            local = v.to_local() if isinstance(v, DTensor) else v
            if not torch.isfinite(local).all():
                raise ValueError(NON_FINITE)
        out[k] = v
    return out


def _local(t):
    """This rank's own shard of ``t``."""
    from torch.distributed.tensor import DTensor

    return t.to_local() if isinstance(t, DTensor) else t


def _head_moved(state: dict, hf_state: dict) -> bool:
    """Whether ``to_hf`` left the model's output head out of ``hf_state`` as a copy of the
    input embeddings (its base repo ties the two) though training moved it off them. The
    HF-backend presets train the two apart (models/hf_transformers). Compares this
    rank's shards, with no collective: the ranks agree on the outcome."""
    head = state.get(_BACKEND_HEAD)
    if head is None or HF_HEAD in hf_state or HF_EMBED not in hf_state:
        return False
    embed = hf_state[HF_EMBED]
    same_layout = getattr(head, "placements", None) == getattr(embed, "placements", None)
    return not (same_layout and _local(head).equal(_local(embed)))


def _with_head(
    state: dict, hf_state: dict, mapping: dict[str, int] | None
) -> tuple[dict, dict[str, int] | None]:
    """``hf_state`` with the model's output head, and the writer's file mapping with it
    in the embeddings' file (a name the mapping leaves out is not written)."""
    if mapping is not None:
        mapping = {**mapping, HF_HEAD: mapping.get(HF_EMBED, 1)}
    return {**hf_state, HF_HEAD: state[_BACKEND_HEAD]}, mapping


def _nbytes(state_dict: dict) -> int:
    """The size of ``state_dict``'s floating tensors in EXPORT_DTYPE (a DTensor counts
    whole).

    ponytail: under pipeline parallelism this is rank 0's stages only; sum every
    stage's if PP exports run short of disk."""
    import torch

    itemsize = getattr(torch, EXPORT_DTYPE).itemsize
    return sum(
        v.numel() * itemsize
        for v in state_dict.values()
        if isinstance(v, torch.Tensor) and v.is_floating_point()
    )


def write_hf(
    hf_state: dict, out: Path, fqn_to_index_mapping: dict[str, int] | None, group=None
) -> None:
    """Write ``hf_state`` (Hugging Face names) as safetensors files in ``out``: every
    rank writes its shards to ``out/sharded``, and rank 0 merges them into ``out``
    inside ``dcp.save``, so a failure on any rank, the merge's included, raises on
    every rank (as a CheckpointException). ``group`` carries the save's collectives.

    ponytail: rank 0 merges every file alone; merge on every rank (torch's
    consolidate_safetensors_files_on_every_rank) if large exports get slow, once its
    per-rank failures can be agreed on before its gather."""
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint import HuggingFaceStorageWriter

    dcp.save(
        hf_state,
        storage_writer=HuggingFaceStorageWriter(
            path=str(out),
            save_distributed=True,
            fqn_to_index_mapping=fqn_to_index_mapping,
            enable_consolidation=True,
            thread_count_consolidation=5,
        ),
        process_group=group,
    )


def adapter_state(state: dict) -> dict:
    """The LoRA adapters in a model's ``state`` (none for a model without)."""
    return {k: v for k, v in state.items() if k.endswith((LORA_A, LORA_B))}


@dataclass(frozen=True)
class PeftAdapter:
    """A LoRA model's adapters as a PEFT LoRA adapter: ``tensors`` under PEFT names,
    and ``config``, its ``adapter_config.json``."""

    tensors: dict
    config: dict


def _lora_settings(model_config) -> dict[str, tuple[int, float]]:
    """Each LoRA-adapted module's ``(rank, alpha)``, by its name in the model."""
    from torchtitan.models.base.module import Module

    return {
        fqn: (cfg.rank, cfg.alpha)
        for fqn, cfg, *_ in model_config.traverse(Module.Config, recurse=True)
        if hasattr(cfg, "rank") and hasattr(cfg, "alpha")
    }


def peft_adapter(lora: dict, sd_adapter) -> PeftAdapter:
    """``lora`` (``adapter_state``) as a PEFT adapter on the base model's Hugging Face
    module names, which ``sd_adapter`` (the model's state-dict adapter) gives.

    Each B goes through ``sd_adapter`` as if it were its projection's weight, so a fused
    projection's B splits exactly as the weight does (``wqkv`` by rows into q/k/v in the
    model's own head layout, ``w13`` into gate/up), and its one A, which the parts
    share, is copied to each: ``B_p @ A`` is the fused update's rows of part p. The
    scale, alpha / rank, is the config's ``lora_alpha / r``."""
    settings = _lora_settings(sd_adapter.model_config)
    tensors, targets, used = {}, set(), set()
    for key, b in lora.items():
        if not key.endswith(LORA_B):
            continue
        module = key.removesuffix(LORA_B)
        a = lora[module + LORA_A]
        if a.dim() != 2:
            raise ValueError(
                f"the adapter on {module} is per expert, which is not exported as a PEFT "
                "adapter yet"
            )
        hf = sd_adapter.to_hf({f"{module}.weight": b})
        if not hf:
            raise ValueError(
                f"the adapter on {module} has no Hugging Face name, so it cannot be exported "
                "as a PEFT adapter"
            )
        used.add(settings[module])
        for hf_key, hf_b in hf.items():
            name = PEFT_PREFIX + hf_key.removesuffix(".weight")
            tensors[f"{name}.lora_A.weight"] = a
            tensors[f"{name}.lora_B.weight"] = hf_b
            targets.add(name.rsplit(".", 1)[-1])
    if len(used) > 1:
        raise ValueError(
            "the model's adapters have different ranks or scales, which one PEFT adapter "
            "config cannot hold"
        )
    ((rank, alpha),) = used
    config = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": rank,
        "lora_alpha": alpha,
        "target_modules": sorted(targets),
        "bias": "none",
    }
    return PeftAdapter(tensors, config)


def write_adapter(adapter: PeftAdapter, out: Path) -> None:
    """Write ``adapter`` to ``out``: every rank gathers its sharded tensors (a
    collective, so every rank calls this), rank 0 writes the two files. Each tensor is
    its own copy: safetensors refuses tensors that share memory, as the parts of a
    fused projection share their A."""
    from safetensors.torch import save_file
    from torch.distributed.tensor import DTensor

    tensors = {
        k: (v.full_tensor() if isinstance(v, DTensor) else v).detach().clone()
        for k, v in sorted(adapter.tensors.items())
    }
    if not _is_rank0():
        return
    save_file(tensors, str(out / ADAPTER_WEIGHTS))
    (out / ADAPTER_CONFIG).write_text(json.dumps(adapter.config, indent=2) + "\n")


def _is_rank0() -> bool:
    import torch.distributed as dist

    return not dist.is_initialized() or dist.get_rank() == 0


def export_group(timeout: timedelta = GROUP_TIMEOUT):
    """A new gloo group of every rank for one export's collectives, or None when the
    trainer runs alone. Every rank makes it at the same point (an export), as
    ``new_group`` requires, and a new one per export means a group a timeout broke is
    never reused."""
    import torch.distributed as dist

    if not dist.is_initialized():
        return None
    return dist.new_group(backend="gloo", timeout=timeout)


def _all(obj: object, group) -> list:
    """``obj`` from every rank, in rank order: how the ranks agree on a phase."""
    import torch.distributed as dist

    if not dist.is_initialized():
        return [obj]
    objs: list = [None] * dist.get_world_size(group)
    dist.all_gather_object(objs, obj, group=group)
    return objs


def _first(errors: list) -> str | None:
    return next((e for e in errors if e is not None), None)


class Publisher:
    """Rank 0's half of an export: finish the directory, then publish it (Hub, then the
    local copy goes) or keep it (the latest ``keep`` on disk), reporting each outcome.

    Hub uploads run one at a time on daemon threads, so a slow upload neither stalls
    rank 0 past the other ranks' collective timeouts nor keeps the job alive: ``wait``
    gives them a bounded time at the end and reports the ones still going. At most
    ``keep`` exports wait on disk for their upload; past that the oldest waiting one is
    dropped. Every upload's outcome is reported exactly once."""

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
        self._uploads: list[tuple[int, Path, threading.Thread]] = []
        self._lock = threading.Lock()
        self._started: set[int] = set()  # uploads past their turn in the queue
        self._settled: set[int] = set()  # uploads whose outcome is reported

    @property
    def root(self) -> Path:
        return self.settings.out_root.resolve()

    def room_error(self, nbytes: int) -> str | None:
        """Why an export of ``nbytes`` would not fit under the export root, if so."""
        self.root.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(self.root).free
        if free >= ROOM_FACTOR * nbytes:
            return None
        return (
            f"not enough disk space for the export: it needs about "
            f"{ROOM_FACTOR * nbytes / 1e9:.1f} GB free under {self.root}, which has "
            f"{free / 1e9:.1f} GB"
        )

    def workdir(self, step: int) -> Path:
        """A new directory to write ``step``'s export in: never ``step-N`` itself, so a
        failed or unfinished one is never taken for an export, nor counts toward
        ``keep``."""
        self.root.mkdir(parents=True, exist_ok=True)
        return Path(tempfile.mkdtemp(dir=self.root, prefix=f".step-{step}-"))

    def fail(self, step: int, tmp: Path | None, error: str) -> None:
        """Report ``step``'s export failed and remove what it wrote."""
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)
        self.report(step, "failed", error=error)

    def publish(self, step: int, tmp: Path) -> None:
        """Finish ``tmp`` (``step``'s weights, just written) and publish or keep it. It
        is consumed either way: moved into place, uploaded then removed, or removed."""
        kind = _kind(tmp)
        try:
            size = finish_dir(tmp, self.hf_assets, self.settings.base_model)
            if self.hub is None:
                out = _place(tmp, self.root / f"step-{step}")
        except Exception as e:  # boundary: reported on the checkpoint
            logger.exception("finishing the step %d export failed", step)
            self.fail(step, tmp, _cause(e))
            return
        if self.hub is None:
            self.report(step, "ready", path=str(out), size_bytes=_dir_size(out), **kind)
            for gone in prune(self.root, self.settings.keep, latest=step):
                self.report(gone, "removed")
            return
        self._drop_waiting_beyond_keep()
        prior = self._uploads[-1][2] if self._uploads else None
        thread = threading.Thread(
            target=self._upload,
            args=(step, tmp, size, prior, kind),
            daemon=True,
            name="pf-upload",
        )
        self._uploads.append((step, tmp, thread))
        thread.start()

    def _settle(self, step: int, status: Status, **fields: object) -> bool:
        """Report an upload's outcome unless it already has one; whether it did."""
        with self._lock:
            if step in self._settled:
                return False
            self._settled.add(step)
            self.report(step, status, **fields)
            return True

    def _drop_waiting_beyond_keep(self) -> None:
        """Make room in the upload queue for one more: fail the oldest exports still
        waiting for their turn (their upload never started) beyond ``keep - 1``."""
        with self._lock:  # one hold: a dropped upload can no longer start (_upload)
            waiting = [
                (step, tmp)
                for step, tmp, _ in self._uploads
                if step not in self._started and step not in self._settled
            ]
            dropped = waiting[: max(0, len(waiting) + 1 - self.settings.keep)]
            for step, _ in dropped:
                self._settled.add(step)
                self.report(
                    step, "failed", error="a newer export replaced it before its upload started"
                )
        for _, tmp in dropped:
            shutil.rmtree(tmp, ignore_errors=True)

    def _upload(
        self,
        step: int,
        tmp: Path,
        size: int,
        prior: threading.Thread | None,
        kind: dict[str, str],
    ) -> None:
        if prior is not None:
            prior.join()  # one commit at a time, in step order
        assert self.hub is not None and self.settings.hub_repo is not None
        try:
            with self._lock:
                if step in self._settled:  # dropped from the queue, or timed out
                    return
                self._started.add(step)
            ref = self.hub.upload(tmp, self.settings.hub_repo, message=f"step {step}")
        except Exception as e:  # noqa: BLE001  thread boundary: reported on the checkpoint
            logger.exception("publishing the step %d export failed", step)
            self._settle(step, "failed", error=_cause(e))
        else:
            self._settle(step, "ready", size_bytes=size, hub=ref, **kind)
        finally:
            # Published, or failed: the save it came from can be exported again.
            shutil.rmtree(tmp, ignore_errors=True)

    def wait(self, timeout: float = UPLOAD_WAIT_S) -> None:
        """Give the uploads started so far ``timeout`` seconds in all; report the ones
        still running as failed and remove their directories (their daemon threads die
        with the process; one finishing later reports nothing)."""
        deadline = time.monotonic() + timeout
        for step, tmp, thread in self._uploads:
            thread.join(max(0.0, deadline - time.monotonic()))
            if thread.is_alive() and self._settle(
                step, "failed", error=f"the upload did not finish within {timeout:.0f}s"
            ):
                shutil.rmtree(tmp, ignore_errors=True)
        self._uploads.clear()


class ServingExport:
    """Exports a trainer's saves per ``settings`` (see the module docstring).

    Every rank writes its shards; rank 0 publishes (``Publisher``). A failed export is
    reported on its checkpoint and never stops training. ``finish`` exports the final
    state when the last step's save never happened (the data ran out first); the
    trainer then waits for the uploads (``publisher.wait``). ``make_group`` makes the
    process group of one export's collectives (``export_group``)."""

    def __init__(
        self,
        settings: ExportSettings,
        publisher: Publisher,
        *,
        make_group: Callable[[], object] = export_group,
    ) -> None:
        self.settings = settings
        self.publisher = publisher
        self.make_group = make_group
        self._exported: int | None = None

    def install(self, engine) -> None:
        """Wrap ``engine.save_checkpoint`` (torchtitan's TrainingEngine) so the saves the
        policy names are exported right after they are written."""
        save = engine.save_checkpoint

        def save_then_export(*, last_step: bool = False) -> bool:
            saved = save(last_step=last_step)
            if saved and (last_step or self.settings.policy == "every_save"):
                self.export(engine.checkpointer, engine.num_completed_steps)
            return saved

        engine.save_checkpoint = save_then_export

    def finish(self, engine) -> None:
        """After training: export the state it ended on if that wasn't exported yet."""
        step = engine.num_completed_steps
        if step > 0 and step != self._exported:
            self.export(engine.checkpointer, step)

    def stop_early(self, engine, reason: str) -> None:
        """Training stopped before its end (``reason``, shown to the user), and the state
        it stopped on is not to be exported: its step's checkpoint says so, unless that
        step was exported already (its outcome, ready or failed, is reported)."""
        step = engine.num_completed_steps
        if _is_rank0() and step > 0 and step != self._exported:
            self.publisher.report(step, "failed", error=reason)

    def export(self, checkpointer, step: int) -> None:
        """Write ``step``'s HF directory from the live model through ``checkpointer``.

        The export runs in phases (room, cast, ``to_hf``, write) and all ranks agree on
        how each one went before the next, so a failure on any rank (no room, NaN/Inf
        in its shard, an OOM) skips the rest on every rank together, before ``to_hf``'s
        own collectives on the training group, and training goes on in step. The write
        (``write_hf``) spreads its own failures. Rank 0 reports the first error. Nothing
        here raises: if the ranks cannot even agree (the export's group failed), each
        gives up on its own."""
        from torch.distributed.checkpoint import CheckpointException
        from torchtitan.components.checkpointer import MODEL

        self._exported = step
        rank0 = _is_rank0()
        tmp: Path | None = None
        error: str | None = None
        group = cast = hf_state = adapter = None
        agreed: list = []
        lora: dict = {}
        try:
            # Every rank makes the group first: a rank that failed before it (a broken
            # stdout on rank 0's report, say) would leave the others in its rendezvous.
            group = self.make_group()
            if rank0:
                self.publisher.report(step, "exporting")
            state = checkpointer.states[MODEL].state_dict()
            # A LoRA model is exported as its adapters, served on its base model.
            lora = adapter_state(state)
            state = lora or state
            if rank0:  # decides where to write and whether it fits
                try:
                    error = self.publisher.room_error(_nbytes(state))
                    tmp = None if error else self.publisher.workdir(step)
                except Exception as e:  # agreed on below
                    error = _cause(e)
            tmp, error = _all((tmp, error), group)[0]
            if error is None:
                try:
                    cast = _cast(state)  # raises on NaN/Inf in this rank's shard
                except Exception as e:  # agreed on below
                    logger.exception("checkpoint export of step %d failed", step)
                    error = _cause(e)
                error = _first(_all(error, group))
            if error is None:
                adapter = getattr(checkpointer, "sd_adapter", None)
                moved = False
                try:
                    if adapter is None:
                        raise ValueError("the model has no Hugging Face state-dict adapter")
                    hf_state = peft_adapter(cast, adapter) if lora else adapter.to_hf(cast)
                    moved = not lora and _head_moved(cast, hf_state)
                except Exception as e:  # agreed on below
                    logger.exception("checkpoint export of step %d failed", step)
                    error = _cause(e)
                agreed = _all((error, moved), group)
                error = _first([e for e, _ in agreed])
            if error is None and lora:
                write_adapter(hf_state, tmp)
            elif error is None:
                mapping = adapter.fqn_to_index_mapping
                if any(m for _, m in agreed):  # on any rank: every rank adds its shard
                    hf_state, mapping = _with_head(cast, hf_state, mapping)
                write_hf(hf_state, tmp, mapping, group)
        except (Exception, CheckpointException) as e:  # boundary: never stops training
            logger.exception("checkpoint export of step %d failed", step)
            error = error or _cause(e)
        finally:
            _destroy(group)
        if not rank0:
            return
        try:
            if error is None:
                self.publisher.publish(step, tmp)
            else:
                self.publisher.fail(step, tmp, error)
        except Exception:  # boundary: never stops training
            logger.exception("publishing the step %d export failed", step)


def _destroy(group) -> None:
    import torch.distributed as dist

    if group is None:
        return
    try:
        dist.destroy_process_group(group)
    except Exception:  # its connections go with the process anyway
        logger.exception("closing an export's process group failed")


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


def saved_steps(folder: Path) -> dict[int, Path]:
    """The steps saved COMPLETELY under ``folder`` (DCP writes .metadata last), in
    order, each with its directory. A run's final model-only save is in
    ``exports/step-N``; the others are ``step-N``."""
    found = {
        s: d
        for d in [*folder.glob("step-*"), *(folder / "exports").glob("step-*")]
        if (s := _step_of(d)) is not None and (d / ".metadata").exists()
    }
    return dict(sorted(found.items()))


def _hf_adapter(model, model_config, hf_assets: Path):
    """The model's Hugging Face state-dict adapter, which names the exported weights."""
    adapter_cls = type(model).state_dict_adapter_cls
    if adapter_cls is None:
        raise ValueError(f"{type(model).__name__} has no Hugging Face state-dict adapter")
    return adapter_cls(model_config, str(hf_assets))


def _write_model(state: dict, adapter, out: Path) -> None:
    """Write a whole model's ``state`` to ``out``, in this process alone."""
    cast = _cast(state)
    hf_state, mapping = adapter.to_hf(cast), adapter.fqn_to_index_mapping
    if _head_moved(cast, hf_state):
        hf_state, mapping = _with_head(cast, hf_state, mapping)
    write_hf(hf_state, out, mapping)


def export_from_dcp(step_dir: Path, out: Path, model_config, hf_assets: Path) -> None:
    """Load ``step_dir``'s model weights into ``model_config``'s model (built on CPU) and
    write them to ``out`` as Hugging Face safetensors, or a LoRA model's adapters alone
    as a PEFT adapter (``Publisher.publish`` finishes the directory)."""
    import torch
    import torch.distributed.checkpoint as dcp
    from torchtitan.components.checkpointer import ModelWrapper

    with torch.device("cpu"):
        model = model_config.build()
    adapter = _hf_adapter(model, model_config, hf_assets)
    state = ModelWrapper(model)._get_state_dict()
    lora = adapter_state(state)
    with torch.inference_mode():
        dcp.load(lora or state, checkpoint_id=str(step_dir))
        if lora:
            write_adapter(peft_adapter(_cast(lora), adapter), out)
        else:
            _write_model(state, adapter, out)


def load_ps_save(path: Path) -> dict:
    """A parameter server's save (``server.pt``: its global model's state dict in fp32,
    outer optimizer and revision), memory-mapped, so only the weights an export reads
    are read."""
    import torch

    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def export_from_ps(weights: dict, out: Path, model_config, hf_assets: Path) -> None:
    """Write a parameter server's global model (``weights``: its save's ``model``) to
    ``out`` as Hugging Face safetensors. They must be ``model_config``'s model's own,
    name for name and shape for shape, so a save of another model fails here, not in
    the server that loads the export."""
    import torch

    with torch.device("meta"):
        model = model_config.build()
    adapter = _hf_adapter(model, model_config, hf_assets)
    model.load_state_dict(weights, assign=True)  # strict: raises on a missing or extra name
    with torch.inference_mode():
        _write_model(weights, adapter, out)


def trainer_config(trainer_args: list[str]):
    """The run's trainer config from its own arguments (``--module M --config C`` and
    every flag the control plane gave the trainer), as the trainer itself resolves it:
    the model, dump folder, checkpoint folder and assets are the run's, not the preset's
    defaults. A LoRA preset's model is adapted here, as its trainer does when it builds."""
    from models.lora.config_registry import LoRAFTConfig, apply_lora
    from panoengine.train.cli import EngineConfigLoader
    from panoengine.train.config import apply_cli_knobs

    try:
        config = EngineConfigLoader().load(trainer_args)
    except SystemExit as e:  # argparse exits on a bad launch option, having printed why
        raise ValueError(
            "the run's trainer arguments did not parse; the export's log says why"
        ) from e
    except ValueError as e:  # a bad field flag
        raise ValueError(f"the run's trainer arguments did not parse: {e}") from e
    config = apply_cli_knobs(config)
    if isinstance(config, LoRAFTConfig):
        apply_lora(config)
    return config


def _dcp_save(trainer_args: list[str], step: int) -> tuple[int, Path, Callable[[Path], None]]:
    """The trainer's save of ``step`` (-1: its latest): the step, the run's base assets,
    and what writes its model to a directory."""
    cfg = trainer_config(trainer_args)
    if cfg.checkpointer is None:
        raise ValueError("the run did not save checkpoints (--enable_checkpoint is off)")
    folder = Path(cfg.dump_folder) / cfg.checkpointer.folder
    saved = saved_steps(folder)
    if not saved:
        raise FileNotFoundError(f"no completed checkpoint save under {folder}")
    if step < 0:
        step = max(saved)
    elif step not in saved:
        raise FileNotFoundError(f"step {step} was not saved (saved steps: {list(saved)})")
    assets = Path(cfg.hf_assets_path)
    return step, assets, lambda out: export_from_dcp(saved[step], out, cfg.model, assets)


def _ps_save(server_args: list[str]) -> tuple[int, Path, Callable[[Path], None]]:
    """The save of the parameter server started with ``server_args``: its revision, the
    run's base assets, and what writes its global model to a directory."""
    from panoengine.decentralized.parameter_server import (
        build_parser,
        global_model_config,
        replica_config,
    )

    try:
        server = build_parser().parse_args(server_args)
    except SystemExit as e:  # argparse exits on a bad option, having printed why
        raise ValueError(
            "the parameter server's arguments did not parse; the export's log says why"
        ) from e
    if not server.checkpoint_path:
        raise ValueError("the parameter server kept no save (its --checkpoint_path is unset)")
    path = Path(server.checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"the parameter server has no save at {path}")
    cfg = replica_config(server)
    saved = load_ps_save(path)
    assets = Path(cfg.hf_assets_path)
    model_config = global_model_config(cfg)
    return (
        int(saved["revision"]),
        assets,
        lambda out: export_from_ps(saved["model"], out, model_config, assets),
    )


def _parse(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    cut = argv.index("--") if "--" in argv else len(argv)
    own, trainer = argv[:cut], argv[cut + 1 :]
    p = argparse.ArgumentParser(
        prog="python -m panoengine.train.export",
        usage="%(prog)s --out_root DIR [--step N | --from_ps] [--hub_repo NAME] [--keep N] "
        "-- <the trainer's args, or with --from_ps the parameter server's>",
    )
    p.add_argument("--step", type=int, help="the save to export (default: the latest)")
    p.add_argument(
        "--from_ps",
        action="store_true",
        help="export a HeLoCo parameter server's save, the run's model: the args after -- "
        "are the server's own (its --checkpoint_path names the save)",
    )
    p.add_argument("--out_root", required=True, type=Path, help="exports land in <out_root>/step-N")
    p.add_argument("--hub_repo", help="commit it to this private Hugging Face repo instead")
    p.add_argument(
        "--keep",
        type=int,
        default=os.environ.get("PF_EXPORT_KEEP", "2"),
        help="exports kept on disk (default: the trainer's PF_EXPORT_KEEP, else 2)",
    )
    args = p.parse_args(own)
    if args.step is not None and args.step < 0:
        p.error("--step must be a saved step (0 or more)")
    if args.step is not None and args.from_ps:
        p.error("--from_ps exports the server's save, which holds one revision: drop --step")
    if args.keep < 1:
        p.error("--keep must keep at least one export")
    if not trainer:
        p.error("pass the run's trainer arguments (or the parameter server's) after --")
    return args, trainer


def main(argv: list[str] | None = None, *, report: Emit = emit) -> int:
    """CLI entry point; the outcome is the PFCHECKPOINT line, the exit code says ok.

    The export (of a trainer's save, or with ``--from_ps`` of a parameter server's) is
    written under a temporary name and published like the trainer's (``Publisher``). A
    step whose export is already on disk, complete (the trainer's, or an earlier one),
    is not exported again: it is reported ready as it is."""
    from torch.distributed.checkpoint import CheckpointException

    args, trainer_args = _parse(sys.argv[1:] if argv is None else argv)
    step = args.step if args.step is not None else -1
    outcome: dict[int, Status] = {}

    def tracked(s: int, status: Status, **fields: object) -> None:
        outcome[s] = status
        report(s, status, **fields)

    tmp = None
    try:
        step, assets, write = (
            _ps_save(trainer_args) if args.from_ps else _dcp_save(trainer_args, step)
        )
        publisher = Publisher(
            ExportSettings(
                "final",
                args.out_root,
                args.hub_repo,
                args.keep,
                os.environ.get("PF_EXPORT_BASE_MODEL") or None,
            ),
            hf_assets=assets,
            hub=HfHub(os.environ.get("HF_TOKEN")) if args.hub_repo else None,
            report=tracked,
        )
        done = publisher.root / f"step-{step}"
        if not args.hub_repo and done.is_dir():
            tracked(step, "ready", path=str(done), size_bytes=_dir_size(done), **_kind(done))
            return 0
        tracked(step, "exporting")
        tmp = publisher.workdir(step)
        write(tmp)
    except (Exception, CheckpointException) as e:  # noqa: BLE001  CLI boundary: the outcome line carries the cause
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)
        if step < 0:  # no step to report it on: the caller reads stderr and the exit code
            print(_cause(e), file=sys.stderr)
        else:
            report(step, "failed", error=_cause(e))
        return 1
    publisher.publish(step, tmp)
    publisher.wait()
    return 0 if outcome.get(step) == "ready" else 1


if __name__ == "__main__":
    sys.exit(main())
