# Copyright (c) Panocular AI.
#
# On-GPU trainer actors for the decentralized_rl coordination strategies. Each class
# extends torchtitan.rl's TrainerActor (the base forward_backward_steps /
# optimizer_step -- stock token-level GRPO loss -- are reused unchanged) with
# only its strategy's weight-exchange endpoints:
#
#   - DiLoCoManagerTrainer: wraps the model + inner optimizer in torchft's
#     ``local_sgd.DiLoCo`` (stock DiLoCo, Douillard et al., 2311.08105), which
#     hooks the inner optimizer's post-step and drives the pseudo-gradient
#     all-reduce + outer Nesterov step automatically every ``sync_every``
#     steps -- no parameter server, no custom outer optimizer.
#   - HeLoCoPolicyTrainer: full-parameter snapshot/restore keyed by canonical
#     named_parameters() FQNs, for the HeLoCo parameter-server exchange.
#   - SnapshotPolicyTrainer: full-parameter snapshot/restore keyed by
#     state_dict() keys, for relay publishing to vLLM generator workers.
#
# HeLoCoPolicyTrainer and SnapshotPolicyTrainer are analogous snapshot/restore
# pairs kept as separate classes: the two exchanges' shapes differ enough not
# to share code (native fused param names for the server wire vs split
# state_dict keys for the generator load path).

import asyncio
import logging
from datetime import timedelta

import torch
import torch.distributed as dist
from monarch.actor import concurrent_endpoint
from torch.distributed.tensor import DTensor, distribute_tensor
from torchft.checkpointing.http_transport import HTTPTransport
from torchft.local_sgd import DiLoCo
from torchft.manager import Manager
from torchft.process_group import ProcessGroupGloo
from torchtitan.components.checkpointer.utils import canonical_fqn
from torchtitan.config import TORCH_DTYPE_MAP
from torchtitan.rl.actors.monarch.trainer import TrainerActor

from panoengine.decentralized.relay import BackgroundPublisher
from panoengine.train import resume, save_upload
from panoengine.train.export import _all, _destroy, export_group, install_from_env

logger = logging.getLogger(__name__)


def _replies_with_full_copy() -> bool:
    """Whether this trainer rank returns the gathered state dict.

    Only rank 0's reply is ever read (every caller takes
    ``_get_rank_0_value``), so the other ranks run each unshard collective and
    keep nothing: a full fp32 copy per rank costs one whole model of host RAM
    per rank, twice over (the tensors and the serialized reply). At 9B with
    TP=2 that was ~150 GB of a ~500 GB window-sync peak."""
    return not dist.is_initialized() or dist.get_rank() == 0


def _step_to_load(engine) -> int:
    """The step of its checkpoint folder torchtitan's load takes (the one it was told,
    else the newest), or -1 for none: then it loads the starting weights."""
    step = engine.config.checkpointer.load_step
    return step if step != -1 else engine.checkpointer._find_load_step()


# How long an RL trainer waits at the end for its Hub uploads. The trainer AND every
# generator still hold their GPUs while it waits, so it is far tighter than a pretrain
# trainer's UPLOAD_WAIT_S; past it the upload is reported failed and the run ends.
# ponytail: a fixed bound, ample for a ~9B model (18 GB) on a cloud uplink; release the
# generators' GPUs before the wait if larger models need longer.
FINAL_UPLOAD_WAIT_S = 600.0


class ServingExportTrainer(TrainerActor):
    """torchtitan's RL trainer actor plus what the control plane asks of its saves: the
    serving-format checkpoint export (PF_EXPORT_*, see panoengine.train.export), and
    the saves kept on the run's storage destination, which a restarted trainer goes on
    from (PF_CKPT_*, see panoengine.train.save_upload and panoengine.train.resume).

    Every strategy's trainer actor derives from it -- SoloRLReplica spawns it in
    place of the base TrainerActor -- so every trainer has the endpoints train()
    calls. Only a trainer that syncs with no one (rl_solo, the async-inference
    learner) is asked for either by the control plane: its saves are the run's. A
    synced trainer's own weights aren't the run's model. Exports follow the saves
    the policy names (the preset's checkpointer interval) and, through
    ``finish_export`` at the end of training, the state the run ended on (the RL
    loops never pass ``last_step``).

    A save holds everything the trainer goes on from: weights, optimizer, LR
    schedule, the step (its policy version), and the controller's prompt stream
    (``resume_state``, which the controller reads back at setup)."""

    def __init__(self, *args, storage_saves: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        # Only when the controller says so (RLTrainer.Config.storage_saves).
        self._save_upload = self._keep_saves() if storage_saves else None
        # Installed after the saves' keeper, so an export (wrapped around it) never
        # delays a save's upload.
        self._serving_export = install_from_env(self.engine, kwargs.get("hf_assets_path"))

    def _keep_saves(self) -> save_upload.SaveUpload | None:
        """Start from the run's newest save on its storage destination (PF_CKPT_RESUME),
        or the one it was told to go on from, when this disk had none (or only an older
        one) for the load the trainer just did. Every rank settles on the same step
        (resume.seed_from_env), which may also set aside a newer one a rank loaded. The
        load is a collective, so the ranks decide together: when the step changed on any
        rank, or they still see different ones, every rank loads again, each the same
        step; else none does. Then keep its saves there. Returns their keeper, if any."""
        loaded = _step_to_load(self.engine)
        resume.seed_from_env(self.engine)
        group = export_group()
        try:
            seen = _all((loaded, _step_to_load(self.engine)), group)
        finally:
            _destroy(group)
        steps = {now for _, now in seen}
        if len(steps) > 1:
            resume._load_exactly(self.engine, min(steps))
        if len(steps) > 1 or any(before != now for before, now in seen):
            self.engine.load_checkpoint()
            self._mark_model_state_dict_ready_for_push()
        return save_upload.install_from_env(self.engine)

    @property
    def model(self) -> torch.nn.Module:
        """The trainer's model. These strategies run no pipeline parallelism,
        so it is the engine's only model part."""
        (model,) = self.engine.model_parts
        return model

    def _clear_inner_optimizer(self) -> None:
        """Drop gradients and optimizer state after a discontinuous weight jump
        (stale momentum would bias the next window)."""
        optimizers = self.engine.optim.optimizers
        optimizers.zero_grad(set_to_none=True)
        for opt in optimizers:
            opt.state.clear()

    @concurrent_endpoint
    async def finish_export(self) -> None:
        """Export the state training ended on (unless already exported) and wait for
        its upload and the saves' uploads; a no-op when the run asks for neither. Every
        rank takes part."""
        if self._serving_export is not None:
            self._serving_export.finish(self.engine)
        await self._wait_for_uploads()

    @concurrent_endpoint
    async def stop_export(self, reason: str) -> None:
        """Training stopped early (``reason``): say its last state is not exported, and
        wait for the uploads already started; a no-op when the run asks for neither."""
        if self._serving_export is not None:
            self._serving_export.stop_early(self.engine, reason)
        await self._wait_for_uploads()

    async def _wait_for_uploads(self) -> None:
        """Thread joins, off the event loop, which other endpoint calls share: up to
        FINAL_UPLOAD_WAIT_S for the export, and the saves' own limit (PF_CKPT_DRAIN_S).
        A trainer that fails on the way never gets here, and keeps only the saves
        already uploaded."""
        if self._serving_export is not None:
            await asyncio.to_thread(self._serving_export.publisher.wait, FINAL_UPLOAD_WAIT_S)
        if self._save_upload is not None:
            await asyncio.to_thread(self._save_upload.drain)


class DiLoCoManagerTrainer(ServingExportTrainer):
    """Trainer that syncs across replicas via torchft ``local_sgd.DiLoCo``.

    Each replica is a single-GPU trainer (TP=1, world_size=1): the model params
    are unsharded on this rank, so DiLoCo's pseudo-gradient all-reduce moves whole
    tensors across replicas (the small-model transport assumption). The base
    ``forward_backward_steps`` / ``optimizer_step`` are reused unchanged -- the
    DiLoCo sync is driven entirely by the inner-optimizer post-step hook.
    """

    def _diloco_state_dict(self) -> dict:
        # Consulted only by the Manager's recovery path (a replica that falls
        # behind after a failed all-reduce). Not exercised in a clean run.
        return {
            "model": self.model.state_dict(),
            "inner_optim": self.engine.optim.optimizers.optimizers[0].state_dict(),
        }

    def _diloco_load_state_dict(self, state_dict: dict) -> None:
        self.model.load_state_dict(state_dict["model"])
        self.engine.optim.optimizers.optimizers[0].load_state_dict(state_dict["inner_optim"])

    @concurrent_endpoint
    async def setup_diloco(
        self,
        *,
        lighthouse_address: str,
        replica_id: int,
        num_replicas: int,
        sync_every: int,
        outer_lr: float = 0.7,
        outer_momentum: float = 0.9,
        max_retries: int | None = None,
    ) -> None:
        """Build the torchft Manager and enter the DiLoCo context.

        ``min_replica_size = num_replicas`` and ``use_async_quorum=False`` make the
        quorum a synchronous barrier over all workers. ``init_sync=False`` because
        every replica loads the SAME HF checkpoint deterministically, so weights
        already agree at step 0 (skips a fragile DTensor-over-HTTP broadcast).
        ``max_retries`` is the Manager's: the syncs that may fail in a row before
        it raises (None retries forever).
        """
        # Each replica owns a private TCPStore (single rank; the Manager needs one
        # even at world_size=1). port=0 -> OS-assigned free port.
        self._diloco_store = dist.TCPStore(
            host_name="localhost", port=0, is_master=True, wait_for_workers=False
        )
        pg = ProcessGroupGloo(timeout=timedelta(seconds=60))
        transport = HTTPTransport(timeout=timedelta(seconds=300), num_chunks=0)

        self._diloco_manager = Manager(
            pg=pg,
            min_replica_size=num_replicas,
            use_async_quorum=False,
            load_state_dict=self._diloco_load_state_dict,
            state_dict=self._diloco_state_dict,
            replica_id=f"diloco_{replica_id}",
            store_addr="localhost",
            store_port=self._diloco_store.port,
            rank=0,
            world_size=1,
            lighthouse_addr=lighthouse_address,
            port=19530 + replica_id,
            connect_timeout=timedelta(seconds=120),
            quorum_timeout=timedelta(seconds=900),
            timeout=timedelta(seconds=900),
            checkpoint_transport=transport,
            init_sync=False,
            max_retries=max_retries,
        )

        inner_optimizer = self.engine.optim.optimizers.optimizers[0]
        outer_optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=outer_lr,
            momentum=outer_momentum,
            nesterov=True,
        )
        self._diloco = DiLoCo(
            self._diloco_manager,
            [self.engine.model_parts[0]],
            inner_optimizer,
            outer_optimizer,
            backup_device=self.engine.device,
            sync_every=sync_every,
        )
        self._diloco.__enter__()
        logger.info(
            "DiLoCoManagerTrainer replica=%d connected to lighthouse=%s "
            "(sync_every=%d, outer_lr=%.3g, momentum=%.3g)",
            replica_id,
            lighthouse_address,
            sync_every,
            outer_lr,
            outer_momentum,
        )

    @concurrent_endpoint
    async def diloco_step_info(self) -> dict:
        """Expose the Manager's current step / participant count for logging."""
        return {
            "current_step": int(self._diloco_manager.current_step()),
            "num_participants": int(self._diloco_manager.num_participants()),
        }

    @concurrent_endpoint
    async def close_diloco(self) -> None:
        if getattr(self, "_diloco", None) is not None:
            self._diloco.__exit__(None, None, None)
            self._diloco = None
        if getattr(self, "_diloco_manager", None) is not None:
            self._diloco_manager.shutdown(wait=False)
            self._diloco_manager = None


class HeLoCoPolicyTrainer(ServingExportTrainer):
    """Trainer + full-parameter snapshot/restore for the HeLoCo sync.

    The base forward_backward_steps/optimizer_step are reused unchanged (stock token-level
    GRPO loss); only the parameter-server exchange endpoints are added. The
    controller drives one window like::

        theta_local = trainer.get_full_state_dict_cpu()   # native names, CPU, fp32
        new_global  = client.push(theta_local, speed)     # server outer step
        trainer.load_full_state_dict_cpu(new_global)      # theta <- global
        trainer.push_model_state_dict()                   # refresh generator
        generator.pull_model_state_dict(v)
    """

    @concurrent_endpoint
    async def get_full_state_dict_cpu(
        self, names: list[str] | None = None
    ) -> dict[str, torch.Tensor]:
        """Return full unsharded *parameters* as native-named fp32 CPU tensors.

        Mirrors ``push_model_state_dict``'s unshard but returns to the controller
        and filters out buffers. ``cpu_offload=True`` keeps gathered tensors off
        the GPU; fp32 because the pseudo-gradient subtraction and outer optimizer
        run in fp32 on the server.

        ``names`` restricts the gather to those canonical parameter names (a
        fragment's slice under fragment-wise sync) — the unshard collectives
        run only for the requested subset, so a fragment window pays
        model/num_fragments of device->CPU traffic, not the whole model. The
        controller ``.call()``s every rank with the same ``names``, so the
        collective order stays aligned.
        """
        # Iterate named_parameters() (the same source param_metadata keys the
        # wire buffers on) and unshard each DTensor with full_tensor(). Do NOT
        # use DCP get_model_state_dict: it triggers per-module state_dict hooks
        # (e.g. FusedQKVLinear's wq/wk/wv split, now default) whose synthetic
        # keys have no real submodule, so DCP's FQN resolution raises
        # AttributeError. named_parameters() yields the real (fused) params, so
        # names stay aligned with the server/client ordering.
        # canonical_fqn strips compile/AC/FSDP wrapper segments (e.g. _orig_mod)
        # so keys match the uncompiled meta-model names the server/client are
        # built from (see param_metadata).
        wanted = None if names is None else set(names)
        keep = _replies_with_full_copy()
        sd = {}
        for name, param in self.model.named_parameters():
            canonical = canonical_fqn(name)
            if wanted is not None and canonical not in wanted:
                continue
            tensor = param.detach()
            if isinstance(tensor, DTensor):
                tensor = tensor.full_tensor()
            if keep:
                sd[canonical] = tensor.to(device="cpu", dtype=torch.float32)
        return sd

    @concurrent_endpoint
    async def load_full_state_dict_cpu(
        self, global_sd: dict[str, torch.Tensor], clear_optimizer: bool = True
    ) -> None:
        """Load global theta (native-named, fp32, CPU) back into the FSDP/TP model.

        Every rank receives the full dict (the controller `.call()`s the whole
        trainer mesh), so each param is distributed onto its own mesh/placement
        here rather than via ``full_state_dict=True, broadcast_from_rank0=True``:
        that path discovers shardings by walking ``named_children()``, which the
        HF transformers backend overrides to the titan-alias view
        (tok_embeddings/layers/...) whose FQNs never match these canonical
        names — full CPU tensors would then reach DTensor params unconverted
        and fail the copy. Keying off the model's own state dict is
        backend-neutral. ``strict=False`` because we send parameters only
        (buffers are not part of the DiLoCo exchange). After the discontinuous
        theta jump we clear the inner optimizer state (stale momentum would
        bias the next window) but leave ``policy_version`` monotone so
        staleness tracking stays correct.

        ``global_sd`` may be a SUBSET of the parameters (one fragment's merged
        slice under fragment-wise sync) — only matching keys are copied.
        ``clear_optimizer=False`` skips the inner-state clear for those
        mid-cycle fragment adopts, keeping the once-per-full-cycle clearing
        cadence the whole-model path has.
        """
        train_dtype = TORCH_DTYPE_MAP[self.engine.precision.dtype]
        # Copy the incoming global theta straight into named_parameters() (same
        # keying as param_metadata / get_full_state_dict_cpu), redistributing
        # each full CPU tensor onto its param's mesh/placement. Avoids DCP
        # set_model_state_dict, which trips on FusedQKVLinear's hook-synthesized
        # wq/wk/wv keys (no real submodule -> FQN AttributeError). Parameters
        # only (buffers are not part of the DiLoCo exchange).
        local_params = {canonical_fqn(n): p for n, p in self.model.named_parameters()}
        with torch.no_grad():
            for k, v in global_sd.items():
                ref = local_params.get(k)
                if ref is None:
                    continue
                v = v.to(dtype=train_dtype, device=ref.device)
                if isinstance(ref, DTensor):
                    v = distribute_tensor(v, ref.device_mesh, ref.placements)
                ref.copy_(v)
        # The next push must read these weights, not the last step's.
        self._mark_model_state_dict_ready_for_push()

        if clear_optimizer:
            self._clear_inner_optimizer()
        logger.info(
            "HeLoCoPolicyTrainer loaded global theta (policy_version=%d)",
            self.policy_version,
        )


class SnapshotPolicyTrainer(ServingExportTrainer):
    """Trainer + full-parameter snapshot/restore endpoints.

    Used by AsyncInferenceReplica, which asks it after every optimizer step to
    publish its weights to the relay tier (see publish_to_relay). The base
    forward_backward_steps/optimizer_step are reused unchanged (stock token-level
    GRPO loss); only the weight-exchange endpoints are added::

        trainer.publish_to_relay(version, relay_urls, num_shards, full_copy_every)
        trainer.load_full_state_dict_cpu(theta)      # theta -> model
    """

    @concurrent_endpoint
    async def publish_to_relay(
        self, version: int, relay_urls: list[str], num_shards: int, full_copy_every: int
    ) -> dict | None:
        """Start publishing the current weights as relay checkpoint
        ``version``, unless this trainer's previous upload is still running.

        The only training pause is the gather plus the device->host copy into
        reused host buffers (~0.5 s at 9B); sharding, hashing and the upload run
        on a thread (BackgroundPublisher). Rank 0 decides "still busy?" and
        broadcasts it, so every rank either joins the gathers or skips them.
        Returns rank 0's ``{"started": bool, "reports": [...]}`` -- the uploads
        that finished since the last call -- and None on the other ranks.

        Publishes what ``push_model_state_dict`` would hand a co-located
        generator (``_trainable_model_state_dict``), so the relay checkpoint
        carries the exact keys the worker's engine loads. DCP
        ``get_model_state_dict`` can't be used here -- it trips on synthetic
        state-dict keys during FQN resolution -- so each DTensor is unsharded
        with ``full_tensor()`` directly.

        bf16 over the wire, except the keys the trainer's own push keeps in
        their dtype (buffers, and parameters such as an fp32 lm_head): halves
        every publish and every worker download. Safe because relay
        checkpoints are a dead end -- workers use them only as the generation
        behavior policy and never train on or push back these weights, so
        unlike the trainer<->server DiLoCo channel the cast can't compound. The
        IS-corrected loss stays consistent: the recorded behavior logprobs come
        from the model that actually generated. Cast before the gather, so it
        moves half the bytes."""
        keep = _replies_with_full_copy()
        if getattr(self, "_relay_publisher", None) is None:
            self._relay_publisher = BackgroundPublisher()
        publisher = self._relay_publisher
        busy = torch.tensor(int(keep and publisher.busy()), device="cuda")
        if dist.is_initialized():
            dist.broadcast(busy, src=0)
        if busy.item():
            return {"started": False, "reports": publisher.take_reports()} if keep else None
        state_dict = self._trainable_model_state_dict()
        keep_dtype = self._preserve_dtype_keys(state_dict)
        for name, tensor in state_dict.items():
            tensor = tensor.detach()
            if name not in keep_dtype:
                tensor = tensor.to(torch.bfloat16)
            if isinstance(tensor, DTensor):
                tensor = tensor.full_tensor()
            if keep:
                publisher.stage(name, tensor)
        if not keep:
            return None
        publisher.start(version, relay_urls, num_shards, full_copy_every)
        return {"started": True, "reports": publisher.take_reports()}

    @concurrent_endpoint
    async def wait_relay_publish(self) -> list[dict] | None:
        """Wait for the in-flight upload to finish; rank 0 returns the reports
        not yet taken. For the initial publish, which the workers need before
        they can generate anything."""
        publisher = getattr(self, "_relay_publisher", None)
        if publisher is None or not _replies_with_full_copy():
            return None
        await asyncio.to_thread(publisher.join)
        return publisher.take_reports()

    @concurrent_endpoint
    async def load_full_state_dict_cpu(
        self, global_sd: dict[str, torch.Tensor]
    ) -> None:
        """Load a full state dict (state_dict()-keyed, fp32, CPU) back into the
        FSDP/TP model — the inverse of a full state_dict() gather.

        Distributes each incoming full tensor onto the placement of the model's
        current state_dict entry, then loads via the model's own
        ``load_state_dict`` (whose FusedQKVLinear hooks re-fuse wq/wk/wv), which
        is fused-QKV-safe unlike DCP ``set_model_state_dict``. ``strict=False``
        tolerates any absent buffers. After the discontinuous theta jump we clear
        the inner optimizer state (stale momentum would bias the next window) but
        leave ``policy_version`` monotone so staleness tracking stays correct.
        """
        train_dtype = TORCH_DTYPE_MAP[self.engine.precision.dtype]
        ref_sd = self.model.state_dict()
        to_load = {}
        for k, v in global_sd.items():
            ref = ref_sd.get(k)
            if ref is None:
                continue
            v = v.to(dtype=train_dtype, device=ref.device)
            if isinstance(ref, DTensor):
                v = distribute_tensor(v, ref.device_mesh, ref.placements)
            to_load[k] = v
        self.model.load_state_dict(to_load, strict=False)
        self._mark_model_state_dict_ready_for_push()
        self._clear_inner_optimizer()
        logger.info(
            "SnapshotPolicyTrainer loaded full theta (policy_version=%d)",
            self.policy_version,
        )
