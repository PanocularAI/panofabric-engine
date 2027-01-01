# Copyright (c) Panocular AI.
#
# Standalone inference-worker process for the async-inference relay swarm.
#
# This role has NO trainer actor at all. upstream's Controller.setup_async
# always spawns a trainer and stores weights from its mesh -- a coupling this
# role deliberately doesn't have, so it can't reuse that setup path. This
# spawns just generator actors and binds TorchStore to THEIR mesh instead;
# weight updates arrive exclusively through the relay tier
# (panoengine.train.rl.relay), never through a local trainer push.
#
# This worker fetches weights via the relay tier (panoengine.train.rl.relay)
# and pushes its generated rollouts to the standalone rollout-queue process
# (rollout_queue.py) via RolloutQueuePushClient -- workers are trusted here,
# so this is a plain push/queue.


# Run as the worker entry point, the RL process environment (the CUDA
# allocator config) must be in place before anything imports torch; the actor
# processes re-apply it at bootstrap. Imported (the registry, a parameter
# server) it is not this module's to change.
if __name__ == "__main__":
    from torchtitan.rl._env import apply_env_defaults

    apply_env_defaults()

import asyncio
import contextlib
import itertools
import logging
import math
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Literal

import torchstore as ts
from monarch.actor import default_bootstrap_cmd, this_host
from renderers import Qwen3RendererConfig
from torchtitan.components.data.multimodal.vision_processor import VisionProcessor
from torchtitan.components.renderer import RendererConfig, from_renderers
from torchtitan.components.tokenizer import HuggingFaceTokenizer
from torchtitan.config import Configurable, PrecisionConfig
from torchtitan.observability.logging import init_logger
from torchtitan.rl.actors.monarch.generator import GeneratorActor
from torchtitan.rl.actors.monarch.provisioning import (
    PerHostProvisioner,
    _bootstrap_generator,
    compute_generator_world_size,
    spawn_cpu_procs,
)
from torchtitan.rl.actors.monarch.router import InterGeneratorRouterActor
from torchtitan.rl.actors.monarch.system import MonarchActorSystem
from torchtitan.rl.actors.monarch.torch_elastic import setup_torch_elastic_env
from torchtitan.rl.actors.system import ServiceHandle
from torchtitan.rl.generator.generator import Generator
from torchtitan.rl.generator.types import RequestSampling
from torchtitan.rl.rollout.rollouter import Rollouter
from torchtitan.rl.routing.inter_generator import InterGeneratorRouter
from torchtitan.tools.utils import get_visible_devices_env_var

from panoengine.decentralized.relay import RELAY_TOKEN_ENV, RelayClient, site_relay
from panoengine.decentralized.rollout_queue import (
    SHARE_CAP,
    Pace,
    RolloutQueuePushClient,
)
from panoengine.train.rl.box import SandboxSettings
from panoengine.train.rl.reward_process import RewardLimits
from panoengine.train.rl.environment import Environment
from panoengine.train.rl.teacher import Teacher
from panoengine.train.rl.train import (
    _ensure_cuda_toolchain,
    load_config,
    run_main,
)

logger = logging.getLogger(__name__)

#: How far one finished group moves a worker's smoothed pace: about the last ten count.
_PACE_SMOOTHING = 0.2


def _site_relay_cache() -> str | None:
    """Where this site's generators share relay shards (RelayClient.site_cache_dir):
    the shared cache root `make ensure` uses -- $PF_ENV_CACHE_DIR, else the real
    home behind a Slurm job's HOME. None (download
    directly) on hosts without one, e.g. a cloud VM; PF_RELAY_SITE_CACHE=0 opts out."""
    if os.environ.get("PF_RELAY_SITE_CACHE") == "0":
        return None
    root = os.environ.get("PF_ENV_CACHE_DIR")
    home = os.path.expanduser("~")
    if not root and "/.sky_clusters/" in home:
        root = home.split("/.sky_clusters/")[0] + "/.panofabric-cache"
    return os.path.join(root, "relay") if root else None


def _max_num_seqs(config: "AsyncInferenceWorker.Config") -> int:
    """vLLM's max_num_seqs per generator DP rank, sized as upstream sizes it
    (``Controller.Config.max_num_seqs_per_generator_dp_rank``) for the
    rollouts this worker keeps in flight: twice the even share, a power of two
    within [token budget / 64, token budget]. The rounding is not cosmetic:
    vLLM's memory profile splits the budget over max_num_seqs, and FlashAttention
    2 writes out of bounds past 64 tokens each."""
    budget = config.generator.max_num_batched_tokens or 2048
    share = math.ceil(
        config.groups_per_round
        * config.group_size
        / config.generator.parallelism.data_parallel_degree
    )
    return min(2 ** math.ceil(math.log2(max(2 * share, budget / 64))), budget)


class AsyncInferenceWorker(Configurable):
    """Inference-only node in the async-inference relay swarm (see module
    docstring for the trainer-less design and rollout-feedback scope
    boundary)."""

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        hf_assets_path: str = ""
        generator: Generator.Config
        """The generator; its ``model`` is the trainer preset's generator model."""
        precision: PrecisionConfig = field(default_factory=PrecisionConfig)
        """The trainer preset's precision: the generator computes in its
        ``param_dtype``."""
        num_topk_logprobs: int = 0
        """The trainer's top-k logprobs per generated token (its loss reads
        them), so a group generated here trains like one generated there."""
        rollouter: Rollouter.Config | None = None
        tokenizer: HuggingFaceTokenizer.Config = field(
            default_factory=HuggingFaceTokenizer.Config
        )
        renderer: RendererConfig = field(
            default_factory=lambda: from_renderers(
                Qwen3RendererConfig(enable_thinking=False)
            )
        )
        vision_processor: VisionProcessor.Config | None = None
        """The trainer preset's image preprocessing, for a task with images: the
        renderer, the generator and the trainer share it."""
        group_size: int = 8
        """Rollouts per group (mirrors the trainer configs' group_size)."""
        groups_per_round: int = 2
        """Rollout groups kept in flight (and pushed to the trainer) per round."""
        relay_addresses: str = ""
        """Comma-separated relay server base URLs. Required -- launch plumbing
        (usually from $ASYNC_INFERENCE_RELAY_ADDRS), set after the preset is
        built, so RelayClient checks it rather than __post_init__."""
        site: str = ""
        """Where this worker runs, as the launcher names the site (usually from
        $ASYNC_INFERENCE_SITE). The workers of a site take shards from the relay
        registered for it with the hub relay, and from the hub relay while there
        is none or it fails."""
        site_relay_host: str = ""
        """This host's address for the rest of its site (usually from
        $ASYNC_INFERENCE_SITE_RELAY_HOST): set on one worker per site, which then
        runs the site's relay beside itself. Needs ``site``."""
        rollout_queue_address: str = ""
        """The standalone rollout-queue process's base URL (e.g.
        "http://localhost:8767"), usually from
        $ASYNC_INFERENCE_ROLLOUT_QUEUE_ADDR. Required -- same launch-plumbing
        reasoning as relay_addresses; checked by RolloutQueuePushClient's own
        constructor."""
        worker_id: int = 0
        poll_interval_s: float = 2.0
        """Seconds between relay polls before the first checkpoint has been
        loaded (once loaded, the worker free-runs and only polls between
        rounds)."""
        num_rounds: int = 0
        """Stop after this many rollout rounds (0 = run until killed)."""
        round_slowdown_factor: float = 1.0
        """Heterogeneous-hardware emulation: stretch each generation round to
        this factor x its measured duration (>1 = a slower inference GPU).
        This is the benchmark's hetero knob -- slow generators simply
        contribute fewer (and staler) rollouts to the shared pool while the
        trainer never waits on them. 1.0 = no slowdown."""
        work_split: Literal["speed", "even"] = "speed"
        """How the pool's groups in flight are split between its workers. "speed":
        by each worker's measured seconds per group, so a slow GPU's groups finish
        with a fast one's instead of arriving later and staler. The rollout queue
        moves one group at a time from the worker whose groups take longest to the
        quickest, while the first takes a quarter longer or more; the pool's total
        stays the sum of the workers' groups_per_round, and no worker takes more
        than twice its own. "even":
        this worker keeps groups_per_round in flight (it still reports its pace,
        so the trainer's metrics show how far apart the workers finish)."""
        dump_folder: str = "outputs/rl_worker"
        environment: Environment = field(default_factory=Environment)
        """A public Verifiers environment to generate for instead of the preset's task."""
        rewards: RewardLimits = field(default_factory=RewardLimits)
        """Time and memory limits, and the environment, of the run's own reward code."""
        teacher: Teacher = field(default_factory=Teacher)
        """A model to distill from, which scores this worker's rollouts (teacher.py)."""
        sandbox: SandboxSettings = field(default_factory=SandboxSettings)
        """The boxes the commands of an agent run's episodes run in."""

        def __post_init__(self):
            if self.group_size < 1:
                raise ValueError(f"group_size must be >= 1, got {self.group_size}")
            if self.groups_per_round < 1:
                raise ValueError(
                    f"groups_per_round must be >= 1, got {self.groups_per_round}"
                )
            if self.round_slowdown_factor < 1.0:
                raise ValueError(
                    "round_slowdown_factor must be >= 1.0, got "
                    f"{self.round_slowdown_factor}"
                )
            if self.generator.model_state_dict_load_mode != "cpu_prefetch":
                raise ValueError(
                    "a worker loads relay checkpoints by prefetch: "
                    'generator.model_state_dict_load_mode must be "cpu_prefetch"'
                )

    def __init__(self, config: "AsyncInferenceWorker.Config"):
        self.config = config
        if config.site_relay_host and not config.site:  # set after __post_init__
            raise ValueError("site_relay_host runs a site's relay: it needs site")
        self._relay_client = RelayClient(
            [u.strip() for u in config.relay_addresses.split(",") if u.strip()],
            site_cache_dir=_site_relay_cache(),
            site=config.site,
            token=os.environ.get(RELAY_TOKEN_ENV, ""),
        )
        self._site_relay = contextlib.AsyncExitStack()
        self._rollout_queue_client = RolloutQueuePushClient(
            config.rollout_queue_address
        )
        self._version = 0
        # This worker's pace (rollout_queue.Pace): tokens per second and seconds per
        # group, smoothed, at _pace_in_flight groups in flight, and how many groups it
        # has measured at that number.
        self._pace_speed = self._pace_seconds = 0.0
        self._pace_in_flight = self._paced = 0
        self.generator_router = None
        self._meshes = []
        self._rollouter = config.rollouter.build(
            max_rollouts_in_flight=config.groups_per_round * config.group_size
        )
        # Only the rollout worker pool: the generator is spawned here, and
        # there is no trainer.
        self._actor_system = MonarchActorSystem(MonarchActorSystem.Config())

    async def setup_async(self) -> None:
        """Spawn one generator on this host's visible GPUs and upstream's
        generator router over it, as ``MonarchActorSystem`` does for a
        controller, and the TorchStore that relay checkpoints reach it through."""
        cfg = self.config
        if cfg.site_relay_host:
            try:
                await self._site_relay.enter_async_context(site_relay(
                    self._relay_client.relay_urls[0], cfg.site, cfg.site_relay_host,
                    os.environ.get(RELAY_TOKEN_ENV, "")))
            except (OSError, ValueError):  # no free port, no token
                # Its site fetches from the hub relay instead: slower, never fatal.
                logger.exception("the site relay could not start")
        world_size = compute_generator_world_size(cfg.generator.parallelism)
        visible = os.environ.get(get_visible_devices_env_var())
        devices = visible.split(",") if visible else [str(i) for i in range(world_size)]
        generator_mesh = this_host().spawn_procs(
            per_host={"gpus": world_size},
            bootstrap=_bootstrap_generator,
            bootstrap_command=default_bootstrap_cmd().with_env(
                PerHostProvisioner(devices).allocate(world_size)
            ),
        )
        self._meshes.append(generator_mesh)
        await setup_torch_elastic_env(generator_mesh)
        k = cfg.num_topk_logprobs
        generator = generator_mesh.spawn(
            "generator",
            GeneratorActor,
            cfg.generator,
            precision=cfg.precision,
            model_path=cfg.hf_assets_path,
            max_num_seqs=_max_num_seqs(cfg),
            max_num_topk_logprobs=k + 2 if k > 0 else 0,
            output_dir=cfg.dump_folder,
            vision_processor=cfg.vision_processor,
        )
        router_mesh = spawn_cpu_procs(1)
        self._meshes.append(router_mesh)
        self.generator_router = router_mesh.spawn(
            "generator_router",
            InterGeneratorRouterActor,
            InterGeneratorRouter.Config(),
            generators=[
                ServiceHandle(
                    all_ranks=generator, rank0=generator.flatten("rank").slice(rank=0)
                )
            ],
        )
        # No trainer mesh exists to host TorchStore's storage volumes; the
        # generator's own mesh does, in TorchStore's plain (non-routing) mode:
        # this process puts each relay checkpoint itself (_load_checkpoint),
        # and the generator's prefetch reads it with its default client. The
        # put resolves this process's client id from $RANK: a lone
        # coordinator is rank 0 of 1.
        os.environ.setdefault("RANK", "0")
        await ts.initialize(mesh=generator_mesh, strategy=ts.LocalRankStrategy())

        tokenizer = cfg.tokenizer.build(tokenizer_path=cfg.hf_assets_path)
        vision = cfg.vision_processor
        renderer = cfg.renderer.build(
            tokenizer=tokenizer,
            vision_processor=vision.build() if vision is not None else None,
        )
        await self._rollouter.setup_async(
            actor_system=self._actor_system,
            tokenizer_config=cfg.tokenizer,
            renderer_config=cfg.renderer,
            hf_assets_path=cfg.hf_assets_path,
            vision_processor_config=vision,
        )
        self._sampling = RequestSampling(
            **asdict(cfg.generator.sampling),
            stop_token_ids=list(renderer.get_stop_token_ids()),
            num_topk_logprobs=k,
            seed=cfg.generator.debug.seed,
        )
        # Every generator rank runs its engine loop before any generate or load.
        await self.generator_router.start_engine_loop.call_one()

    async def _load_checkpoint(self, version: int, state_dict: dict) -> None:
        """Put the relay-fetched state dict into TorchStore under the key
        `Trainer.push_model_state_dict` uses, then pull it into the generator
        through the router, as a controller does after a trainer push.

        Takes ownership of ``state_dict`` and empties it once TorchStore holds
        the weights: the put copies them into shared memory before returning,
        and kept, this dict was another full 18 GB at 9B. TorchStore's own copy stays:
        deleting its keys made every next put allocate fresh shared-memory
        segments while the old ones stayed mapped and pinned in each process's
        segment cache, where a repeated put otherwise reuses them in place."""
        await ts.put_state_dict(state_dict, "model_state_dict")
        state_dict.clear()
        await self.generator_router.pull_model_state_dict.call_one(version)
        self._version = version
        logger.info(
            "[worker %d] loaded checkpoint v%d via relay",
            self.config.worker_id,
            version,
        )

    async def _rollout_one_group(self, index: int):
        """Generate ONE rollout group and return ``(group, version, seconds)``,
        seconds being how long it took, and version the checkpoint the group was
        SPAWNED under -- the send must
        tag it with that, not with whatever the worker holds at send time (a
        checkpoint may swap while the group is in flight). Mirrors the
        controller's _rollout_loop body, minus the training-batch plumbing this
        role has no use for -- the trainer assembles training batches from these
        groups itself once they land in its buffer.

        round_slowdown_factor (heterogeneous-hardware emulation) stretches the
        group's own duration, keeping its concurrency slot occupied the way a
        slower inference GPU would."""

        version = self._version
        group_id = self.config.worker_id * 1_000_000_000 + index
        t0 = time.perf_counter()
        _, sample = self._rollouter.get_training_sample()
        try:
            group = await self._rollouter.run_group_rollouts(
                generate_fn=self._generate_fn,
                release_session_fn=self._release_session_fn,
                sample=sample,
                # An int, unique per worker; the version travels alongside the
                # group, not in its id.
                group_id=group_id,
                group_size=self.config.group_size,
                sampling=self._sampling,
            )
        finally:
            # The group makes no more generation calls: drop its cache salts.
            await self.generator_router.release_groups.call_one([group_id])
        factor = self.config.round_slowdown_factor
        if factor > 1.0:
            await asyncio.sleep((factor - 1.0) * (time.perf_counter() - t0))
        return group, version, time.perf_counter() - t0

    def _measure(self, group, in_flight: int, seconds: float) -> Pace | None:
        """Fold one finished group, which took ``seconds`` with ``in_flight``
        groups kept in flight, into this worker's smoothed pace at that number.
        A new number starts a new measurement, seeded with the mean of its first
        round (that many groups). Returns the pace to send the queue with the
        group, or None until that round has finished: the queue moves no group
        until every worker has measured its share."""
        if in_flight != self._pace_in_flight:
            self._pace_in_flight, self._paced = in_flight, 0
        tokens = sum(len(t.completion_token_ids) for r in group.rollouts for t in r.turns)
        weight = 1 / (self._paced + 1) if self._paced < in_flight else _PACE_SMOOTHING
        self._pace_speed += weight * (in_flight * tokens / seconds - self._pace_speed)
        self._pace_seconds += weight * (seconds - self._pace_seconds)
        self._paced += 1
        if self._paced < in_flight:
            return None
        return Pace(
            self.config.groups_per_round,
            self._pace_speed,
            self._pace_seconds,
            in_flight,
            self.config.work_split,
        )

    async def run(self) -> None:
        """Free-run generation as a CONTINUOUS pipeline: keep groups_per_round
        rollout groups in flight and spawn a replacement the moment one
        completes, sending each finished group to the trainer's rollout queue
        immediately. The engine therefore never drains to a round's last
        straggler (the old round barrier left it at 1-2 running sequences for
        most of each round -- measured 0.385 vs ~1.5 rollouts/s/engine against
        the co-located loop).

        A newer checkpoint downloads from the relay in the background and swaps
        in with groups still in flight -- the same in-flight weight update the
        co-located async loop performs on its engines every optimizer step; a
        group keeps the version it was spawned under (see _rollout_one_group).
        The worker never waits for a newer checkpoint before generating (that
        would deadlock the trainer; its max_staleness bound tolerates the
        skew). Before the first checkpoint lands, poll every poll_interval_s.
        Counts a round per groups_per_round groups sent; stops after
        config.num_rounds rounds (0 = run until cancelled).

        How many groups it keeps in flight is the rollout queue's answer to its
        pace (work_split): groups_per_round until the queue says otherwise, and
        never more than SHARE_CAP times that.

        The mean reward of the rollouts generated here is the benchmark's
        learning-curve signal: the trainer logs it per window as it consumes
        them (RLControllerMixin.train's ``reward`` field), so a decoupled swarm
        needs no separate greedy validator to measure progress."""
        rounds = 0
        sent = 0
        group_index = itertools.count()
        inflight: set[asyncio.Task] = set()
        # Each running group's task -> the groups kept in flight when it started.
        loads: dict[asyncio.Task, int] = {}
        target = self.config.groups_per_round
        fetch = asyncio.ensure_future(
            self._relay_client.fetch_latest(min_version=self._version)
        )
        try:
            while self.config.num_rounds == 0 or rounds < self.config.num_rounds:
                if fetch.done():
                    # None on a failed fetch. Raises when the checkpoint is in another
                    # format or not what its header says: no retry gets past that.
                    result = fetch.result()
                    if result is not None:
                        version, state_dict = result
                        await self._load_checkpoint(version, state_dict)
                    fetch = asyncio.ensure_future(
                        self._relay_client.fetch_latest(min_version=self._version)
                    )
                if self._version == 0:
                    # No weights loaded yet -- nothing to generate from.
                    await asyncio.sleep(self.config.poll_interval_s)
                    continue
                own = self.config.groups_per_round
                share = max(1, min(self._rollout_queue_client.share or own, SHARE_CAP * own))
                if share != target:
                    target = share
                    logger.info(
                        "[worker %d] keeps %d groups in flight (it made %.0f tokens/s, "
                        "%.1fs per group)",
                        self.config.worker_id, target, self._pace_speed,
                        self._pace_seconds,
                    )
                while len(inflight) < target:
                    task = asyncio.create_task(self._rollout_one_group(next(group_index)))
                    inflight.add(task)
                    loads[task] = target
                # The timeout keeps checkpoint swaps from being gated on a
                # slow group's completion.
                done, inflight = await asyncio.wait(
                    inflight,
                    return_when=asyncio.FIRST_COMPLETED,
                    timeout=self.config.poll_interval_s or 1.0,
                )
                for task in done:
                    group, version, seconds = task.result()
                    # A group started under an older share says nothing about this one.
                    load = loads.pop(task)
                    pace = self._measure(group, load, seconds) if load == target else None
                    accepted = await self._rollout_queue_client.send(
                        self.config.worker_id, version, [group], pace
                    )
                    if not accepted:
                        logger.warning(
                            "[worker %d] trainer rejected/unreachable; dropped "
                            "a rollout group",
                            self.config.worker_id,
                        )
                    sent += 1
                    if sent % self.config.groups_per_round == 0:
                        rounds += 1
        finally:
            for task in (fetch, *inflight):
                if not task.done():
                    task.cancel()
            await asyncio.gather(fetch, *inflight, return_exceptions=True)

    @property
    def _generate_fn(self):
        """Upstream's GenerateFn over this worker's router. It is shipped to
        the rollout worker processes, so it captures the router handle, never
        ``self``: pickling the whole worker (datasets, relay and queue clients)
        once took ~0.8 s of event-loop time per group."""
        return _make_generate_fn(self.generator_router)

    @property
    def _release_session_fn(self):
        return _make_release_session_fn(self.generator_router)

    async def close(self) -> None:
        # Generators first, so in-flight rollouts fail fast (Rollouter.close).
        if self.generator_router is not None:
            try:
                await self.generator_router.close_generators.call_one()
            except Exception:
                logger.exception("closing the generator failed")
        await self._rollouter.close()
        for mesh in self._meshes:
            try:
                await mesh.stop()
            except Exception:
                logger.exception("stopping a proc mesh failed")
        self._meshes = []
        await self._site_relay.aclose()


def _make_generate_fn(generator_router):
    """``Controller._make_generate_fn`` for a router handle: reserve a
    generator (sticky on the routing session), generate, release."""

    async def generate(
        prompt, *, request_id, group_id, routing_session_id=None, sampling_config
    ):
        generator = await generator_router.reserve.call_one(
            request_id, routing_session_id=routing_session_id
        )
        try:
            return await generator.generate.call_one(
                prompt,
                request_id=request_id,
                group_id=group_id,
                routing_session_id=routing_session_id,
                sampling_config=sampling_config,
            )
        finally:
            generator_router.release_reservation.broadcast(request_id)

    return generate


def _make_release_session_fn(generator_router):
    """``Controller._make_release_session_fn`` for a router handle."""

    async def release_session(*, routing_session_id):
        try:
            await generator_router.release_session.call_one(
                routing_session_id=routing_session_id
            )
        except Exception:
            # A failed release shouldn't fail the rollout.
            logger.exception("releasing routing session %s failed", routing_session_id)

    return release_session


_ENV_OVERRIDES = {
    "relay_addresses": (("ASYNC_INFERENCE_RELAY_ADDRS",), str),
    "site": (("ASYNC_INFERENCE_SITE",), str),
    "site_relay_host": (("ASYNC_INFERENCE_SITE_RELAY_HOST",), str),
    "rollout_queue_address": (("ASYNC_INFERENCE_ROLLOUT_QUEUE_ADDR",), str),
    "worker_id": (("ASYNC_INFERENCE_WORKER_ID",), int),
    "round_slowdown_factor": (("ASYNC_INFERENCE_ROUND_SLOWDOWN",), float),
}


async def _main():
    _ensure_cuda_toolchain()
    # A stdout handler for this process's logger.info lines (see train.main).
    init_logger()
    worker = load_config(_ENV_OVERRIDES).build()
    try:
        await worker.setup_async()
        await worker.run()
    finally:
        await worker.close()
    return worker._actor_system


def run_worker() -> None:
    """Entrypoint body for `python -m panoengine.train.rl.worker`."""
    run_main(_main)


if __name__ == "__main__":
    run_worker()
