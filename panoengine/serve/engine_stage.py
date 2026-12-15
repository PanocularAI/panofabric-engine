# Copyright (c) Panocular AI.
#
# vLLM-engine stage for the cross-site pipeline, built on the
# prime-vllm technique (github.com/PrimeIntellect-ai/prime-vllm):
#
# Each stage runs an INDEPENDENT, standalone vLLM engine (TP=1, PP=1 from
# vLLM's point of view) over an engine-mode sharder checkpoint (its layer
# range renumbered 0-based, embed/norm/head replicated). Stages are stitched
# with torch forward hooks — vLLM's own PP machinery (and its SupportsPP
# restriction) is never involved:
#
#   non-first stage: PRE-hook on layers[0]   <= inject upstream (hidden,
#                                               residual); positions local
#   non-last  stage: POST-hook on layers[-1] => send (hidden, residual) down,
#                                               ONE frame (one latency payment)
#   last      stage: sampler POST-hook       => send sampled tokens DIRECTLY to
#                                               stage 0 on the ring-return link
#   non-last  stage: sampler POST-hook       <= overwrite the LOCAL sampler's
#                                               tokens with the ring's real ones
#
# Token distribution: stage 0 receives the token straight off the last stage
# (one hop — the ring closes with stage 0 dialing the last stage, the same
# dial-out trick as every other link) and forwards it DOWNSTREAM for the
# middle stages' bookkeeping. The forward pipelines ahead of the next step's
# hidden-state frame on the same ordered link, so middles get their copy off
# the critical path — per-token cost is the post's N x latency floor, not the
# 2N+1 payments the old two-frames-per-hop + hop-by-hop upstream relay paid.
#
# Lockstep needs no shared scheduler: every stage calls the SAME
# llm.generate(prompts, sampling_params) with identical inputs, so every
# engine's scheduler advances the same sequences in the same order; each
# stage's KV cache covers only its own layers. Real KV cache + vLLM kernels,
# full-batch synchronous schedule (the blog's recommendation for
# memory-bandwidth-bound decode).
#
# vLLM version note: prime-vllm pins the V0 engine; here the V1 engine is
# driven in-process via VLLM_ENABLE_V1_MULTIPROCESSING=0 (verified on this
# tree: InprocClient -> EngineCore -> UniProcExecutor -> GPUModelRunner),
# with enforce_eager so the hooks fire every step.
#
#   python -m panoengine.serve.engine_stage --stage-dir staged/stage1 \
#       --listen-port 9201 [--next host:9202] --prompts p.txt --out o.txt

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import link_auth
from . import stage_transport as tp
from .image_formats import narrow

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")


# Upper bound on how long a stage waits on the transport — both at BOOT
# (listening for the upstream dial-in / retry-dialing the downstream
# neighbor, where cloud stages start minutes apart: per-node image-pull
# variance alone was measured at 13 minutes between two same-region nodes)
# and inside hooks (a hot-swap: peers wait in their recvs while every stage
# fetches its shard). The boot waits MUST tolerate the full skew: a
# too-short accept window kills the tail stage before its upstream ever
# provisions, and the whole run with it.
_LINK_TIMEOUT_S = float(os.environ.get("PANOFABRIC_LINK_TIMEOUT_S", "3600"))

# How long a dialer waits between attempts when the listener closed before its
# challenge (at its handshake cap, or not up yet).
_REDIAL_S = 1.0


# The model family's vLLM parsers, from the environment (like the gateway's
# settings: an engine older than them boots without them, and its gateway's
# capabilities say so). The tool-call parser (e.g. hermes) makes stage 0 answer
# with OpenAI tool_calls; the reasoning parser (e.g. qwen3) splits the reasoning
# out of the answer and makes a grammar start after it, so it must MATCH on every
# stage. Empty: none.
TOOL_CALL_PARSER_ENV = "PANOFABRIC_SPLICE_TOOL_CALL_PARSER"
REASONING_PARSER_ENV = "PANOFABRIC_SPLICE_REASONING_PARSER"

# The longest a request's grammar (structured outputs, a forced tool call) may take
# to compile on stage 0. Every stage compiles it again on its step thread, where
# every request in flight waits for it, so a slower one is refused. Size alone does
# not bound it: many optional properties or deep nesting compile in seconds from a
# few kilobytes.
GRAMMAR_BUDGET_S = 0.1
# How many grammars refused as too slow stage 0 remembers (by digest), and refuses
# again without compiling: its first compile left each in its grammar cache, where
# compiling it again takes no time, while every other stage would compile it cold.
_SLOW_GRAMMARS_KEPT = 4096


# "step: N" progress lines: every step for the first N (the supervisor's
# start_steps readiness gate needs a few), then every Nth.
_STEP_LOG_EVERY = 25


class SyncLink:
    """Blocking facade over a StageLink for use inside torch hooks (which
    run synchronously inside vLLM's forward): the asyncio loop runs in a
    daemon thread and hooks block on run_coroutine_threadsafe futures.

    Links dialed or accepted by the same stage may share one loop (pass
    `loop`): the last stage's up + ring links live on its listener's loop."""

    def __init__(self, loop: asyncio.AbstractEventLoop | None = None):
        if loop is None:
            loop = asyncio.new_event_loop()
            threading.Thread(target=loop.run_forever, daemon=True).start()
        self._loop = loop
        self._link: tp.StageLink | None = None
        self._server: tp.StageServer | None = None
        # set once listen_classify has bound listen_port (port 0 takes a free one)
        self.listening = threading.Event()
        self.listen_port: int | None = None

    # Generous: a stage blocks here across a hot-swap's shard fetch (a
    # multi-GB WAN download inside the step barrier), not just a token hop.
    def _run(self, coro, timeout=_LINK_TIMEOUT_S):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout)

    def dial_hello(self, host: str, port: int, role: str,
                   profile: "tp.LinkProfile | None" = None, *, stage: int) -> str:
        """Dial out as stage `stage`, introduce this connection's role ("up": the
        normal i -> i+1 link; "ring": stage 0's return link to the last stage),
        and return the listener's ack role ("last" | "mid") — how stage 0 learns
        whether its downstream neighbor IS the last stage. Both sides prove the
        run's link token first, and that the link ends at the stage it should
        (link_auth); a refusal raises LinkAuthError with its cause instead of
        waiting out the boot window."""
        token = link_auth.link_token()

        async def _dh():
            deadline = asyncio.get_running_loop().time() + _LINK_TIMEOUT_S
            while True:
                link = await tp.dial(host, port, profile=profile,
                                     retry_s=_LINK_TIMEOUT_S)
                try:
                    return link, await link_auth.dial(link, role, token, stage)
                except link_auth.LinkClosedEarly:
                    await link.close()   # at its cap, or still starting
                    if asyncio.get_running_loop().time() > deadline:
                        raise
                    await asyncio.sleep(_REDIAL_S)
                except BaseException:
                    await link.close()
                    raise
        self._link, ack = self._run(_dh())
        return ack

    def listen_classify(self, port: int, ack: str, want_ring: bool,
                        on_ring, profile: "tp.LinkProfile | None" = None,
                        *, stage: int) -> None:
        """Listen as stage `stage` and adopt exactly the links it takes: one "up"
        (from stage-1) and, on the LAST stage of a 3+-stage splice (want_ring),
        one "ring" (stage 0's). Every other dialer is refused before its handshake
        completes, and once all are adopted the port stops accepting. Returns
        once the up link is connected; a ring not adopted by then is delivered
        later via on_ring(link, loop). Boot-order-safe: ring-before-up and
        up-before-ring both work, and stage 0 blocks on the ring handshake, so
        the ring is adopted here before any step can run."""
        token = link_auth.link_token()
        open_roles = {"up", "ring"} if want_ring else {"up"}
        ring_seen = False

        async def _classify(link):
            role = await link_auth.accept(link, token, stage=stage, ack=ack,
                                          open_roles=open_roles)
            if not open_roles:
                self._server.stop_accepting()   # this stage has all its links
            return role, link

        async def _adopted():
            # (role, link) of the next dialer that proved the run's token for a
            # link this stage still takes; the server drops every other one
            return await self._server.accept(timeout=_LINK_TIMEOUT_S)

        async def _la():
            nonlocal ring_seen
            self._server = await tp.listen("0.0.0.0", port, profile=profile,
                                           handshake=_classify)
            self.listen_port = self._server.port
            self.listening.set()
            while True:
                role, link = await _adopted()
                if role == "up":
                    return link
                ring_seen = True
                on_ring(link, self._loop)

        async def _ring_bg():
            try:
                _, link = await _adopted()     # only the ring is still open
            except asyncio.TimeoutError:
                return       # no ring dial ever came (defensive; see below)
            on_ring(link, self._loop)

        self._link = self._run(_la())
        if want_ring and not ring_seen:
            asyncio.run_coroutine_threadsafe(_ring_bg(), self._loop)

    @classmethod
    def adopt(cls, link: "tp.StageLink",
              loop: asyncio.AbstractEventLoop) -> "SyncLink":
        s = cls(loop)
        s._link = link
        return s

    def send(self, tag: str, *tensors) -> None:
        self._run(self._link.send(tag, *tensors))

    def recv(self, expect: str) -> list:
        """Receive one frame, asserting its tag: the per-link frame order is
        load-bearing (hr / tok / ctl strictly alternate by construction), so
        a mismatch is a protocol bug that must fail loudly here — consuming
        a mis-ordered frame as tensor data would silently corrupt lockstep."""
        tag, tensors = self._run(self._link.recv())
        if tag != expect:
            raise RuntimeError(
                f"stage link protocol error: expected {expect!r} frame, got "
                f"{tag!r} — stages are out of lockstep")
        return tensors

    def recv_any(self) -> tuple[str, list]:
        """Receive one frame, returning its tag. Wave mode's ring reader
        consumes token frames from ALL waves off one link, so the tag is
        data ("tok:2"), not an assertion. No timeout: the ring reader idles
        indefinitely between requests, and a timed-out result() leaves the
        recv coroutine pending to swallow the next frame."""
        return self._run(self._link.recv(), timeout=None)

    def close(self) -> None:
        if self._link is not None:
            self._run(self._link.close())
        if self._server is not None:
            self._run(self._server.close())


def _model_runner(llm):
    """The verified V1 in-process access chain to the GPUModelRunner."""
    ec = llm.llm_engine.engine_core
    inner = getattr(ec, "engine_core", ec)
    dw = inner.model_executor.driver_worker
    return getattr(dw, "worker", dw).model_runner


class EngineStage:
    """One splice stage. tp>1 runs the stage TENSOR-PARALLEL: launch under
    `torchrun --nproc-per-node=N` and every rank builds its own EngineStage
    (vLLM external_launcher backend => in-process model runner per rank, so
    the hooks fire on every rank). Rank 0 owns the transport; received
    tensors are broadcast to the other TP ranks (sends need no gather —
    activations between decoder layers are replicated post-all-reduce)."""

    def __init__(self, stage_dir: Path, *, gpu_memory_utilization: float = 0.45,
                 max_model_len: int = 8192, tp: int = 1,
                 sync_scheduler: bool = False, reasoning_parser: str = ""):
        from vllm import LLM

        self.tp = tp
        self.rank = int(os.environ.get("RANK", "0"))
        info = json.loads(
            (Path(stage_dir) / "config.json").read_text())["panofabric_stage"]
        if not info.get("engine_mode"):
            raise ValueError(
                f"{stage_dir} is a stripped (HF-runtime) shard; the engine "
                "stage needs sharder --engine-mode output")
        self.info = info
        self.stage_dir = Path(stage_dir)
        self.is_first = info["layer_start"] == 0
        self.is_last = info["layer_end"] == info["num_source_layers"]
        self.steps = 0
        self.up: SyncLink | None = None      # toward stage 0
        self.down: SyncLink | None = None    # toward the last stage
        # ring-return link (N >= 3 only): stage 0 <-> last stage, carrying
        # sampled tokens straight back in ONE hop. For N == 2 the down/up
        # pair IS the ring, so this stays None and the token paths fall back
        # to it. next_is_last drives the middles' token forwarding: the stage
        # before the last must NOT forward (the last samples the token itself
        # and never expects a tok frame on its up link).
        self.ring: SyncLink | None = None
        self.next_is_last = False
        # Wave-interleaved mode (SpliceServer --waves): the driver loop sets
        # this to the wave being stepped so the hooks tag/expect frames per
        # wave ("hr:2"); None = legacy lockstep (untagged frames, sampler
        # blocks for the ring token inside the step).
        self.current_wave: int | None = None
        kwargs = {}
        if tp > 1:
            kwargs = dict(tensor_parallel_size=tp,
                          distributed_executor_backend="external_launcher",
                          disable_custom_all_reduce=True)
        if sync_scheduler:
            # Wave mode masks the scheduler's queues around each subset
            # step; the (default) AsyncScheduler keeps one-step-behind
            # bookkeeping ACROSS step() calls, which masking corrupts
            # (KeyError in _update_after_schedule) and which defers admits
            # into later — wrong-wave — steps. The synchronous scheduler
            # completes schedule->execute->update inside each step() call.
            kwargs["async_scheduling"] = False
        if reasoning_parser:
            # A grammar (structured outputs, a forced tool call) starts where the
            # model's reasoning ends: the engine finds that end with this parser.
            kwargs["reasoning_parser"] = reasoning_parser
        # The grammar backend, named: xgrammar, which the grammar warm-up
        # (warm_grammar_backend) already selects on every rank under `auto`.
        # Named, a schema only another backend compiles is refused as
        # unsupported when the request is validated, rather than by
        # grammar_init's one-backend-per-engine check.
        narrow()   # the image formats this engine opens (image_formats.py)
        self.llm = LLM(model=str(stage_dir), enforce_eager=True,
                       gpu_memory_utilization=gpu_memory_utilization,
                       max_model_len=max_model_len, dtype="bfloat16",
                       disable_log_stats=True,
                       structured_outputs_config={"backend": "xgrammar"},
                       # Stage 0 serves chat (stage_chat.py): no image links, no video.
                       # An empty domain list means any host to vLLM; this one can never
                       # match a host, as it holds a `/`.
                       allowed_media_domains=["links-disabled/use-data-urls"],
                       limit_mm_per_prompt={"video": 0},
                       **kwargs)
        compile_grammars_on_step_thread(self.llm)
        self._hooks = []

    def _tp_broadcast(self, template, received):
        """Share a transport-received tensor with the other TP ranks over
        vLLM's OWN TP-group communicator. Critical: NOT the default process
        group — issuing a collective on a second communicator that shares the
        forward pass's CUDA stream races vLLM's per-layer all-reduces and
        corrupts activations non-deterministically. `template` (a local
        tensor of the SAME shape/dtype/device the received data will take —
        the schedules are identical across the pipeline, so shapes match)
        gives every rank a buffer; rank 0 fills it, then all ranks broadcast
        on the TP group, which orders correctly against vLLM's collectives."""
        if self.tp == 1:
            return received
        from vllm.distributed.parallel_state import get_tp_group
        buf = template.clone()
        if self.rank == 0:
            buf.copy_(received.reshape(template.shape).to(template.device))
        get_tp_group().broadcast(buf, src=0)
        return buf

    def ctl_broadcast(self, frame: dict | None) -> dict:
        """Fan a serving ctl frame out to this stage's other TP ranks (rank 0
        passes the frame; peers pass None and receive it). Rides the TP
        group's CPU (gloo) communicator: no CUDA kernel spins while a peer
        is parked waiting between requests, and it cannot interleave with
        the forward pass's NCCL collectives."""
        if self.tp == 1:
            return frame
        import torch.distributed as dist
        from vllm.distributed.parallel_state import get_tp_group
        g = get_tp_group()
        return _ctl_wire(frame, self.rank == 0,
                         lambda t: dist.broadcast(t, src=g.ranks[0],
                                                  group=g.cpu_group))

    def connect(self, *, listen_port: int | None, next_addr: str | None,
                ring_addr: str | None = None,
                profile: "tp.LinkProfile | None" = None) -> None:
        # downstream side listens; upstream dials (one dial direction) —
        # accept AFTER dialing our own downstream so a chain boots tail-first
        if self.rank != 0:
            return          # transport is rank 0's job; ranks sync via bcast
        print("stage link auth: " + (
            "on (the run's link token)" if link_auth.link_token() else
            f"OFF ({link_auth.LINK_TOKEN_ENV} is unset: any peer that speaks the "
            "handshake can join)"), flush=True)
        me = self.info["stage"]
        if next_addr:
            host, port = next_addr.rsplit(":", 1)
            self.down = SyncLink()
            ack = self.down.dial_hello(host, int(port), "up", profile, stage=me)
            self.next_is_last = ack == "last"
        if self.is_first and self.down is not None and not self.next_is_last:
            # N >= 3: close the ring by dialing the LAST stage directly (its
            # existing listener; the hello names this connection's role).
            # Same dial-out direction as every other link, so NAT posture is
            # unchanged. Blocking on the hello-ack here guarantees the last
            # stage has classified the ring before any step runs.
            if not ring_addr:
                raise RuntimeError(
                    "a splice with 3+ stages needs --ring <last stage "
                    "host:listen_port> on stage 0: sampled tokens return "
                    "directly instead of relaying hop-by-hop upstream")
            rhost, rport = ring_addr.rsplit(":", 1)
            self.ring = SyncLink()
            self.ring.dial_hello(rhost, int(rport), "ring", profile, stage=me)

        def _on_ring(link, loop):
            self.ring = SyncLink.adopt(link, loop)

        if not self.is_first:
            self.up = SyncLink()
            # a 2-stage splice has no ring: its down/up pair is the ring
            self.up.listen_classify(listen_port,
                                    "last" if self.is_last else "mid",
                                    want_ring=self.is_last and me >= 2,
                                    on_ring=_on_ring, profile=profile, stage=me)

    def install_hooks(self) -> None:
        import torch
        mr = _model_runner(self.llm)
        layers = mr.model.model.layers
        device = next(mr.model.parameters()).device

        if not self.is_first:
            def inject(module, args, kwargs):
                # decoder layer forward(positions, hidden_states, residual):
                # keep LOCAL positions, replace hidden/residual with the
                # upstream stage's output for this exact scheduler step. The
                # local hidden_states (computed from the replicated embeds)
                # is the shape/dtype/device template for the TP broadcast.
                local_h = (args[1] if len(args) >= 2
                           else kwargs["hidden_states"])
                hr_tag = ("hr" if self.current_wave is None
                          else f"hr:{self.current_wave}")
                if self.tp == 1:
                    h_recv, r_recv = self.up.recv(hr_tag)
                    h = h_recv.to(device)
                    r = r_recv.to(device) if r_recv.numel() else None
                else:
                    got = self.up.recv(hr_tag) if self.rank == 0 else (None, None)
                    h = self._tp_broadcast(local_h, got[0])
                    # non-first stages always carry a real residual
                    r = self._tp_broadcast(local_h, got[1])
                sig = list(args)
                if len(sig) >= 2:
                    sig[1] = h
                    if len(sig) >= 3:
                        sig[2] = r
                    return tuple(sig), kwargs
                kwargs["hidden_states"] = h
                if "residual" in kwargs:
                    kwargs["residual"] = r
                return args, kwargs

            self._hooks.append(layers[0].register_forward_pre_hook(
                inject, with_kwargs=True))

        if not self.is_last:
            def ship(module, args, output):
                if self.rank != 0:      # activations replicated: rank 0 sends
                    return output
                h, r = output if isinstance(output, tuple) else (output, None)
                # Materialize to CPU HERE, in the forward thread — its current
                # stream is the one that produced h (incl. TP all-reduces).
                # The transport thread runs on a different stream; handing it
                # a CUDA tensor is a cross-stream race (the original source
                # of the TP-splice non-determinism: .cpu() there read
                # not-yet-materialized all-reduce output).
                h = h.detach().cpu()
                r = r.detach().cpu() if r is not None else None
                # ONE frame for both tensors: a frame pays the link latency
                # once, and hidden+residual always travel together
                self.down.send(
                    "hr" if self.current_wave is None
                    else f"hr:{self.current_wave}",
                    h, r if r is not None else torch.empty(0))
                return output

            self._hooks.append(layers[-1].register_forward_hook(ship))

        # This nightly's V1 sampler is a plain class (not nn.Module — no hook
        # API), and the model runner looks it up per call: intercept by
        # replacing the ATTRIBUTE with a delegating proxy.
        stage = self

        class _SamplerTap:
            def __init__(self, inner):
                self._inner = inner

            def __getattr__(self, name):
                return getattr(self._inner, name)

            def __call__(self, *a, **k):
                out = self._inner(*a, **k)
                wave = stage.current_wave
                if stage.is_last:
                    if stage.rank == 0:
                        toks = out.sampled_token_ids.detach().cpu()
                        tag = "tok" if wave is None else f"tok:{wave}"
                        # direct to stage 0 (ring); N == 2: up IS stage 0
                        (stage.ring or stage.up).send(tag, toks)
                elif wave is not None:
                    # Wave mode: token bookkeeping is deferred/dropped. The
                    # local sample is a placeholder — non-first stages discard
                    # their embeddings (inject overwrites hidden at layer 0),
                    # and stage 0 patches the true ring token into the
                    # runner's token cache before this wave's NEXT step, so
                    # nothing downstream of this step ever consumes it. Stops
                    # ride ctl aborts from stage 0 (every request runs
                    # ignore_eos; only stage 0 sees true tokens).
                    if stage.rank == 0 and stage.is_first:
                        # sampler-row -> request mapping for this step: the
                        # driver keys the arriving ring token frame to these.
                        # This runner's sampler is called (logits,
                        # input_batch) — row order IS the batch's req order.
                        ib = a[1] if len(a) >= 2 else k["input_batch"]
                        n = out.sampled_token_ids.shape[0]
                        stage.last_rows = list(ib.req_ids[:n])
                else:
                    real = out.sampled_token_ids
                    if stage.rank == 0:
                        if stage.is_first:
                            # one hop off the ring (N == 2: off the pair link)
                            src = stage.ring or stage.down
                            got_cpu = src.recv("tok")[0]
                        else:
                            # middles: the token arrives from UPSTREAM, queued
                            # right behind the hr frame this step consumed —
                            # already in flight, ordered, zero extra wait
                            got_cpu = stage.up.recv("tok")[0]
                        if not stage.next_is_last:
                            # forward for the next middle's bookkeeping; the
                            # frame pipelines ahead of our next hr on the same
                            # link, off the critical path. The stage BEFORE
                            # the last never forwards: the last stage samples
                            # the token itself.
                            stage.down.send("tok", got_cpu)
                        got = got_cpu.reshape(real.shape).to(real.device)
                    else:
                        got = None
                    got = stage._tp_broadcast(real, got)
                    real.copy_(got)
                if stage.is_first:
                    # control-plane progress convention (the supervisor parses
                    # "step: N" for readiness/progress). Emitted for the first
                    # few steps, then throttled: one line per decode step
                    # buried the island's own logs in a long session.
                    stage.steps += 1
                    if (stage.steps <= _STEP_LOG_EVERY
                            or stage.steps % _STEP_LOG_EVERY == 0):
                        print(f"step: {stage.steps}", flush=True)
                return out

        self._orig_sampler = mr.sampler
        self._mr = mr
        mr.sampler = _SamplerTap(mr.sampler)

    def generate(self, prompts: list[str], max_tokens: int,
                 seed: int = 0) -> list[str]:
        from vllm import SamplingParams
        sp = SamplingParams(max_tokens=max_tokens, temperature=0.0, seed=seed)
        outs = self.llm.generate(prompts, sp)
        return [o.outputs[0].text for o in outs]

    def close(self) -> None:
        for h in self._hooks:
            h.remove()
        if getattr(self, "_orig_sampler", None) is not None:
            self._mr.sampler = self._orig_sampler
        for link in (self.up, self.down, self.ring):
            if link is not None:
                link.close()


def ensure_shard(staging: Path, stage: int, source_model: str,
                 stage_memories: list[float]) -> Path:
    """Idempotent local sharding for colocated splice islands: whichever
    stage process arrives first shards the source checkpoint into `staging`
    (file-locked); the rest wait for the manifest. Remote islands would
    fetch their pre-sharded stage dir via serve/weights.py instead."""
    import fcntl
    import time as _time

    from .sharder import shard_checkpoint

    staging.mkdir(parents=True, exist_ok=True)
    manifest = staging / "pipeline.json"
    lock = staging / ".shard.lock"
    # Shards are cached under a name-keyed dir, so a resubmission with a
    # DIFFERENT model/stage count/shape would silently serve the previous
    # run's weights. Fingerprint what the shards were built from and reshard
    # when it changes.
    fingerprint = json.dumps({"model": source_model,
                              "memories": stage_memories}, sort_keys=True)
    fp_path = staging / ".shard.fingerprint"
    with open(lock, "w") as lf:
        try:
            fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
            stale = (manifest.exists()
                     and (not fp_path.exists()
                          or fp_path.read_text() != fingerprint))
            if stale:
                import shutil as _sh
                print(f"resharding {staging}: shards were built from a "
                      "different model/shape", flush=True)
                for child in staging.iterdir():
                    if child.name not in (".shard.lock",):
                        _sh.rmtree(child, ignore_errors=True) if child.is_dir() \
                            else child.unlink(missing_ok=True)
            if not manifest.exists():
                from huggingface_hub import snapshot_download
                src = snapshot_download(source_model)
                shard_checkpoint(Path(src), staging, stage_memories,
                                 engine_mode=True)
                fp_path.write_text(fingerprint)
        except BlockingIOError:
            pass
    deadline = _time.time() + 1800
    while not manifest.exists():
        if _time.time() > deadline:
            raise TimeoutError(f"sharding never completed in {staging}")
        _time.sleep(2)
    return staging / f"stage{stage}"


def reload_stage_weights(model_runner, stage_dir: Path) -> int:
    """Hot-swap this stage's weights in place from a (freshly fetched,
    sha256-verified) engine-mode shard — the RL splice variant's core
    mechanic: each stage swaps ONLY its own layer range, between lockstep
    steps, so the pipeline serves new weights without a restart. Uses
    vLLM's own load_weights (HF-name mapping incl. fused params)."""
    from safetensors.torch import load_file

    tensors = load_file(str(Path(stage_dir) / "model.safetensors"))
    loaded = model_runner.model.load_weights(iter(tensors.items()))
    return len(loaded) if loaded is not None else len(tensors)


def _ctl_encode(obj) -> "object":
    import torch
    return torch.frombuffer(bytearray(json.dumps(obj).encode()),
                            dtype=torch.uint8).clone()


def _ctl_decode(tensor) -> dict:
    return json.loads(bytes(tensor.tolist()).decode())


def _ctl_wire(frame: dict | None, is_src: bool, bcast) -> dict:
    """Length-prefixed ctl-frame broadcast over a tensor-broadcast callable
    (torch.distributed.broadcast bound to a group: in-place fill on
    receivers). Pure wire logic — unit-testable without a process group."""
    import torch
    if is_src:
        payload = _ctl_encode(frame)
        bcast(torch.tensor([payload.numel()], dtype=torch.int64))
        bcast(payload)
        return frame
    n = torch.zeros(1, dtype=torch.int64)
    bcast(n)
    payload = torch.zeros(int(n.item()), dtype=torch.uint8)
    bcast(payload)
    return _ctl_decode(payload)


def _params_from(admit: dict, *, ignore_eos: bool = False):
    """Every stage's sampling params for an admitted request: greedy, so the
    splice stays deterministic, with the request's grammar (structured outputs,
    a forced tool call) and detokenization. Identical on every stage: the
    schedulers must decide identically, and a grammar only ever constrains the
    last stage's real sample (elsewhere it shapes placeholders nobody reads)."""
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind, StructuredOutputsParams
    grammar = admit.get("structured_outputs")
    return SamplingParams(
        max_tokens=admit["max_tokens"], temperature=0.0, seed=0,
        ignore_eos=ignore_eos,
        skip_special_tokens=admit.get("skip_special_tokens", True),
        structured_outputs=StructuredOutputsParams(**grammar) if grammar else None,
        # each step's new text and tokens only: stage 0 streams them as they come
        output_kind=RequestOutputKind.DELTA)


def compile_grammars_on_step_thread(llm) -> None:
    """Make `llm`'s engine compile grammars on its step thread. Compiled in the
    background, a request would wait for its grammar a different number of steps
    on each stage, and the stages' schedulers, which must decide identically,
    would diverge (vLLM compiles synchronously for its own external_launcher
    ranks for the same reason). A vLLM without the switch fails the stage at
    boot rather than corrupting answers."""
    manager = _scheduler(llm).structured_output_manager
    if not hasattr(manager, "_use_async_grammar_compilation"):
        raise RuntimeError(
            "this vLLM cannot compile grammars synchronously (its structured-output "
            "manager has no _use_async_grammar_compilation): a splice's stages "
            "would diverge; run the vLLM this engine is built against")
    manager._use_async_grammar_compilation = False


# The scheduler's waiting queues, every one of which a wave step masks.
WAITING_QUEUES = ("waiting", "kv_holding_waiting", "async_kv_waiting")


def require_waiting_queues(sched) -> None:
    """Refuse a scheduler without every queue in WAITING_QUEUES. A vLLM that
    renamed or moved one would leave its requests unmasked, and a wave's step
    would schedule other waves' requests: wave mode fails the stage at boot
    rather than corrupting answers."""
    missing = [name for name in WAITING_QUEUES if not hasattr(sched, name)]
    if missing:
        raise RuntimeError(
            f"this vLLM's scheduler has no {', '.join(missing)}: a wave step masks "
            f"other waves' requests in {', '.join(WAITING_QUEUES)}; run the vLLM "
            "this engine is built against, or serve without --waves")


def _scheduler(llm):
    """The verified V1 in-process access chain to the Scheduler (the wave
    driver masks its running queue around each subset step)."""
    ec = llm.llm_engine.engine_core
    inner = getattr(ec, "engine_core", ec)
    return inner.scheduler


# idle serving cadence: stage 0 emits a no-op ctl frame this often so
# follower stages' transport recvs and TP peers' gloo broadcasts never sit
# unfed long enough to trip a communicator timeout
_HEARTBEAT_S = 10.0


class SpliceServer:
    """Streaming/serving splice (serving lockstep).

    Every stage runs the SAME manual engine loop; per iteration stage 0
    decides which new requests join and broadcasts a control frame down the
    chain: {"admits": [(id, prompt, max_tokens)...], "step": bool}. Each
    stage relays the frame, add_request()s the SAME ids/prompts/params in
    the SAME order, then step()s — so every V1 scheduler makes identical
    decisions with REAL continuous batching (requests join mid-flight).
    The existing forward hooks move hidden states / tokens during step().
    Stage 0 additionally runs an OpenAI-compatible HTTP server (chat through
    vLLM's own chat serving: tools, structured outputs, reasoning); greedy-only
    (temperature forced to 0) so the splice stays deterministic."""

    def __init__(self, stage: EngineStage, http_port: int | None, *,
                 http_host: str = "0.0.0.0",
                 admin_token: str = "", api_key: str = "",
                 model_name: str = "cross-site-pipeline", waves: int = 0):
        import queue as _q
        self.stage = stage
        self.eng = stage.llm.llm_engine
        self.http_port = http_port
        # 127.0.0.1 behind a co-located gateway (panoengine.serve.gateway runs this
        # stage as its child): then only that gateway can reach /v1/* at all.
        self.http_host = http_host
        # waves >= 1: interleaved mode — requests are partitioned into
        # `waves` groups; each group steps independently so a stage computes
        # wave j while wave i's frames are on the wire, instead of the whole
        # pipeline idling through every ring traversal. 0 = legacy lockstep.
        self.waves = waves
        if waves:
            require_waiting_queues(_scheduler(stage.llm))
        self.wave_of: dict[str, int] = {}       # rid -> wave (every stage)
        self._aborts_by_wave: dict[int, list[str]] = {}
        self.inbox: "_q.Queue" = _q.Queue()      # admits (see submit)
        self.results: dict[str, "_q.Queue"] = {}
        self.seq = 0
        self.admin_token = admin_token
        # The gateway's upstream key: /v1/* on stage 0's public port answers
        # only the gateway in front of it (see gateway.upstream_key_middleware).
        self.api_key = api_key
        # What /v1/models advertises and responses echo. Clients (chat UIs)
        # show this in their model picker, so it must be the REAL repo id —
        # the pipeline is an implementation detail of how it is served.
        self.model_name = model_name
        # Stage 0 compiles a request's grammar here first, off the step thread
        # (check_grammar); two at a time.
        self._grammar_pool = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="grammar-check")
        self._clock = time.monotonic
        self._slow_grammars: OrderedDict[bytes, float] = OrderedDict()   # digest -> s
        # rids whose client vanished: dropped from every stage's engine on
        # the next frame (an abandoned request would otherwise decode to
        # max_tokens in lockstep, pinning the whole pipeline)
        self._aborts: list[str] = []
        self._pending_reload: str | None = None
        # _pending_reload crosses threads: the aiohttp thread schedules a
        # reload, the lockstep thread claims it. Without the lock a reload
        # posted between frame construction and the clear was dropped after
        # the API had already answered "scheduled".
        self._reload_lock = threading.Lock()

    def _drain_aborts(self) -> list[str]:
        with self._reload_lock:
            pending, self._aborts = self._aborts, []
        return pending

    def abort(self, rid: str) -> None:
        with self._reload_lock:
            self._aborts.append(rid)
        q = self.results.pop(rid, None)
        if q is not None:
            # wakes a reader blocked on the queue (an executor thread otherwise
            # waits on it forever)
            q.put(("", [], "abort"))

    def _claim_reload(self) -> str | None:
        with self._reload_lock:
            pending, self._pending_reload = self._pending_reload, None
        return pending

    def _do_reload(self, manifest_url: str) -> None:
        import shutil as _sh
        import tempfile as _tf

        from .weights import fetch_stage
        # Fetch into a temp dir and ALWAYS remove it: a stage shard is
        # multi-GB and an RL run reloads on every weight push, so leaking
        # one per reload fills the disk within a handful of swaps.
        dest = Path(_tf.mkdtemp(prefix="stage-reload-"))
        try:
            fetch_stage(manifest_url, self.stage.info["stage"], dest)
            n = reload_stage_weights(_model_runner(self.stage.llm), dest)
        finally:
            _sh.rmtree(dest, ignore_errors=True)
        print(f"hot-swapped stage weights ({n} tensors) from "
              f"{manifest_url}", flush=True)

    # ------------------------- stage 0: HTTP ------------------------- #

    def _start_http(self, *, tool_parser: str = "",
                    reasoning_parser: str = "") -> None:
        """Stage 0's OpenAI-compatible server: chat through vLLM's own chat
        serving (panoengine.serve.stage_chat: the chat template with tools,
        tool_choice, the tool-call and reasoning parsers, streaming, usage),
        the model list, and the weight hot-swap."""
        from aiohttp import web

        from panoengine.serve.gateway import upstream_key_middleware
        from panoengine.serve.stage_chat import chat_handler

        server = self

        async def reload_weights(request):
            # Replacing the served model is privileged: gate it on the
            # launch's admin token. Stage 0's port is public unless --serve-host
            # binds it to loopback (behind a co-located gateway, which replaces
            # every client bearer with its upstream key, so reloads can't come
            # through it).
            auth = request.headers.get("Authorization", "")
            if (not server.admin_token
                    or auth != f"Bearer {server.admin_token}"):
                return web.json_response({"error": "admin token required"},
                                         status=401)
            body = await request.json()
            url = body.get("manifest_url")
            if not isinstance(url, str) or not url:
                return web.json_response({"error": "manifest_url required"},
                                         status=400)
            with server._reload_lock:
                server._pending_reload = url
            return web.json_response({"status": "reload scheduled at next "
                                                "step barrier"})

        async def models(request):
            return web.json_response({"object": "list", "data": [
                {"id": server.model_name, "object": "model",
                 "owned_by": "panofabric",
                 # how it is served, for anything that wants the detail
                 "panofabric_serving": "spliced pipeline"}]})

        chat = chat_handler(self, tool_parser=tool_parser,
                            reasoning_parser=reasoning_parser)
        app = web.Application(middlewares=[upstream_key_middleware(server.api_key)])
        app.add_routes([web.post("/v1/chat/completions", chat),
                        web.post("/admin/reload", reload_weights),
                        web.get("/v1/models", models),
                        web.get("/health", lambda r: web.Response(text="ok"))])
        self._serve_in_background(app)

    def submit(self, admit: dict) -> tuple[str, "queue.Queue"]:
        """Stage 0: queue a request (`admit` without its id: token_ids,
        max_tokens, and the optional grammar and reasoning fields _admit reads)
        for the driver loop; returns its id and result queue. Refuses here,
        with ValueError, what an engine would refuse: an admitted request
        reaches every stage before any engine sees it, so a request vLLM
        rejects would take down the whole pipeline."""
        import queue

        rid = f"r{self.seq}"
        self.seq += 1
        admit = {**admit, "rid": rid}
        self.eng.input_processor.process_inputs(
            rid, {"prompt_token_ids": admit["token_ids"]}, _params_from(admit),
            supported_tasks=self.eng.get_supported_tasks())
        out_q: queue.Queue = queue.Queue()
        self.results[rid] = out_q
        self.inbox.put(admit)
        return rid, out_q

    async def check_grammar(self, admit: dict) -> None:
        """Stage 0: compile the grammar of `admit` (a request for submit) off the
        step thread, which also warms this stage's grammar cache. Raises
        ValueError when it does not compile, or took longer than
        GRAMMAR_BUDGET_S (see there)."""
        grammar = admit.get("structured_outputs")
        if not grammar:
            return
        key = hashlib.sha256(json.dumps(grammar, sort_keys=True).encode()).digest()
        took = self._slow_grammars.get(key)
        if took is None:
            loop = asyncio.get_running_loop()
            took = await loop.run_in_executor(self._grammar_pool, self._timed_compile, admit)
        if took > GRAMMAR_BUDGET_S:
            self._slow_grammars[key] = took
            self._slow_grammars.move_to_end(key)
            while len(self._slow_grammars) > _SLOW_GRAMMARS_KEPT:
                self._slow_grammars.popitem(last=False)
            raise ValueError(
                f"this request's schema (its response_format, or the tools a forced "
                f"tool call chooses from) takes {took * 1000:.0f} ms to compile, and a "
                f"spliced pipeline allows {GRAMMAR_BUDGET_S * 1000:.0f} ms: every "
                "stage compiles it while the requests in flight wait. Send a "
                "simpler schema or fewer tools")

    def warm_grammar_backend(self) -> None:
        """Build this stage's grammar backend now, with a trivial schema. Building
        it reads the whole vocabulary (a few hundred ms): left to the first request
        with a grammar, that time would count against that request's compile budget
        on stage 0 and stall the requests in flight on every stage."""
        self._compile_grammar({"token_ids": [0], "max_tokens": 1,
                               "structured_outputs": {"json": {"type": "object"}}})

    def _timed_compile(self, admit: dict) -> float:
        start = self._clock()
        self._compile_grammar(admit)
        return self._clock() - start

    def _compile_grammar(self, admit: dict) -> None:
        """Compile `admit`'s grammar with this stage's own structured-output
        manager, as its step thread would (which then finds it cached). Raises
        ValueError when it does not compile."""
        from types import SimpleNamespace

        from vllm.v1.structured_output.request import StructuredOutputRequest

        req = self.eng.input_processor.process_inputs(
            "grammar-check", {"prompt_token_ids": admit["token_ids"]},
            _params_from(admit), supported_tasks=self.eng.get_supported_tasks())
        params = req.sampling_params
        probe = SimpleNamespace(
            request_id="grammar-check", sampling_params=params,
            structured_output_request=StructuredOutputRequest.from_sampling_params(params))
        _scheduler(self.stage.llm).structured_output_manager.grammar_init(probe)
        grammar = probe.structured_output_request.grammar
        if isinstance(grammar, Exception):
            raise ValueError(f"the request's grammar does not compile: {grammar}") from grammar

    async def stream_results(self, rid: str, out_q, client_gone=None):
        """Stage 0: request `rid`'s result-queue items as the driver loop puts
        them, the last one carrying a finish reason. Stops early once
        `client_gone()` says nobody is listening any more; a request whose
        reader stops before its end (that, a close, a cancel) is aborted on
        every stage, which would otherwise decode it to max_tokens."""
        loop = asyncio.get_running_loop()
        finished = False
        try:
            while not finished:
                item = await loop.run_in_executor(None, out_q.get)
                finished = item[2] is not None
                yield item
                if not finished and client_gone is not None and client_gone():
                    return
        finally:
            if not finished:
                self.abort(rid)

    def _serve_in_background(self, app):
        """Serve `app` on http_host:http_port from a daemon thread's event loop;
        return its runner once the site is bound."""
        from aiohttp import web

        loop = asyncio.new_event_loop()
        bound = threading.Event()
        box: dict = {}

        def _serve():
            asyncio.set_event_loop(loop)
            try:
                runner = web.AppRunner(app)
                loop.run_until_complete(runner.setup())
                site = web.TCPSite(runner, self.http_host, self.http_port)
                loop.run_until_complete(site.start())
                box["runner"] = runner
            except Exception as exc:  # noqa: BLE001 - any setup error is raised below as the cause
                box["error"] = exc    # e.g. the port is taken
            finally:
                bound.set()
            if "runner" in box:
                loop.run_forever()

        threading.Thread(target=_serve, daemon=True).start()
        bound.wait(timeout=60)
        if "runner" not in box:
            raise RuntimeError(
                f"stage 0 could not serve on {self.http_host}:{self.http_port}"
            ) from box.get("error")
        return box["runner"]

    def _admit(self, admits: list[dict], *, ignore_eos: bool = False) -> None:
        for a in admits:
            params = _params_from(a, ignore_eos=ignore_eos)
            req = self.eng.input_processor.process_inputs(
                a["rid"], {"prompt_token_ids": a["token_ids"]},
                params, supported_tasks=self.eng.get_supported_tasks())
            # What vLLM's server hands its engine with a chat request: whether the
            # prompt already ended the model's reasoning, and the template kwargs
            # (thinking on or off), so a grammar starts after the reasoning.
            req.reasoning_ended = a.get("reasoning_ended")
            req.reasoning_parser_kwargs = a.get("reasoning_parser_kwargs")
            self.eng.add_request(a["rid"], req, params)

    def _abort(self, rids: list[str]) -> None:
        """Drop requests from THIS stage's engine (called on every stage from
        the same ctl frame, so the schedulers stay identical). vLLM takes the
        ids as a list and skips any it no longer holds."""
        if rids:
            self.eng.abort_request(list(rids))

    def _emit(self, frame: dict) -> None:
        """Send a ctl frame down the transport ring AND fan it out to this
        stage's TP peer ranks (each a no-op when absent)."""
        if self.stage.down is not None:
            self.stage.down.send("ctl", _ctl_encode(frame))
        self.stage.ctl_broadcast(frame)

    def _broadcast_step(self, admits: list[dict]) -> list:
        frame = {"admits": admits, "step": True,
                 "aborts": self._drain_aborts(),
                 "reload": self._claim_reload()}
        self._emit(frame)
        if frame["reload"]:
            self._do_reload(frame["reload"])
        self._abort(frame["aborts"])
        self._admit(admits)
        outs = self.eng.step()
        return outs

    def _fail_requests(self, rids: list[str]) -> None:
        """Hand a step's error (printed by the caller) back to the waiting HTTP
        handlers instead of leaving them blocked on their result queues forever.
        Result-queue items are (text delta, token ids delta, finish reason: None
        until the last item)."""
        for rid in rids:
            q = self.results.pop(rid, None)
            if q is not None:
                q.put(("", [], "error"))

    def _heartbeat(self) -> None:
        """No-op ctl frame emitted while idle: keeps follower/peer recvs
        inside their (gloo / socket) timeouts, and lets a hot-swap scheduled
        during an idle stretch propagate without waiting for a request."""
        frame = {"admits": [], "step": False,
                 "aborts": self._drain_aborts(),
                 "reload": self._claim_reload()}
        self._emit(frame)
        # apply the broadcast aborts to THIS stage's engine too — followers
        # abort on the frame, and an asymmetric abort desyncs the schedulers
        self._abort(frame["aborts"])
        for rid in frame["aborts"]:
            self.wave_of.pop(rid, None)
        if frame["reload"]:
            self._do_reload(frame["reload"])

    # ------------------------- driver loops -------------------------- #

    def run_first(self) -> None:
        import queue as _q
        while True:
            admits = []
            # block while idle so the chain sleeps between requests, waking
            # every _HEARTBEAT_S to emit a no-op frame down the ring
            if not self.eng.has_unfinished_requests():
                try:
                    admits.append(self.inbox.get(timeout=_HEARTBEAT_S))
                except _q.Empty:
                    self._heartbeat()
                    continue
            while not self.inbox.empty():
                try:
                    admits.append(self.inbox.get_nowait())
                except _q.Empty:
                    break
            try:
                outs = self._broadcast_step(admits)
            except Exception as exc:      # noqa: BLE001 - never kill the ring
                # The frame is already broadcast, so every stage is in the
                # same state; report to the clients and keep serving rather
                # than taking the whole pipeline down.
                print(f"step failed: {exc!r}", flush=True)
                self._fail_requests([a["rid"] for a in admits])
                continue
            for out in outs:   # each step's new text and tokens (output deltas)
                done = out.outputs[0]
                q = self.results.get(out.request_id)
                if q is not None:
                    q.put((done.text, list(done.token_ids),
                           done.finish_reason if out.finished else None))
                if out.finished:
                    self.results.pop(out.request_id, None)

    def run_follower(self) -> None:
        while True:
            frame = _ctl_decode(self.stage.up.recv("ctl")[0])
            if self.stage.down is not None:
                self.stage.down.send("ctl", _ctl_encode(frame))
            self.stage.ctl_broadcast(frame)     # local TP peers, if any
            if frame.get("reload"):
                self._do_reload(frame["reload"])
            self._abort(frame.get("aborts") or [])
            self._admit(frame["admits"])
            if frame["step"]:
                self.eng.step()

    # --------------------- wave-interleaved drivers -------------------- #
    #
    # Same lockstep contract per wave (identical admits/steps on every
    # stage), but `waves` independent request groups rotate through each
    # stage's engine: while wave i's hidden states / token ride the WAN,
    # the stage steps wave j. Per-sequence latency stays ring-bound;
    # aggregate scales toward xwaves. Correctness rests on two facts:
    # non-first stages DISCARD local embeddings (inject overwrites hidden
    # at layer 0), so their placeholder token bookkeeping feeds nothing;
    # and stage 0 patches each true ring token into its runner's CPU token
    # cache before that wave's next step embeds it.

    def _step_wave(self, wave: int | None) -> list:
        """One engine step restricted to `wave`'s requests: other waves'
        running requests are stashed off the scheduler's queue around the
        step (their KV blocks stay allocated; V1 schedules from
        self.running each step, so masking it is sufficient)."""
        if wave is None:
            return self.eng.step()
        sched = self._sched
        mine, others = [], []
        for r in sched.running:
            # the engine mints an INTERNAL id "{external}-{8 hex}" per
            # request (v1 input_processor); our maps key by the external id
            ext = (getattr(r, "external_req_id", None)
                   or r.request_id.rsplit("-", 1)[0])
            (mine if self.wave_of.get(ext) == wave else others).append(r)
        # the waiting queues must be masked too: the scheduler may defer an
        # admit past its own wave's step (budget, prefill throttling), and the
        # NEXT wave's schedule() would otherwise pull it into the wrong wave.
        # Every one of them (WAITING_QUEUES); a scheduler without one fails the
        # stage at boot (require_waiting_queues).
        stashed = [(q, self._stash_other_waves(q, wave))
                   for q in (getattr(sched, name) for name in WAITING_QUEUES)]
        sched.running = mine
        self.stage.current_wave = wave
        try:
            return self.eng.step()
        finally:
            sched.running.extend(others)
            for q, theirs in stashed:
                for r in theirs:
                    q.add_request(r)
            self.stage.current_wave = None

    def _stash_other_waves(self, queue, wave: int) -> list:
        """Take every request not of `wave` out of a scheduler queue, keeping the
        rest in order; returns those taken."""
        kept, stashed = [], []
        while queue:
            r = queue.pop_request()
            ext = (getattr(r, "external_req_id", None)
                   or r.request_id.rsplit("-", 1)[0])
            (kept if self.wave_of.get(ext) == wave else stashed).append(r)
        for r in kept:
            queue.add_request(r)
        return stashed

    def _stop_token_ids(self) -> set[int]:
        """Every token id that ends a request, as the engines' own stop check
        counts them (and a grammar's end allows): the tokenizer's EOS and the
        generation config's (a model may end its turn on either)."""
        from vllm import SamplingParams
        probe = self.eng.input_processor.process_inputs(
            "stop-ids", {"prompt_token_ids": [0]}, SamplingParams(max_tokens=1),
            supported_tasks=self.eng.get_supported_tasks())
        return set(probe.sampling_params.all_stop_token_ids)

    def _patch_next_input(self, rid: str, tok: int) -> None:
        """Overwrite the placeholder the runner booked for `rid`'s last
        sampled token with the TRUE ring token, before the wave's next step
        gathers it into input_ids (V1 builds inputs from the CPU token
        cache each step, so patching here is sufficient and race-free —
        the wave cannot step again until this ran)."""
        rs = self.stage._mr.req_states
        row = rs.req_id_to_index.get(rid)
        if row is None:      # finished/aborted between steps
            return
        # This runner builds decode input ids from last_sampled_tokens (see
        # vllm/v1/worker/gpu/input_batch.py's prepare kernel), so overwriting
        # the placeholder here is patching exactly what the wave's next step
        # embeds. all_token_ids keeps the placeholder — irrelevant for greedy
        # serving (it feeds penalties/prompt-logprobs, which the splice
        # forces off), noted in case those ever get enabled.
        rs.last_sampled_tokens[row, 0] = tok

    def run_first_waves(self) -> None:
        import queue as _q

        from transformers import AutoTokenizer

        G = self.waves
        stage = self.stage
        self._sched = _scheduler(stage.llm)
        tok = AutoTokenizer.from_pretrained(stage.stage_dir)
        stop_ids = self._stop_token_ids()
        ring = stage.ring or stage.down

        row_q = {w: _q.Queue() for w in range(G)}   # per step: rid row order
        tok_q = {w: _q.Queue() for w in range(G)}   # arrived token tensors
        outstanding = [False] * G     # wave has a step in flight on the ring
        live: list[set] = [set() for _ in range(G)]
        true_ids: dict[str, list[int]] = {}
        prev_text: dict[str, str] = {}
        max_toks: dict[str, int] = {}
        skip_special: dict[str, bool] = {}   # how each request's text decodes

        def reader() -> None:
            while True:
                tag, tensors = ring.recv_any()
                tok_q[int(tag.split(":", 1)[1])].put(tensors[0])

        threading.Thread(target=reader, daemon=True).start()

        def forget(rid: str) -> None:
            """Drop stage 0's bookkeeping for a request that left its wave
            (finished, aborted, failed); its wave mapping (wave_of) is the
            caller's to drop, when every engine has dropped the request too."""
            wv = self.wave_of.get(rid)
            if wv is not None:
                live[wv].discard(rid)
            for m in (true_ids, prev_text, max_toks, skip_special):
                m.pop(rid, None)

        def absorb(w: int) -> None:
            """Wave w's ring token arrived: patch runners' view, stream true
            text, decide stops. Runs on the driver thread only."""
            toks = tok_q[w].get()
            if row_q[w].empty():
                # the matching step failed after the last stage had already
                # sampled (its frame still arrives): drop it, free the wave
                outstanding[w] = False
                return
            rids = row_q[w].get_nowait()
            for irid, t in zip(rids, toks.flatten().tolist()):
                # row rids are the runner's INTERNAL ids ("{external}-{8hex}",
                # v1 input_processor); our bookkeeping keys by external
                rid = irid.rsplit("-", 1)[0]
                if rid not in live[w]:
                    continue                      # aborted mid-flight
                true_ids[rid].append(t)
                self._patch_next_input(irid, t)
                eos = t in stop_ids
                # length-finish is decided HERE, not from engine outputs:
                # this runner reports request completion asynchronously (a
                # step late), and there is no ring token after the last step
                # to flush a late finish against
                length_done = len(true_ids[rid]) >= max_toks[rid]
                finished = eos or length_done
                delta = ""
                if not eos:   # a stop token's text is no part of the answer (as
                    #           vLLM's own detokenizer leaves it out)
                    text = tok.decode(true_ids[rid],
                                      skip_special_tokens=skip_special[rid])
                    if not length_done:
                        # a character split across tokens decodes as U+FFFD
                        # until its last byte arrives: hold it back until then
                        text = text.rstrip("\ufffd")
                    delta = text[len(prev_text[rid]):]
                    prev_text[rid] = text
                q = self.results.get(rid)
                if q is not None:   # every token: parsers read the ids too
                    q.put((delta, [t], ("stop" if eos else "length")
                           if finished else None))
                if eos and not length_done:
                    # every stage runs ignore_eos: ONLY this loop sees true
                    # tokens, so the stop is ours to call — as a synchronized
                    # ctl abort on the request's own wave (the engines would
                    # otherwise decode to max_tokens)
                    self._aborts_by_wave.setdefault(w, []).append(rid)
                if finished:
                    forget(rid)
                    self.results.pop(rid, None)
                    if length_done:
                        # engines self-finished this request in the same
                        # step everywhere — safe to forget its wave now
                        self.wave_of.pop(rid, None)
                    # EOS-only stop: the request keeps RUNNING on every
                    # engine (ignore_eos) until its abort frame lands, so
                    # the wave mapping must survive until that emission —
                    # dropping it now would misclassify the request out of
                    # its wave's steps and diverge stage 0 from followers
                    # (the abort-emission path pops it)
            outstanding[w] = False

        next_wave = 0
        while True:
            moved = False
            for w in range(G):
                while not tok_q[w].empty():
                    absorb(w)
                    moved = True
            # client-side aborts (HTTP disconnects) land in self._aborts
            # without a wave; route them, and the request leaves its wave now
            # (a ring token still in flight for it is dropped by absorb)
            for rid in self._drain_aborts():
                wv = self.wave_of.get(rid)
                if wv is not None:
                    forget(rid)
                    self._aborts_by_wave.setdefault(wv, []).append(rid)
            # step the next eligible wave
            stepped = False
            for k in range(G):
                w = (next_wave + k) % G
                if outstanding[w]:
                    continue
                admits = []
                if not self.inbox.empty() and len(live[w]) == min(
                        len(live[v]) for v in range(G)):
                    # new requests join the emptiest eligible wave
                    while not self.inbox.empty():
                        try:
                            admits.append(self.inbox.get_nowait())
                        except _q.Empty:
                            break
                aborts = self._aborts_by_wave.pop(w, [])
                if not admits and not live[w] and not aborts:
                    continue
                frame = {"admits": admits, "step": True, "aborts": aborts,
                         "reload": self._claim_reload(), "wave": w}
                self._emit(frame)
                if frame["reload"]:
                    self._do_reload(frame["reload"])
                self._abort(aborts)
                for rid in aborts:
                    self.wave_of.pop(rid, None)   # now out of every engine
                for a in admits:
                    rid = a["rid"]
                    self.wave_of[rid] = w
                    live[w].add(rid)
                    true_ids[rid] = []
                    prev_text[rid] = ""
                    max_toks[rid] = a["max_tokens"]
                    skip_special[rid] = a.get("skip_special_tokens", True)
                # ignore_eos everywhere: stage 0's own engine books
                # placeholder samples too, and a placeholder that happens to
                # be the EOS id must not end the request
                self._admit(admits, ignore_eos=True)
                stage.last_rows = None
                try:
                    outs = self._step_wave(w)
                except Exception as exc:  # noqa: BLE001 - never kill the ring
                    import traceback
                    traceback.print_exc()
                    print(f"step failed: {exc!r}", flush=True)
                    self._fail_requests([a["rid"] for a in admits])
                    for a in admits:
                        live[w].discard(a["rid"])
                    continue
                if stage.last_rows:
                    # sampler rows for this step, captured by the tap in
                    # batch order — the mapping key for the ring token frame.
                    # An abort-only step samples nothing: no frame will come,
                    # so the wave must NOT be marked in flight (deadlock).
                    row_q[w].put(list(stage.last_rows))
                    outstanding[w] = True
                # finish/streaming ride the ring tokens, not engine outputs
                # (which lag a step on this runner and carry placeholder text
                # anyway), except a request the engines failed: one whose
                # grammar did not compile ends on every stage at once, and no
                # ring token will ever come for it
                for out in outs:
                    if out.finished and out.outputs[0].finish_reason == "error":
                        forget(out.request_id)   # from its own wave
                        self.wave_of.pop(out.request_id, None)
                        self._fail_requests([out.request_id])
                next_wave = (w + 1) % G
                stepped = True
                break
            if not (moved or stepped):
                # idle or every wave in flight: wait briefly for a token
                # frame or a new request; heartbeat keeps peers' recvs fed
                try:
                    a = self.inbox.get(timeout=0.002 if any(
                        outstanding) else _HEARTBEAT_S)
                    self.inbox.put(a)     # re-queue; admitted next pass
                except _q.Empty:
                    if not any(outstanding):
                        self._heartbeat()

    def run_follower_waves(self) -> None:
        self._sched = _scheduler(self.stage.llm)
        try:
            while True:
                frame = _ctl_decode(self.stage.up.recv("ctl")[0])
                if self.stage.down is not None:
                    self.stage.down.send("ctl", _ctl_encode(frame))
                self.stage.ctl_broadcast(frame)     # local TP peers, if any
                if frame.get("reload"):
                    self._do_reload(frame["reload"])
                w = frame.get("wave")
                for a in frame["admits"]:
                    self.wave_of[a["rid"]] = w
                aborts = frame.get("aborts") or []
                self._abort(aborts)
                for rid in aborts:
                    self.wave_of.pop(rid, None)
                self._admit(frame["admits"], ignore_eos=True)
                if frame["step"]:
                    self._step_wave(w)
        except BaseException:
            # a dead follower silently stalls the whole chain: make the
            # cause unmissable in the island log before dying
            print("FOLLOWER DRIVER DIED — pipeline will stall", flush=True)
            raise

    def run_tp_peer(self) -> None:
        """Non-zero TP ranks of ANY stage. No transport, no HTTP — each ctl
        frame arrives from the stage's rank 0 over the TP cpu group; the
        rank mirrors the admit/step decisions so its engine participates in
        the stage's collectives (and the splice hooks) in lockstep."""
        if self.waves:
            self._sched = _scheduler(self.stage.llm)
        while True:
            frame = self.stage.ctl_broadcast(None)
            if frame.get("reload"):
                self._do_reload(frame["reload"])
            w = frame.get("wave")
            for a in frame["admits"]:
                self.wave_of[a["rid"]] = w
            self._abort(frame.get("aborts") or [])
            self._admit(frame["admits"], ignore_eos=self.waves > 0)
            if frame["step"]:
                self._step_wave(w) if self.waves else self.eng.step()


def splice_server(stage: EngineStage, args: argparse.Namespace) -> SpliceServer:
    """A serving splice's per-stage server, from the command line (secrets from the
    env: argv is visible in `ps`)."""
    return SpliceServer(stage, args.serve_port,
                        http_host=args.serve_host,
                        admin_token=os.environ.get("PANOFABRIC_RELOAD_ADMIN_TOKEN",
                                                   args.admin_token),
                        api_key=os.environ.get("VLLM_API_KEY", ""),
                        model_name=(args.served_model_name or args.ensure_from
                                    or "cross-site-pipeline"),
                        waves=args.waves)


def build_parser() -> argparse.ArgumentParser:
    """The engine stage's command line."""
    p = argparse.ArgumentParser(description="vLLM pipeline engine stage")
    p.add_argument("--stage-dir", required=True)
    p.add_argument("--listen-port", type=int, default=None)
    p.add_argument("--next", default=None, help="host:port of next stage")
    p.add_argument("--ring", default=None,
                   help="stage 0, 3+ stages: host:listen_port of the LAST "
                        "stage — closes the token-return ring in one hop")
    p.add_argument("--prompts", default=None,
                   help="file, one prompt per line — IDENTICAL on all stages")
    p.add_argument("--prompt", action="append", default=[],
                   help="inline prompt (repeatable); alternative to --prompts")
    p.add_argument("--ensure-from", default=None,
                   help="HF model id: shard it into --stage-dir's parent if "
                        "the stage checkpoint is missing (colocated splices)")
    p.add_argument("--manifest-url", default=None,
                   help="REMOTE-SITE weights: fetch this stage's shard "
                        "(sha256-verified) from a published manifest tree "
                        "instead of any local/shared checkpoint")
    p.add_argument("--jitter-ms", type=float, default=0.0,
                   help="WAN sim: uniform jitter added to --latency-ms")
    p.add_argument("--bandwidth-mbps", type=float, default=0.0,
                   help="WAN sim: pace link sends to this bandwidth")
    p.add_argument("--stage", type=int, default=None,
                   help="stage index (with --ensure-from)")
    p.add_argument("--stage-memories", default=None,
                   help="comma-separated per-stage GiB (with --ensure-from)")
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--tp", type=int, default=1,
                   help="tensor-parallel ranks for THIS stage (launch under "
                        "torchrun --nproc-per-node=N)")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.45)
    p.add_argument("--max-model-len", type=int, default=8192,
                   help="context window per stage (prompt + output). 8192 "
                        "suits thinking models, whose <think> blocks alone "
                        "can exceed a 2k window")
    p.add_argument("--latency-ms", type=float, default=0.0)
    p.add_argument("--out", default=None, help="stage 0: write outputs")
    p.add_argument("--served-model-name", default="",
                   help="model id to advertise on /v1/models (defaults to "
                        "--ensure-from's repo id); clients show this")
    p.add_argument("--admin-token", default="",
                   help="bearer required by POST /admin/reload (weight "
                        "hot-swap); empty disables the route")
    p.add_argument("--serve-port", type=int, default=None,
                   help="SERVING splice: stage 0 exposes an OpenAI-compatible "
                        "server on this port (no --prompt needed); other "
                        "stages follow the broadcast control frames")
    p.add_argument("--serve-host", default="0.0.0.0",
                   help="address stage 0's OpenAI server binds; 127.0.0.1 "
                        "behind a co-located gateway")
    p.add_argument("--waves", type=int, default=0,
                   help="serving splice: interleave requests across this "
                        "many independent wave groups so stages compute one "
                        "wave while another's frames ride the WAN (aggregate "
                        "throughput ~x waves; per-sequence speed unchanged). "
                        "0 = legacy lockstep. Must MATCH on every stage.")
    return p


def main() -> None:
    p = build_parser()
    args = p.parse_args()

    stage_dir = Path(args.stage_dir)
    if args.manifest_url:
        from .weights import fetch_stage
        if args.stage is None:
            p.error("--manifest-url requires --stage")
        stage_dir = fetch_stage(args.manifest_url, args.stage, stage_dir)
    elif args.ensure_from:
        stage_dir = ensure_shard(
            stage_dir.parent, args.stage, args.ensure_from,
            [float(x) for x in (args.stage_memories or "").split(",") if x])

    stage = EngineStage(stage_dir,
                        gpu_memory_utilization=args.gpu_memory_utilization,
                        max_model_len=args.max_model_len, tp=args.tp,
                        sync_scheduler=bool(args.waves),
                        reasoning_parser=os.environ.get(REASONING_PARSER_ENV, ""))
    stage.connect(listen_port=args.listen_port, next_addr=args.next,
                  ring_addr=args.ring,
                  profile=tp.LinkProfile(latency_ms=args.latency_ms,
                                         jitter_ms=args.jitter_ms,
                                         bandwidth_mbps=args.bandwidth_mbps,
                                         seed=args.stage or 0))
    stage.install_hooks()
    if args.serve_port is not None or (not args.prompt and not args.prompts
                                       and not stage.is_first):
        # serving splice: every stage runs the manual lockstep loop forever
        server = splice_server(stage, args)
        server.warm_grammar_backend()   # every rank of every stage
        if stage.rank != 0:
            # TP peers of any stage: no HTTP bind, no transport — mirror
            # rank 0's ctl frames (the crash in the wild: every rank ran
            # the rank-0 loops, racing the port bind / hitting a None link)
            server.run_tp_peer()
        elif stage.is_first:
            server._start_http(
                tool_parser=os.environ.get(TOOL_CALL_PARSER_ENV, ""),
                reasoning_parser=os.environ.get(REASONING_PARSER_ENV, ""))
            (server.run_first_waves if args.waves else server.run_first)()
        else:
            (server.run_follower_waves if args.waves
             else server.run_follower)()
        return
    prompts = list(args.prompt)
    if args.prompts:
        prompts += [ln for ln in Path(args.prompts).read_text().splitlines()
                    if ln.strip()]
    if not prompts:
        raise SystemExit("no prompts: pass --prompt or --prompts")
    texts = stage.generate(prompts, args.max_new_tokens)
    if stage.is_first:
        body = "\n---\n".join(texts)
        if args.out:
            Path(args.out).write_text(body)
        print(f"STAGE0_OUTPUT\n{body}", flush=True)
    stage.close()


if __name__ == "__main__":
    main()
