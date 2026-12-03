# Copyright (c) Panocular AI.
#
# Stage transport for the cross-site pipeline.
#
# Point-to-point async TCP between pipeline stages: hidden states flow
# forward, sampled token ids flow backward. ONE dial direction — stage i
# dials stage i+1, and stage 0 dials the LAST stage (the ring-return link),
# so the NAT'd side always dials out and both directions of every link ride
# that single connection; only the downstream side needs a reachable port.
#
# Wire format, one FRAME (one latency payment, any number of tensors):
#   [4B big-endian header length][header JSON][tensor bytes]...[tensor bytes]
# header: {"tag": str, "tensors": [{"dtype": "float16", "shape": [..],
#                                   "nbytes": int}, ...]}
# A frame may carry zero tensors (hello frames are header-only). Tensors are
# serialized as raw contiguous bytes (numpy buffer) — no pickle, nothing
# executable on the wire. TLS and WireGuard are ops layers above.
#
# Latency model (`LinkProfile`): one-way latency + seeded jitter delay each
# frame's DELIVERY, but frames PIPELINE — a frame sent 1ms after another
# arrives ~1ms after it, not a full latency later. That is how propagation
# delay behaves on a real WAN: only transmission serializes, modeled by the
# per-byte pacing term. The previous model slept the full latency inside
# each send() in sequence, so back-to-back frames each paid the whole
# latency — the measured ~9.8 latency payments per step where the topology
# has 6 links, and the reason shipping hidden+residual as two messages cost
# double.

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import random
import struct
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

logger = logging.getLogger(__name__)

_LEN = struct.Struct(">I")


@dataclass(frozen=True)
class LinkProfile:
    """Userspace WAN simulation for one link direction: fixed one-way
    latency + seeded jitter per frame, and byte-count pacing to model
    bandwidth. Deterministic per (seed, frame sequence) so simulated runs
    are reproducible. Zero values disable each effect; LinkProfile() is a
    perfect link."""

    latency_ms: float = 0.0
    jitter_ms: float = 0.0          # uniform [0, jitter_ms) added per frame
    bandwidth_mbps: float = 0.0     # 0 = unlimited
    seed: int = 0

    def delays(self):
        """Stateful per-frame delay generator: (propagation_s, per_byte_s)."""
        rng = random.Random(self.seed)
        per_byte = (8 / (self.bandwidth_mbps * 1e6)
                    if self.bandwidth_mbps else 0.0)
        while True:
            jitter = rng.uniform(0, self.jitter_ms) if self.jitter_ms else 0.0
            yield (self.latency_ms + jitter) / 1000.0, per_byte


_MAX_HEADER = 1 << 16
_MAX_TENSOR = 1 << 31   # 2 GiB per tensor: far above any hidden-state slab


def _to_wire(tensor) -> tuple[dict, bytes]:
    import torch
    t = tensor.detach().contiguous().cpu()
    # bfloat16 has no numpy dtype: ship its raw 2-byte words as int16
    view = t.view(torch.int16) if t.dtype == torch.bfloat16 else t
    payload = view.numpy().tobytes()
    return ({"dtype": str(t.dtype).removeprefix("torch."),
             "shape": list(t.shape), "nbytes": len(payload)}, payload)


def _from_wire(header: dict, payload: bytes):
    import numpy as np
    import torch
    dtype = getattr(torch, header["dtype"])
    if dtype == torch.bfloat16:
        t = torch.from_numpy(np.frombuffer(payload, dtype=np.int16).copy())
        return t.view(torch.bfloat16).reshape(header["shape"])
    np_dtype = torch.empty(0, dtype=dtype).numpy().dtype
    arr = np.frombuffer(payload, dtype=np_dtype).copy()
    return torch.from_numpy(arr).reshape(header["shape"])


class StageLink:
    """One bidirectional stage-to-stage connection. Symmetric API on both
    ends: `send(tag, *tensors)` / `tag, tensors = await recv()`.

    Sends enqueue to a single pump task that writes each frame at its
    propagation deadline (enqueue time + latency), FIFO — the delivery
    schedule of a real long-haul link. send() returns once the frame is
    queued, so a hook forwarding a token never stalls the compute behind
    it, and a token frame pipelines with the hidden-state frame that
    follows it on the same link."""

    def __init__(self, reader: asyncio.StreamReader,
                 writer: asyncio.StreamWriter, *,
                 profile: LinkProfile | None = None):
        self._reader = reader
        self._writer = writer
        self.profile = profile or LinkProfile()
        self._delays = self.profile.delays()
        self._recv_lock = asyncio.Lock()
        self._sendq: asyncio.Queue = asyncio.Queue()
        self._pump: asyncio.Task | None = None
        # loop time the last whole frame arrived; None before the first
        self.last_frame_at: float | None = None

    async def _pump_frames(self) -> None:
        loop = asyncio.get_event_loop()
        broken = False
        while True:
            due, buffers = await self._sendq.get()
            try:
                if not broken:
                    delay = due - loop.time()
                    if delay > 0:
                        await asyncio.sleep(delay)
                    # buffers written as-is, no concatenation: payloads can
                    # be MBs and joining would memcpy the whole frame again
                    self._writer.writelines(buffers)
                    await self._writer.drain()
            except (ConnectionError, OSError):
                # peer gone: keep draining the queue (dropping frames) so
                # close()'s join() completes; the recv side reports the loss
                broken = True
            finally:
                self._sendq.task_done()

    async def send(self, tag: str, *tensors) -> None:
        metas, payloads = [], []
        for t in tensors:
            meta, payload = _to_wire(t)
            metas.append(meta)
            payloads.append(payload)
        hbytes = json.dumps({"tag": tag, "tensors": metas}).encode()
        propagation_s, per_byte_s = next(self._delays)
        nbytes = _LEN.size + len(hbytes) + sum(len(p) for p in payloads)
        # propagation delays this frame's delivery; transmission time scales
        # with the frame's bytes. The pump preserves wire order, so delayed
        # frames still arrive in send order.
        due = (asyncio.get_event_loop().time()
               + propagation_s + per_byte_s * nbytes)
        if self._pump is None:
            self._pump = asyncio.get_event_loop().create_task(
                self._pump_frames())
        self._sendq.put_nowait(
            (due, [_LEN.pack(len(hbytes)), hbytes, *payloads]))

    async def recv(self, *, max_tensor_bytes: int = _MAX_TENSOR
                   ) -> tuple[str, list]:
        """One frame. `max_tensor_bytes` caps each tensor before its bytes are
        read; 0 reads a header-only frame (such as a hello), and a frame that lists
        any tensor is refused before its descriptors are looked at."""
        async with self._recv_lock:
            hlen = _LEN.unpack(await self._reader.readexactly(_LEN.size))[0]
            if hlen > _MAX_HEADER:
                raise ValueError(f"header too large: {hlen}")
            header = json.loads(await self._reader.readexactly(hlen))
            if max_tensor_bytes == 0 and header["tensors"]:
                raise ValueError("a header-only frame lists tensors")
            tensors = []
            for meta in header["tensors"]:
                if not 0 <= meta["nbytes"] <= max_tensor_bytes:
                    raise ValueError(f"tensor too large: {meta['nbytes']}")
                payload = await self._reader.readexactly(meta["nbytes"])
                tensors.append(_from_wire(meta, payload))
            self.last_frame_at = asyncio.get_running_loop().time()
        return header["tag"], tensors

    async def close(self) -> None:
        # flush queued frames first so a final token is never dropped
        if self._pump is not None:
            await self._sendq.join()
            self._pump.cancel()
        self._writer.close()
        try:
            await self._writer.wait_closed()
        except (ConnectionError, OSError):
            pass


# Checks a freshly accepted connection: returns what accept() hands out, or
# None (or raises) for a connection that is not a peer stage.
Handshake = Callable[[StageLink], Awaitable[object]]


async def listen(host: str, port: int, *,
                 profile: LinkProfile | None = None,
                 handshake: Handshake | None = None) -> "StageServer":
    """Downstream side: accept dial-ins (the upstream neighbor; on the last
    stage, also stage 0's ring-return dial). With `handshake`, accept() hands
    out only connections that pass it."""
    server = StageServer(profile=profile, handshake=handshake)
    _rate_limit_accept_errors(asyncio.get_running_loop(), server._log)
    server._server = await asyncio.start_server(server._on_connect, host, port)
    return server


def _rate_limit_accept_errors(loop: asyncio.AbstractEventLoop,
                              log: "_RateLimitedLog") -> None:
    """asyncio reports every failed accept (EMFILE under a connection flood) with a
    traceback: tens of thousands of lines. Rate-limit those; the rest go on to the
    loop's previous handler."""
    previous = loop.get_exception_handler()

    def handler(loop_, context):
        if "socket.accept() out of system resource" in str(context.get("message")):
            log.warn("could not accept a connection: %s", context.get("exception"))
        elif previous is not None:
            previous(loop_, context)
        else:
            loop_.default_exception_handler(context)

    loop.set_exception_handler(handler)


# Handshakes a listener runs at once, in all and from one source address: a flood
# of connections must not exhaust the stage's descriptors. Past either cap, the
# oldest of those connections that has not sent a whole frame yet is closed to make
# room at once (a real dialer sends its hello at once). Otherwise the new connection
# waits its turn, its hello unread, behind earlier ones from its address, until a
# handshake ends or the oldest goes quiet for STALLED_S (a real dialer answers each
# handshake frame one round trip later, so this assumes a round trip well under
# STALLED_S) and is closed to make room. Waiting first come, first served means a
# client cannot get ahead by reconnecting the moment it is closed. At most
# MAX_PARKED_PER_SOURCE wait per address, for up to PARK_S; past that a new
# connection is closed without a word. When MAX_PARKED wait in all, the address with
# the most waiting gives up its newest place to an address with fewer, so a new
# address always gets one.
MAX_PENDING_HANDSHAKES = 32
MAX_PENDING_PER_SOURCE = 4
STALLED_S = 1.5
MAX_PARKED = 64
MAX_PARKED_PER_SOURCE = 16
PARK_S = 5.0
_PARK_POLL_S = 0.02


class _RateLimitedLog:
    """At most one warning per `every_s`; the rest are counted into the next one."""

    def __init__(self, every_s: float = 10.0):
        self.every_s = every_s
        self._last = float("-inf")
        self._quiet = 0

    def warn(self, msg: str, *args) -> None:
        now = asyncio.get_event_loop().time()
        if now - self._last < self.every_s:
            self._quiet += 1
            return
        more = f" (+{self._quiet} more not logged)" if self._quiet else ""
        logger.warning(msg + more, *args)
        self._last, self._quiet = now, 0


class StageServer:
    """The listening side. A stage's port is reachable by anyone who can reach
    the node (on a cloud launch it is open in the security group), so each
    connection runs its handshake in its own task: one that never speaks can't
    hold up the real neighbor, and one that fails is closed and forgotten
    instead of being handed out, or killing the stage that accepted it. At most
    MAX_PENDING_HANDSHAKES run at once, MAX_PENDING_PER_SOURCE from one address
    (see there for who waits and who makes room), and refusals are logged
    rate-limited."""

    def __init__(self, *, profile: LinkProfile | None = None,
                 handshake: Handshake | None = None):
        self._profile = profile
        self._handshake = handshake
        self._server = None
        self._accepted: asyncio.Queue = asyncio.Queue()
        # in-flight handshakes, oldest first -> the address each came from
        self._pending: dict[StageLink, str | None] = {}
        # connections waiting for room, first come first served, per address
        self._parked: dict[str | None, deque] = {}
        self._log = _RateLimitedLog()

    async def _on_connect(self, reader, writer):
        link = StageLink(reader, writer, profile=self._profile)
        if self._handshake is None:
            await self._accepted.put(link)
            return
        peer = writer.get_extra_info("peername")
        source = peer[0] if peer else None
        if not await self._admit(source):
            self._log.warn("closed a connection from %s: %d link handshakes already "
                           "in flight", peer, len(self._pending))
            await link.close()
            return
        self._pending[link] = source
        try:
            accepted = await self._handshake(link)
        except Exception as exc:  # a stranger's bytes: any failure = not a stage
            # the reason, never the frame: a stranger's bytes stay out of the log
            reason = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
            self._log.warn("rejected hello from %s: %s", peer, reason)
            accepted = None
        finally:
            self._pending.pop(link, None)
        if accepted is None:
            await link.close()
        else:
            await self._accepted.put(accepted)

    async def _admit(self, source: str | None) -> bool:
        """Room for one more handshake from `source`, at once or once its turn comes
        (see MAX_PENDING_HANDSHAKES); False when it may not wait, or waited PARK_S."""
        queue = self._parked.get(source)
        if not queue and self._make_room(source, quiet_s=math.inf):
            return True
        if queue is not None and len(queue) >= MAX_PARKED_PER_SOURCE:
            return False
        if (sum(len(q) for q in self._parked.values()) >= MAX_PARKED
                and not self._give_up_a_place(source)):
            return False
        queue = self._parked.setdefault(source, deque())
        dropped = asyncio.Event()   # set when this place is given up to another address
        queue.append(dropped)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + PARK_S
        try:
            while loop.time() < deadline:
                await asyncio.sleep(_PARK_POLL_S)
                if dropped.is_set():
                    return False
                if queue[0] is dropped and self._make_room(source, quiet_s=STALLED_S):
                    return True
            return False
        finally:
            with contextlib.suppress(ValueError):   # gone already if given up
                queue.remove(dropped)
            if not queue and self._parked.get(source) is queue:
                del self._parked[source]

    def _give_up_a_place(self, source: str | None) -> bool:
        """Every place to wait is taken: the newest waiting connection of the address
        with the most waiting gives its place to `source`, if that address has more
        waiting than `source` does."""
        most = max(self._parked, key=lambda src: len(self._parked[src]))
        if len(self._parked[most]) <= len(self._parked.get(source, ())):
            return False
        queue = self._parked[most]
        queue.pop().set()
        if not queue:
            del self._parked[most]
        return True

    def _make_room(self, source: str | None, *, quiet_s: float) -> bool:
        """Room for one more handshake from `source`. At a cap, close the oldest
        connection (from that source when its own cap is reached) that has sent no
        whole frame yet, or none for `quiet_s`; False when there is none."""
        same = [lk for lk, src in self._pending.items() if src == source]
        if len(same) >= MAX_PENDING_PER_SOURCE:
            pool = same
        elif len(self._pending) >= MAX_PENDING_HANDSHAKES:
            pool = list(self._pending)
        else:
            return True
        now = asyncio.get_running_loop().time()
        idle = next((lk for lk in pool if lk.last_frame_at is None
                     or now - lk.last_frame_at > quiet_s), None)
        if idle is None:
            return False
        del self._pending[idle]
        idle._writer.close()   # its handshake fails and closes it
        return True

    def stop_accepting(self) -> None:
        """Close the listening socket; connections already accepted stay up."""
        self._server.close()

    async def accept(self, timeout: float = 30.0):
        """The next connection: a StageLink, or with a handshake, whatever it
        returned for the next one that passed."""
        return await asyncio.wait_for(self._accepted.get(), timeout)

    @property
    def port(self) -> int:
        return self._server.sockets[0].getsockname()[1]

    async def close(self) -> None:
        self._server.close()
        await self._server.wait_closed()


async def dial(host: str, port: int, *,
               profile: LinkProfile | None = None,
               retry_s: float = 30.0) -> StageLink:
    """Upstream side: dial the downstream stage, retrying while it boots."""
    deadline = asyncio.get_event_loop().time() + retry_s
    while True:
        try:
            reader, writer = await asyncio.open_connection(host, port)
            return StageLink(reader, writer, profile=profile)
        except (ConnectionError, OSError):
            if asyncio.get_event_loop().time() > deadline:
                raise
            await asyncio.sleep(0.3)
