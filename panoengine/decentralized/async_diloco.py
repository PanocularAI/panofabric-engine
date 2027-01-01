# Copyright (c) Panocular AI
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""
AsyncDiLoCo — Real Asynchronous DiLoCo
=======================================
A central parameter server holds the authoritative global model weights and
applies the outer optimizer. Workers independently push pseudo-gradients
after every window of inner steps and pull updated global parameters back.

Reference: https://arxiv.org/pdf/2401.09135
"""

import contextlib
import dataclasses
import functools
from collections import OrderedDict
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor

import http.client
import json
import logging
import math
import os
import socket
import threading
import time
import urllib.error   # HTTPError: the 503 busy-retry path in _session_roundtrip
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler
from types import TracebackType
from typing import Any, BinaryIO, Callable, Dict, List, Optional, Tuple, Type, Union
from urllib.parse import parse_qs, urlparse, urlunparse

import torch
import torch.distributed as dist
import torch.profiler
from torch import nn, optim
from torch.distributed.tensor import DTensor

from torchft.http import _IPv6HTTPServer
from torchft.parameter_server import _resolve_advertise_host

logger: logging.Logger = logging.getLogger(__name__)

_MAX_HEADER_BYTES: int = 1 << 16
# Newest committed push id per worker, kept for this many workers (see
# AsyncDiLoCoServer: exactly-once pushes).
_PUSH_IDS_KEPT: int = 1024
# How long a worker on its way out waits on each push it still owes the server.
_EXIT_FLUSH_TIMEOUT_S: float = 30.0


class _BoundHTTPServer(_IPv6HTTPServer):
    """_IPv6HTTPServer on a given host too: that class opens an IPv6 socket wherever
    the machine has one, and an IPv4 address (127.0.0.1) can't be bound to it."""

    def __init__(self, address: Tuple[str, int], handler: Any) -> None:
        host, port = address
        if host:
            self.address_family = socket.getaddrinfo(
                host, port, type=socket.SOCK_STREAM
            )[0][0]
        super().__init__(address, handler)


def _full_value(p: torch.Tensor) -> torch.Tensor:
    """The parameter's value as ONE whole tensor.

    Plain tensors and whole/replicated DTensors return the local tensor
    (storage-shared, no communication). A sharded DTensor is materialized via
    ``full_tensor()`` — a collective over the parameter's mesh, so in replica
    mode every rank must reach this call for every parameter in the same
    order (they do: ``named_parameters()`` order is fixed per model).
    """
    if isinstance(p, DTensor):
        local = p.to_local()
        if tuple(local.shape) == tuple(p.shape):
            return local
        return p.full_tensor()
    return p


def _local_shard_slices(p: "DTensor") -> Tuple[slice, ...]:
    """Index of this rank's shard inside the parameter's GLOBAL tensor.

    Uses the DTensor placement metadata (never numel/world arithmetic: FSDP2
    pads nothing here, and uneven dims give ranks different shard sizes).
    """
    # Private torch API (present in the pinned 2.13 nightlies); flagged in the
    # update-submodules ledger. The public fallback would be reconstructing
    # offsets from p.placements by hand.
    from torch.distributed.tensor._utils import (
        compute_local_shape_and_global_offset,
    )

    shape, offset = compute_local_shape_and_global_offset(
        p.shape, p.device_mesh, p.placements
    )
    return tuple(slice(o, o + s) for o, s in zip(offset, shape))


def _read_exact(stream: BinaryIO, nbytes: int) -> Union[bytearray, memoryview]:
    """Read exactly ``nbytes`` from a stream or raise on early EOF.

    Returns a WRITABLE bytearray of exactly ``nbytes``, filled in place, so
    :func:`_bytes_to_tensor` can wrap it with no copy at all.

    This matters because these payloads are whole-model-sized: a pseudo-gradient
    is 2.2 GiB fp32 for a 0.6B model, ~30 GiB for an 8B one. The previous
    grow-then-freeze form (``bytearray()`` + ``extend`` + ``bytes(buf)``) paid
    THREE full-size allocations per in-flight push on the parameter server — the
    growth buffer, the immutable copy, and then another bytearray inside
    _bytes_to_tensor — which is a large part of why a cloud PS OOM'd with two
    workers (panofabric docs/heloco-ps-memory.md).

    A body already in memory (a staged exchange's) is handed out as a view of
    its own bytes, not copied again.
    """
    if isinstance(stream, _BufferReader):
        return stream.take(nbytes)
    buf = bytearray(nbytes)
    _read_exact_into(stream, memoryview(buf))
    return buf


def _read_exact_into(stream: BinaryIO, view: memoryview) -> None:
    """Fill ``view`` completely from ``stream`` or raise on early EOF.

    The zero-copy core of :func:`_read_exact` — and, given a memoryview over a
    tensor's own storage, the streaming request path's way of landing wire bytes
    DIRECTLY in their destination buffer with no intermediate allocation at all.
    """
    nbytes = view.nbytes
    off = 0
    # readinto avoids materializing each chunk; every stream we use here
    # (http.server's rfile, http.client's HTTPResponse) is a BufferedIOBase.
    readinto = getattr(stream, "readinto", None)
    while off < nbytes:
        if readinto is not None:
            n = readinto(view[off:])
        else:  # pragma: no cover - test doubles / exotic streams
            chunk = stream.read(nbytes - off)
            n = len(chunk)
            if n:
                view[off : off + n] = chunk
        if not n:
            raise IOError(
                f"connection closed after {off}/{nbytes} payload bytes"
            )
        off += n


def _tensor_to_bytes(t: torch.Tensor) -> bytes:
    return t.detach().contiguous().cpu().numpy().tobytes()


def _bytes_to_tensor(
    data: Union[bytes, bytearray, memoryview], dtype: torch.dtype
) -> torch.Tensor:
    """Wrap a buffer as a tensor, WITHOUT copying when the buffer allows it.

    ``torch.frombuffer`` needs a writable buffer and keeps a reference to it, so
    a bytearray (what :func:`_read_exact` now returns), or a view of one, is
    wrapped in place — the payload is never duplicated. Immutable ``bytes``
    still has to be copied; only callers holding literal payloads (tests) pass
    those.
    """
    if isinstance(data, bytes):
        data = bytearray(data)
    return torch.frombuffer(data, dtype=dtype)


def _bf16_bytes(t: torch.Tensor) -> bytes:
    """fp32 tensor -> bf16 wire bytes (numel * 2). Bitcast through uint16 because
    numpy has no bfloat16; the bytes are the bf16 pattern either way."""
    return (
        t.detach().to(torch.bfloat16).contiguous().view(torch.uint16)
        .numpy().tobytes()
    )


def _quantize_int8(
    flat: torch.Tensor, numels: List[int]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Blockwise symmetric int8 quantization of a flat fp32 buffer, one block
    per parameter tensor: ``scale_b = max|x_b| / 127``, ``q = round(x/scale)``.

    Per-element error is bounded by ``scale_b/2 = max|x_b|/254`` — relative
    to each block's own magnitude, following the DiLoCo int8 practice of
    quantizing only the worker→server pseudo-gradients.

    Returns ``(int8_values, fp32_scales)`` with one scale per block.
    """
    q = torch.empty(flat.numel(), dtype=torch.int8)
    scales = torch.empty(len(numels), dtype=torch.float32)
    offset = 0
    for i, n in enumerate(numels):
        chunk = flat[offset : offset + n]
        scale = chunk.abs().max().item() / 127.0
        if scale == 0.0:
            scale = 1.0  # all-zero block: any scale round-trips to zeros
        q[offset : offset + n] = (
            torch.round(chunk / scale).clamp_(-127, 127).to(torch.int8)
        )
        scales[i] = scale
        offset += n
    return q, scales


def _dequantize_int8(
    q: torch.Tensor, scales: torch.Tensor, numels: List[int]
) -> torch.Tensor:
    """Inverse of :func:`_quantize_int8`."""
    flat = torch.empty(q.numel(), dtype=torch.float32)
    offset = 0
    for i, n in enumerate(numels):
        flat[offset : offset + n] = q[offset : offset + n].float() * scales[i]
        offset += n
    return flat


# A sparse push finds each bigger tensor's threshold in a sample this size.
_PICK_SAMPLE = 1 << 16


def _sparsify_int8(
    flat: torch.Tensor, numels: List[int], fraction: float
) -> Tuple[torch.Tensor, bytes]:
    """
    A sparse push: of each parameter tensor, only about ``fraction × numel``
    of its values largest in magnitude, int8-quantized as
    :func:`_quantize_int8` does (one scale per tensor, from the values sent).
    The values sent are all those at least the ``ceil(fraction × n)``-th
    largest of a random sample of ``n`` = ``_PICK_SAMPLE`` of them (of all of
    them, in a smaller tensor), so the count varies a little; it is on the
    wire. That costs a fraction of a full sort. A value that rounds to 0 is
    not sent.

    Returns ``(sent, body)``: ``sent`` is ``flat`` with every value not sent
    set to 0 and the rest as the server decodes them, bit for bit, so
    ``flat - sent`` is exactly what this push left out. ``body`` is the wire
    form (see ``AsyncDiLoCoServer``, ``sparse_int8``), read by
    :func:`_read_sparse_int8`.
    """
    sent = torch.zeros_like(flat)
    scales = torch.empty(len(numels), dtype=torch.float32)
    counts = torch.empty(len(numels), dtype=torch.int32)
    parts: List[bytes] = []
    gen = torch.Generator().manual_seed(0)  # the same sample every push
    for i, (x, out) in enumerate(zip(flat.split(numels), sent.split(numels))):
        a = x.abs()
        if a.numel() > _PICK_SAMPLE:
            a_s = a[torch.randint(a.numel(), (_PICK_SAMPLE,), generator=gen)]
        else:
            a_s = a
        th = a_s.kthvalue(a_s.numel() - math.ceil(fraction * a_s.numel()) + 1).values
        # At a threshold of 0 every zero would be picked, and none sent.
        pos = (a >= th if th > 0 else a > 0).nonzero().squeeze(1)
        top = a[pos].max().item() if pos.numel() else 0.0
        scale = top / 127.0 or 1.0  # nothing to send: any scale
        q = torch.round(x[pos] / scale).clamp_(-127, 127).to(torch.int8)
        pos, q = pos[q != 0], q[q != 0]
        scales[i], counts[i] = scale, q.numel()
        out[pos] = q.float() * scales[i]  # what the server computes
        parts += [_tensor_to_bytes(pos.to(torch.int32)), _tensor_to_bytes(q)]
    body = b"".join([_tensor_to_bytes(scales), _tensor_to_bytes(counts), *parts])
    return sent, body


def _read_sparse_int8(
    stream: BinaryIO, numels: List[int], out: List[torch.Tensor]
) -> None:
    """Read one ``sparse_int8`` body (:func:`_sparsify_int8`) into ``out``,
    one flat fp32 tensor per parameter: zeros but where the push sent a value."""
    scales = _bytes_to_tensor(_read_exact(stream, len(numels) * 4), torch.float32)
    counts = _bytes_to_tensor(_read_exact(stream, len(numels) * 4), torch.int32)
    for i, (n, k, buf) in enumerate(zip(numels, counts.tolist(), out)):
        if not 0 <= k <= n:
            raise ValueError(f"{k} values sent of a tensor of {n}")
        buf.zero_()
        if not k:
            continue  # torch.frombuffer refuses an empty buffer
        pos = _bytes_to_tensor(_read_exact(stream, k * 4), torch.int32).long()
        q = _bytes_to_tensor(_read_exact(stream, k), torch.int8)
        if not (0 <= int(pos.min()) and int(pos.max()) < n):
            raise ValueError(f"a position outside a tensor of {n} values")
        buf[pos] = q.float() * scales[i]


def _fragment_bounds(
    numels: List[int], num_fragments: int
) -> List[Tuple[int, int]]:
    """Partition parameters into ``num_fragments`` contiguous, numel-balanced
    fragments (Decoupled DiLoCo, arXiv 2604.21428 — the paper bin-packs
    tensors; we keep fragments CONTIGUOUS in ``named_parameters()`` order so
    every fragment is a contiguous slice of the existing flat wire layout,
    and transformer parameters are homogeneous enough that balance is
    near-identical).

    Returns half-open ``(start_param_idx, end_param_idx)`` ranges covering all
    parameters. Deterministic from ``(numels, num_fragments)`` alone, so the
    client and server derive identical tables independently — the wire only
    carries the fragment INDEX, never the layout.
    """
    n_params = len(numels)
    if num_fragments < 1:
        raise ValueError(f"num_fragments must be >= 1, got {num_fragments}")
    if num_fragments > n_params:
        raise ValueError(
            f"num_fragments ({num_fragments}) exceeds the parameter tensor "
            f"count ({n_params})"
        )
    total = sum(numels)
    bounds: List[Tuple[int, int]] = []
    start = 0
    acc = 0
    for i, n in enumerate(numels):
        acc += n
        remaining_frags = num_fragments - len(bounds) - 1  # after this one
        if remaining_frags == 0:
            continue  # the last fragment takes everything that remains
        remaining_params = n_params - (i + 1)
        # Cut once the running numel crosses this fragment's ideal boundary,
        # or when every remaining fragment needs one of the remaining params.
        if (
            acc * num_fragments >= (len(bounds) + 1) * total
            or remaining_params == remaining_frags
        ):
            bounds.append((start, i + 1))
            start = i + 1
    bounds.append((start, n_params))
    return bounds


class DelayedNesterovOptimizer(optim.Optimizer):
    """
    Outer optimizer implementing Delayed Nesterov Momentum (DN) for async DiLoCo.

    Standard Nesterov applied to every worker push amplifies gradient staleness:
    each stale pseudo-gradient accumulates momentum in a stale direction. DN
    decouples the gradient application from the momentum correction:

      - Between milestones: each push applies ``ε · g / N`` (pure gradient,
        no momentum) so workers always receive updated params.
      - Every N-th push (milestone): additionally applies ``ε · β · m_new``
        (Nesterov correction) where ``m_new = β·m + avg_grad``.

    Total parameter change over N pushes equals ``-ε · (avg_grad + β · m_new)``,
    identical to standard Nesterov applied once to the *average* of N gradients.
    Momentum is never amplified by individual stale updates.

    Setting ``nesterov_period=1`` recovers standard Nesterov-SGD.

    **Async multi-worker note**: in a multi-worker server, ``grad_buffer``
    accumulates pushes from all workers interleaved. With heterogeneous workers
    a fast worker may dominate the buffer before a slow one contributes, making
    ``avg_grad`` at a milestone a cross-worker mixture rather than a single
    worker's window average. Set ``nesterov_period`` ≥ number of workers so
    each milestone includes at least one push per worker on average.

    Reference: Algorithm 3, "Asynchronous Local SGD" (2024),
        https://arxiv.org/abs/2401.09135
    """

    def __init__(
        self,
        params: Any,
        lr: float = 0.7,
        momentum: float = 0.9,
        nesterov_period: int = 10,
    ) -> None:
        """
        Args:
            params: Model parameters (same signature as any ``optim.Optimizer``).
            lr: Outer learning rate ε.
            momentum: Nesterov momentum coefficient β.
            nesterov_period: Number of worker pushes N between momentum
                corrections. Higher values reduce staleness amplification
                at the cost of less frequent momentum updates.
        """
        if nesterov_period < 1:
            raise ValueError("nesterov_period must be >= 1")
        defaults = dict(lr=lr, momentum=momentum, nesterov_period=nesterov_period)
        super().__init__(params, defaults)
        self._push_count: int = 0

    @torch.no_grad()
    def step(self, closure: Any = None) -> None:  # type: ignore[override]
        """
        Process one worker pseudo-gradient push.

        Expects ``p.grad`` to be set to the worker's pseudo-gradient before
        calling (same contract as ``AsyncDiLoCoServer._handle_sync``).
        """
        self._push_count += 1

        for group in self.param_groups:
            lr: float = group["lr"]
            beta: float = group["momentum"]
            N: int = group["nesterov_period"]
            is_milestone: bool = (self._push_count % N == 0)

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.detach()
                state = self.state[p]

                if "grad_buffer" not in state:
                    state["grad_buffer"] = torch.zeros_like(p)
                    # float32 avoids precision loss when accumulating momentum across many pushes
                    state["m"] = torch.zeros_like(p, dtype=torch.float32)

                state["grad_buffer"].add_(g)

                if is_milestone:
                    avg_grad = state["grad_buffer"] / N
                    m: torch.Tensor = state["m"]
                    m.mul_(beta).add_(avg_grad)
                    p.add_(-(g / N + beta * m), alpha=lr)
                    state["grad_buffer"].zero_()
                else:
                    # Pure gradient descent: apply 1/N fraction, no momentum
                    p.add_(-g / N, alpha=lr)


#: A grace batch waits at least this share of ``grace_period`` for an island that
#: is due: the slack for an island a little later than its own last gap says.
_GRACE_MIN_SHARE: float = 0.1


@dataclasses.dataclass
class _GraceBatch:
    """One grace-period aggregation window, of one fragment (0 at P=1).

    Created by the first worker to arrive. Subsequent workers that arrive
    before it closes (see ``AsyncDiLoCoServer._grace_wait_locked``) append
    their pseudo-gradients to ``grads_list``. The first thread that finds it
    due to close becomes the *processor*:
    at claim time the batch is detached from the server (late arrivals open
    a fresh batch), so the processor can safely iterate ``grads_list``. It
    applies each worker's update sequentially (matching paper Algorithm 2:
    θ ← sync(θ, w.update) for each w in arrival order), fills ``snapshot_flat``
    / ``revision`` / ``pool_speed``, then publishes so every other thread in
    the batch can continue. If processing fails, ``error`` is published
    instead so waiters fail fast rather than hanging.
    """
    grads_list: List[Dict[str, torch.Tensor]]  # per-worker pseudo_grads, arrival order
    speeds: List[float]                         # per-worker speeds (for DyLU pool)
    pushes: List[Optional[Tuple[str, int]]]     # per-worker (worker_id, push_id)
    dtypes: List[str]                           # per-worker wire dtype
    opened: float                               # time.monotonic() of its first push
    claimed: bool = False                       # processor has been elected
    done: bool = False                          # results (or error) are ready
    error: Optional[str] = None                 # set if the processor failed
    snapshot_flat: Optional[torch.Tensor] = None
    revision: int = 0                           # global-model revision of snapshot
    pool_speed: float = 0.0                     # DyLU pool speed after step


#: Most connections one transfer opens, whatever ``$PF_HUB_CONNECTIONS`` asks.
_MAX_HUB_CONNECTIONS: int = 32
#: Smallest range a staged exchange sends on its own connection: a body of
#: fewer than two of these is not split (the split costs a round trip).
_PART_BYTES: int = 8 << 20


def hub_connections(env: Mapping[str, str] = os.environ) -> int:
    """``$PF_HUB_CONNECTIONS``: how many parallel connections each transfer to the
    hub (parameter-server push and pull, relay fetch) opens. One flow over a long
    path often carries a fraction of what the path can; the control plane sets it
    per island from the measured link to the hub. 1 when unset or not a number,
    at most _MAX_HUB_CONNECTIONS."""
    raw = env.get("PF_HUB_CONNECTIONS") or "1"
    try:
        return min(max(1, int(raw)), _MAX_HUB_CONNECTIONS)
    except ValueError:
        _warn_bad_hub_connections(raw)
        return 1


@functools.cache
def _warn_bad_hub_connections(raw: str) -> None:
    logger.warning("PF_HUB_CONNECTIONS=%r is not a whole number; using 1 connection", raw)


def _env_number(name: str, env: Mapping[str, str] = os.environ) -> float:
    """``$name`` as a finite number of at least 0; 0 when unset or not one."""
    raw = env.get(name) or "0"
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or value < 0:
        _warn_bad_env_number(name, raw)
        return 0.0
    return value


@functools.cache
def _warn_bad_env_number(name: str, raw: str) -> None:
    logger.warning("%s=%r is not a number of at least 0; ignoring it", name, raw)


# A sparse push sends 5 bytes a value (int8 and an int32 position), a whole
# int8 push 1: from this fraction up a sparse one is no smaller.
_MAX_SPARSE_PUSH = 0.2


def _sparse_push(fraction: Optional[float], numels: List[int]) -> float:
    """A worker's ``sparse_push``, for a model of tensors of ``numels``
    values: the fraction of each tensor a push sends; ``None`` reads
    ``$PF_SPARSE_PUSH``. 0 sends whole pushes."""
    fraction = _env_number("PF_SPARSE_PUSH") if fraction is None else fraction
    if not 0.0 <= fraction < _MAX_SPARSE_PUSH:
        raise ValueError(
            f"sparse_push (PF_SPARSE_PUSH) is the fraction of each tensor a push "
            f"sends, from 0 to below {_MAX_SPARSE_PUSH}; got {fraction}. A sparse "
            f"push sends 5 bytes a value (the value and its position) and a whole "
            f"int8 push 1, so from {_MAX_SPARSE_PUSH} up it saves nothing"
        )
    if fraction and max(numels, default=0) > 2**31:
        raise ValueError(
            f"sparse_push (PF_SPARSE_PUSH) cannot be used with this model: it has "
            f"a tensor of {max(numels)} values, more than the 2**31 a sparse push "
            f"can tell apart (it sends each value's position as a 32-bit number)"
        )
    return fraction


def _fragment_sync_delay(
    delay: Optional[int], sync_every: int, num_fragments: int
) -> int:
    """A worker's ``fragment_sync_delay``: the inner steps it trains after
    sending a fragment before it takes the merged fragment back; ``None``
    reads ``$PF_FRAGMENT_SYNC_DELAY``. 0 waits the whole fragment window."""
    delay = _env_number("PF_FRAGMENT_SYNC_DELAY") if delay is None else delay
    window = sync_every // num_fragments
    if delay != int(delay) or not 0 <= delay <= window or (delay and num_fragments < 2):
        raise ValueError(
            f"fragment_sync_delay (PF_FRAGMENT_SYNC_DELAY) is how many steps a "
            f"worker trains after it sends a fragment before it takes the merged "
            f"fragment back: a whole number up to the {window} steps between two "
            f"fragment sends (sync_every / num_fragments), and 0 for all of them. "
            f"It needs num_fragments of 2 or more. Got {delay} with "
            f"{num_fragments} fragment(s)"
        )
    return int(delay)


def _parts(nbytes: int, connections: int) -> int:
    """How many ranges a staged exchange splits ``nbytes`` into: one per
    connection, none smaller than _PART_BYTES (so 0 or 1 for a small body)."""
    return min(connections, nbytes // _PART_BYTES)


def _byte_ranges(nbytes: int, parts: int) -> List[Tuple[int, int]]:
    """``[start, end)`` of ``parts`` contiguous, near-equal ranges covering
    ``nbytes`` (fewer when there are fewer bytes than parts)."""
    parts = max(1, min(parts, nbytes))
    bounds = [nbytes * i // parts for i in range(parts + 1)]
    return list(zip(bounds[:-1], bounds[1:]))


def _in_parallel(fn: Callable[[int, int], None], ranges: List[Tuple[int, int]]) -> None:
    """``fn(start, end)`` for every range, one thread each; re-raises the first
    failure."""
    with ThreadPoolExecutor(max_workers=len(ranges)) as pool:
        for future in [pool.submit(fn, a, b) for a, b in ranges]:
            future.result()


class _BufferReader:
    """A body held in memory, read the way the wire code reads a socket
    (``readline``, ``readinto``): a staged request on the server, a staged
    response on the client."""

    def __init__(self, buf: bytearray) -> None:
        self._buf = buf
        self._view = memoryview(buf)
        self._pos = 0

    def readline(self, limit: int = -1) -> bytes:
        end = len(self._buf) if limit < 0 else min(len(self._buf), self._pos + limit)
        newline = self._buf.find(b"\n", self._pos, end)
        stop = end if newline < 0 else newline + 1
        line = bytes(self._view[self._pos : stop])
        self._pos = stop
        return line

    def readinto(self, view: memoryview) -> int:
        n = min(view.nbytes, len(self._buf) - self._pos)
        view[:n] = self._view[self._pos : self._pos + n]
        self._pos += n
        return n

    def take(self, nbytes: int) -> memoryview:
        """The next ``nbytes`` as a view of the body, not a copy."""
        if self._pos + nbytes > len(self._buf):
            raise IOError(
                f"body ends after {len(self._buf) - self._pos}/{nbytes} payload bytes"
            )
        view = self._view[self._pos : self._pos + nbytes]
        self._pos += nbytes
        return view


class _ServerBusy(Exception):
    """Every staged-upload slot is taken: answered 503, as a busy POST is."""


@dataclasses.dataclass
class _Staged:
    """One side of a staged exchange: a request body its ranged uploads fill, or
    a response its ranged downloads read."""
    buf: Optional[Any]                          # bytearray (upload) / memoryview (reply)
    size: int
    worker: Optional[str]                       # whose exchange it is
    ranges: List[Tuple[int, int]] = dataclasses.field(default_factory=list)  # uploads claimed
    moved: int = 0                              # bytes uploaded / downloaded so far
    in_flight: int = 0                          # ranges moving right now
    touched: float = dataclasses.field(default_factory=time.monotonic)


class AsyncDiLoCoServer:
    """
    Central parameter server for AsyncDiLoCo.

    Stores the authoritative global model weights and outer optimizer state.
    Each worker performs one push-pull cycle per sync:
      1. Worker sends pseudo-gradients (outer_params - local_params)
      2. Server applies outer optimizer step
      3. Server sends updated global params back to the worker

    Thread-safe: concurrent worker sessions serialize around the optimizer step.
    The model passed here acts as the global (outer) model and should be on CPU.
    The outer_optimizer must reference this model's parameters.

    Every committed outer step increments the server's global-model
    *revision*. Workers track the revision their pseudo-gradient is relative
    to; a push whose baseline revision is ahead of the server's (possible only
    after the server restored from an older checkpoint) is rejected and the
    worker resyncs instead of silently corrupting the outer trajectory.

    **Surviving a restart.** A worker names itself (``worker_id``) and numbers
    its pushes (``push_id``, rising per worker). The server keeps the newest
    committed id per worker with the revision it landed at, so a push sent
    again because its reply was lost is applied at most once. Every server
    process has its own ``gen`` (a fresh token per start); a worker echoes the
    ``gen`` its baseline came from. A saving server also says in every reply
    which revision its last finished save holds (``saved``) and which one a
    save in progress captured (``saving``); a save captures the state at the
    moment it claims a revision, and only one save writes at a time.

    A worker keeps its own committed pushes that no finished save holds yet,
    summed per fragment (see :class:`_OwnPushes`). After a restart, its next
    push carries an old ``gen`` and is refused with ``restored``, the revision
    up to which this worker's pushes survived, and ``applied_id``, its newest
    push id in the restored state. The worker then sends its pushes newer than
    ``restored`` (and the refused one, if its id is above ``applied_id``) as
    one fresh push, applied once through the outer optimizer like any other.
    What holds: a window this worker pushed is applied exactly once, across
    any number of restarts, as long as the worker process lives. With
    fragments, a fragment's lost pushes ride on its next push; on a clean exit
    the worker makes one short try to send what it still owes, and names in a
    warning what does not land. A worker restarted under a new id loses its
    windows since the last finished save; none is applied twice.

    **Weighting by tokens.** Islands with different batch sizes train
    different amounts per step. A worker that knows its tokens per inner step
    says them in each push (``tokens``); the server keeps each worker's latest
    count and replies to a worker whose count it holds with their mean
    (``tokens_ref``). The worker scales its next push by its tokens per step
    over that mean. Per step, not per window: a pseudo-gradient already grows
    with the steps behind it (DyLU gives islands windows of different
    lengths), so weighting it by its window's tokens would count the steps
    twice, and an island with twice the steps would count four times as much
    (the bias FedNova corrects). So an island with half the batch of another
    counts half per step, and islands with the same batch count exactly as
    before, bit for bit. A worker's first push weighs 1, as the mean does not
    hold its count yet. The worker applies the weight, not the server, so a
    push it sends again after a restart keeps the weight it had and is never
    weighted twice. A push without a count weighs 1 (``tokens_per_step`` 0
    turns weighting off). HeLoCo's block correction does not scale with the
    push: its confidence ``|D|/(|D| + kappa*|m|)`` falls as the push gets
    smaller, so a push weighted down is shrunk and rotated less than the same
    push at weight 1.

    **Transport**: each sync is a single worker-initiated HTTP ``POST /sync``
    carrying length-prefixed, coalesced buffers — no per-tensor round trips
    and no side-channel process group. Because the server never dials the
    worker, only worker→server reachability is required (NAT'd workers work),
    and everything (sync, heartbeat, status) is served on **one** port.

    Wire format (all parameter data flattened and concatenated in
    ``named_parameters()`` order, little-endian):
      - Request body: one JSON line
        ``{"flag": 0|1, "speed": float, "baseline_revision": int,
        "dtype": "float32"|"bfloat16"|"int8", "numel": int}``, optionally with
        ``"worker_id": str``, ``"push_id": int``, ``"gen": str`` (the
        server process the worker's baseline came from) and ``"resend": 1``
        (a push sent again: the reply carries no parameters, the worker keeps
        its own) and ``"tokens": int`` (its tokens per inner step), followed, when
        ``flag == 1`` (full sync; ``flag == 0`` is
        pull-only), by the raw pseudo-gradient payload:
          - ``dtype == "float32"``: ``numel × 4`` bytes.
          - ``dtype == "int8"`` (``should_quantize``): one fp32 scale per
            parameter tensor (``num_params × 4`` bytes, blockwise symmetric
            quantization) then ``numel`` int8 bytes.
          - ``dtype == "sparse_int8"`` (a worker's ``sparse_push``, only to a
            server that says ``"sparse": 1``): one fp32 scale per parameter
            tensor, then one int32 count per tensor (how many of its values
            the push sends), then per tensor its ``count`` int32 positions
            (within the tensor) and their ``count`` int8 values. Every value
            not sent is 0 (see :func:`_sparsify_int8`).
        Fragment-wise sync (``num_fragments`` > 1) adds ``"fragment": int``
        and ``"num_fragments": int`` to a push's header; the payload then
        covers only that fragment's parameters (its contiguous
        ``named_parameters()`` slice — see :func:`_fragment_bounds`), with
        one int8 scale per parameter IN the fragment. Both ends must agree
        on ``num_fragments`` (validated per push). Pull-only requests are
        always whole-model.
      - Response body (200): one JSON line
        ``{"new_steps": int, "revision": int, "applied": bool, "numel": int,
        "rejoin": 1, "gen": str}``, plus ``"saved"`` and ``"saving"`` (int or
        null) from a saving server, ``"committed": int`` (the revision a push
        with an id landed at) on an applied push, and ``"restored": int`` and
        ``"applied_id": int`` (with no parameters) on a push refused after a
        restart (``rejoin`` tells a worker all this is understood here; an
        older server sends none of these keys), ``"sparse": 1`` (this server
        takes ``sparse_int8`` pushes; an older one does not say it, and gets
        dense pushes), and ``"tokens_ref": float``
        (the workers' mean tokens per step) to a worker whose count it holds
        followed by ``numel × 4`` raw float32 bytes of the global params —
        the pushed fragment's slice for a fragment push, the whole model
        otherwise (the download is never quantized — see
        ``should_quantize``).
        Failures are plain HTTP errors (500 processing / 503 at capacity),
        so a broken sync fails fast instead of wedging the worker.

    **Staged exchange** (a client with ``connections`` > 1): the same request
    and response bytes, each split over several connections, because one flow
    over a long path often carries a fraction of what the path can. Every
    request names the session ``S`` and the worker ``W``
    (``?session=S&worker=W``); a worker runs one exchange at a time, so a new
    session drops that worker's earlier ones.
      - A big request body goes up first. ``PUT /sync?...&offset=0&total=N``
        with no body opens the upload (503 when ``max_sessions`` uploads are
        open already); then ``PUT /sync?...&offset=O&total=N``, in parallel:
        bytes ``[O, O + Content-Length)`` of the body (``N`` bytes in all).
        Ranges must not overlap and must cover the body exactly.
      - ``POST /sync?...`` with no body once every byte is up, or with the
        body as usual when it was small: handled exactly as above. A big
        response is kept under ``S`` and only its header line is sent, with
        ``"staged": M`` (its remaining ``M`` bytes).
      - ``GET /sync?session=S&offset=O&length=L``, in parallel: those bytes of
        the response. The last one frees it.
    A 503 on the POST keeps the uploaded body for the retry. A session idle
    for ``request_timeout`` with nothing moving is dropped.

    **Security**: HTTP here is unauthenticated plaintext. Run on a trusted,
    isolated network (VPC / WireGuard or similar); anyone who can reach the
    port can read or poison the model.
    """

    def __init__(
        self,
        model: nn.Module,
        outer_optimizer: optim.Optimizer,
        port: int = 0,
        bind_host: str = "",
        advertise_host: Optional[str] = None,
        max_sessions: int = 128,
        request_timeout: float = 600.0,
        dylu_H: int = 0,
        dylu_timeout: float = 300.0,
        dylu_percentile: float = 0.9,
        heartbeat_timeout: float = 15.0,
        should_quantize: bool = False,
        grace_period: float = 0.0,
        checkpoint_path: Optional[str] = None,
        checkpoint_every: int = 10,
        num_fragments: int = 1,
    ) -> None:
        """
        Args:
            model: The global (outer) model on CPU. Its parameters are the
                authoritative weights shared across all workers.
            outer_optimizer: Outer optimizer bound to ``model.parameters()``.
            port: HTTP port serving /sync, /heartbeat and /status
                (0 = OS-assigned). Set explicitly so the single port can be
                pre-opened in firewalls / security groups and advertised
                statically.
            bind_host: interface to bind the HTTP server to (default: all).
            advertise_host: hostname/IP workers use to reach this server.
                Defaults to ``$TORCHFT_PS_ADVERTISE_HOST`` if set, otherwise
                ``socket.gethostname()`` — set explicitly for any multi-host
                deployment.
            max_sessions: cap on concurrently processing sync sessions;
                requests beyond it receive 503 so a flood of workers cannot
                exhaust server threads/RAM.
            request_timeout: socket timeout in seconds for each sync request;
                a dead peer occupies a handler thread for at most this long.
                This bounds a STALL, not the transfer: it must cover the
                longest the peer can go without moving a byte, which on a
                shared hub is a GIL-starvation window, not a bandwidth
                figure. A 4B model syncs ~21 GB per roundtrip (4.4 GB int8
                up, 16.3 GB fp32 down) at 350-500 MB/s while the relay
                fans out 8.8 GB checkpoints from the same process -- the
                old 60 s default timed out BOTH ends mid-body and killed
                the run. Defaults to 600 s.
            dylu_H: Maximum local steps H for Dynamic Local Updates (DyLU).
                Per the paper (Eq. 6), each worker w is assigned
                ``floor(v(w) / v_ref * H)`` steps (capped at H) so slower
                workers finish each window in roughly the same wall-clock
                time as the fastest workers, where ``v_ref`` is a high
                percentile of the recent speed pool (see ``dylu_percentile``).
                Set to 0 (default) to disable DyLU; workers keep their own
                ``sync_every`` unchanged.
            dylu_timeout: Seconds after which a worker that has not synced
                is removed from the active set W. Defaults to 300 s.
            dylu_percentile: Percentile of the speed pool used as the DyLU
                reference speed. Using a high percentile instead of the max
                keeps a single mis-measured outlier window from shrinking
                every worker's window until ``dylu_timeout`` expires it.
                Defaults to 0.9.
            heartbeat_timeout: Seconds without a heartbeat before a worker
                is considered departed and removed from the active set.
                Workers send heartbeats every ``heartbeat_interval`` seconds
                (configured on the worker side; default 2 s). Defaults to 15 s.
            should_quantize: If True, receive worker pseudo-gradients as
                blockwise symmetric int8 over the wire (~4× upload
                bandwidth reduction; one fp32 scale per parameter tensor,
                per-element error ≤ ``max|Δ_b|/254`` within each block).
                The server→worker parameter download always stays float32:
                quantizing the authoritative params would compound error
                into every worker's baseline each sync — only the
                worker→server pseudo-gradients are quantized, following the
                DiLoCo int8 practice. Must match the worker's
                ``should_quantize`` setting.
            grace_period: The longest the server waits after the first worker
                delivers pseudo-gradients (of one fragment) before applying
                them: workers arriving within the window are applied as one
                batch, and each gets the model with all of them (§3.3 of the
                paper). The wait adapts: it ends once every worker still in the
                run has pushed, and otherwise lasts until the last one due is
                expected, from its own gap between its pushes of that fragment,
                plus a tenth of ``grace_period``; it never waits for a worker
                that left (no heartbeat, or finished) or one not due within
                ``grace_period``. A worker that has not pushed that fragment
                twice yet, and any batch while the server knows no worker by
                name, gets the whole ``grace_period``. 0.0 (default) disables
                grace-period aggregation.
            checkpoint_path: File path for periodic server-state checkpoints
                (global model, outer optimizer state, revision, push ids and
                the server processes before this one). If the file exists at
                construction time, state is restored from it. None (default)
                disables checkpointing.
            checkpoint_every: Outer steps between checkpoints when
                ``checkpoint_path`` is set. Defaults to 10.
            num_fragments: Fragment-wise sync (Decoupled DiLoCo,
                arXiv 2604.21428). The model is partitioned into this many
                contiguous, numel-balanced fragments (:func:`_fragment_bounds`)
                and workers push/pull ONE fragment per (shortened) window on a
                staggered rotation — every transfer and per-push transient is
                model/num_fragments sized. Each fragment's outer step is exact:
                momentum, HeLoCo block correction and look-ahead are all
                per-parameter, so P fragment pushes commit bitwise the same
                state as one whole-model push of the same deltas. Must match
                the workers' ``num_fragments``. 1 (default) is the legacy
                whole-model protocol. With ``grace_period`` each fragment
                batches on its own.
        """
        self._lock = threading.Lock()
        self._model = model
        self._outer_optimizer = outer_optimizer
        self._param_names: List[str] = []
        self._param_shapes: List[torch.Size] = []
        self._param_numels: List[int] = []
        for name, p in model.named_parameters():
            self._param_names.append(name)
            self._param_shapes.append(p.shape)
            self._param_numels.append(p.numel())
        self._total_numel: int = sum(self._param_numels)
        self._params_by_name: Dict[str, nn.Parameter] = dict(
            model.named_parameters()
        )
        self._num_fragments: int = num_fragments
        self._frag_bounds: List[Tuple[int, int]] = _fragment_bounds(
            self._param_numels, num_fragments
        )
        self._frag_numels: List[int] = [
            sum(self._param_numels[a:b]) for a, b in self._frag_bounds
        ]

        self._quantize: bool = should_quantize
        self._grace_period: float = grace_period
        # The open grace batch of each fragment (see _GraceBatch).
        self._grace_batches: Dict[int, _GraceBatch] = {}
        self._grace_cond: threading.Condition = threading.Condition()
        # (worker, fragment) -> when its last push of that fragment came, and the
        # gap before that one (None after its first): when it is due next.
        self._arrivals: Dict[Tuple[str, int], Tuple[float, Optional[float]]] = {}
        self._dylu_H: int = dylu_H
        self._dylu_timeout: float = dylu_timeout
        self._dylu_percentile: float = dylu_percentile
        # DyLU speed pool: list of (v(w), timestamp) from all recent sessions.
        # Per-worker identity not needed — a pool percentile is sufficient.
        self._worker_speeds: List[Tuple[float, float]] = []
        # Heartbeat registry: worker_id → last_seen monotonic timestamp
        self._heartbeats: Dict[str, float] = {}
        # Workers that announced completion via /done. Kept apart from _heartbeats so a
        # finished worker can never be mistaken for a lost one (see the /done handler).
        self._finished: set[str] = set()
        self._heartbeat_timeout: float = heartbeat_timeout
        # Each worker's tokens per step, from its latest push that said them (see
        # "Weighting by tokens"); a worker that leaves is forgotten.
        self._tokens: Dict[str, int] = {}

        # Global-model revision: incremented on every committed outer step.
        self._revision: int = 0
        # Whole-model snapshots by revision, retained for delta downloads: a
        # worker asking for a delta names the revision it holds
        # (baseline_revision), and the delta is computed against the snapshot
        # SERVED at that revision. Bounded ring -- a baseline older than the
        # ring falls back to a full download, so eviction is never a
        # correctness problem, only a bandwidth one. 8 revisions of a 0.6B
        # model is ~19 GB on the hub.
        self._served: "OrderedDict[int, torch.Tensor]" = OrderedDict()
        self._served_max = 8
        self._applied_pushes: int = 0
        self._last_step_time: Optional[float] = None  # wall clock, for /status
        # One snapshot per FRAGMENT shared by all sessions until that
        # fragment's next commit (K concurrent syncs no longer cost K
        # model-size clones; the caches sum to at most one model copy).
        # P=1: key 0 is the whole model — the legacy behavior exactly.
        self._snapshot_cache: Dict[int, Tuple[int, torch.Tensor]] = {}
        # Exactly-once pushes: per worker, its newest committed push id and
        # the revision it landed at.
        self._applied_push_ids: "OrderedDict[str, Tuple[int, int]]" = OrderedDict()
        # This server process, and every one before it whose state this one
        # carries on: [gen, revision it started from] (see "Surviving a
        # restart"; _load_checkpoint prepends the saved ones).
        self._gen: str = uuid.uuid4().hex[:12]
        self._lineage: List[List[Any]] = [[self._gen, 0]]
        # Revision held by the last finished save, and the one a save in
        # progress captured (reported in every reply of a saving server).
        self._saved: Optional[int] = None
        self._saving: Optional[int] = None
        self._save_lock = threading.Lock()  # one writer at a time

        self._checkpoint_path: Optional[str] = checkpoint_path
        self._checkpoint_every: int = checkpoint_every
        self._last_checkpoint_revision: int = 0
        self._checkpoint_thread: Optional[threading.Thread] = None
        # Called with (path, revision) after each periodic save, on its thread
        # (panoengine.train.save_upload.PsUpload keeps it in the run's bucket).
        self.on_checkpoint: Optional[Callable[[str, int], None]] = None
        if checkpoint_path is not None and os.path.exists(checkpoint_path):
            self._load_checkpoint(checkpoint_path)

        self._advertise_host: str = _resolve_advertise_host(advertise_host)
        self._session_slots = threading.BoundedSemaphore(max_sessions)
        self._max_sessions = max_sessions
        self._shutdown_event = threading.Event()
        # Staged exchanges by session (see the class docstring): request bodies
        # being uploaded, and responses being downloaded. An uploaded body is
        # wire-sized (bf16: half the fp32 model) and held until its POST takes
        # it; at most max_sessions are open at once.
        self._uploads: Dict[str, _Staged] = {}
        self._replies: Dict[str, _Staged] = {}
        self._staged_lock = threading.Lock()
        self._staged_idle_s = request_timeout
        # The largest request body a push can have: a sparse_int8 one that
        # sends every value (5 bytes each, plus a scale and a count per
        # parameter) is bigger than an fp32 one, behind its header line.
        self._max_body = (
            _MAX_HEADER_BYTES + 5 * self._total_numel + 8 * len(self._param_numels)
        )
        # Streaming request path (grace_period == 0 only): pushes are read
        # chunk-by-chunk into ONE persistent, lazily-allocated buffer set instead
        # of fresh whole-model allocations per push. The buffers are shared, so
        # read+apply is serialized by this lock; that bounds the server's
        # per-push memory at ONE model copy total — independent of how many
        # workers push concurrently — at the cost of queueing uploads, a bounded
        # delay HeLoCo's staleness tolerance absorbs (it is also exactly what
        # max_sessions=1 would impose). Grace batching needs private per-worker
        # gradients, so it keeps the materializing path.
        self._stream_lock = threading.Lock()
        self._stream_bufs: Optional[Dict[str, torch.Tensor]] = None

        server_ref = self

        class _Handler(BaseHTTPRequestHandler):
            # Socket timeout for each request: bounds how long a dead peer
            # can park a handler thread (R7).
            timeout = request_timeout

            def do_POST(self) -> None:
                parsed = urlparse(self.path)
                if parsed.path != "/sync":
                    self._respond(400, b"unknown path")
                    return
                query = parse_qs(parsed.query)
                session = query.get("session", [None])[0]
                worker = query.get("worker", [None])[0]
                if not server_ref._session_slots.acquire(blocking=False):
                    self._busy()
                    return
                try:
                    # A staged session's body was uploaded already (do_PUT).
                    staged = (
                        None if session is None
                        else server_ref._take_body(session, worker)
                    )
                    body: BinaryIO = self.rfile if staged is None else staged
                    header = json.loads(
                        body.readline(_MAX_HEADER_BYTES)
                    )
                    is_full_sync = bool(header["flag"])
                    worker_id = header.get("worker_id")
                    push_id = header.get("push_id")
                    gen = header.get("gen")
                    resend = bool(header.get("resend"))
                    tokens = int(header.get("tokens") or 0)
                    if tokens < 0:
                        raise ValueError(f"a push of {tokens} tokens per step")
                    flat_grads: Optional[torch.Tensor] = None
                    stream_bufs: Optional[Dict[str, torch.Tensor]] = None
                    # Streaming read (grace off): land the body in the shared
                    # persistent buffers instead of fresh whole-model
                    # allocations — see _stream_body_into_bufs. Grace batching
                    # holds several workers' gradients at once, so it keeps the
                    # materializing read below.
                    use_streaming = (
                        is_full_sync and server_ref._grace_period == 0.0
                    )
                    fragment: Optional[int] = None
                    wire_dtype = header.get("dtype", "float32")
                    if is_full_sync:
                        numel = int(header["numel"])
                        # A fragmented server accepts only fragment pushes at
                        # its own P; a P=1 server only the legacy whole-model
                        # header. One spec field drives both ends, so any
                        # mismatch is a config bug — fail loudly.
                        if "fragment" in header:
                            client_p = int(header.get("num_fragments", 0))
                            if client_p != server_ref._num_fragments:
                                raise ValueError(
                                    f"num_fragments mismatch: client "
                                    f"{client_p}, server "
                                    f"{server_ref._num_fragments}"
                                )
                            fragment = int(header["fragment"])
                            if not 0 <= fragment < server_ref._num_fragments:
                                raise ValueError(
                                    f"fragment index {fragment} out of range "
                                    f"(num_fragments="
                                    f"{server_ref._num_fragments})"
                                )
                            expected_numel = server_ref._frag_numels[fragment]
                        else:
                            if server_ref._num_fragments != 1:
                                raise ValueError(
                                    "whole-model push to a fragmented server "
                                    f"(num_fragments="
                                    f"{server_ref._num_fragments})"
                                )
                            expected_numel = server_ref._total_numel
                        if numel != expected_numel:
                            raise ValueError(
                                f"pseudo-gradient numel mismatch: got {numel}, "
                                f"expected {expected_numel}"
                            )
                        # One int8 scale per parameter the push covers.
                        numels = (
                            server_ref._param_numels
                            if fragment is None
                            else server_ref._param_numels[
                                slice(*server_ref._frag_bounds[fragment])
                            ]
                        )
                        if use_streaming:
                            pass  # body is read under the stream lock below
                        elif wire_dtype == "int8":
                            scales = _bytes_to_tensor(
                                _read_exact(body, len(numels) * 4),
                                torch.float32,
                            )
                            q = _bytes_to_tensor(
                                _read_exact(body, numel), torch.int8
                            )
                            flat_grads = _dequantize_int8(q, scales, numels)
                        elif wire_dtype == "sparse_int8":
                            flat_grads = torch.empty(numel)
                            _read_sparse_int8(
                                body, numels, list(flat_grads.split(numels))
                            )
                        elif wire_dtype == "bfloat16":
                            flat_grads = _bytes_to_tensor(
                                _read_exact(body, numel * 2),
                                torch.bfloat16,
                            ).to(torch.float32)
                        elif wire_dtype == "float32":
                            flat_grads = _bytes_to_tensor(
                                _read_exact(body, numel * 4),
                                torch.float32,
                            )
                        else:
                            raise ValueError(
                                f"unsupported wire dtype {wire_dtype!r}"
                            )

                    if use_streaming:
                        # Shared buffers: read + apply as one exclusive
                        # section. The lock is released before the response is
                        # written — the snapshot is an immutable per-revision
                        # copy, so a slow reader can't stall the next apply.
                        with server_ref._stream_lock:
                            stream_bufs = server_ref._stream_body_into_bufs(
                                body, wire_dtype, fragment
                            )
                            resp, snapshot_flat = server_ref._handle_sync(
                                is_full_sync=is_full_sync,
                                worker_speed=float(header.get("speed", 0.0)),
                                baseline_revision=int(
                                    header.get("baseline_revision", 0)
                                ),
                                flat_grads=None,
                                pseudo_grads=stream_bufs,
                                fragment=fragment,
                                worker_id=worker_id,
                                push_id=push_id,
                                gen=gen,
                                tokens=tokens,
                                wire_dtype=wire_dtype,
                            )
                    else:
                        resp, snapshot_flat = server_ref._handle_sync(
                            is_full_sync=is_full_sync,
                            worker_speed=float(header.get("speed", 0.0)),
                            baseline_revision=int(
                                header.get("baseline_revision", 0)
                            ),
                            flat_grads=flat_grads,
                            fragment=fragment,
                            worker_id=worker_id,
                            push_id=push_id,
                            gen=gen,
                            tokens=tokens,
                            wire_dtype=wire_dtype,
                        )

                    if resend:
                        # A re-sent push's worker keeps its own parameters.
                        snapshot_flat = snapshot_flat[:0]
                    resp["numel"] = snapshot_flat.numel()
                    # bf16 download, sent only to a client that
                    # advertised `accept_dtype` in its push header, and the
                    # response always names its encoding in `dtype` (a client
                    # also uses the key's presence to learn this server takes
                    # bf16 uploads).
                    # fp32 on the wire carried precision the worker's bf16
                    # inner compute immediately discarded; the server's own
                    # master copy stays fp32, so each download's rounding is
                    # one bf16 ulp of the authoritative value, never
                    # cumulative.
                    # Delta download: the worker names the revision it holds
                    # and we ship only the CHANGE since then, int8-quantized --
                    # a delta is small-magnitude and zero-centered, so it earns
                    # the same treatment the pseudo-gradient upload gets. Only
                    # for whole-model exchanges (a fragment worker's baseline
                    # is mutated slice-by-slice and never matches a retained
                    # whole-model snapshot), and only while the baseline is
                    # still in the ring -- otherwise fall through to full.
                    base_rev = int(header.get("baseline_revision", -1))
                    delta_base = None
                    if (
                        header.get("accept_delta")
                        and snapshot_flat.numel() > 0
                        and fragment is None
                        and server_ref._num_fragments == 1
                        and server_ref._same_model_at(base_rev, gen)
                    ):
                        with server_ref._lock:
                            delta_base = server_ref._served.get(base_rev)
                    if delta_base is not None:
                        resp["dtype"] = "delta_int8"
                        resp["delta_from"] = base_rev
                        q, scales = _quantize_int8(
                            snapshot_flat - delta_base,
                            server_ref._param_numels,
                        )
                        body_bytes = (
                            _tensor_to_bytes(scales) + _tensor_to_bytes(q)
                        )
                        payload = memoryview(body_bytes)
                    elif header.get("accept_dtype") == "bfloat16":
                        resp["dtype"] = "bfloat16"
                        body_t = (
                            snapshot_flat.contiguous()
                            .to(torch.bfloat16).view(torch.uint16)
                        )
                        payload = memoryview(body_t.numpy()).cast("B")
                    else:
                        resp["dtype"] = "float32"
                        # Zero-copy body: a memoryview over the snapshot's own
                        # storage; converting would duplicate the whole-model
                        # response (2.2 GiB at 0.6B) per in-flight reply. The
                        # snapshot is a per-revision immutable copy, so writing
                        # from it directly is safe even after the cache moves
                        # on — our reference keeps this revision alive.
                        payload = memoryview(
                            snapshot_flat.contiguous().numpy()
                        ).cast("B")
                    if (
                        snapshot_flat.numel() > 0
                        and fragment is None
                        and server_ref._num_fragments == 1
                    ):
                        with server_ref._lock:
                            server_ref._served[resp["revision"]] = snapshot_flat
                            while len(server_ref._served) > server_ref._served_max:
                                server_ref._served.popitem(last=False)
                    if session is not None and payload.nbytes >= 2 * _PART_BYTES:
                        server_ref._stage_reply(session, worker, payload)
                        resp = {**resp, "staged": payload.nbytes}
                        self._respond(200, (json.dumps(resp) + "\n").encode())
                        return
                    head = (json.dumps(resp) + "\n").encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header(
                        "Content-Length", str(len(head) + payload.nbytes)
                    )
                    self.end_headers()
                    self.wfile.write(head)
                    self.wfile.write(payload)
                except Exception as exc:
                    # Fail the sync fast with a plain HTTP error: the worker
                    # drops the push and resyncs instead of wedging.
                    logger.exception("sync session failed")
                    if session is not None:
                        server_ref._drop_staged(session)
                    try:
                        self._respond(
                            500, f"{type(exc).__name__}: {exc}".encode()
                        )
                    except Exception:
                        pass  # peer already gone
                finally:
                    server_ref._session_slots.release()

            def do_PUT(self) -> None:
                """One byte range of a staged request body."""
                parsed = urlparse(self.path)
                if parsed.path != "/sync":
                    self._respond(400, b"unknown path")
                    return
                query = parse_qs(parsed.query)
                try:
                    session = query["session"][0]
                    nbytes = int(self.headers.get("Content-Length", 0))
                    view = server_ref._stage_range(
                        session, query.get("worker", [None])[0],
                        int(query["offset"][0]), nbytes, int(query["total"][0]),
                    )
                except _ServerBusy:
                    self._busy()
                    return
                except (KeyError, ValueError) as exc:
                    self._respond(400, f"{type(exc).__name__}: {exc}".encode())
                    return
                try:
                    _read_exact_into(self.rfile, view)
                except Exception:
                    logger.exception("staged upload failed")  # peer gone mid-body
                    if nbytes:
                        server_ref._staged_moved(server_ref._uploads, session, 0)
                    return
                # Counted before the 200: the client posts as soon as its last
                # range is answered. An empty request (the opening one) claims
                # no range.
                if nbytes:
                    server_ref._staged_moved(server_ref._uploads, session, nbytes)
                self._respond(200, b"ok")

            def do_GET(self) -> None:
                parsed = urlparse(self.path)
                if parsed.path == "/sync":
                    # One byte range of a staged response.
                    query = parse_qs(parsed.query)
                    session = query.get("session", [""])[0]
                    try:
                        length = int(query["length"][0])
                        view = server_ref._reply_range(
                            session, int(query["offset"][0]), length
                        )
                    except (KeyError, ValueError) as exc:
                        self._respond(400, f"{type(exc).__name__}: {exc}".encode())
                        return
                    moved = 0
                    try:
                        self.send_response(200)
                        self.send_header("Content-Type", "application/octet-stream")
                        self.send_header("Content-Length", str(length))
                        self.end_headers()
                        self.wfile.write(view)
                        moved = length
                    finally:
                        server_ref._staged_moved(server_ref._replies, session, moved)
                elif parsed.path == "/heartbeat":
                    wids = parse_qs(parsed.query).get("worker_id", [])
                    if not wids:
                        self._respond(400, b"missing worker_id")
                        return
                    worker_id = wids[0]
                    with server_ref._lock:
                        is_new = worker_id not in server_ref._heartbeats
                        server_ref._heartbeats[worker_id] = time.monotonic()
                        n = len(server_ref._heartbeats)
                    if is_new:
                        logger.info(f"Worker joined: {worker_id} ({n} active)")
                    self._respond(200, b"ok")
                elif parsed.path == "/done":
                    # A worker that finished its planned steps is NOT a lost worker.
                    # Without this the two are indistinguishable -- both simply stop
                    # heartbeating -- so a fast island that completed its run made the
                    # slower island's cohort gate block until it timed out.
                    wids = parse_qs(parsed.query).get("worker_id", [])
                    if not wids:
                        self._respond(400, b"missing worker_id")
                        return
                    with server_ref._lock:
                        server_ref._finished.add(wids[0])
                        server_ref._heartbeats.pop(wids[0], None)
                        server_ref._forget_worker_locked(wids[0])
                        n = len(server_ref._finished)
                    server_ref._wake_grace_batches()
                    logger.info(f"Worker finished: {wids[0]} ({n} done)")
                    self._respond(200, b"ok")
                elif parsed.path == "/status":
                    self._respond(
                        200,
                        json.dumps(server_ref.status()).encode(),
                        content_type="application/json",
                    )
                else:
                    self._respond(400, b"unknown path")

            def _respond(
                self, code: int, body: bytes, content_type: str = "text/plain"
            ) -> None:
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _busy(self) -> None:
                """503: every slot is taken; come back after Retry-After."""
                self.send_response(503)
                self.send_header("Retry-After", "1")
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, fmt: str, *args: Any) -> None:
                pass  # suppress default access-log noise

        self._server = _BoundHTTPServer((bind_host, port), _Handler)
        self._server.daemon_threads = True
        threading.Thread(
            target=self._server.serve_forever, daemon=True
        ).start()
        logger.info(f"Started AsyncDiLoCoServer on {self.address()}")

        # Daemon monitor that logs join/leave events and evicts stale entries
        threading.Thread(
            target=self._run_heartbeat_monitor, daemon=True
        ).start()

    # ------------------------------------------------------------------ #
    # Staged exchanges (see the class docstring).
    # ------------------------------------------------------------------ #

    def _start_session_locked(self, worker: Optional[str]) -> None:
        """Before a new session of ``worker``: drop its earlier ones (a worker
        runs one exchange at a time, so they are a push that failed midway),
        and every session idle for ``request_timeout`` with nothing moving."""
        cutoff = time.monotonic() - self._staged_idle_s
        for table in (self._uploads, self._replies):
            for session in [
                s for s, st in table.items()
                if (worker is not None and st.worker == worker)
                or (st.touched < cutoff and not st.in_flight)
            ]:
                del table[session]

    def _stage_range(
        self, session: str, worker: Optional[str], offset: int, nbytes: int, total: int
    ) -> memoryview:
        """Where one uploaded range of ``session``'s request body lands. The
        first request opens the upload (raises _ServerBusy when max_sessions
        are open); the body is allocated when its first bytes come."""
        if not 0 < total <= self._max_body:
            raise ValueError(f"a staged body of {total} bytes (at most {self._max_body})")
        if offset < 0 or nbytes < 0 or offset + nbytes > total:
            raise ValueError(f"bytes {offset}+{nbytes} of a {total}-byte body")
        with self._staged_lock:
            staged = self._uploads.get(session)
            if staged is None:
                self._start_session_locked(worker)
                if len(self._uploads) >= self._max_sessions:
                    raise _ServerBusy()
                staged = self._uploads[session] = _Staged(None, total, worker)
            elif staged.size != total:
                raise ValueError(f"session {session} is {staged.size} bytes, not {total}")
            if not nbytes:
                return memoryview(b"")
            if any(offset < end and start < offset + nbytes for start, end in staged.ranges):
                raise ValueError(f"bytes {offset}+{nbytes} overlap a range already sent")
            if staged.buf is None:
                staged.buf = bytearray(total)
            staged.ranges.append((offset, offset + nbytes))
            staged.in_flight += 1
            staged.touched = time.monotonic()
            return memoryview(staged.buf)[offset : offset + nbytes]

    def _staged_moved(
        self, table: Dict[str, _Staged], session: str, nbytes: int
    ) -> None:
        """A range finished: ``nbytes`` landed (an upload) or went out (a
        download), 0 when it failed. A response is freed once all of it went
        out."""
        with self._staged_lock:
            staged = table.get(session)
            if staged is None:
                return
            staged.in_flight -= 1
            staged.moved += nbytes
            staged.touched = time.monotonic()
            if table is self._replies and staged.moved >= staged.size:
                del table[session]

    def _take_body(self, session: str, worker: Optional[str]) -> Optional[_BufferReader]:
        """``session``'s uploaded request body, now the caller's; it must be
        complete. None when nothing was uploaded under ``session`` (its POST
        carries the body), which starts the session."""
        with self._staged_lock:
            staged = self._uploads.pop(session, None)
            if staged is None:
                self._start_session_locked(worker)
                return None
        # Claimed ranges never overlap, so all of them landing covers the body.
        if staged.buf is None or staged.in_flight or staged.moved != staged.size:
            raise ValueError(
                f"session {session}: {staged.moved} of {staged.size} bytes uploaded"
            )
        return _BufferReader(staged.buf)

    def _stage_reply(self, session: str, worker: Optional[str], payload: memoryview) -> None:
        """Keep ``session``'s response body for its ranged downloads."""
        with self._staged_lock:
            self._replies[session] = _Staged(payload, payload.nbytes, worker)

    def _reply_range(self, session: str, offset: int, length: int) -> memoryview:
        with self._staged_lock:
            staged = self._replies.get(session)
            if staged is None:
                raise KeyError(f"no staged response for session {session}")
            if offset < 0 or length < 0 or offset + length > staged.size:
                raise ValueError(f"bytes {offset}+{length} of a {staged.size}-byte response")
            staged.in_flight += 1
            staged.touched = time.monotonic()
        return staged.buf[offset : offset + length]

    def _drop_staged(self, session: str) -> None:
        with self._staged_lock:
            self._uploads.pop(session, None)
            self._replies.pop(session, None)

    def _port(self) -> int:
        return self._server.socket.getsockname()[1]

    def address(self) -> str:
        """URL workers POST syncs to. Pass to :class:`AsyncDiLoCo`."""
        return f"http://{self._advertise_host}:{self._port()}/sync"

    def heartbeat_address(self) -> str:
        """
        Return the URL workers should send heartbeats to (same port as the
        sync endpoint — one port to open and advertise).

        Pass this to :class:`AsyncDiLoCo` as ``heartbeat_address``::

            server = AsyncDiLoCoServer(model, outer_opt)
            with AsyncDiLoCo(server.address(), model, inner_opt, sync_every=100,
                             heartbeat_address=server.heartbeat_address()):
                ...
        """
        return f"http://{self._advertise_host}:{self._port()}/heartbeat"

    def status_address(self) -> str:
        """URL of the JSON status endpoint (see :meth:`status`)."""
        return f"http://{self._advertise_host}:{self._port()}/status"

    def status(self) -> Dict[str, Any]:
        """
        Liveness/progress snapshot for external supervisors (also served as
        JSON at ``/status``).
        """
        with self._lock:
            now = time.monotonic()
            cutoff = now - self._heartbeat_timeout
            active = {
                wid: round(now - ts, 3)
                for wid, ts in self._heartbeats.items()
                if ts >= cutoff
            }
            return {
                "active_workers": active,  # worker_id → heartbeat staleness (s)
                "worker_count": len(active),
                # Workers that completed their planned steps and left cleanly. A
                # cohort gate must count these as present: they are done, not lost.
                "finished_count": len(self._finished),
                "revision": self._revision,
                "applied_pushes": self._applied_pushes,
                "last_outer_step_time": self._last_step_time,
                "dylu_pool_size": len(self._worker_speeds),
                "num_fragments": self._num_fragments,
            }

    def shutdown(self) -> None:
        """Stop the HTTP server and the heartbeat monitor, releasing their
        threads and socket."""
        self._shutdown_event.set()
        self._server.shutdown()
        self._server.server_close()

    def _run_heartbeat_monitor(self) -> None:
        """
        Background daemon: evict workers whose heartbeats have expired and
        log the departure. Runs at half the heartbeat_timeout cadence so
        departures are detected within ~1.5× heartbeat_timeout of the last
        heartbeat (same trade-off as the Lighthouse eviction loop).
        """
        while not self._shutdown_event.wait(self._heartbeat_timeout / 2):
            departed: List[str] = []
            with self._lock:
                cutoff = time.monotonic() - self._heartbeat_timeout
                for wid, ts in list(self._heartbeats.items()):
                    if ts < cutoff:
                        del self._heartbeats[wid]
                        self._forget_worker_locked(wid)
                        departed.append(wid)
                n = len(self._heartbeats)
            if departed:
                self._wake_grace_batches()
            for wid in departed:
                logger.info(
                    f"Worker departed (no heartbeat): {wid} ({n} active)"
                )

    def _forget_worker_locked(self, worker_id: str) -> None:
        """What the server learned about a worker that left. Hold ``self._lock``."""
        self._tokens.pop(worker_id, None)
        for key in [k for k in self._arrivals if k[0] == worker_id]:
            del self._arrivals[key]

    def _wake_grace_batches(self) -> None:
        """A worker left: open grace batches stop waiting for it. Call without
        ``self._lock`` (a batch takes it inside ``_grace_cond``)."""
        with self._grace_cond:
            self._grace_cond.notify_all()

    def active_workers(self) -> Dict[str, float]:
        """
        Return ``{worker_id: last_seen_timestamp}`` for all workers whose
        most recent heartbeat arrived within ``heartbeat_timeout`` seconds.

        The timestamp is from ``time.monotonic()``; subtract from the current
        ``time.monotonic()`` to get the staleness in seconds.
        """
        with self._lock:
            cutoff = time.monotonic() - self._heartbeat_timeout
            return {
                wid: ts
                for wid, ts in self._heartbeats.items()
                if ts >= cutoff
            }

    def worker_count(self) -> int:
        """Number of workers currently sending heartbeats."""
        return len(self.active_workers())

    # ------------------------------------------------------------------ #
    # Checkpointing (R3)                                                  #
    # ------------------------------------------------------------------ #

    def save_checkpoint(self, path: str) -> int:
        """
        Atomically persist the server's authoritative state: global model,
        outer optimizer state, revision, push ids and the server processes
        this one carries on from. Tensors are cloned under the lock; the
        (slow) disk write happens outside it. Returns the revision saved.

        One save writes at a time. A save to this server's own
        ``checkpoint_path`` is announced to workers: ``saving`` from the
        moment it captures the state, ``saved`` once the file is in place.
        """
        with self._save_lock:
            ours = path == self._checkpoint_path
            with self._lock:
                state = {
                    "model": {
                        k: v.detach().clone()
                        for k, v in self._model.state_dict().items()
                    },
                    "outer_optimizer": _clone_tensors(
                        self._outer_optimizer.state_dict()
                    ),
                    "revision": self._revision,
                    "applied_pushes": self._applied_pushes,
                    "push_ids": {w: list(p) for w, p in self._applied_push_ids.items()},
                    "lineage": [list(g) for g in self._lineage],
                }
                if ours:
                    self._saving = self._revision
            try:
                tmp = f"{path}.tmp"
                os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
                torch.save(state, tmp)
                os.replace(tmp, path)
            except BaseException:
                if ours:
                    with self._lock:
                        self._saving = None
                raise
            if ours:
                # One step: a reply never shows this save as neither.
                with self._lock:
                    self._saving, self._saved = None, state["revision"]
        logger.info(f"Checkpointed server state at revision {state['revision']} to {path}")
        return state["revision"]

    def _load_checkpoint(self, path: str) -> None:
        state = torch.load(path, weights_only=True)
        self._model.load_state_dict(state["model"])
        self._outer_optimizer.load_state_dict(state["outer_optimizer"])
        self._revision = state["revision"]
        self._applied_pushes = state["applied_pushes"]
        # .get: older checkpoints have neither push ids nor processes (an
        # unknown one then stands for the process that wrote it).
        self._applied_push_ids = OrderedDict(
            (w, (int(p[0]), int(p[1]))) for w, p in state.get("push_ids", {}).items()
        )
        self._lineage = [list(g) for g in state.get("lineage", [[None, 0]])]
        self._lineage.append([self._gen, self._revision])
        self._saved = self._revision
        self._last_checkpoint_revision = self._revision
        logger.info(f"Restored server state at revision {self._revision} from {path}")

    def _maybe_checkpoint(self, *, final: bool = False) -> None:
        """Start a periodic save when one is due. It runs on its own thread, so the
        worker whose push made it due gets its response without waiting for the
        disk; while a save is still writing, the next one waits for a later
        revision. ``final``: at shutdown, save any revision not saved yet."""
        if self._checkpoint_path is None:
            return
        with self._lock:
            writing = (
                self._checkpoint_thread is not None
                and self._checkpoint_thread.is_alive()
            )
            behind = self._revision - self._last_checkpoint_revision
            due = not writing and (
                behind > 0 if final else behind >= self._checkpoint_every
            )
            if not due:
                return
            # Claim before saving so concurrent sessions don't double-save
            self._last_checkpoint_revision = self._revision
            self._checkpoint_thread = threading.Thread(
                target=self._periodic_checkpoint,
                args=(self._checkpoint_path,),
                name="ps-checkpoint",
                daemon=True,
            )
            self._checkpoint_thread.start()

    def _periodic_checkpoint(self, path: str) -> None:
        try:
            revision = self.save_checkpoint(path)
            if self.on_checkpoint is not None:
                self.on_checkpoint(path, revision)
        except Exception:
            logger.exception("periodic checkpoint failed; training continues")

    def checkpoint_final(self) -> None:
        """Start a save of the revisions since the last one (shutdown), unless a save
        is still writing; wait_for_checkpoint waits for it."""
        self._maybe_checkpoint(final=True)

    def wait_for_checkpoint(self, timeout: Optional[float] = None) -> None:
        """Block until the periodic save in flight, if any, has finished."""
        thread = self._checkpoint_thread
        if thread is not None:
            thread.join(timeout)

    # ------------------------------------------------------------------ #
    # Flat-buffer helpers (R1: one coalesced transfer per direction)      #
    # ------------------------------------------------------------------ #

    def _same_model_at(self, revision: int, gen: Optional[str]) -> bool:
        """Whether a worker's baseline at ``revision`` is the model this server
        process served at that revision, so a delta against it is safe. A
        restart reuses revision numbers: only a baseline from this process
        (same ``gen``) qualifies, or, for a worker that names no gen, one no
        restart could have replaced (at or before every restore point)."""
        if gen is not None:
            return gen == self._gen
        return all(revision <= start for _, start in self._lineage[1:])

    def _survived_to_locked(self, gen: str) -> int:
        """The revision up to which pushes made under server process ``gen``
        are in this state: the lowest restore point since that process (one
        this server does not know of: its own start). Must hold the lock."""
        gens = [g for g, _ in self._lineage]
        later = self._lineage[gens.index(gen) + 1:] if gen in gens else self._lineage[-1:]
        return min(start for _, start in later)

    def _frag_names(self, fragment: Optional[int]) -> List[str]:
        """The parameter names a push covers: one fragment's contiguous slice,
        or every parameter for whole-model (``fragment=None``; P=1 legacy)."""
        if fragment is None:
            return self._param_names
        a, b = self._frag_bounds[fragment]
        return self._param_names[a:b]

    def _stream_body_into_bufs(
        self, rfile: BinaryIO, wire_dtype: str, fragment: Optional[int] = None
    ) -> Dict[str, torch.Tensor]:
        """Read one push's body parameter-by-parameter into the persistent
        streaming buffers, returning them shaped like :meth:`_unflatten`'s dict.

        Caller must hold ``self._stream_lock`` (the buffers are shared) and have
        validated the header's numel. The values produced are BITWISE IDENTICAL
        to the materializing path: fp32 bytes land directly in the destination
        via readinto, and the int8 path applies the same per-parameter-block
        ``q.float() * scale`` that ``_dequantize_int8`` does — only the buffer
        they land in changes, from a fresh whole-model allocation per push to
        one reused set. Peak transient drops from O(model) per concurrent push
        to O(largest parameter) on the int8 path and O(socket chunk) on fp32.

        A fragment push fills (and returns) only that fragment's buffers; the
        rest of the lazily-allocated set is untouched.
        """
        if self._stream_bufs is None:
            self._stream_bufs = {
                name: torch.empty(shape, dtype=torch.float32)
                for name, shape in zip(self._param_names, self._param_shapes)
            }
        names = self._frag_names(fragment)
        numels = [self._params_by_name[n].numel() for n in names]
        bufs = {name: self._stream_bufs[name] for name in names}
        if wire_dtype == "int8":
            scales = _bytes_to_tensor(
                _read_exact(rfile, len(numels) * 4), torch.float32
            )
            for i, (name, n) in enumerate(zip(names, numels)):
                q = _bytes_to_tensor(_read_exact(rfile, n), torch.int8)
                torch.mul(q.float(), scales[i], out=bufs[name].view(-1))
        elif wire_dtype == "sparse_int8":
            _read_sparse_int8(rfile, numels, [bufs[n].view(-1) for n in names])
        elif wire_dtype == "bfloat16":
            for name, n in zip(names, numels):
                bufs[name].view(-1).copy_(
                    _bytes_to_tensor(
                        _read_exact(rfile, n * 2), torch.bfloat16
                    )
                )
        elif wire_dtype == "float32":
            for name in names:
                flat = bufs[name].view(-1)
                _read_exact_into(
                    rfile, memoryview(flat.numpy()).cast("B")
                )
        else:
            raise ValueError(f"unsupported wire dtype {wire_dtype!r}")
        return bufs

    def _unflatten(
        self, flat: torch.Tensor, fragment: Optional[int] = None
    ) -> Dict[str, torch.Tensor]:
        """Split one flat buffer into per-parameter views (no copies). With
        ``fragment`` set, the buffer covers only that fragment's slice."""
        a, b = (
            (0, len(self._param_names))
            if fragment is None
            else self._frag_bounds[fragment]
        )
        out: Dict[str, torch.Tensor] = {}
        offset = 0
        for name, shape, numel in zip(
            self._param_names[a:b],
            self._param_shapes[a:b],
            self._param_numels[a:b],
        ):
            out[name] = flat[offset : offset + numel].view(shape)
            offset += numel
        return out

    def _frag_snapshot_locked(self, fragment: int) -> torch.Tensor:
        """One fragment's flat snapshot, built at most once per commit TO THAT
        FRAGMENT (a commit only moves its own fragment's params and momentum,
        so other fragments' cached snapshots stay valid — the caches sum to at
        most one model copy). Must hold ``self._lock``."""
        cached = self._snapshot_cache.get(fragment)
        if cached is not None:
            return cached[1]
        names = self._frag_names(fragment)
        snap = self._build_snapshot_locked(names)
        flat = torch.cat(
            [snap[name].detach().reshape(-1).float() for name in names]
        )
        self._snapshot_cache[fragment] = (self._revision, flat)
        return flat

    def _snapshot_flat(
        self, fragment: Optional[int] = None
    ) -> Tuple[torch.Tensor, int]:
        """
        Return ``(flat_params, revision)`` — one fragment's slice, or the
        whole model when ``fragment`` is None (pull-only requests and the
        P=1 legacy protocol, where fragment 0 IS the whole model).
        """
        with self._lock:
            if fragment is not None or self._num_fragments == 1:
                return self._frag_snapshot_locked(fragment or 0), self._revision
            flat = torch.cat(
                [
                    self._frag_snapshot_locked(f)
                    for f in range(self._num_fragments)
                ]
            )
            return flat, self._revision

    def _build_snapshot_locked(
        self, names: List[str]
    ) -> Dict[str, torch.Tensor]:
        """
        Parameters to send back to workers, restricted to ``names`` (one
        fragment's slice, or all parameters). Must be called with
        ``self._lock`` held. Subclasses may override (e.g. HeLoCo's
        look-ahead shift).
        """
        return {name: self._params_by_name[name].data for name in names}

    # ------------------------------------------------------------------ #
    # Outer-step application                                              #
    # ------------------------------------------------------------------ #

    def _commit_step_locked(
        self,
        grads: Dict[str, torch.Tensor],
        fragment: int = 0,
        push: Optional[Tuple[str, int]] = None,
    ) -> None:
        """Apply one outer step over exactly the parameters in ``grads`` (one
        fragment's, or all of them). Must be called with ``self._lock`` held.
        ``push`` (worker_id, push_id) is recorded with the step and the
        revision it made, so a checkpoint never holds one without the other.
        A push whose id is applied already is skipped: a copy sent again can
        wait in the same grace batch as the first.

        ``zero_grad()`` leaves every other parameter's ``.grad`` as None and
        both outer optimizers skip None grads, so a single optimizer steps one
        fragment natively — momentum is per-parameter state.
        """
        if push is not None and push[1] <= self._applied_push_ids.get(push[0], (0, 0))[0]:
            return
        with torch.no_grad():
            for name, g in grads.items():
                p = self._params_by_name[name]
                p.grad = g.to(p.dtype)
        self._outer_optimizer.step()
        self._outer_optimizer.zero_grad()
        self._revision += 1
        self._applied_pushes += 1
        self._last_step_time = time.time()
        self._snapshot_cache.pop(fragment, None)
        if push is not None:
            worker_id, push_id = push
            self._applied_push_ids[worker_id] = (push_id, self._revision)
            self._applied_push_ids.move_to_end(worker_id)
            while len(self._applied_push_ids) > _PUSH_IDS_KEPT:
                self._applied_push_ids.popitem(last=False)

    def _apply_one(
        self,
        pseudo_grads: Dict[str, torch.Tensor],
        fragment: int = 0,
        push: Optional[Tuple[str, int]] = None,
        wire_dtype: str = "float32",
    ) -> None:
        """
        Apply one worker's pseudo-gradient as one outer step. Subclasses may
        override to transform the gradient first (e.g. HeLoCo block
        correction) as long as they end with ``_commit_step_locked``.
        ``wire_dtype`` is how the push came: a ``sparse_int8`` one is 0
        wherever it sent nothing.
        """
        with self._lock:
            self._commit_step_locked(pseudo_grads, fragment, push)

    def _record_speeds_locked(self, speeds: List[float]) -> None:
        """Add worker speeds to the DyLU pool. Must hold ``self._lock``."""
        if self._dylu_H <= 0:
            return
        now = time.monotonic()
        for spd in speeds:
            if spd > 0:
                self._worker_speeds.append((spd, now))

    def _pool_speed_locked(self) -> float:
        """
        DyLU reference speed: expire stale entries, then take the configured
        percentile of the pool (robust to a single outlier, unlike max).
        Must hold ``self._lock``.
        """
        cutoff = time.monotonic() - self._dylu_timeout
        self._worker_speeds = [
            (s, ts) for s, ts in self._worker_speeds if ts >= cutoff
        ]
        if not self._worker_speeds:
            return 0.0
        speeds = sorted(s for s, _ in self._worker_speeds)
        idx = math.ceil(self._dylu_percentile * (len(speeds) - 1))
        return speeds[idx]

    def _dylu_steps(self, worker_speed: float, pool_speed: float) -> int:
        """Recommended local steps for a worker (paper Eq. 6, capped at H)."""
        if self._dylu_H > 0 and worker_speed > 0 and pool_speed > 0:
            return min(
                self._dylu_H,
                max(1, int(worker_speed / pool_speed * self._dylu_H)),
            )
        return self._dylu_H  # 0 → disabled

    # ------------------------------------------------------------------ #
    # Grace-period aggregation                                            #
    # ------------------------------------------------------------------ #

    def _note_arrival_locked(self, worker_id: str, fragment: int) -> None:
        """A fresh push of ``fragment`` from ``worker_id`` came now (see
        ``_arrivals``). Hold ``self._lock``."""
        now = time.monotonic()
        last = self._arrivals.get((worker_id, fragment))
        self._arrivals[(worker_id, fragment)] = (
            now, None if last is None else now - last[0]
        )

    def _grace_wait_locked(self, batch: _GraceBatch, fragment: int) -> float:
        """How long after its first push ``batch`` closes (see ``grace_period``
        in the constructor). Hold ``self._lock``."""
        longest = self._grace_period
        live = (
            set(self._heartbeats) | {w for w, _ in self._arrivals}
        ) - self._finished
        if not live:
            return longest  # no worker known by name: the fixed window
        shortest = longest * _GRACE_MIN_SHARE
        wait: Optional[float] = None  # None: no worker still in the run is due
        for worker in live - {p[0] for p in batch.pushes if p is not None}:
            last, gap = self._arrivals.get((worker, fragment), (0.0, None))
            if gap is None:
                return longest  # not learned yet
            due = last + gap - batch.opened
            if -gap < due <= longest:  # due within the window, or a little late
                wait = max(wait or 0.0, due + shortest)
        return 0.0 if wait is None else min(max(wait, shortest), longest)

    def _grace_accumulate_and_wait(
        self,
        pseudo_grads: Dict[str, torch.Tensor],
        worker_speed: float,
        push: Optional[Tuple[str, int]] = None,
        fragment: int = 0,
        wire_dtype: str = "float32",
    ) -> Tuple[_GraceBatch, bool]:
        """Accumulate pseudo-grads into ``fragment``'s grace window and wait.

        Returns ``(batch, is_processor)``.  If ``is_processor`` is True the
        caller must process the batch and call :meth:`_grace_batch_publish`
        (with an error on failure) to unblock all waiting threads. At claim
        time the batch is detached from ``self._grace_batches`` so workers
        arriving after the processor election open a fresh batch instead of
        racing the processor's iteration of ``grads_list``. The close time is
        worked out again whenever a thread wakes: a push that completes the
        batch, or a worker leaving, closes it at once.

        Non-processor threads return only after the batch is published; they
        must check ``batch.error``.
        """
        i_am_processor = False
        with self._grace_cond:
            batch = self._grace_batches.get(fragment)
            if batch is None:
                batch = self._grace_batches[fragment] = _GraceBatch(
                    grads_list=[], speeds=[], pushes=[], dtypes=[],
                    opened=time.monotonic(),
                )
            batch.grads_list.append(pseudo_grads)
            batch.speeds.append(worker_speed)
            batch.pushes.append(push)
            batch.dtypes.append(wire_dtype)

            while not (batch.done or batch.claimed):
                with self._lock:
                    remaining = (
                        batch.opened
                        + self._grace_wait_locked(batch, fragment)
                        - time.monotonic()
                    )
                if remaining <= 0:
                    batch.claimed = True
                    # Detach: late arrivals open a fresh batch; grads_list is
                    # now safe for the processor to iterate without the lock.
                    del self._grace_batches[fragment]
                    i_am_processor = True
                    break
                self._grace_cond.wait(timeout=remaining)

            # Non-processor: another thread claimed it — wait for it to publish
            if not i_am_processor:
                while not batch.done:
                    self._grace_cond.wait()

        return batch, i_am_processor

    def _grace_batch_publish(
        self, batch: _GraceBatch, error: Optional[str] = None
    ) -> None:
        """Mark batch done (optionally with an error) and wake all waiters."""
        with self._grace_cond:
            batch.error = error
            batch.done = True
            self._grace_cond.notify_all()

    # ------------------------------------------------------------------ #
    # Sync processing                                                     #
    # ------------------------------------------------------------------ #

    @torch.profiler.record_function("async_diloco.handle_sync")
    def _handle_sync(
        self,
        is_full_sync: bool,
        worker_speed: float,
        baseline_revision: int,
        flat_grads: Optional[torch.Tensor],
        pseudo_grads: Optional[Dict[str, torch.Tensor]] = None,
        fragment: Optional[int] = None,
        worker_id: Optional[str] = None,
        push_id: Optional[int] = None,
        gen: Optional[str] = None,
        tokens: int = 0,
        wire_dtype: str = "float32",
    ) -> Tuple[Dict[str, Any], torch.Tensor]:
        """
        Process one worker sync (transport-independent core; the HTTP handler
        does the framing — see the class docstring for the wire format).

        Subclasses reuse this unchanged and customize behavior via
        :meth:`_apply_one` and :meth:`_build_snapshot_locked`.

        ``pseudo_grads`` short-circuits the unflatten for the streaming path,
        whose per-parameter dict already exists (the shared streaming buffers —
        caller holds ``_stream_lock`` for the duration of this call).

        ``fragment`` scopes a fragment push: the gradients cover that
        fragment's parameters and the returned ``flat_params`` is its slice.
        ``None`` is a whole-model sync (the P=1 protocol, and every
        pull-only request).

        ``worker_id``/``push_id`` make the push exactly-once; ``gen`` (the
        server process the worker's baseline came from) lets a restarted
        server refuse a push with what the worker needs to send its lost
        pushes again (see the class docstring, "Surviving a restart").
        ``tokens`` (the worker's tokens per step; 0: not said) feeds the mean
        a reply carries (see "Weighting by tokens"). ``wire_dtype`` (the
        push's ``dtype``) goes on to :meth:`_apply_one`.

        Returns ``({"new_steps", "revision", "applied", ...}, flat_params)``.
        """
        applied = False
        reply: Dict[str, Any] = {}
        push = (
            (worker_id, int(push_id))
            if worker_id is not None and push_id is not None
            else None
        )
        if is_full_sync:
            if pseudo_grads is None:
                assert flat_grads is not None
                # The HTTP handler already dequantized to fp32.
                pseudo_grads = self._unflatten(flat_grads, fragment)

            with self._lock:
                last = self._applied_push_ids.get(worker_id) if push else None
                # A worker naming a gen is stale when its baseline came from
                # another server process; one naming none, when its baseline
                # is ahead of this server (a restore from an older save).
                stale = (
                    gen != self._gen
                    if gen is not None
                    else baseline_revision > self._revision
                )
                dup = not stale and last is not None and push[1] <= last[0]
                if tokens and worker_id is not None:
                    self._tokens[worker_id] = tokens
                if worker_id is not None and not (stale or dup):
                    self._note_arrival_locked(worker_id, fragment or 0)
                if stale and gen is not None:
                    reply["restored"] = self._survived_to_locked(gen)
                    reply["applied_id"] = last[0] if last is not None else 0
            if dup:
                # Its reply was lost and it came again: applied once already.
                logger.info(
                    f"Push {push[1]} from {worker_id} was applied already; "
                    "not applying it again"
                )
                applied = True
                new_steps = self._dylu_H
                snapshot_flat, revision = self._snapshot_flat(fragment)
            elif stale and gen is not None:
                # From before this server process started (it restored from a
                # save, or started over): refused with what the worker needs
                # to send its own lost pushes again, and no parameters.
                logger.warning(
                    f"Refusing push {push_id} from {worker_id}: it is from "
                    "before this server restarted; it sends its pushes since "
                    f"revision {reply['restored']} again"
                )
                new_steps = self._dylu_H
                snapshot_flat, revision = torch.empty(0), self._revision
            elif stale:
                # Only possible after this server restored from an older
                # checkpoint: the pseudo-gradient is relative to params we no
                # longer have continuity with. Reject; the worker resyncs.
                logger.warning(
                    f"Rejecting push with baseline revision {baseline_revision} "
                    f"ahead of server revision {self._revision} "
                    "(server restored from checkpoint?)"
                )
                new_steps = self._dylu_H
                snapshot_flat, revision = self._snapshot_flat(fragment)
            elif self._grace_period > 0.0:
                batch, i_am_processor = self._grace_accumulate_and_wait(
                    pseudo_grads, worker_speed, push, fragment or 0, wire_dtype
                )

                if i_am_processor:
                    try:
                        # Update DyLU pool once for all workers in the batch
                        with self._lock:
                            self._record_speeds_locked(batch.speeds)
                            batch.pool_speed = self._pool_speed_locked()

                        # Apply each worker's update sequentially (paper
                        # Algorithm 2: θ ← sync(θ, w.update) in arrival order)
                        for grads, one, dtype in zip(
                            batch.grads_list, batch.pushes, batch.dtypes
                        ):
                            self._apply_one(grads, fragment or 0, one, dtype)

                        batch.snapshot_flat, batch.revision = (
                            self._snapshot_flat(fragment)
                        )
                    except Exception as exc:
                        self._grace_batch_publish(
                            batch, error=f"{type(exc).__name__}: {exc}"
                        )
                        raise
                    self._grace_batch_publish(batch)
                    self._maybe_checkpoint()

                if batch.error is not None:
                    # Fail this session too (HTTP 500) so its worker drops
                    # the push and resyncs.
                    raise RuntimeError(
                        f"grace batch processing failed: {batch.error}"
                    )

                applied = True
                snapshot_flat, revision = batch.snapshot_flat, batch.revision
                new_steps = self._dylu_steps(worker_speed, batch.pool_speed)
            else:
                with self._lock:
                    self._record_speeds_locked([worker_speed])
                    pool_speed = self._pool_speed_locked()
                self._apply_one(pseudo_grads, fragment or 0, push, wire_dtype)
                applied = True
                snapshot_flat, revision = self._snapshot_flat(fragment)
                new_steps = self._dylu_steps(worker_speed, pool_speed)
                self._maybe_checkpoint()
        else:
            snapshot_flat, revision = self._snapshot_flat()
            new_steps = self._dylu_H

        with self._lock:
            if applied and push is not None:
                reply["committed"] = self._applied_push_ids[worker_id][1]
            # Read after the commit: see _OwnPushes for why that matters.
            reply["rejoin"] = 1  # push ids and refusals with "restored" understood
            reply["sparse"] = 1  # sparse_int8 pushes understood
            reply["gen"] = self._gen
            if self._checkpoint_path is not None:
                reply["saved"], reply["saving"] = self._saved, self._saving
            if worker_id in self._tokens:  # see "Weighting by tokens": a first push weighs 1
                reply["tokens_ref"] = sum(self._tokens.values()) / len(self._tokens)
        reply.update(new_steps=new_steps, revision=revision, applied=applied)
        return reply, snapshot_flat


def _clone_tensors(obj: Any) -> Any:
    """Recursively clone all tensors in a state-dict-like structure."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().clone()
    if isinstance(obj, dict):
        return {k: _clone_tensors(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clone_tensors(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_tensors(v) for v in obj)
    return obj


@dataclasses.dataclass
class _InflightPush:
    """One background fragment exchange: launched at a fragment boundary,
    joined and adopted at the NEXT boundary (Decoupled DiLoCo's overlap —
    the roundtrip has a full fragment-window of inner steps to complete
    before anything blocks on it). Exactly one is outstanding at a time."""

    fragment: int
    thread: Optional[threading.Thread] = None
    # (flat_params, new_steps, revision, applied) from _session_roundtrip
    result: Optional[Tuple[torch.Tensor, int, int, bool]] = None
    error: Optional[BaseException] = None
    # The push's own part (baseline minus parameters at the send), kept so
    # the take can carry over what was trained since. None once the baseline
    # itself was moved to the parameters at the send (_shift_baseline).
    local: Optional[torch.Tensor] = None


@dataclasses.dataclass
class _Unacked:
    """A push whose reply never came: it may or may not have landed. Sent again
    as it was (same id), the server applies it at most once."""

    push_id: int
    payload: torch.Tensor  # flat fp32, before any wire encoding
    fragment: Optional[int]
    # ``payload`` = ``local`` (this worker's baseline minus its parameters
    # then), times its token weight, + ``owed`` (its pushes a restart lost,
    # weighted already) + ``residual`` (what this fragment's sparse pushes
    # left out); any may be None. A sparse push sends part of that sum:
    # ``payload`` is then the part, and ``wire`` its sparse_int8 body.
    local: Optional[torch.Tensor]
    owed: Optional[torch.Tensor]
    residual: Optional[torch.Tensor] = None
    wire: Optional[bytes] = None


class ParameterServerSavesFailing(RuntimeError):
    """The parameter server's saves keep failing, so this worker would have to
    hold more of its own pushes than it is allowed to."""


@dataclasses.dataclass
class _PushGroup:
    """Some of this worker's committed pushes, summed per fragment in fp32:
    the ones the save that claimed revision ``claim`` holds (None: no save has
    claimed them yet). ``newest`` is the revision the newest of them made."""

    claim: Optional[int]
    newest: int = -1
    sums: Dict[int, torch.Tensor] = dataclasses.field(default_factory=dict)


class _OwnPushes:
    """This worker's own committed pushes that no finished save holds yet, so
    that after a restart it can send exactly the ones the restore lost.

    Fed with each applied push: the revision it made and the server's
    ``saved`` / ``saving`` read after that commit. The server claims a save
    at its current revision, captures the state in the same step, and writes
    one save at a time, so a claim this worker had not seen came after every
    push it had filed: those all go in that claim's group (or, when ``saved``
    covers them all, are dropped). A group goes once a finished save covers
    its claim. Normally that leaves at most two groups (one claimed, one not
    yet); failed saves add one each, and past ``MAX_GROUPS`` the worker stops
    rather than guess.

    The restore point can be a save this worker never heard of, claimed and
    finished after its last reply; it then holds every push the worker filed.
    So a group is lost to a restore at ``s`` exactly when its newest push is
    after ``s`` (:meth:`lost_since`).
    """

    MAX_GROUPS = 3

    def __init__(self) -> None:
        self.claim: Optional[int] = None  # the newest claim seen
        self.groups: List[_PushGroup] = []

    def note(
        self,
        revision: int,
        fragment: int,
        payload: torch.Tensor,
        saved: Optional[int],
        saving: Optional[int],
    ) -> None:
        claims = [c for c in (saved, saving) if c is not None]
        newest = max(claims) if claims else None
        if newest is not None and (self.claim is None or newest > self.claim):
            if saved is not None and all(g.newest <= saved for g in self.groups):
                self.groups = []
            else:
                for g in self.groups:
                    if g.claim is None:
                        g.claim = newest
            self.claim = newest
        if saved is None or revision > saved:
            claim = (
                self.claim
                if self.claim is not None and revision <= self.claim
                else None
            )
            group = next((g for g in self.groups if g.claim == claim), None)
            if group is None:
                group = _PushGroup(claim)
                self.groups.append(group)
            group.newest = max(group.newest, revision)
            held = group.sums.get(fragment)
            group.sums[fragment] = (
                payload.float().clone() if held is None else held.add_(payload)
            )
        if saved is not None:
            self.groups = [
                g for g in self.groups if g.claim is None or g.claim > saved
            ]
        if len(self.groups) > self.MAX_GROUPS:
            raise ParameterServerSavesFailing(
                "the parameter server's saves keep failing: this worker would "
                f"have to hold {len(self.groups)} unsaved sets of its own "
                "pushes. Stopping, so a restart cannot lose them. Check the "
                "parameter server's disk."
            )

    def lost_since(self, restored: int) -> Dict[int, torch.Tensor]:
        """The sums, per fragment, of the pushes a restore at revision
        ``restored`` lost; forgets every push."""
        lost: Dict[int, torch.Tensor] = {}
        for g in self.groups:
            if g.newest > restored:
                for f, t in g.sums.items():
                    lost[f] = t if f not in lost else lost[f].add_(t)
        self.claim, self.groups = None, []
        return lost


class AsyncDiLoCo:
    """
    AsyncDiLoCo worker trainer.

    Wraps an inner training loop via a context manager. After every
    ``sync_every`` inner optimizer steps the worker:
      1. Computes pseudo-gradients: ``global_params - local_params``
      2. Pushes them to :class:`AsyncDiLoCoServer`
      3. Pulls the updated global parameters
      4. Resets the local model to the new global parameters

    Workers operate fully independently — no cross-worker communication. Each
    sync is a single worker-initiated HTTP request, so only worker→server
    reachability is required (workers may sit behind NAT).

    Fault tolerance: a failed sync never kills the training loop. The push is
    dropped, inner training continues on the current params, and the worker
    retries at subsequent window boundaries (with exponential backoff) using
    a pull-only resync once the server is reachable again.

    Example::

        server = AsyncDiLoCoServer(global_model, outer_optimizer)
        server_addr = server.address()

        with AsyncDiLoCo(server_addr, model, inner_optimizer, sync_every=100):
            for inputs, labels in dataloader:
                inner_optimizer.zero_grad()
                loss = criterion(model(inputs), labels)
                loss.backward()
                inner_optimizer.step()
    """

    def __init__(
        self,
        server_address: str,
        model: nn.Module,
        inner_optimizer: optim.Optimizer,
        sync_every: int,
        backup_device: Optional[torch.device] = None,
        fragment_update_alpha: float = 0.0,
        heartbeat_address: Optional[str] = None,
        heartbeat_interval: float = 2.0,
        should_quantize: bool = False,
        reset_inner_state: bool = False,
        resync_backoff_max: float = 60.0,
        sync_timeout: float = 600.0,
        busy_retries: int = 10,
        min_replicas: int = 0,
        min_replicas_timeout: float = 600.0,
        replica_pg: Optional[dist.ProcessGroup] = None,
        num_fragments: int = 1,
        wire_bf16: Optional[bool] = None,
        transient_retries: int = 2,
        connections: Optional[int] = None,
        tokens_per_step: Optional[int] = None,
        train_below_min_s: Optional[float] = None,
        sparse_push: Optional[float] = None,
        fragment_sync_delay: Optional[int] = None,
    ) -> None:
        """
        Args:
            server_address: HTTP address returned by
                :py:meth:`AsyncDiLoCoServer.address`.
            model: The local worker model (may live on GPU).
            inner_optimizer: Inner optimizer applied every step.
            sync_every: Number of inner steps between server syncs.
            backup_device: Device for storing the global parameter backup.
                Defaults to CPU.
            fragment_update_alpha: Blends local and global params after each
                sync: ``p = (1 - alpha) * global + alpha * local``.
                ``alpha=0`` (default): full reset to global params (standard DiLoCo).
                ``alpha=1``: keep fully local params (outer optimizer has no effect).
                With fragments, ``global`` also holds what was trained on the
                fragment since its send (see ``fragment_sync_delay``).
            heartbeat_address: URL returned by
                :py:meth:`AsyncDiLoCoServer.heartbeat_address`.
                When provided, a daemon thread pings this endpoint every
                ``heartbeat_interval`` seconds so the server can track
                which workers are active. Pass ``None`` (default) to
                disable heartbeats.
            heartbeat_interval: Seconds between heartbeat pings to the server.
                Must be well below the server's ``heartbeat_timeout``.
                Defaults to 2 s.
            should_quantize: If True, upload pseudo-gradients as blockwise
                symmetric int8 (~4× upload bandwidth reduction; the
                parameter download stays float32 — see
                ``AsyncDiLoCoServer.should_quantize``). Must match the
                server's setting.
            reset_inner_state: If True, clear the inner optimizer state after
                every sync. Standard DiLoCo persists inner AdamW state across
                windows (that persistence is load-bearing for convergence),
                so this defaults to False; enable only if you have evidence
                the reset helps for your workload.
            resync_backoff_max: Cap in seconds on the exponential backoff
                between resync attempts while the server is unreachable.
            sync_timeout: Socket timeout in seconds for each sync request.
                Must exceed the server's ``grace_period`` (the server holds
                the response while aggregating the batch) AND the longest
                the server can go without writing a byte -- see
                ``AsyncDiLoCoServer.request_timeout`` for why that is a
                GIL-starvation window on a shared hub, not a bandwidth
                figure. Defaults to 600 s.
            busy_retries: How many times to re-send a push the server refused
                with 503 (all ``max_sessions`` slots busy), waiting the
                advertised ``Retry-After`` between attempts. Retrying is what
                makes a session cap safe: without it the refusal reaches the
                sync catch-all, which DROPS the push and re-baselines, losing
                the window's pseudo-gradient. Set 0 to restore that old
                behavior.
            replica_pg: REPLICA MODE — a (gloo) process group spanning every
                rank of one multi-GPU/multi-node replica whose model may be
                DTensor-sharded (FSDP/TP/2-D; never pipeline-split — PP
                changes ``named_parameters()`` itself). The replica then
                behaves as ONE parameter-server worker: rank 0 of the group
                owns the HTTP session, the heartbeat identity, and the
                full-model CPU backup; window boundaries gather full
                parameter values (``DTensor.full_tensor()``), rank 0 does the
                roundtrip, broadcasts a status word all control flow keys off
                (so ranks can never diverge on adopt/resync decisions), then
                broadcasts the pulled params parameter-by-parameter for each
                rank to slice its own shard from. Every rank of the replica
                must construct and drive this object in lockstep (same
                ``sync_every``, same step cadence). ``None`` (default) is the
                single-process behavior, byte-for-byte.
            connections: How many parallel connections each exchange with the
                server opens (its staged exchange); ``None`` reads
                ``$PF_HUB_CONNECTIONS`` (default 1, one plain request).
            num_fragments: Fragment-wise sync with communication overlap
                (Decoupled DiLoCo, arXiv 2604.21428). ``sync_every`` stays the
                FULL cycle: the model is split into this many contiguous,
                numel-balanced fragments and every ``sync_every /
                num_fragments`` inner steps ONE fragment (rotating) is pushed
                in a BACKGROUND thread; its merged result is adopted at the
                NEXT fragment boundary while the next fragment's exchange is
                in flight — the roundtrip has a full fragment-window of steps
                to complete before anything blocks on it (fewer with
                ``fragment_sync_delay``). Requires
                ``sync_every % num_fragments == 0`` and must match the
                server's ``num_fragments``. 1 (default) is the legacy
                synchronous whole-model sync, byte-for-byte.
            transient_retries: How many times to send a push again, 1 s then
                2 s later, when its reply does not come (connection refused or
                dropped, timeout, HTTP 5xx). Only to a server that dedups push
                ids (it says so in every reply), so a push that landed before
                its reply was lost is not applied twice. A push still without
                a reply after that is kept and sent again at a later boundary
                instead of being dropped. Defaults to 2.
            tokens_per_step: Tokens this worker (the whole replica) trains per
                inner step. Each push then says them, and is weighted by them
                against the cohort's mean (see
                ``AsyncDiLoCoServer``, "Weighting by tokens"). ``None`` reads
                ``$PF_TOKENS_PER_STEP``; unset or 0, pushes carry no count and
                weigh as they always did.
            train_below_min_s: Mid-run, how long this worker trains on when
                fewer than ``min_replicas`` workers are left, before it stops
                with the reason. A worker that comes back (registers again)
                ends the count. ``None`` reads ``$PF_TRAIN_BELOW_MIN_S``;
                unset or 0, training pauses at the boundary and waits for the
                cohort as at startup (``min_replicas_timeout``).
            sparse_push: The fraction of each parameter tensor a push sends,
                from 0 to below 0.2 (from there up a whole int8 push is no
                bigger): only its values largest in magnitude, as int8
                (``sparse_int8`` in ``AsyncDiLoCoServer``'s wire format). What a
                push leaves out, and what int8 rounds off, is kept per fragment
                and added to that fragment's next push, so nothing is lost but
                the remainder at the end of training. It costs one more fp32
                copy of the model in this worker's memory. Only to a server
                that takes sparse pushes; an older one gets whole pushes.
                ``None`` reads ``$PF_SPARSE_PUSH``; unset or 0, pushes are
                whole.
            fragment_sync_delay: With ``num_fragments`` of 2 or more, how many
                inner steps this worker trains after it sends a fragment
                before it waits for the reply and takes the merged fragment
                back, from 1 to ``sync_every / num_fragments``. What it trained
                on that fragment meanwhile is carried over onto the merged
                fragment and goes with its next push. A shorter delay gives
                the exchange less time: the link must move a fragment's push
                and pull in that many steps or training waits. ``None`` reads
                ``$PF_FRAGMENT_SYNC_DELAY``; unset or 0, the whole window up
                to the next fragment send (torchft's ``fragment_sync_delay=0``
                is the opposite: it waits at once).
        """
        if num_fragments < 1:
            raise ValueError(
                f"num_fragments must be >= 1, got {num_fragments}"
            )
        if num_fragments > 1 and sync_every % num_fragments != 0:
            raise ValueError(
                f"sync_every ({sync_every}) must be divisible by "
                f"num_fragments ({num_fragments})"
            )
        self._server_address = server_address
        self._model = model
        self._inner_optimizer = inner_optimizer
        self._sync_every = sync_every
        self._fragment_update_alpha = fragment_update_alpha
        self._quantize = should_quantize
        # bf16 wire, negotiated: advertised in every header; a response that
        # NAMES its dtype proves the server bf16-capable, and uploads switch
        # too. Default on -- the exchange is link-limited so halving the bytes
        # halves the boundary, and the server's master copy stays fp32 so the 
        # rounding is one bf16 ulp
        # of the authoritative value, never cumulative. `wire_bf16=False`
        # keeps the wire bitwise fp32 (tests that assert exact equality;
        # debugging).
        # None -> honor $PF_WIRE_BF16 (default on). The knob exists for the
        # convergence study's fp32 CONTROL arm: the compressed wire is
        # default-on with no spec field, and islands can only reach a worker
        # constructor through their env. "0"/"false"/"off" disable.
        if wire_bf16 is None:
            wire_bf16 = os.environ.get("PF_WIRE_BF16", "1").strip().lower() not in (
                "0", "false", "off")
        self._wire_bf16 = wire_bf16
        self._server_bf16 = False
        self._connections = hub_connections() if connections is None else connections
        self._tokens_per_step = int(
            _env_number("PF_TOKENS_PER_STEP") if tokens_per_step is None else tokens_per_step
        )
        # Delta downloads ride the same knob as bf16 (wire_bf16=False means a
        # bitwise-fp32 wire, full stop). _have_baseline flips once
        # _global_params holds a WHOLE adopted model; the refresh counter
        # forces a full download every _delta_refresh_every-th exchange, which
        # bounds the drift a chain of quantized deltas can accumulate (each
        # delta is exact against the snapshot the SERVER holds, but the worker
        # holds the quantized reconstruction of it -- see _session_roundtrip).
        self._have_baseline = False
        self._delta_refresh_every = 8
        self._deltas_since_full = 0
        self._reset_inner_state = reset_inner_state
        self._sync_timeout = sync_timeout
        self._local_step = 0
        self._inner_steps = 0  # every inner step trained: the comm metrics' step
        # Communication accounting for the metrics sink (see _emit_comm_metrics):
        # per-exchange bytes and wall time, plus running totals, so a run reports
        # what it actually moved rather than an estimate.
        self._exchange_count = 0
        self._comm_seconds_total = 0.0
        self._comm_bytes_up_total = 0
        self._comm_bytes_down_total = 0
        self._hooks: List[Any] = []
        self._window_start: float = 0.0
        # Replica mode (see the docstring): rank 0 of `replica_pg` is the
        # replica's LEAD — the only rank that speaks to the server.
        self._replica_pg = replica_pg
        self._is_lead: bool = (
            replica_pg is None or dist.get_rank(replica_pg) == 0
        )
        self._lead_rank: Optional[int] = (
            None if replica_pg is None else dist.get_global_rank(replica_pg, 0)
        )
        backup = backup_device or torch.device("cpu")
        # The wire layout: DTensor .shape/.numel() are the GLOBAL shape, so
        # these match the server's own named_parameters() layout even when
        # this rank only holds a shard.
        self._param_names: List[str] = [
            name for name, _ in model.named_parameters()
        ]
        self._param_numels: List[int] = [
            p.numel() for _, p in model.named_parameters()
        ]
        self._total_numel: int = sum(self._param_numels)
        # Fragment-wise sync state: the SAME deterministic partition the
        # server derives (the wire carries only the fragment index).
        self._num_fragments: int = num_fragments
        self._frag_bounds: List[Tuple[int, int]] = _fragment_bounds(
            self._param_numels, num_fragments
        )
        self._frag_numels: List[int] = [
            sum(self._param_numels[a:b]) for a, b in self._frag_bounds
        ]
        self._frag_idx: int = 0
        self._inflight: Optional[_InflightPush] = None
        self._sync_delay = _fragment_sync_delay(
            fragment_sync_delay, sync_every, num_fragments
        )
        self._said_delay_too_long = False  # see _apply_dylu
        self._params_by_name: Dict[str, torch.Tensor] = dict(
            model.named_parameters()
        )
        # Full-model backup of the last-adopted global params: pseudo-gradients
        # are computed against it. Only the lead ever reads it, so followers
        # skip it entirely (a sharded rank couldn't cheaply fill it anyway).
        # Its CONTENT before the first pull is never read — __enter__ adopts
        # the server's params into it — so replica mode allocates empty; the
        # single-process path keeps the value snapshot for drivers that skip
        # __enter__ (e.g. the decentralized_rl HeLoCoRLClient pattern).
        self._global_params: Dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, p in model.named_parameters():
                if replica_pg is None:
                    self._global_params[name] = p.detach().to(backup).clone()
                elif self._is_lead:
                    self._global_params[name] = torch.empty(
                        tuple(p.shape), dtype=p.dtype, device=backup
                    )

        # Revision of the global model our params are based on (see
        # AsyncDiLoCoServer: lets the server detect pushes computed against a
        # baseline it no longer has continuity with).
        self._baseline_revision: int = 0

        # Failed-sync recovery state (see _step_post_hook)
        self._pending_resync: bool = False
        self._resync_at: float = 0.0
        self._resync_backoff: float = 1.0
        self._resync_backoff_max: float = resync_backoff_max
        self._busy_retries: int = busy_retries
        # Exactly-once pushes (see AsyncDiLoCoServer, "Surviving a restart").
        self._transient_retries: int = transient_retries
        self._push_seq: int = 0
        self._unacked: Optional[_Unacked] = None
        self._server_rejoin: bool = False  # the server said it takes push ids
        self._gen: Optional[str] = None  # the server process of our baseline
        self._reply: Dict[str, Any] = {}  # the last response's header
        self._own = _OwnPushes()
        # Per fragment (0 at P=1): own pushes a restart lost, not sent again
        # yet; they ride on that fragment's next push.
        self._owed: Dict[int, torch.Tensor] = {}
        # Sparse pushes (see sparse_push): per fragment, what its pushes left
        # out; the server says whether it takes them.
        self._sparse_push = _sparse_push(sparse_push, self._param_numels)
        self._server_sparse = False
        self._residual: Dict[int, torch.Tensor] = {}
        # The window right after a resync started from stale params and an
        # unusual boundary — exclude it from DyLU speed measurement.
        self._skip_speed_report: bool = False

        # Heartbeat: persistent daemon thread pinging the server while in context.
        # Disabled if heartbeat_address is None.
        self._heartbeat_interval = heartbeat_interval
        # Unique per instance (uuid, not a module counter): every worker
        # process must register under a distinct id, hostname-prefixed for
        # readable logs.
        self._worker_id: str = f"{socket.gethostname()}-{uuid.uuid4().hex[:8]}"
        # Replica mode: the LEAD is the replica's one worker identity — a
        # follower heartbeat would register the replica K times, and DyLU /
        # grace batching / rho=1/sqrt(K) all assume workers are replicas.
        if heartbeat_address is not None and self._is_lead:
            self._heartbeat_url: Optional[str] = (
                f"{heartbeat_address}?worker_id={self._worker_id}"
            )
        else:
            self._heartbeat_url = None
        self._heartbeat_stop: Optional[threading.Event] = None
        self._heartbeat_thread: Optional[threading.Thread] = None
        # Cohort gate (see _await_cohort). The status URL is the /sync address
        # with its path swapped -- the worker is handed /sync and /heartbeat,
        # never /status.
        self._min_replicas = int(min_replicas or 0)
        self._min_replicas_timeout = float(min_replicas_timeout)
        self._train_below_min_s = (
            _env_number("PF_TRAIN_BELOW_MIN_S")
            if train_below_min_s is None
            else train_below_min_s
        )
        self._below_min_since: Optional[float] = None  # monotonic, while below
        self._status_url: Optional[str] = (
            urlunparse(urlparse(server_address)._replace(path="/status", query=""))
            if server_address
            else None
        )

    def _await_cohort(self, startup: bool = True) -> None:
        """Block until ``min_replicas`` replicas are registered with the server.

        A registered "worker" in this module IS a replica -- only a replica's lead
        holds the HTTP session and heartbeat identity -- so the name matches
        torchft's lighthouse knob and the ``ft.min_replica_size`` spec field that
        feeds it. One vocabulary end to end.

        The parameter-server equivalent of torchft's lighthouse ``min_replicas``:
        heloco is asynchronous by design and a lone worker will happily train and
        push by itself, so a run whose whole point is cross-island synchronization
        can go green having synchronized NOTHING.

        Checked at STARTUP and again at every sync boundary, mirroring the
        lighthouse: ``min_replicas`` there gates every quorum, not just the first,
        so a cohort that shrinks mid-run stops training instead of quietly
        degrading to solo pushes. ``startup`` only changes the log wording. With
        ``train_below_min_s`` the boundaries use :meth:`_check_cohort` instead.

        Counts replicas, not ranks: a 4-GPU island registers once.

        CAVEAT for multi-GPU replicas: the gate is lead-only, so while the lead
        polls here its FOLLOWERS are already waiting in the boundary collective.
        Keep ``min_replicas_timeout`` below the replica process-group timeout, or
        the followers abort the collective before the lead gives up. Single-GPU
        replicas have no followers and are unaffected.

        Raises on timeout rather than training alone. A verification run must fail
        loudly when its premise does not hold; an operator who prefers a solo run
        sets min_replicas=0 (the default) and gets exactly the old behavior.
        """
        if self._min_replicas <= 1 or not self._is_lead:
            return
        if self._status_url is None:
            logger.warning(
                "min_replicas=%d requested but the server address yields no /status "
                "URL; starting without waiting for the cohort", self._min_replicas
            )
            return
        deadline = time.monotonic() + self._min_replicas_timeout
        last_seen = -1
        while True:
            count = self._cohort_count()
            if count >= self._min_replicas:
                if not startup or last_seen >= 0:
                    logger.info(
                        "cohort ready: %d/%d workers registered; %s",
                        count, self._min_replicas,
                        "starting training" if startup else "resuming training",
                    )
                return
            if count != last_seen and count >= 0:
                # Mirrors the lighthouse's "New quorum not ready, only have N
                # participants" line, so the wait is visible in the run's logs.
                logger.info(
                    "%s cohort: only have %d worker(s), need min_replicas %d",
                    "waiting for" if startup else "training paused, waiting for",
                    count, self._min_replicas,
                )
                last_seen = count
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"waited {self._min_replicas_timeout:.0f}s for {self._min_replicas} "
                    f"workers to register with the parameter server at "
                    f"{self._status_url}; only {max(count, 0)} present. Training alone "
                    f"would silently defeat the point of a multi-island run -- raise "
                    f"min_replicas_timeout if provisioning is just slow, or set "
                    f"min_replicas=0 to allow a solo run."
                )
            time.sleep(min(2.0, self._heartbeat_interval))

    def _check_cohort(self) -> None:
        """At a window boundary: is the cohort still ``min_replicas`` strong?

        With ``train_below_min_s`` the worker trains on below the floor for
        that long, counted from the first boundary that found it below, and
        then stops with the reason; a boundary that finds the cohort back ends
        the count. A probe that fails (server out of reach) changes nothing:
        the push path deals with that. Without it, the boundary waits as at
        startup (:meth:`_await_cohort`). Lead only, like the gate.
        """
        if self._train_below_min_s <= 0:
            self._await_cohort(startup=False)
            return
        if self._min_replicas <= 1 or not self._is_lead or self._status_url is None:
            return
        count = self._cohort_count()
        if count < 0:
            return
        if count >= self._min_replicas:
            if self._below_min_since is not None:
                logger.info(
                    "cohort back: %d/%d workers registered; training as before",
                    count, self._min_replicas,
                )
            self._below_min_since = None
            return
        now = time.monotonic()
        if self._below_min_since is None:
            self._below_min_since = now
            logger.warning(
                "only %d workers are left, fewer than the minimum cohort of %d; "
                "training goes on with them for up to %.0fs while the others come back",
                count, self._min_replicas, self._train_below_min_s,
            )
        elif now - self._below_min_since >= self._train_below_min_s:
            # The control plane recognises this wording to end the run: keep it.
            raise TimeoutError(
                f"training went on for {self._train_below_min_s:.0f}s with fewer "
                f"workers than the minimum cohort of {self._min_replicas}, and the "
                f"others did not come back (only {count} registered with the "
                f"parameter server). Stopping. Raise PF_TRAIN_BELOW_MIN_S to wait "
                f"longer, or lower the minimum cohort."
            )

    def _cohort_count(self) -> int:
        """Workers registered with the server, finished ones included; -1 when
        the server could not be asked."""
        assert self._status_url is not None
        try:
            with urllib.request.urlopen(self._status_url, timeout=10.0) as resp:
                snap = json.loads(resp.read())
                # finished_count matters as much as worker_count: an island that
                # completed its steps has left for a GOOD reason, and blocking on
                # it deadlocks the slower island's last boundary (run 9a64a0588dc3).
                return (int(snap.get("worker_count", 0))
                        + int(snap.get("finished_count", 0)))
        except Exception as e:  # noqa: BLE001 - the server may still be coming up
            logger.debug("cohort probe failed: %s", e)
            return -1

    def __enter__(self) -> "AsyncDiLoCo":
        # Start heartbeats before the initial pull: on a large model the pull
        # is the worker's longest silent phase and it should be visible to
        # the server for all of it.
        if self._heartbeat_url is not None:
            self._heartbeat_stop = threading.Event()
            self._heartbeat_thread = threading.Thread(
                target=self._run_heartbeat, daemon=True
            )
            self._heartbeat_thread.start()
        try:
            # Order matters: our own heartbeat must be running or we would never
            # count ourselves and every worker would wait for the others forever.
            self._await_cohort()
            self._initial_pull()
        except Exception:
            self._stop_heartbeat()
            raise
        self._hooks.append(
            self._inner_optimizer.register_step_post_hook(self._step_post_hook)
        )
        return self

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc_value: Optional[BaseException],
        traceback: Optional[TracebackType],
    ) -> bool:
        # Fragment mode: drain (never adopt) an in-flight exchange — the
        # process is shutting down and replica followers couldn't join the
        # adopt broadcast anyway.
        inflight = self._inflight
        thread = inflight.thread if inflight is not None else None
        if thread is not None:
            # Capped independently of _sync_timeout: that bounds a stall
            # mid-transfer (minutes), this is a discard on the way out.
            thread.join(timeout=min(self._sync_timeout, 60.0))
        self._inflight = None
        if exc_type is None and thread is not None and thread.is_alive():
            self._warn_dropped("its last push got no answer in time")
        elif exc_type is None:
            self._flush_owed()
        # Announce completion BEFORE the heartbeat stops: a peer still training reads
        # the cohort from /status, and a worker that simply goes quiet is
        # indistinguishable from one that crashed. Only on a clean exit -- an
        # exception here is a real loss and must keep blocking the cohort.
        if exc_type is None:
            self._announce_done()
        self._stop_heartbeat()
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
        return False

    def _flush_owed(self) -> None:
        """On a clean exit: one short try to land what this worker still owes
        the server, exactly once as ever: the push whose reply never came, and
        the pushes a restart lost that no later push of their fragment carried
        (with fragments, that push may not come before the end), sent whole
        with what that fragment's sparse pushes left out. What does not land
        is named in a warning. Lead only; a no-op on an older server."""
        if not self._server_rejoin or (self._unacked is None and not self._owed):
            return
        # The worker is done: no later exchange needs the usual patience, and
        # no later push would carry what a sparse one left out.
        self._transient_retries = 0
        self._sync_timeout = min(self._sync_timeout, _EXIT_FLUSH_TIMEOUT_S)
        self._sparse_push = 0.0
        try:
            if self._unacked is not None:
                self._resend_unacked()
            while self._owed:  # each push takes its fragment's sum out
                key = min(self._owed)
                self._push_roundtrip(0.0, None, key if self._num_fragments > 1 else None)
        except Exception as exc:  # noqa: BLE001 - never fail a finished run on this
            self._warn_dropped(f"the parameter server could not be reached ({exc})")
            return
        logger.info("AsyncDiLoCo sent the server what this worker still owed it")

    def _warn_dropped(self, why: str) -> None:
        """On the way out: name what this worker trained that may not have
        reached the server."""
        dropped = [f"fragment {f}'s pushes a restart lost" for f in sorted(self._owed)]
        if self._unacked is not None:
            u = self._unacked
            dropped.insert(0, f"push {u.push_id} (fragment {u.fragment or 0})")
        if dropped:
            logger.warning(
                "AsyncDiLoCo is stopping and %s; these windows of its training "
                "may never have reached the server: %s",
                why,
                "; ".join(dropped),
            )

    def _announce_done(self) -> None:
        """Tell the parameter server this worker finished its planned steps.

        Best-effort: a failure here costs a peer a cohort-timeout at worst, never
        correctness, so it must not raise on the way out of a successful run.
        """
        if self._status_url is None or not self._is_lead:
            return
        url = self._status_url.replace("/status", "/done")
        sep = "&" if "?" in url else "?"
        try:
            with urllib.request.urlopen(
                f"{url}{sep}worker_id={self._worker_id}", timeout=10.0
            ):
                pass
        except Exception as e:  # noqa: BLE001 - never fail a completed run on this
            logger.debug("done announcement failed: %s", e)

    def _stop_heartbeat(self) -> None:
        if self._heartbeat_stop is not None:
            self._heartbeat_stop.set()
        if self._heartbeat_thread is not None:
            self._heartbeat_thread.join(timeout=self._heartbeat_interval * 2)
            self._heartbeat_thread = None

    def _run_heartbeat(self) -> None:
        """
        Daemon thread: ping the server's /heartbeat endpoint every
        ``heartbeat_interval`` seconds while this worker is in context.

        Mirrors the ``_run_heartbeat`` loop in ``manager.rs`` (Lighthouse).
        Failures are logged at DEBUG and retried on the next tick — transient
        network hiccups should not kill the training loop.
        """
        assert self._heartbeat_stop is not None
        assert self._heartbeat_url is not None
        while not self._heartbeat_stop.wait(self._heartbeat_interval):
            try:
                with urllib.request.urlopen(
                    self._heartbeat_url, timeout=5.0
                ) as resp:
                    resp.read()
            except Exception as exc:
                logger.debug("Heartbeat failed (will retry): %s", exc)

    def _step_post_hook(
        self,
        _optim: optim.Optimizer,
        _args: Tuple[Any, ...],
        _kwargs: Dict[str, Any],
    ) -> None:
        self._local_step += 1
        self._inner_steps += 1
        # Fragment mode shortens the boundary cadence: one fragment syncs per
        # sync_every/P window, so a full rotation still moves the whole model
        # every sync_every steps (P=1: the legacy whole-model boundary).
        window = self._sync_every // self._num_fragments
        if self._local_step == self._sync_delay < window:
            self._take_inflight()
        if self._local_step < window:
            return

        # Lighthouse parity: min_replicas gates EVERY quorum there, so re-check the
        # cohort at every sync boundary here. Pushing into a cohort that has shrunk
        # below the floor is the silent-solo-training failure this exists to stop,
        # unless train_below_min_s allows it for a while.
        self._check_cohort()

        if self._replica_pg is not None:
            self._boundary_replica()
        elif self._pending_resync:
            # Server was unreachable on a previous boundary: send the failed
            # push again (or, to an older server, re-baseline pull-only) with
            # backoff, and keep training locally in the meantime.
            if time.monotonic() >= self._resync_at:
                self._try_resync()
        elif self._num_fragments > 1:
            self._boundary_fragment()
        else:
            try:
                self._sync()
            except ParameterServerSavesFailing:
                raise
            except Exception as exc:
                # A server/network failure must not kill the training loop.
                # The server may have committed the push before the reply
                # failed: a server that dedups push ids gets it again as it
                # was (applied once); an older one never sees it again, and
                # we re-baseline via a pull-only resync instead.
                logger.warning(
                    "AsyncDiLoCo sync failed; continuing local training "
                    "(will send it again or resync): %s",
                    exc,
                )
                self._pending_resync = True
                self._resync_backoff = 1.0
                self._resync_at = time.monotonic()

        self._local_step = 0
        self._window_start = time.monotonic()

    def _try_resync(self) -> None:
        """After a failed sync: send the failed push again to a server that
        dedups push ids, else attempt a pull-only re-baseline."""
        try:
            if self._unacked is not None and self._server_rejoin:
                self._resend_unacked()
            else:
                self._pull_global()
        except ParameterServerSavesFailing:
            raise
        except Exception as exc:
            self._resync_at = time.monotonic() + self._resync_backoff
            self._resync_backoff = min(
                self._resync_backoff * 2, self._resync_backoff_max
            )
            logger.warning(
                "AsyncDiLoCo resync failed (next attempt in %.0fs): %s",
                self._resync_at - time.monotonic(),
                exc,
            )
            return
        self._pending_resync = False
        self._resync_backoff = 1.0
        self._skip_speed_report = True
        logger.info(
            "AsyncDiLoCo resynced to server revision %d", self._baseline_revision
        )

    # ------------------------------------------------------------------ #
    # Fragment-wise sync (num_fragments > 1): staggered rotation with     #
    # overlapped communication (Decoupled DiLoCo, arXiv 2604.21428)       #
    # ------------------------------------------------------------------ #

    def _enter_resync(self) -> None:
        """Schedule a pull-only whole-model re-baseline (fragment paths: a
        failed or rejected fragment exchange invalidates the pipeline, and
        the pull refreshes every fragment's baseline at once)."""
        self._pending_resync = True
        self._resync_backoff = 1.0
        self._resync_at = time.monotonic()

    def _window_speed(self) -> float:
        """Inner steps/sec over the window just ended (0.0 right after a
        resync — that window started from stale params, exclude it from
        DyLU measurement)."""
        if self._skip_speed_report:
            self._skip_speed_report = False
            return 0.0
        elapsed = time.monotonic() - self._window_start
        return self._local_step / elapsed if elapsed > 0 else 0.0

    def _window_tokens(self) -> Optional[int]:
        """The tokens per inner step the window just ended trained, which its
        push says and is weighted by (per step, not per window: see
        ``AsyncDiLoCoServer``, "Weighting by tokens"); None when this worker
        does not know them."""
        return self._tokens_per_step or None

    def _token_weight(self, tokens: int) -> float:
        """A push's weight: its tokens per step over the cohort's mean, from
        the server's last reply. 1 while that mean does not hold this worker's
        own count yet (its first push), and against an older server."""
        ref = self._reply.get("tokens_ref")
        return tokens / float(ref) if ref else 1.0

    def _apply_dylu(self, new_steps: int) -> None:
        """Adopt a DyLU window-length recommendation. ``new_steps`` always
        means the FULL cycle; fragment mode rounds it to a multiple of P so
        the boundary cadence stays integral."""
        if new_steps > 0 and self._num_fragments > 1:
            new_steps = max(
                self._num_fragments,
                new_steps // self._num_fragments * self._num_fragments,
            )
        if new_steps > 0 and new_steps != self._sync_every:
            logger.info(
                f"AsyncDiLoCo DyLU: sync_every updated "
                f"{self._sync_every} → {new_steps}"
            )
            self._sync_every = new_steps
            window = new_steps // self._num_fragments
            if window < self._sync_delay and not self._said_delay_too_long:
                self._said_delay_too_long = True
                logger.warning(
                    "AsyncDiLoCo: the parameter server shortened the window to "
                    "%d steps per fragment, fewer than fragment_sync_delay (%d). "
                    "Each fragment now comes back at the next send. Said once.",
                    window,
                    self._sync_delay,
                )

    def _fragment_pseudo_grad(self, fragment: int) -> torch.Tensor:
        """Δ = θ_baseline − θ_local over ONE fragment's parameters, flat fp32
        CPU (the fragment-scoped form of :meth:`_sync`'s whole-model loop)."""
        a, b = self._frag_bounds[fragment]
        grad_chunks: List[torch.Tensor] = []
        with torch.no_grad():
            for name in self._param_names[a:b]:
                local_cpu = self._params_by_name[name].detach().cpu()
                grad_chunks.append(
                    (self._global_params[name] - local_cpu).reshape(-1).float()
                )
        return torch.cat(grad_chunks)

    def _launch_push(
        self, fragment: int, speed: float, flat_grads: torch.Tensor
    ) -> None:
        """Start one fragment exchange in the background. The 503 busy-retry
        loop lives inside _session_roundtrip and works unchanged there."""
        inflight = _InflightPush(fragment=fragment, local=flat_grads)
        tokens = self._window_tokens()

        def _run() -> None:
            try:
                inflight.result = self._push_roundtrip(
                    speed, flat_grads, fragment, tokens=tokens
                )
            except BaseException as exc:  # surfaced at join, never raised here
                inflight.error = exc

        inflight.thread = threading.Thread(
            target=_run, daemon=True, name=f"asyncdiloco-push-f{fragment}"
        )
        self._inflight = inflight
        inflight.thread.start()

    def _join_and_adopt_inflight(self) -> bool:
        """Join the outstanding fragment exchange (backpressure: blocks only
        if the roundtrip was slower than one fragment-window of training) and
        adopt its merged fragment. Returns False when this boundary must not
        launch a new push (failure or rejection → whole-model resync)."""
        inflight = self._inflight
        if inflight is None:
            return True  # first boundary of the pipeline: nothing in flight
        inflight.thread.join()
        # Cleared only now: until its push is done, _shift_baseline finds it.
        self._inflight = None
        if isinstance(inflight.error, ParameterServerSavesFailing):
            raise inflight.error
        if inflight.error is not None:
            logger.warning(
                "AsyncDiLoCo fragment sync failed; continuing local training "
                "(will send it again or resync): %s",
                inflight.error,
            )
            self._enter_resync()
            return False
        flat_params, new_steps, revision, applied = inflight.result
        if not applied:
            # Stale baseline (server checkpoint restore): EVERY fragment's
            # baseline is stale, so skip the fragment-sized response and
            # re-baseline the whole model via the resync path.
            logger.warning(
                "AsyncDiLoCo fragment push rejected by server (baseline "
                "revision %d); scheduling whole-model resync",
                self._baseline_revision,
            )
            self._skip_speed_report = True
            self._enter_resync()
            return False
        self._adopt_fragment(
            inflight.fragment, flat_params, revision, new_steps, inflight.local
        )
        return True

    def _adopt_fragment(
        self,
        fragment: int,
        flat_params: torch.Tensor,
        revision: int,
        new_steps: int,
        local: Optional[torch.Tensor],
    ) -> None:
        """Install one merged fragment into the baseline backup, and into the
        model with what this worker trained on it since its send carried over:
        ``p = merged + (p_now - p_send)``, ``p_send`` being the baseline minus
        the push's own part ``local`` (the baseline itself when None). That
        progress goes with the fragment's next push, so every step still
        lands once.

        With ``fragment_update_alpha`` > 0 the result lerps toward the
        parameter's current local value, which leaves the legacy blend
        between the merge and the parameters at the send, plus the carry.
        """
        a, b = self._frag_bounds[fragment]
        alpha = self._fragment_update_alpha
        with torch.no_grad():
            offset = 0
            for name in self._param_names[a:b]:
                p = self._params_by_name[name]
                n = p.numel()
                chunk = flat_params[offset : offset + n].view(p.shape)
                p.data.add_(
                    self._merged_since_send(name, chunk, local, offset).to(p.device),
                    alpha=1.0 - alpha,
                )
                offset += n
                self._global_params[name].copy_(chunk)
        self._baseline_revision = revision
        if self._reset_inner_state and fragment == self._num_fragments - 1:
            # Opt-in reset keeps its once-per-full-cycle cadence.
            self._inner_optimizer.state.clear()
        self._apply_dylu(new_steps)

    def _merged_since_send(
        self,
        name: str,
        merged: torch.Tensor,
        local: Optional[torch.Tensor],
        offset: int,
    ) -> torch.Tensor:
        """``merged - p_send`` for one parameter of the fragment taken back:
        what the merge moved it by from where this worker's push left off
        (see :meth:`_adopt_fragment`). Lead only."""
        sent_from = self._global_params[name]
        if local is not None:
            part = local[offset : offset + sent_from.numel()]
            sent_from = sent_from - part.view(sent_from.shape)
        return merged - sent_from

    def _take_inflight(self) -> None:
        """Adopt the fragment in flight ``fragment_sync_delay`` steps after
        its send, before the next fragment boundary. A failed exchange leaves
        the resync to that boundary. Replica mode: every rank calls this at
        the same step, so the lead's outcome broadcast stays lockstep."""
        if self._replica_pg is not None:
            self._join_replica_fragment()
        else:
            self._join_and_adopt_inflight()

    def _boundary_fragment(self) -> None:
        """One fragment boundary (single-process): adopt the previous
        fragment's merged result, then launch this fragment's exchange."""
        if not self._join_and_adopt_inflight():
            return
        fragment = self._frag_idx
        self._frag_idx = (fragment + 1) % self._num_fragments
        speed = self._window_speed()
        self._launch_push(fragment, speed, self._fragment_pseudo_grad(fragment))

    # ------------------------------------------------------------------ #
    # Replica mode (replica_pg): one PS session per multi-rank replica    #
    # ------------------------------------------------------------------ #

    # Broadcast words (lead -> followers). Action picks the boundary branch;
    # outcome picks the post-HTTP branch. _OUT_NONE: fragment mode's first
    # boundary — nothing in flight yet, nothing to adopt, proceed to launch.
    _ACT_SKIP, _ACT_SYNC, _ACT_RESYNC, _ACT_ABORT = 0, 1, 2, 3
    _OUT_FAIL, _OUT_ADOPT, _OUT_ADOPT_BLEND, _OUT_NONE, _OUT_ABORT = 0, 1, 2, 3, 4
    # Every rank stops on the lead's ParameterServerSavesFailing.
    _ABORT_MSG = "the parameter server's saves keep failing (see the replica lead's log)"

    def _bcast_words(self, words: List[int]) -> List[int]:
        """Broadcast small control integers from the lead. Every branch the
        replica takes around an HTTP attempt keys off these words — per-rank
        decisions (clocks, exceptions the followers never saw) would pick
        different branches and deadlock the next collective."""
        t = torch.tensor(
            words if self._is_lead else [0] * len(words), dtype=torch.int64
        )
        dist.broadcast(t, src=self._lead_rank, group=self._replica_pg)
        return t.tolist()

    def _boundary_replica(self) -> None:
        """One window boundary in replica mode: the lead decides the action
        (its resync clock is the replica's), everyone follows the broadcast."""
        act = self._ACT_SKIP
        if self._is_lead:
            if not self._pending_resync:
                act = self._ACT_SYNC
            elif time.monotonic() < self._resync_at:
                act = self._ACT_SKIP
            elif self._unacked is not None and self._server_rejoin:
                # Sending the failed push again changes no parameters, so the
                # lead does it alone; the replica syncs at the next boundary.
                try:
                    self._try_resync()
                except ParameterServerSavesFailing:
                    act = self._ACT_ABORT
            else:
                act = self._ACT_RESYNC
        (act,) = self._bcast_words([act])
        if act == self._ACT_ABORT:
            raise ParameterServerSavesFailing(self._ABORT_MSG)
        if act == self._ACT_SYNC:
            if self._num_fragments > 1:
                self._boundary_fragment_replica()
            else:
                self._sync_replica()
        elif act == self._ACT_RESYNC:
            self._resync_replica()

    @torch.profiler.record_function("async_diloco.sync_replica")
    def _sync_replica(self) -> None:
        """Replica-mode :meth:`_sync`: gather full values -> lead HTTP ->
        outcome broadcast -> adopt. Failure semantics mirror the
        single-process path (drop the push, pull-only resync later)."""
        need_local = self._fragment_update_alpha > 0.0
        blend_local: Dict[str, torch.Tensor] = {}
        grad_chunks: List[torch.Tensor] = []
        with torch.no_grad():
            for name, p in self._model.named_parameters():
                if need_local:
                    local = p.to_local() if isinstance(p, DTensor) else p
                    # Per-rank snapshot of the rank's OWN slice: the blend
                    # lerps each rank's post-adopt shard toward it.
                    blend_local[name] = local.detach().cpu().clone()
                # Collective for sharded params — every rank participates,
                # only the lead consumes the value (one param at a time, so
                # the GPU transient is the largest parameter, not the model).
                full = _full_value(p)
                if self._is_lead:
                    grad_chunks.append(
                        (self._global_params[name] - full.detach().cpu())
                        .reshape(-1)
                        .float()
                    )
                del full

        outcome, new_steps, revision = self._OUT_FAIL, 0, 0
        flat_params: Optional[torch.Tensor] = None
        if self._is_lead:
            logger.info(
                f"AsyncDiLoCo syncing after {self._sync_every} inner steps"
            )
            if self._skip_speed_report:
                speed = 0.0
                self._skip_speed_report = False
            else:
                elapsed = time.monotonic() - self._window_start
                speed = self._local_step / elapsed if elapsed > 0 else 0.0
            try:
                flat_params, new_steps, revision, applied = (
                    self._push_roundtrip(
                        speed, torch.cat(grad_chunks), tokens=self._window_tokens()
                    )
                )
                if applied:
                    outcome = (
                        self._OUT_ADOPT_BLEND if need_local else self._OUT_ADOPT
                    )
                else:
                    # Stale baseline (e.g. server checkpoint restore): the
                    # response is a pure re-baseline, never blended.
                    logger.warning(
                        "AsyncDiLoCo push rejected by server (baseline "
                        "revision %d); re-baselining to server revision %d",
                        self._baseline_revision,
                        revision,
                    )
                    self._skip_speed_report = True
                    outcome = self._OUT_ADOPT
            except ParameterServerSavesFailing:
                outcome = self._OUT_ABORT
            except Exception as exc:
                logger.warning(
                    "AsyncDiLoCo sync failed; continuing local training "
                    "(will send it again or resync): %s",
                    exc,
                )
                self._pending_resync = True
                self._resync_backoff = 1.0
                self._resync_at = time.monotonic()
        outcome, new_steps = self._bcast_words([outcome, new_steps])
        if outcome == self._OUT_ABORT:
            raise ParameterServerSavesFailing(self._ABORT_MSG)
        if outcome != self._OUT_FAIL:
            self._adopt_replica(
                flat_params,
                revision,
                new_steps,
                blend_local if outcome == self._OUT_ADOPT_BLEND else None,
            )

    def _boundary_fragment_replica(self) -> None:
        """One fragment boundary in replica mode. Phase 1 joins and adopts
        the previous fragment's exchange. Phase 2 gathers this fragment's
        pseudo-gradient with collectives on the MAIN thread, then only the
        lead's HTTP roundtrip runs in the background."""
        if not self._join_replica_fragment():
            return  # the resync path takes over at the next boundary

        fragment = self._frag_idx
        self._frag_idx = (fragment + 1) % self._num_fragments
        a, b = self._frag_bounds[fragment]
        grad_chunks: List[torch.Tensor] = []
        with torch.no_grad():
            for name in self._param_names[a:b]:
                # Collective for sharded params — every rank participates in
                # the same order, only the lead consumes the value.
                full = _full_value(self._params_by_name[name])
                if self._is_lead:
                    grad_chunks.append(
                        (self._global_params[name] - full.detach().cpu())
                        .reshape(-1)
                        .float()
                    )
                del full
        if self._is_lead:
            self._launch_push(
                fragment, self._window_speed(), torch.cat(grad_chunks)
            )

    def _join_replica_fragment(self) -> bool:
        """Replica-mode :meth:`_join_and_adopt_inflight`: the lead joins the
        outstanding fragment exchange and every rank adopts its result (every
        branch keys off broadcast words — per-rank decisions would diverge and
        deadlock the next collective). Returns False when the exchange failed
        or was rejected (whole-model resync)."""
        out, new_steps, frag_prev = self._OUT_NONE, 0, 0
        revision = 0
        flat_params: Optional[torch.Tensor] = None
        local: Optional[torch.Tensor] = None
        if self._is_lead:
            inflight = self._inflight
            if inflight is not None:
                inflight.thread.join()
                self._inflight = None  # only now, as in _join_and_adopt_inflight
                frag_prev, local = inflight.fragment, inflight.local
                if isinstance(inflight.error, ParameterServerSavesFailing):
                    out = self._OUT_ABORT
                elif inflight.error is not None:
                    logger.warning(
                        "AsyncDiLoCo fragment sync failed; continuing local "
                        "training (will send it again or resync): %s",
                        inflight.error,
                    )
                    self._enter_resync()
                    out = self._OUT_FAIL
                else:
                    flat_params, new_steps, revision, applied = inflight.result
                    if applied:
                        out = self._OUT_ADOPT
                    else:
                        logger.warning(
                            "AsyncDiLoCo fragment push rejected by server "
                            "(baseline revision %d); scheduling whole-model "
                            "resync",
                            self._baseline_revision,
                        )
                        self._skip_speed_report = True
                        self._enter_resync()
                        out = self._OUT_FAIL
        out, new_steps, frag_prev = self._bcast_words(
            [out, new_steps, frag_prev]
        )
        if out == self._OUT_ABORT:
            raise ParameterServerSavesFailing(self._ABORT_MSG)
        if out == self._OUT_ADOPT:
            self._adopt_replica_fragment(
                frag_prev, flat_params, revision, new_steps, local
            )
        return out != self._OUT_FAIL

    def _adopt_replica_fragment(
        self,
        fragment: int,
        flat_params: Optional[torch.Tensor],
        revision: int,
        new_steps: int,
        local: Optional[torch.Tensor],
    ) -> None:
        """Fragment-scoped :meth:`_adopt_replica`: the lead broadcasts, per
        parameter, what the merge moved it by from where the push left off
        (:meth:`_merged_since_send`, from its own ``local``); each rank adds
        its slice to its shard, carrying over what it trained since the send
        (see :meth:`_adopt_fragment`, alpha included)."""
        alpha = self._fragment_update_alpha
        a, b = self._frag_bounds[fragment]
        with torch.no_grad():
            offset = 0
            for name in self._param_names[a:b]:
                p = self._params_by_name[name]
                numel = p.numel()
                shape = tuple(p.shape)
                if self._is_lead:
                    merged = flat_params[offset : offset + numel].view(shape)
                    full = self._merged_since_send(name, merged, local, offset).float()
                    self._global_params[name].copy_(merged)
                else:
                    full = torch.empty(shape, dtype=torch.float32)
                offset += numel
                dist.broadcast(
                    full, src=self._lead_rank, group=self._replica_pg
                )
                if isinstance(p, DTensor):
                    shard = p.to_local()
                    chunk = (
                        full
                        if tuple(shard.shape) == shape
                        else full[_local_shard_slices(p)]
                    )
                else:
                    shard, chunk = p.data, full
                shard.add_(chunk.to(shard.device), alpha=1.0 - alpha)
                del full
        if self._is_lead:
            self._baseline_revision = revision
        if self._reset_inner_state and fragment == self._num_fragments - 1:
            self._inner_optimizer.state.clear()
        self._apply_dylu(new_steps)

    def _resync_replica(self) -> None:
        """Replica-mode :meth:`_try_resync`: pull-only re-baseline; backoff
        state lives on the lead alone."""
        outcome, new_steps, revision = self._OUT_FAIL, 0, 0
        flat_params: Optional[torch.Tensor] = None
        if self._is_lead:
            try:
                flat_params, new_steps, revision, _ = self._session_roundtrip(
                    flag=0.0, speed=0.0, flat_grads=None
                )
                outcome = self._OUT_ADOPT
            except Exception as exc:
                self._resync_at = time.monotonic() + self._resync_backoff
                self._resync_backoff = min(
                    self._resync_backoff * 2, self._resync_backoff_max
                )
                logger.warning(
                    "AsyncDiLoCo resync failed (next attempt in %.0fs): %s",
                    self._resync_at - time.monotonic(),
                    exc,
                )
        outcome, new_steps = self._bcast_words([outcome, new_steps])
        if outcome == self._OUT_FAIL:
            return
        self._adopt_replica(flat_params, revision, new_steps, None)
        if self._is_lead:
            self._pending_resync = False
            self._resync_backoff = 1.0
            self._skip_speed_report = True
            logger.info("AsyncDiLoCo resynced to server revision %d", revision)

    def _adopt_replica(
        self,
        flat_params: Optional[torch.Tensor],
        revision: int,
        new_steps: int,
        blend_local: Optional[Dict[str, torch.Tensor]],
    ) -> None:
        """Replica-mode :meth:`_adopt_global`: broadcast the pulled fp32
        params parameter-by-parameter (bounded follower memory — one full
        parameter at a time, never the flat model) and install each rank's
        own slice in place, sliced by the DTensor placement offsets."""
        with torch.no_grad():
            offset = 0
            for (name, p), numel in zip(
                self._model.named_parameters(), self._param_numels
            ):
                shape = tuple(p.shape)
                if self._is_lead:
                    full = flat_params[offset : offset + numel].view(shape)
                else:
                    full = torch.empty(shape, dtype=torch.float32)
                offset += numel
                dist.broadcast(
                    full, src=self._lead_rank, group=self._replica_pg
                )
                if isinstance(p, DTensor):
                    # to_local() shares storage: writes land in the model.
                    local = p.to_local()
                    chunk = (
                        full
                        if tuple(local.shape) == shape
                        else full[_local_shard_slices(p)]
                    )
                else:
                    local, chunk = p.data, full
                local.copy_(chunk)  # device move + dtype cast in one hop
                if blend_local is not None:
                    local.lerp_(
                        blend_local[name].to(local.device, local.dtype),
                        self._fragment_update_alpha,
                    )
                if self._is_lead:
                    self._global_params[name].copy_(full)
                del full
        if self._is_lead:
            self._baseline_revision = revision
        # A whole adopted model is what delta downloads reconstruct
        # against; fragment adopts never flip this.
        self._have_baseline = True
        if self._reset_inner_state:
            self._inner_optimizer.state.clear()
        # DyLU: new_steps arrives via the outcome broadcast, so every rank
        # moves to the same window length on the same boundary.
        self._apply_dylu(new_steps)

    def _pull_global_replica(self) -> None:
        """Replica-mode pull: failure raises on EVERY rank (so __enter__
        propagates consistently instead of stranding followers in a
        broadcast that will never come)."""
        outcome, new_steps, revision = self._OUT_FAIL, 0, 0
        flat_params: Optional[torch.Tensor] = None
        err: Optional[Exception] = None
        if self._is_lead:
            try:
                flat_params, new_steps, revision, _ = self._session_roundtrip(
                    flag=0.0, speed=0.0, flat_grads=None
                )
                outcome = self._OUT_ADOPT
            except Exception as exc:
                err = exc
        outcome, new_steps = self._bcast_words([outcome, new_steps])
        if outcome == self._OUT_FAIL:
            raise RuntimeError(
                "AsyncDiLoCo pull failed on the replica lead"
            ) from err
        self._adopt_replica(flat_params, revision, new_steps, None)

    # ------------------------------------------------------------------ #
    # Session plumbing                                                    #
    # ------------------------------------------------------------------ #

    # Bytes on the wire per element, by the dtype the header names.
    _WIRE_ITEMSIZE = {"float32": 4, "bfloat16": 2, "delta_int8": 1, "int8": 1}

    def _emit_comm_metrics(self, seconds: float, bytes_up: int,
                           bytes_down: int, fragment: Optional[int],
                           applied: bool = False) -> None:
        """One `PFMETRICS {json}` line per exchange.

        The control plane parses any PFMETRICS payload verbatim (numeric values,
        `step` required), so these keys reach the metrics store and the charts
        with no parser change. Communication used to be only INFERRABLE, by
        differencing step timestamps around a boundary — which cannot separate
        transfer time from the stall it causes, and cannot see bytes at all."""
        self._exchange_count += 1
        self._comm_seconds_total += seconds
        self._comm_bytes_up_total += bytes_up
        self._comm_bytes_down_total += bytes_down
        total = bytes_up + bytes_down
        payload = {
            # The inner steps trained when the exchange ended (0: the first
            # pull). A driver without inner steps (HeLoCoRLClient) counts
            # exchanges.
            "step": getattr(self, "_inner_steps", self._exchange_count),
            "comm/exchange": self._exchange_count,
            "comm/seconds": round(seconds, 4),
            "comm/bytes_up": bytes_up,
            "comm/bytes_down": bytes_down,
            "comm/bytes_total": total,
            # Effective goodput for THIS exchange: payload bytes over the
            # blocking round trip (a whole-model sync stops training for it).
            "comm/mbps": round(total * 8 / seconds / 1e6, 2) if seconds > 0 else 0.0,
            "comm/seconds_cumulative": round(self._comm_seconds_total, 3),
            "comm/gb_cumulative": round(
                (self._comm_bytes_up_total + self._comm_bytes_down_total) / 1e9, 4),
            # 1 when the server merged this exchange's push; 0 for a pull and
            # for a push it refused. A row alone does not say a window landed.
            "comm/applied": int(applied),
        }
        if fragment is not None:
            payload["comm/fragment"] = fragment
        logger.info("PFMETRICS %s", json.dumps(payload, sort_keys=True))

    def _session_roundtrip(
        self,
        flag: float,
        speed: float,
        flat_grads: Optional[torch.Tensor],
        fragment: Optional[int] = None,
        push_id: Optional[int] = None,
        resend: bool = False,
        tokens: Optional[int] = None,
        sparse: Optional[bytes] = None,
    ) -> Tuple[torch.Tensor, int, int, bool]:
        """
        One push/pull cycle: a single HTTP POST to the server's /sync
        endpoint (see :class:`AsyncDiLoCoServer` for the wire format).
        ``fragment`` scopes the push (and the returned params) to one
        fragment's slice; pull-only requests are always whole-model.
        A push with a ``push_id`` is sent again on a transient failure when
        the server dedups ids; ``resend`` asks for no parameters back.
        ``sparse`` is ``flat_grads`` as a sparse_int8 body, sent instead. The
        response's header is kept in ``self._reply``.

        Fragment mode runs this on a background thread — it only reads
        construction-time state plus ``_baseline_revision`` (an int read,
        benign against the main thread's adopt), and exactly one exchange is
        in flight at a time.

        Returns ``(flat_params, new_steps, revision, applied)``.
        """
        header: Dict[str, Any] = {
            "flag": int(flag),
            "speed": speed,
            "baseline_revision": self._baseline_revision,
        }
        # getattr, like _num_fragments below: some drivers build the client
        # through __new__ with only the fields they use.
        worker_id = getattr(self, "_worker_id", None)
        if worker_id is not None:
            header["worker_id"] = worker_id
        if push_id is not None:
            header["push_id"] = push_id
        if getattr(self, "_gen", None) is not None:
            header["gen"] = self._gen
        if resend:
            header["resend"] = 1
        if tokens:
            header["tokens"] = tokens
        if self._wire_bf16:
            # Download negotiation: an old server ignores this key and replies
            # fp32 with no `dtype` field; a new one replies bf16 AND names it.
            header["accept_dtype"] = "bfloat16"
            # Delta download: only when this worker holds a whole adopted
            # baseline the server can still have (fragment workers mutate the
            # baseline slice-wise and never qualify), and not on a refresh
            # round. The server falls back to full on its own whenever the
            # named revision has left its ring, so this is an offer, not a
            # demand.
            if (
                self._have_baseline
                and not resend
                and fragment is None
                and getattr(self, "_num_fragments", 1) == 1
                and self._deltas_since_full < self._delta_refresh_every
            ):
                header["accept_delta"] = 1
        expected_numel = (
            0
            if resend
            else self._total_numel
            if fragment is None
            else self._frag_numels[fragment]
        )
        body = b""
        if flat_grads is not None:
            header["numel"] = flat_grads.numel()
            numels = self._param_numels
            if fragment is not None:
                header["fragment"] = fragment
                header["num_fragments"] = self._num_fragments
                a, b = self._frag_bounds[fragment]
                numels = self._param_numels[a:b]
            if sparse is not None:
                header["dtype"] = "sparse_int8"
                body = sparse
            elif self._quantize:
                q, scales = _quantize_int8(flat_grads, numels)
                header["dtype"] = "int8"
                body = _tensor_to_bytes(scales) + _tensor_to_bytes(q)
            elif self._server_bf16:
                # The server named a dtype in an earlier response (the initial
                # pull, at the latest), so it understands bf16 uploads. Never
                # sent blind: a pre-bf16 server would 500 the push and the
                # catch-all in _step_post_hook would silently drop the window.
                header["dtype"] = "bfloat16"
                body = _bf16_bytes(flat_grads)
            else:
                header["dtype"] = "float32"
                body = _tensor_to_bytes(flat_grads)

        payload = (json.dumps(header) + "\n").encode() + body
        # Several connections: one staged session (see AsyncDiLoCoServer). A
        # big body goes up in parallel ranges first, once (a 503 on its opening
        # PUT is retried like one on the POST): a 503 on the POST re-sends only
        # the POST, and the upload's time counts in every attempt.
        session = uuid.uuid4().hex if self._connections > 1 else None
        post_body = payload
        staged_s = 0.0

        # 503 means "all session slots busy, come back" (the server's
        # max_sessions semaphore), NOT a failure: WAIT AND RETRY THE SAME PUSH.
        # Letting it escape would reach _step_post_hook's catch-all, which drops
        # the push and re-baselines — throwing away the whole window's
        # pseudo-gradient. That turns a capped-concurrency server (the memory fix
        # for a central PS) into silent training loss, so the cap is only safe
        # with this retry.
        # A push with an id is also sent again when its reply does not come:
        # only to a server that dedups ids, so one that landed before its
        # reply was lost is not applied twice. Every other error propagates.
        retries = (
            getattr(self, "_transient_retries", 0)
            if push_id is not None and getattr(self, "_server_rejoin", False)
            else 0
        )
        busy = transient = 0
        while True:
            # Times the BLOCKING round trip: upload, server-side outer step, and
            # the download the worker then adopts. With num_fragments=1 this is
            # exactly the training stall at a boundary.
            _comm_t0 = time.monotonic() - staged_s
            try:
                if session and post_body and _parts(len(post_body), self._connections) > 1:
                    # A fresh session per upload attempt: a retried one would
                    # overlap its own ranges claimed before the failure.
                    session = uuid.uuid4().hex
                    post_body = self._stage_upload(session, post_body)
                    staged_s = time.monotonic() - _comm_t0
                    if post_body:  # the server cannot stage: a plain exchange
                        session = None
                with self._sync_response(session, post_body) as (resp_header, resp):
                    numel = int(resp_header["numel"])
                    if "restored" in resp_header:
                        expected_numel = 0  # refused after a restart: no params
                    if numel != expected_numel:
                        raise ValueError(
                            f"global param numel mismatch: got {numel}, "
                            f"expected {expected_numel} — model/server mismatch?"
                        )
                    # A response that names its dtype is from a server that
                    # also takes bf16 uploads; remember for the next push.
                    self._server_bf16 = (
                        self._wire_bf16 and "dtype" in resp_header
                    )
                    self._server_rejoin = bool(resp_header.get("rejoin"))
                    self._server_sparse = bool(resp_header.get("sparse"))
                    self._reply = resp_header
                    if getattr(self, "_gen", None) is None and "gen" in resp_header:
                        self._gen = resp_header["gen"]  # our first reply's
                    if numel == 0:  # no parameters: a re-sent push or a refusal
                        flat_params = torch.empty(0)
                    elif resp_header.get("dtype") == "delta_int8":
                        if int(resp_header["delta_from"]) != self._baseline_revision:
                            raise ValueError(
                                "delta against revision "
                                f"{resp_header['delta_from']} but this worker "
                                f"holds {self._baseline_revision}"
                            )
                        scales = _bytes_to_tensor(
                            _read_exact(resp, len(self._param_numels) * 4),
                            torch.float32,
                        )
                        q = _bytes_to_tensor(
                            _read_exact(resp, numel), torch.int8
                        )
                        flat_params = self._baseline_flat() + _dequantize_int8(
                            q, scales, self._param_numels
                        )
                        self._deltas_since_full += 1
                    elif resp_header.get("dtype") == "bfloat16":
                        flat_params = _bytes_to_tensor(
                            _read_exact(resp, numel * 2), torch.bfloat16
                        ).to(torch.float32)
                    else:
                        flat_params = _bytes_to_tensor(
                            _read_exact(resp, numel * 4), torch.float32
                        )
                    if resp_header.get("dtype") != "delta_int8":
                        self._deltas_since_full = 0
                    # Downstream bytes from the dtype the server named: the body
                    # is streamed, so count it from the wire format rather than
                    # buffering it twice. delta_int8 also carries one fp32 scale
                    # per parameter.
                    _dt = resp_header.get("dtype", "float32")
                    _down = numel * self._WIRE_ITEMSIZE.get(_dt, 4)
                    if _dt == "delta_int8":
                        _down += len(self._param_numels) * 4
                    self._emit_comm_metrics(
                        time.monotonic() - _comm_t0,
                        len(payload),
                        _down + len(json.dumps(resp_header)) + 1,   # + its header line
                        fragment,
                        applied=bool(resp_header["applied"]),
                    )
                break
            except urllib.error.HTTPError as exc:
                if exc.code == 503 and busy < self._busy_retries:
                    busy += 1
                    # Honor Retry-After when the server sends it (it does:
                    # "1"), else fall back to the same delay.
                    try:
                        delay = float(exc.headers.get("Retry-After", 1.0))
                    except (TypeError, ValueError):
                        delay = 1.0
                    logger.debug(
                        "Server busy (503); retrying push in %.1fs "
                        "(attempt %d/%d)",
                        delay,
                        busy,
                        self._busy_retries,
                    )
                    time.sleep(min(delay, self._sync_timeout))
                    continue
                if exc.code == 503 or exc.code < 500 or transient >= retries:
                    raise
                error: BaseException = exc
            except (OSError, http.client.HTTPException, json.JSONDecodeError) as exc:
                if transient >= retries:
                    raise
                error = exc
            transient += 1
            logger.warning(
                "push %d got no reply (%s); sending it again in %ds",
                push_id,
                error,
                2 ** (transient - 1),
            )
            time.sleep(2 ** (transient - 1))
            # The server took (or dropped) the staged body: upload it again.
            session = uuid.uuid4().hex if self._connections > 1 else None
            post_body, staged_s = payload, 0.0

        return (
            flat_params,
            int(resp_header["new_steps"]),
            int(resp_header["revision"]),
            bool(resp_header["applied"]),
        )

    def _session_url(self, session: str) -> str:
        return f"{self._server_address}?session={session}&worker={self._worker_id}"

    def _stage_upload(self, session: str, payload: bytes) -> bytes:
        """Upload ``payload`` under ``session`` in parallel byte ranges ahead of
        its ``POST /sync``; returns what that POST carries then: nothing, or
        ``payload`` itself from a server too old to stage (which also drops
        this client to one connection). Raises HTTPError 503 while every
        upload slot is taken."""
        url = f"{self._session_url(session)}&total={len(payload)}"

        def put(start: int, end: int) -> None:
            request = urllib.request.Request(
                f"{url}&offset={start}", data=view[start:end],
                headers={"Content-Type": "application/octet-stream"}, method="PUT",
            )
            with urllib.request.urlopen(request, timeout=self._sync_timeout) as resp:
                resp.read()

        view = memoryview(payload)
        try:
            put(0, 0)  # opens the upload: a busy server says so before any bytes go
        except urllib.error.HTTPError as exc:
            if exc.code not in (404, 405, 501):
                raise
            logger.warning(
                "the parameter server cannot split a transfer over several "
                "connections (HTTP %d); using one", exc.code,
            )
            self._connections = 1
            return payload
        _in_parallel(put, _byte_ranges(len(payload), _parts(len(payload), self._connections)))
        return b""

    @contextlib.contextmanager
    def _sync_response(
        self, session: Optional[str], body: bytes
    ) -> Iterator[Tuple[Dict[str, Any], BinaryIO]]:
        """The header line and the rest of one ``POST /sync``'s response: read
        off its connection, or, when the server kept a staged ``session``'s
        big response, downloaded in parallel ranges first. Raises HTTPError as
        urlopen does (a 503 included)."""
        request = urllib.request.Request(
            self._server_address if session is None else self._session_url(session),
            data=body,
            headers={"Content-Type": "application/octet-stream"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self._sync_timeout) as resp:
            header = json.loads(resp.readline(_MAX_HEADER_BYTES))
            if "staged" not in header:
                yield header, resp
                return
        buf = bytearray(int(header["staged"]))
        view = memoryview(buf)

        def get(start: int, end: int) -> None:
            url = (f"{self._server_address}?session={session}"
                   f"&offset={start}&length={end - start}")
            with urllib.request.urlopen(url, timeout=self._sync_timeout) as part:
                _read_exact_into(part, view[start:end])

        _in_parallel(get, _byte_ranges(len(buf), max(1, _parts(len(buf), self._connections))))
        yield header, _BufferReader(buf)

    def _scope_names(self, fragment: Optional[int]) -> List[str]:
        """The parameters an exchange covers: one fragment's, or all."""
        if fragment is None:
            return self._param_names
        a, b = self._frag_bounds[fragment]
        return self._param_names[a:b]

    def _baseline_flat(self, fragment: Optional[int] = None) -> torch.Tensor:
        """This worker's adopted baseline (of one fragment, or all) as one flat
        fp32 tensor, in the canonical parameter order (the layout every wire
        payload uses)."""
        return torch.cat(
            [
                self._global_params[name].reshape(-1).float()
                for name in self._scope_names(fragment)
            ]
        )

    def _push_roundtrip(
        self,
        speed: float,
        grads: Optional[torch.Tensor],
        fragment: Optional[int] = None,
        *,
        tokens: Optional[int] = None,
    ) -> Tuple[torch.Tensor, int, int, bool]:
        """Push ``grads`` (this worker's baseline minus its parameters; None:
        nothing new) under a new id, with the pushes a restart lost that this
        fragment still owes. Until its reply comes it is kept, so a failed
        push is sent again later (:meth:`_resend_unacked`), not dropped.

        ``tokens`` (this worker's tokens per step) goes in the header and
        weights ``grads`` (:meth:`_token_weight`) before anything is kept:
        what is owed or sent again carries the weight it had, so it is never
        weighted twice.

        With ``sparse_push``, to a server that takes it, the push sends part
        of all that plus what this fragment's pushes before left out (see
        :func:`_sparsify_int8`), and keeps the rest for the next one. From
        here on ``payload`` is the part sent: what the server applies, what
        is sent again, and what a restart makes this worker owe.

        A refusal after a restart (``restored`` in the reply) is answered at
        once: the pushes it lost, and this one if it did not survive, go
        again as one fresh push, whose result is returned. An older server's
        refusal is returned as it came (``applied`` False). Lead only."""
        key = fragment or 0
        owed = self._owed.pop(key, None)
        sent = grads
        if grads is not None and tokens:
            weight = self._token_weight(tokens)
            sent = grads if weight == 1.0 else grads * weight
        payload = owed if sent is None else sent if owed is None else sent + owed
        residual = self._residual.get(key)
        if residual is not None:
            payload = payload + residual
        wire = None
        if self._sparse_push and self._server_sparse:
            numels = (
                self._param_numels
                if fragment is None
                else self._param_numels[slice(*self._frag_bounds[fragment])]
            )
            whole = payload
            payload, wire = _sparsify_int8(whole, numels, self._sparse_push)
            self._residual[key] = whole - payload
        else:
            self._residual.pop(key, None)  # carried whole by this push
        self._push_seq += 1
        push_id = self._push_seq
        self._unacked = _Unacked(
            push_id, payload, fragment, grads, owed, residual, wire
        )
        result = self._session_roundtrip(
            1.0, speed, payload, fragment, push_id=push_id, tokens=tokens,
            sparse=wire,
        )
        self._unacked = None
        reply = self._reply
        if result[3]:
            self._note_push(reply, key, payload)
            return result
        if "restored" not in reply:
            return result
        self._account_refusal(reply, push_id, payload, key)
        # ``grads`` is owed now: should the push below fail, the next one
        # carries only what this worker learns from here.
        self._shift_baseline(fragment, grads)
        if key in self._owed:
            return self._push_roundtrip(0.0, None, fragment)
        # Nothing of this fragment to send again: take the model as it is.
        flat_params, new_steps, revision, _ = self._session_roundtrip(
            0.0, 0.0, None
        )
        if fragment is not None:
            a, b = self._frag_bounds[fragment]
            start = sum(self._param_numels[:a])
            flat_params = flat_params[start : start + self._frag_numels[fragment]]
        return flat_params, new_steps, revision, True

    def _note_push(self, reply: Dict[str, Any], key: int, payload: torch.Tensor) -> None:
        """Remember an applied push until a finished save holds it (only a
        saving server that answers refusals with ``restored`` needs that)."""
        if self._server_rejoin and "saved" in reply and "committed" in reply:
            self._own.note(
                int(reply["committed"]), key, payload, reply["saved"], reply["saving"]
            )

    def _account_refusal(
        self, reply: Dict[str, Any], push_id: int, payload: torch.Tensor, key: int
    ) -> None:
        """The server restarted and refused push ``push_id``: owe, per
        fragment, this worker's pushes the restore lost, plus this one unless
        it survived. From now on this worker speaks to the new server."""
        restored = int(reply["restored"])
        lost = self._own.lost_since(restored)
        if push_id > int(reply.get("applied_id", 0)):
            lost[key] = payload if key not in lost else lost[key] + payload
        for f, t in lost.items():
            self._owed[f] = t if f not in self._owed else self._owed[f] + t
        self._gen = reply["gen"]
        self._have_baseline = False  # a baseline from before the restart
        logger.warning(
            "AsyncDiLoCo: the parameter server restarted and kept this worker's "
            "pushes up to revision %d; it sends its later ones again",
            restored,
        )

    def _shift_baseline(
        self, fragment: Optional[int], local: Optional[torch.Tensor]
    ) -> None:
        """Account a push's ``local`` part (baseline minus parameters then):
        the baseline becomes the parameters the push was computed from, so
        the next push carries only what this worker learned since."""
        if local is None:
            return
        with torch.no_grad():
            offset = 0
            for name in self._scope_names(fragment):
                base = self._global_params[name]
                chunk = local[offset : offset + base.numel()].view(base.shape)
                offset += base.numel()
                base.sub_(chunk.to(base.dtype))  # baseline - delta = local then
        # No longer a snapshot the server holds: the next download is full.
        self._have_baseline = False
        inflight = getattr(self, "_inflight", None)  # None: HeLoCoRLClient
        if inflight is not None and inflight.local is local:
            inflight.local = None  # its take carries over from this baseline

    def _resend_unacked(self) -> None:
        """Send the push whose reply never came again, as it was. Raises while
        the server is still out of reach; the push is then kept. Lead only.

        Applied (now, or before its reply was lost: either way once) or
        refused by a restarted server (which makes this worker owe it, unless
        it survived), it is accounted for. Either way this worker trains on
        from where the push left off: its baseline becomes the parameters the
        push was computed from, and its next push carries what it learned
        since, plus anything it owes."""
        u = self._unacked
        assert u is not None
        try:
            _, _, revision, applied = self._session_roundtrip(
                1.0, 0.0, u.payload, u.fragment,
                push_id=u.push_id, resend=True, sparse=u.wire,
            )
        except urllib.error.HTTPError as exc:
            if exc.code >= 500:
                # Busy, or failing mid-way (the first copy may have landed):
                # kept and sent again later, as on a dropped connection.
                raise
            # It answered, so it is up, and refused it as malformed: the push
            # is dropped and its progress rides on the next one, which starts
            # from the same baseline.
            self._unacked = None
            key = u.fragment or 0
            if u.owed is not None:
                self._owed[key] = u.owed if key not in self._owed else self._owed[key] + u.owed
            # What the fragment's pushes left out before this one, as it was.
            self._residual.pop(key, None)
            if u.residual is not None:
                self._residual[key] = u.residual
            logger.warning(
                "AsyncDiLoCo push %d failed on the server again (%s); its "
                "progress goes with the next push",
                u.push_id,
                exc,
            )
            return
        self._unacked = None
        reply = self._reply
        if applied:
            self._note_push(reply, u.fragment or 0, u.payload)
            self._baseline_revision = revision
        elif "restored" in reply:
            self._account_refusal(reply, u.push_id, u.payload, u.fragment or 0)
        self._shift_baseline(u.fragment, u.local)
        logger.info(
            "AsyncDiLoCo push %d is accounted for; training goes on from "
            "where it left off",
            u.push_id,
        )

    def _adopt_global(
        self,
        flat_params: torch.Tensor,
        revision: int,
        new_steps: int,
        blend_local: Optional[Dict[str, torch.Tensor]] = None,
    ) -> None:
        """Install newly pulled global params into the model and backup."""
        with torch.no_grad():
            offset = 0
            for name, p in self._model.named_parameters():
                n = p.numel()
                chunk = flat_params[offset : offset + n].view(p.shape)
                offset += n
                self._global_params[name].copy_(chunk)
                p.data.copy_(chunk.to(p.device))
                if blend_local is not None:
                    p.data.lerp_(
                        blend_local[name].to(p.device),
                        self._fragment_update_alpha,
                    )
        self._baseline_revision = revision
        # A whole adopted model is what delta downloads reconstruct
        # against; fragment adopts never flip this.
        self._have_baseline = True

        if self._reset_inner_state:
            # Optional deviation from DiLoCo (which persists inner state
            # across windows); see the constructor docstring.
            self._inner_optimizer.state.clear()

        self._apply_dylu(new_steps)

    def _pull_global(self) -> None:
        """Pull current global params (flag=0) and adopt them wholesale."""
        if self._replica_pg is not None:
            self._pull_global_replica()
            return
        flat_params, new_steps, revision, _ = self._session_roundtrip(
            flag=0.0, speed=0.0, flat_grads=None
        )
        self._adopt_global(flat_params, revision, new_steps)

    @torch.profiler.record_function("async_diloco.initial_pull")
    def _initial_pull(self) -> None:
        """Pull current global params from server without sending any pseudo-gradient.

        Called at __enter__ so the local model and _global_params are aligned
        with the server's authoritative weights before the first inner window starts.
        Also receives the server's DyLU H value as the initial sync_every hint.
        """
        self._pull_global()
        if self._sparse_push and self._is_lead and not self._server_sparse:
            logger.warning(
                "PF_SPARSE_PUSH (sparse_push) is set, but the parameter server is "
                "older and takes no sparse pushes; this worker sends whole pushes"
            )
        self._window_start = time.monotonic()

    @torch.profiler.record_function("async_diloco.sync")
    def _sync(self) -> None:
        """Push pseudo-gradients to server and pull new global params.

        Note: the outer step is committed on the server before the response is
        delivered. If the return transfer fails, the push is sent again under
        the same id (the server applies it at most once); an older server that
        keeps no ids never gets it again, and the caller
        (:meth:`_step_post_hook`) re-baselines via a pull-only resync instead.
        """
        logger.info(f"AsyncDiLoCo syncing after {self._sync_every} inner steps")

        if self._skip_speed_report:
            speed = 0.0
            self._skip_speed_report = False
        else:
            elapsed = time.monotonic() - self._window_start
            speed = self._local_step / elapsed if elapsed > 0 else 0.0

        # Snapshot local params for alpha blend (only needed when alpha > 0)
        need_local = self._fragment_update_alpha > 0.0
        local_params: Dict[str, torch.Tensor] = {}
        grad_chunks: List[torch.Tensor] = []
        with torch.no_grad():
            # self._param_names (fixed insertion-order list) guarantees the
            # flat layout matches the server's named_parameters() order.
            for name, p in self._model.named_parameters():
                local_cpu = p.detach().cpu()
                if need_local:
                    local_params[name] = local_cpu
                grad_chunks.append(
                    (self._global_params[name] - local_cpu).reshape(-1).float()
                )
        flat_grads = torch.cat(grad_chunks)

        flat_params, new_steps, revision, applied = self._push_roundtrip(
            speed, flat_grads, tokens=self._window_tokens()
        )

        if not applied:
            # Server rejected the push (stale baseline, e.g. after a server
            # checkpoint restore): treat the response as a pure resync.
            logger.warning(
                "AsyncDiLoCo push rejected by server (baseline revision %d); "
                "re-baselining to server revision %d",
                self._baseline_revision,
                revision,
            )
            self._adopt_global(flat_params, revision, new_steps)
            self._skip_speed_report = True
            return

        self._adopt_global(
            flat_params,
            revision,
            new_steps,
            blend_local=local_params if need_local else None,
        )
