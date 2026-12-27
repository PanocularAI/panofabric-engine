# Copyright (c) Panocular AI.
#
# A replica's GPU health, for the gateway in front of it. ASGI middleware for the
# replica's vLLM server:
#
#   python -m vllm.entrypoints.openai.api_server ... \
#       --middleware panoengine.serve.gpu_health.GpuHealthRoute \
#       --middleware panoengine.serve.upstream_guard.UpstreamKeyGuard
#
# (vLLM wraps the app in each --middleware in turn, so the last one listed sees a
# request first: listed before the key guard, the route asks for the key too.)
# adds GET /gpu/health, which reads this process's GPUs with NVML and answers 200 with
#   {"state": "healthy" | "unhealthy" | "unknown", "fault": <code> | null,
#    "detail": <words> | null, "gpus": [<one reading per GPU>]}
# The gateway reads it beside /health and stops sending an unhealthy replica new
# requests (gateway/fleet.py). A reading also says how hard the GPU works (load, memory,
# temperature, power), which the gateway passes on to the control plane. The route always
# answers 200: a fault is not a dead server, and /health keeps vLLM's own meaning. "unknown"
# (no NVML: no NVIDIA driver, or an AMD node; or a read that failed or took too long) never
# drains anything.
#
# The rule (`verdict`): a GPU is unhealthy when it shows one of these.
#   gpu_lost       NVML answers NVML_ERROR_GPU_IS_LOST for it: "the target GPU has
#                  fallen off the bus or is otherwise inaccessible" (NVML API
#                  reference, Return values).
#   gpu_ecc        Uncorrectable ECC errors since the driver loaded:
#                  nvmlDeviceGetTotalEccErrors(UNCORRECTED, VOLATILE) > 0. "Volatile
#                  counts are reset each time the driver loads" (nvmlEccCounterType_t);
#                  an uncorrectable error ends the work that hit it and the GPU wants a
#                  reset (NVIDIA GPU Memory Error Management, XID 48).
#   gpu_row_remap  Memory a GPU reset must repair: nvmlDeviceGetRemappedRows reports a
#                  pending remap ("a reset will be required to actually remap the
#                  row") or a failed one ("a row remapping ever failed"), or, before
#                  Ampere, nvmlDeviceGetRetiredPagesPendingStatus reports pages
#                  "pending retirement and need a reboot to fully retire".
#   gpu_throttle   A hardware slowdown held for THROTTLE_S: the HW slowdown, HW thermal
#                  slowdown or HW power brake bit of nvmlDeviceGetCurrentClocksEventReasons
#                  ("reducing the core clocks by a factor of 2 or more"; an indicator of
#                  a temperature too high or an external power brake). NVIDIA notes the
#                  bit "may be also reported during PState or clock change", so a brief
#                  one counts for nothing. The software power cap and software thermal
#                  bits are a loaded GPU's normal state and count for nothing.
# A field the GPU does not support (no ECC on a consumer card, no row remapping before
# Ampere) is no signal either way.
#
# Which GPUs: NVML lists every GPU on the machine, whatever CUDA_VISIBLE_DEVICES says,
# so the ones read are those CUDA_VISIBLE_DEVICES names, by index or GPU- UUID (all of
# them when it is unset, as in a container given only its own). An index is taken as
# NVML's, which matches CUDA's on a machine of one GPU model (CUDA orders the fastest
# first, NVML by PCI bus); a MIG name reads every GPU.

from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import Awaitable, Callable, Mapping, MutableMapping, Sequence
from dataclasses import asdict, dataclass
from functools import cache
from typing import Any, Literal, Protocol

ROUTE = "/gpu/health"
# A hardware slowdown counts once it has held this long.
THROTTLE_S = 60.0
# A reading answers every request for this long (the gateway probes every few seconds).
CACHE_S = 5.0
# A read that takes longer counts as unknown, inside the gateway's 4 s probe timeout.
# It goes on in its thread: until it ends, every request answers unknown at once
# rather than starting another (a hung driver costs one thread, not one per probe).
READ_TIMEOUT_S = 3.0

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]
FaultCode = Literal["gpu_lost", "gpu_ecc", "gpu_row_remap", "gpu_throttle"]


@dataclass(frozen=True)
class GpuReading:
    """One GPU as NVML read it. None: the GPU does not support that query."""

    index: int
    uuid: str | None = None
    lost: bool = False
    ecc_uncorrected: int | None = None
    remap_pending: bool | None = None
    remap_failed: bool | None = None
    retired_pending: bool | None = None
    hw_slowdown: bool | None = None
    # How hard it works, which no rule judges: the control plane draws it.
    load: float | None = None   # the share of the last moment it was busy, 0 to 1
    memory_used: int | None = None   # bytes, with memory_total
    memory_total: int | None = None
    temperature_c: float | None = None
    power_w: float | None = None


@dataclass(frozen=True)
class Fault:
    code: FaultCode
    detail: str


class HealthUnknown(Exception):
    """The GPUs could not be read at all (no NVML, no GPU of this process)."""


class GpuReader(Protocol):
    def read(self) -> list[GpuReading]:
        """This process's GPUs. Raises HealthUnknown when there is nothing to read."""
        ...


def verdict(gpus: list[GpuReading], *, throttled_s: float) -> Fault | None:
    """The rule (see the module comment): the first fault found, or None.
    `throttled_s` is how long a hardware slowdown has held without a break."""
    for g in gpus:
        name = f"GPU {g.index}"
        if g.lost:
            return Fault("gpu_lost", f"{name} is lost: NVML cannot reach it")
        if g.ecc_uncorrected:
            return Fault("gpu_ecc", f"{name}: {g.ecc_uncorrected} uncorrectable ECC "
                                    "errors since the driver loaded")
        if g.remap_failed:
            return Fault("gpu_row_remap", f"{name}: a memory row remapping failed")
        if g.remap_pending or g.retired_pending:
            return Fault("gpu_row_remap", f"{name}: memory waits for a GPU reset to "
                                          "remap or retire bad rows")
    if throttled_s >= THROTTLE_S:
        return Fault("gpu_throttle", f"hardware slowdown (thermal or power brake) "
                                     f"held for {throttled_s:.0f} s")
    return None


def own_indices(count: int, visible: str | None,
                uuids: Callable[[], list[str | None]]) -> list[int]:
    """The NVML indices of this process's GPUs (see the module comment)."""
    if visible is None:
        return list(range(count))
    picked: list[int] = []
    for item in (x.strip() for x in visible.split(",")):
        if item.isdigit():
            idx: int | None = int(item)
        elif item.startswith("GPU-"):   # CUDA takes a unique prefix of the UUID
            idx = next((i for i, u in enumerate(uuids()) if u and u.startswith(item)),
                       None)
        else:
            return list(range(count))
        if idx is not None and idx < count and idx not in picked:
            picked.append(idx)
    return picked


class NvmlReader:
    """GpuReader over NVML (nvidia-ml-py, which vLLM installs)."""

    def __init__(self, env: Mapping[str, str] = os.environ) -> None:
        self._env = env

    def read(self) -> list[GpuReading]:
        try:
            import pynvml
        except ImportError as e:
            raise HealthUnknown("no NVML bindings (nvidia-ml-py)") from e
        try:
            pynvml.nvmlInit()
        except pynvml.NVMLError as e:   # no NVIDIA driver here (an AMD node, a CPU box)
            raise HealthUnknown(f"NVML unavailable: {e}") from e
        try:
            count = pynvml.nvmlDeviceGetCount()

            @cache
            def uuids() -> list[str | None]:
                return [_uuid(pynvml, i) for i in range(count)]

            mine = own_indices(count, self._env.get("CUDA_VISIBLE_DEVICES"), uuids)
            if not mine:
                raise HealthUnknown("NVML lists none of this process's GPUs")
            return [_read_one(pynvml, i) for i in mine]
        finally:
            pynvml.nvmlShutdown()


class _Lost(Exception):
    pass


def _query(pynvml: Any, call: Callable[[], Any]) -> Any:
    """`call()`'s value; None when NVML cannot answer it for this GPU (not supported,
    no permission); _Lost when the GPU is lost."""
    try:
        return call()
    except pynvml.NVMLError_GpuIsLost as e:
        raise _Lost from e
    except pynvml.NVMLError:
        return None


def _uuid(pynvml: Any, index: int) -> str | None:
    try:
        return pynvml.nvmlDeviceGetUUID(pynvml.nvmlDeviceGetHandleByIndex(index))
    except pynvml.NVMLError:   # lost, or no answer: it is no GPU of ours then
        return None


def _read_one(pynvml: Any, index: int) -> GpuReading:
    try:
        h = pynvml.nvmlDeviceGetHandleByIndex(index)
        uuid = _query(pynvml, lambda: pynvml.nvmlDeviceGetUUID(h))
        ecc = _query(pynvml, lambda: pynvml.nvmlDeviceGetTotalEccErrors(
            h, pynvml.NVML_MEMORY_ERROR_TYPE_UNCORRECTED, pynvml.NVML_VOLATILE_ECC))
        rows = _query(pynvml, lambda: pynvml.nvmlDeviceGetRemappedRows(h))
        retired = _query(pynvml, lambda: pynvml.nvmlDeviceGetRetiredPagesPendingStatus(h))
        reasons = _query(pynvml, lambda: pynvml.nvmlDeviceGetCurrentClocksEventReasons(h))
        busy = _query(pynvml, lambda: pynvml.nvmlDeviceGetUtilizationRates(h))
        memory = _query(pynvml, lambda: pynvml.nvmlDeviceGetMemoryInfo(h))
        heat = _query(pynvml, lambda: pynvml.nvmlDeviceGetTemperature(
            h, pynvml.NVML_TEMPERATURE_GPU))
        milliwatts = _query(pynvml, lambda: pynvml.nvmlDeviceGetPowerUsage(h))
    except (_Lost, pynvml.NVMLError_GpuIsLost):
        return GpuReading(index, lost=True)
    hw = (pynvml.nvmlClocksEventReasonHwSlowdown
          | pynvml.nvmlClocksEventReasonHwThermalSlowdown
          | pynvml.nvmlClocksEventReasonHwPowerBrakeSlowdown)
    return GpuReading(
        index, uuid=uuid, ecc_uncorrected=ecc,
        # (corrected rows, uncorrected rows, pending, failure occurred)
        remap_pending=None if rows is None else bool(rows[2]),
        remap_failed=None if rows is None else bool(rows[3]),
        retired_pending=None if retired is None else retired == pynvml.NVML_FEATURE_ENABLED,
        hw_slowdown=None if reasons is None else bool(reasons & hw),
        load=None if busy is None else busy.gpu / 100,
        memory_used=None if memory is None else memory.used,
        memory_total=None if memory is None else memory.total,
        temperature_c=heat,
        power_w=None if milliwatts is None else milliwatts / 1000,
    )


class GpuHealth:
    """This process's GPU health report: read at most every CACHE_S, the throttle
    held across readings. Called from one event loop."""

    def __init__(self, reader: GpuReader, *,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._reader = reader
        self._clock = clock
        self._throttled_since: float | None = None
        self._cached: tuple[float, dict] | None = None
        self._reading: asyncio.Future[list[GpuReading]] | None = None

    async def report(self) -> dict:
        now = self._clock()
        if self._cached is not None and now - self._cached[0] < CACHE_S:
            return self._cached[1]
        fresh = self._reading is None   # one read at a time, however long it takes
        if self._reading is None:
            self._reading = asyncio.ensure_future(asyncio.to_thread(self._reader.read))
        try:
            gpus = await asyncio.wait_for(asyncio.shield(self._reading),
                                          READ_TIMEOUT_S if fresh else 0)
        except asyncio.TimeoutError:
            return _report("unknown", None, "the GPU read has not finished "
                                            f"({READ_TIMEOUT_S:.0f} s and counting)")
        except HealthUnknown as e:
            report = _report("unknown", None, str(e))
        except Exception as e:   # noqa: BLE001  never a 500 for a probe; say what broke
            report = _report("unknown", None, f"the GPU read failed: {e}")
        else:
            report = self._judge(gpus, now)
        self._reading = None
        self._cached = (now, report)
        return report

    def _judge(self, gpus: list[GpuReading], now: float) -> dict:
        if not any(g.hw_slowdown for g in gpus):
            self._throttled_since = None
        elif self._throttled_since is None:
            self._throttled_since = now
        held = 0.0 if self._throttled_since is None else now - self._throttled_since
        fault = verdict(gpus, throttled_s=held)
        if fault is None:
            return _report("healthy", None, None, gpus)
        return _report("unhealthy", fault.code, fault.detail, gpus)


def _report(state: str, fault: str | None, detail: str | None,
            gpus: Sequence[GpuReading] = ()) -> dict:
    return {"state": state, "fault": fault, "detail": detail,
            "gpus": [asdict(g) for g in gpus]}


class GpuHealthRoute:
    """See the module comment. vLLM builds it as `GpuHealthRoute(app)`; tests give it
    a reader."""

    def __init__(self, app: ASGIApp, *, reader: GpuReader | None = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.app = app
        self.health = GpuHealth(reader or NvmlReader(), clock=clock)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (scope["type"] != "http" or scope.get("method") != "GET"
                or scope.get("path") != ROUTE):
            await self.app(scope, receive, send)
            return
        body = json.dumps(await self.health.report()).encode()
        await send({"type": "http.response.start", "status": 200,
                    "headers": [(b"content-type", b"application/json"),
                                (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})
