# Copyright (c) Panocular AI.
#
# A replica's GPU health (serve/gpu_health.py): the rule, driven by a fake reader;
# the NVML reader, over a fake pynvml module; and the route, with raw ASGI calls.
# No GPU, no NVML library, no network.

from __future__ import annotations

import asyncio
import json
import sys
import threading
import types

import pytest

from panoengine.serve.gpu_health import (
    CACHE_S,
    THROTTLE_S,
    GpuHealth,
    GpuHealthRoute,
    GpuReading,
    HealthUnknown,
    NvmlReader,
    own_indices,
    verdict,
)


class FakeReader:
    """Answers the readings it is given (or raises `error`), counting reads."""

    def __init__(self, gpus: list[GpuReading] | None = None,
                 error: Exception | None = None) -> None:
        self.gpus = gpus or [GpuReading(0)]
        self.error = error
        self.reads = 0

    def read(self) -> list[GpuReading]:
        self.reads += 1
        if self.error is not None:
            raise self.error
        return self.gpus


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


# ---------------------------------------------------------------- the rule -- #


@pytest.mark.parametrize(("gpu", "code"), [
    (GpuReading(0, lost=True), "gpu_lost"),
    (GpuReading(0, ecc_uncorrected=2), "gpu_ecc"),
    (GpuReading(0, remap_pending=True), "gpu_row_remap"),
    (GpuReading(0, remap_failed=True), "gpu_row_remap"),
    (GpuReading(0, retired_pending=True), "gpu_row_remap"),
])
def test_each_fault_makes_the_gpu_unhealthy(gpu, code):
    fault = verdict([GpuReading(1), gpu], throttled_s=0.0)
    assert fault is not None and fault.code == code
    assert "GPU 0" in fault.detail


def test_a_healthy_gpu_and_unsupported_fields_are_no_fault():
    clean = GpuReading(0, ecc_uncorrected=0, remap_pending=False, remap_failed=False,
                       retired_pending=False, hw_slowdown=False)
    unsupported = GpuReading(1)   # a consumer card: no ECC, no row remapping
    assert verdict([clean, unsupported], throttled_s=0.0) is None


def test_a_slowdown_counts_only_once_it_has_held():
    assert verdict([GpuReading(0)], throttled_s=THROTTLE_S - 1) is None
    fault = verdict([GpuReading(0)], throttled_s=THROTTLE_S)
    assert fault is not None and fault.code == "gpu_throttle"


# --------------------------------------------------------- which GPUs are ours -- #


@pytest.mark.parametrize(("visible", "want"), [
    (None, [0, 1, 2, 3]),            # unset: a container given only its own
    ("1", [1]),
    ("2,0", [2, 0]),
    ("7", []),                       # not on this machine
    ("GPU-bbb", [1]),                # a UUID prefix, as CUDA takes it
    ("MIG-123", [0, 1, 2, 3]),       # a form it cannot map: all of them
])
def test_own_indices(visible, want):
    assert own_indices(4, visible, lambda: ["GPU-aaa1", "GPU-bbb2", None, "GPU-ddd4"]) == want


# ------------------------------------------------------------- the report -- #


def test_report_is_healthy_unhealthy_or_unknown():
    reader = FakeReader([GpuReading(0, uuid="GPU-a", ecc_uncorrected=0)])
    health = GpuHealth(reader, clock=Clock())
    report = asyncio.run(health.report())
    assert (report["state"], report["fault"]) == ("healthy", None)
    assert report["gpus"][0]["uuid"] == "GPU-a"

    sick = GpuHealth(FakeReader([GpuReading(3, ecc_uncorrected=1)]), clock=Clock())
    report = asyncio.run(sick.report())
    assert (report["state"], report["fault"]) == ("unhealthy", "gpu_ecc")
    assert "GPU 3" in report["detail"]

    none = GpuHealth(FakeReader(error=HealthUnknown("no NVML")), clock=Clock())
    assert asyncio.run(none.report())["state"] == "unknown"
    broken = GpuHealth(FakeReader(error=RuntimeError("boom")), clock=Clock())
    report = asyncio.run(broken.report())
    assert report["state"] == "unknown" and "boom" in report["detail"]


def test_a_reading_is_reused_for_cache_s():
    clock, reader = Clock(), FakeReader()
    health = GpuHealth(reader, clock=clock)

    async def main() -> None:
        await health.report()
        clock.now = CACHE_S - 0.1
        await health.report()
        assert reader.reads == 1
        clock.now = CACHE_S
        await health.report()
        assert reader.reads == 2

    asyncio.run(main())


def test_a_slowdown_held_across_readings_becomes_a_fault_and_a_break_resets_it():
    clock = Clock()
    reader = FakeReader([GpuReading(0, hw_slowdown=True)])
    health = GpuHealth(reader, clock=clock)

    async def at(t: float) -> str:
        clock.now = t
        return (await health.report())["state"]

    async def main() -> None:
        assert await at(0.0) == "healthy"
        assert await at(THROTTLE_S - 1) == "healthy"
        reader.gpus = [GpuReading(0, hw_slowdown=False)]   # one break
        assert await at(THROTTLE_S + 5) == "healthy"
        reader.gpus = [GpuReading(0, hw_slowdown=True)]
        assert await at(THROTTLE_S + 10) == "healthy"
        assert await at(2 * THROTTLE_S + 10) == "unhealthy"

    asyncio.run(main())


def test_a_read_that_hangs_is_unknown_and_not_started_twice(monkeypatch):
    monkeypatch.setattr("panoengine.serve.gpu_health.READ_TIMEOUT_S", 0.05)
    release = threading.Event()

    class Hanging(FakeReader):
        def read(self) -> list[GpuReading]:
            self.reads += 1
            release.wait(5)
            return self.gpus

    reader = Hanging()
    health = GpuHealth(reader, clock=Clock())

    async def main() -> None:
        assert (await health.report())["state"] == "unknown"
        loop = asyncio.get_running_loop()
        began = loop.time()
        assert (await health.report())["state"] == "unknown"
        assert loop.time() - began < 0.04   # the read still running: answered at once
        assert reader.reads == 1
        release.set()
        await asyncio.sleep(0.05)
        assert (await health.report())["state"] == "healthy"
        assert reader.reads == 1

    asyncio.run(main())


# ------------------------------------------------------------- the reader -- #


class FakeNvml(types.ModuleType):
    """The part of pynvml the reader calls, over a table of GPUs."""

    class NVMLError(Exception):
        pass

    class NVMLError_GpuIsLost(NVMLError):  # noqa: N801  pynvml's name
        pass

    class NVMLError_NotSupported(NVMLError):  # noqa: N801
        pass

    NVML_MEMORY_ERROR_TYPE_UNCORRECTED = 1
    NVML_VOLATILE_ECC = 0
    NVML_FEATURE_ENABLED = 1
    nvmlClocksEventReasonSwPowerCap = 0x4
    nvmlClocksEventReasonHwSlowdown = 0x8
    nvmlClocksEventReasonHwThermalSlowdown = 0x40
    nvmlClocksEventReasonHwPowerBrakeSlowdown = 0x80

    def __init__(self, gpus: list[dict], *, init_error: Exception | None = None) -> None:
        super().__init__("pynvml")
        self.gpus = gpus
        self.init_error = init_error
        self.inits = self.shutdowns = 0

    def nvmlInit(self) -> None:  # noqa: N802
        if self.init_error is not None:
            raise self.init_error
        self.inits += 1

    def nvmlShutdown(self) -> None:  # noqa: N802
        self.shutdowns += 1

    def nvmlDeviceGetCount(self) -> int:  # noqa: N802
        return len(self.gpus)

    def nvmlDeviceGetHandleByIndex(self, i: int) -> dict:  # noqa: N802
        if self.gpus[i].get("lost"):
            raise self.NVMLError_GpuIsLost()
        return self.gpus[i]

    def _get(self, h: dict, key: str):
        value = h.get(key)
        if value is None:
            raise self.NVMLError_NotSupported()
        return value

    def nvmlDeviceGetUUID(self, h: dict) -> str:  # noqa: N802
        return self._get(h, "uuid")

    def nvmlDeviceGetTotalEccErrors(self, h: dict, kind: int, counter: int) -> int:  # noqa: N802
        assert (kind, counter) == (1, 0)   # uncorrected, volatile
        return self._get(h, "ecc")

    def nvmlDeviceGetRemappedRows(self, h: dict) -> tuple:  # noqa: N802
        return self._get(h, "rows")

    def nvmlDeviceGetRetiredPagesPendingStatus(self, h: dict) -> int:  # noqa: N802
        return self._get(h, "retired")

    def nvmlDeviceGetCurrentClocksEventReasons(self, h: dict) -> int:  # noqa: N802
        return self._get(h, "reasons")

    NVML_TEMPERATURE_GPU = 0

    def nvmlDeviceGetUtilizationRates(self, h: dict) -> types.SimpleNamespace:  # noqa: N802
        return types.SimpleNamespace(gpu=self._get(h, "busy"), memory=1)

    def nvmlDeviceGetMemoryInfo(self, h: dict) -> types.SimpleNamespace:  # noqa: N802
        used, total = self._get(h, "memory")
        return types.SimpleNamespace(used=used, total=total, free=total - used)

    def nvmlDeviceGetTemperature(self, h: dict, sensor: int) -> int:  # noqa: N802
        assert sensor == 0
        return self._get(h, "heat")

    def nvmlDeviceGetPowerUsage(self, h: dict) -> int:  # noqa: N802
        return self._get(h, "milliwatts")


def _read(monkeypatch, nvml: FakeNvml, env: dict[str, str] | None = None) -> list[GpuReading]:
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    return NvmlReader(env or {}).read()


def test_the_nvml_reader_reads_each_field(monkeypatch):
    nvml = FakeNvml([
        {"uuid": "GPU-a", "ecc": 0, "rows": (0, 0, 0, 0), "reasons": 0x4},   # power cap
        {"uuid": "GPU-b", "ecc": 3, "rows": (1, 2, 1, 1), "retired": 1, "reasons": 0x40},
        {"uuid": "GPU-c"},                                     # nothing supported
    ])
    a, b, c = _read(monkeypatch, nvml)
    assert a == GpuReading(0, uuid="GPU-a", ecc_uncorrected=0, remap_pending=False,
                           remap_failed=False, hw_slowdown=False)
    assert b == GpuReading(1, uuid="GPU-b", ecc_uncorrected=3, remap_pending=True,
                           remap_failed=True, retired_pending=True, hw_slowdown=True)
    assert c == GpuReading(2, uuid="GPU-c")
    assert (nvml.inits, nvml.shutdowns) == (1, 1)


def test_the_nvml_reader_reads_how_hard_a_gpu_works_as_far_as_it_says(monkeypatch):
    nvml = FakeNvml([{"busy": 87, "memory": (60, 80), "heat": 71, "milliwatts": 412_500},
                     {"busy": 0, "heat": 30}])
    a, b = _read(monkeypatch, nvml)
    assert (a.load, a.memory_used, a.memory_total, a.temperature_c, a.power_w) == (
        0.87, 60, 80, 71, 412.5)
    assert (b.load, b.memory_used, b.temperature_c, b.power_w) == (0.0, None, 30, None)
    assert verdict([a, b], throttled_s=0.0) is None   # no rule judges any of it


def test_the_nvml_reader_reads_only_this_processs_gpus_and_marks_a_lost_one(monkeypatch):
    nvml = FakeNvml([{"uuid": "GPU-a"}, {"lost": True}, {"uuid": "GPU-c", "ecc": 5}])
    assert _read(monkeypatch, nvml, {"CUDA_VISIBLE_DEVICES": "1"}) == [
        GpuReading(1, lost=True)]
    # a neighbour's lost GPU neither shows nor breaks the UUID lookup
    assert _read(monkeypatch, nvml, {"CUDA_VISIBLE_DEVICES": "GPU-c"}) == [
        GpuReading(2, uuid="GPU-c", ecc_uncorrected=5)]


def test_no_nvml_is_unknown(monkeypatch):
    nvml = FakeNvml([], init_error=FakeNvml.NVMLError("library not found"))
    with pytest.raises(HealthUnknown, match="NVML unavailable"):
        _read(monkeypatch, nvml)
    with pytest.raises(HealthUnknown, match="none of this process"):
        _read(monkeypatch, FakeNvml([{"uuid": "GPU-a"}]), {"CUDA_VISIBLE_DEVICES": "4"})


# -------------------------------------------------------------- the route -- #


called: list[str] = []   # the paths the wrapped app (vLLM) was called with


async def _app(scope, receive, send):
    called.append(scope["path"])
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b"vllm"})


def _call(route: GpuHealthRoute, method: str, path: str) -> list[dict]:
    """What the route sent for one request."""
    sent: list[dict] = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    asyncio.run(route({"type": "http", "method": method, "path": path, "headers": []},
                      receive, send))
    return sent


def test_the_route_answers_200_with_the_report_and_passes_everything_else():
    called.clear()
    route = GpuHealthRoute(_app, reader=FakeReader([GpuReading(0, remap_failed=True)]))
    sent = _call(route, "GET", "/gpu/health")
    assert sent[0]["status"] == 200 and not called
    report = json.loads(sent[1]["body"])
    assert (report["state"], report["fault"]) == ("unhealthy", "gpu_row_remap")
    for method, path in (("GET", "/health"), ("POST", "/gpu/health"), ("GET", "/v1/models")):
        sent = _call(route, method, path)
        assert sent[1]["body"] == b"vllm"
    assert called == ["/health", "/gpu/health", "/v1/models"]


def test_behind_the_key_guard_the_route_needs_the_upstream_key(monkeypatch):
    """Listed before the guard (`--middleware` order: the last listed is outermost),
    the route is covered by it: a GPU report is no business of a direct caller."""
    from panoengine.serve.upstream_guard import UpstreamKeyGuard

    monkeypatch.setenv("VLLM_API_KEY", "up")
    app = UpstreamKeyGuard(GpuHealthRoute(_app, reader=FakeReader()))

    def get(auth: str | None) -> int:
        sent: list[dict] = []

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message):
            sent.append(message)

        headers = [(b"authorization", auth.encode())] if auth else []
        asyncio.run(app({"type": "http", "method": "GET", "path": "/gpu/health",
                         "headers": headers}, receive, send))
        return sent[0]["status"]

    assert (get(None), get("Bearer up")) == (401, 200)
