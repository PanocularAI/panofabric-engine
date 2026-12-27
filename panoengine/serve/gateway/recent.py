# Copyright (c) Panocular AI.
#
# The gateway's last requests, one row each, for the control plane:
#   POST /gateway/requests  the newest rows first, those of some keys only when asked
#   GET  /gateway/samples   each replica's last minute: how fast it answered, what it
#                           read and wrote, what waits in its engine, and its GPUs' load
# A row says who asked, for which model, when, how it ended, how long it took and how
# many tokens it read and wrote. It never holds any text: not of the prompt, not of the
# answer, not a tool's or an image's name. Rows live in this process's memory only (the
# newest ROWS of them, a few MB), are written to no log, and end with it.
#
# Every request from a known key that would run the model has one, refused ones too. A
# request without a valid key has none: anybody could push out the others with them.
#
# Times count from when the request reached the gateway: `first_ms` until the first byte
# of a streamed answer (the first token; see latency.py for the routes that have one),
# `total_ms` until the answer's end. `queue_ms` is how long the request waited in the
# replica's own queue, which vLLM reports beside the usage when it is started with
# --enable-per-request-metrics (metering.queue_time); None without it.

from __future__ import annotations

import re
import time
from collections import deque
from collections.abc import Callable, Collection, Iterable
from dataclasses import asdict, dataclass

from panoengine.serve.gateway.latency import nearest_rank
from panoengine.serve.metering import usage_tokens

ROWS = 10_000
# What a samples read looks back on: the control plane reads once a minute.
SAMPLE_S = 60.0
# A client that hung up before its answer began got no status; nginx's number for it.
HUNG_UP = 499

_GAUGE = re.compile(r"^vllm:(num_requests_running|num_requests_waiting|kv_cache_usage_perc)"
                    r"(?:\{[^}]*\})?\s+(\S+)", re.MULTILINE)


@dataclass(slots=True)
class Row:
    """One request (see the module comment)."""

    started: float   # when it came, on the gateway's clock
    id: str   # its X-Request-Id
    key_id: str
    path: str
    model: str
    at: float = 0.0   # when it came, Unix seconds
    status: int = 0
    # Who answered last: a replica's address, or what a name led to; None: nobody was asked.
    replica: str | None = None
    stream: bool = False
    cut: bool = False   # its answer began and did not end...
    broken: bool = False   # ...because its replica failed, not because its client left
    first_ms: float | None = None
    total_ms: float = 0.0
    queue_ms: float | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0

    def used(self, usage: dict, queue_ms: float | None) -> None:
        """Its answer's usage record, and how long it waited in the replica's queue."""
        self.input_tokens, self.output_tokens, self.cached_tokens = usage_tokens(usage)
        self.queue_ms = None if queue_ms is None else round(queue_ms, 1)

    @property
    def token_ms(self) -> float | None:
        """The mean time between two tokens of a streamed answer."""
        if self.first_ms is None or self.cut or self.output_tokens < 2:
            return None
        return (self.total_ms - self.first_ms) / (self.output_tokens - 1)


class Recent:
    """The newest rows. Used only from the event loop, so no lock."""

    def __init__(self, clock: Callable[[], float], *, size: int = ROWS,
                 wall: Callable[[], float] = time.time) -> None:
        self._clock = clock
        self._wall = wall
        self._rows: deque[tuple[float, Row]] = deque(maxlen=size)   # (when it ended, it)

    def ended(self, row: Row) -> None:
        """`row`'s request is over."""
        now = self._clock()
        row.total_ms = round((now - row.started) * 1000.0, 1)
        row.at = round(self._wall() - (now - row.started), 3)
        self._rows.append((now, row))

    def newest(self, *, keys: Collection[str] | None, limit: int) -> list[dict]:
        """Up to `limit` rows, the last to end first; those of `keys` only when given."""
        found: list[dict] = []
        for _, row in reversed(self._rows):
            if len(found) >= limit:
                break
            if keys is None or row.key_id in keys:
                found.append({k: v for k, v in asdict(row).items() if k != "started"})
        return found

    def since(self, seconds: float) -> list[Row]:
        """The rows that ended in the last `seconds`."""
        after = self._clock() - seconds
        found: list[Row] = []
        for ended, row in reversed(self._rows):
            if ended <= after:
                break
            found.append(row)
        return found


def _p(values: Iterable[float | None], q: float) -> float | None:
    known = sorted(v for v in values if v is not None)
    return round(nearest_rank(known, q), 1) if known else None


def speeds(rows: list[Row]) -> dict[str, float | int | None]:
    """What `rows` say of how fast they were answered and what they moved."""
    good = [r for r in rows if 200 <= r.status < 300 and not r.cut]
    return {
        "requests": len(rows),
        "errors": sum(r.broken or (r.status >= 400 and r.status != HUNG_UP) for r in rows),
        "input_tokens": sum(r.input_tokens for r in rows),
        "output_tokens": sum(r.output_tokens for r in rows),
        "cached_tokens": sum(r.cached_tokens for r in rows),
        **{f"{name}_p{q}": _p((getattr(r, name) for r in good), q / 100)
           for name in ("first_ms", "token_ms", "total_ms", "queue_ms") for q in (50, 95)},
    }


def engine_gauges(metrics: str) -> dict[str, float | None]:
    """What a replica's own /metrics says of now: requests it runs and those that wait in
    its queue, and the share of its KV cache in use (0 to 1). None: it does not say."""
    seen: dict[str, float] = {}
    for name, value in _GAUGE.findall(metrics):
        try:
            number = float(value)
        except ValueError:
            continue
        share = name == "kv_cache_usage_perc"   # over several engines: the fullest
        seen[name] = max(seen.get(name, 0.0), number) if share else seen.get(name, 0.0) + number
    return {"running": seen.get("num_requests_running"),
            "waiting": seen.get("num_requests_waiting"),
            "kv_used": seen.get("kv_cache_usage_perc")}
