# Copyright (c) Panocular AI.
#
# How long each replica takes to answer, as the gateway sees it. Streamed and
# non-streamed answers are kept apart: a backend sends nothing of a non-streamed
# answer until the whole generation is done, so mixing the two would read a long
# answer as a slow replica.
#   stream  the time to the first byte of a streamed (text/event-stream) answer's
#           body: with vLLM, its first token (its headers go out before that)
#   whole   the total time of a non-streamed answer, until its body's last byte
# Both count from when the gateway sent the request. Only generation answered 2xx
# is timed (see answer_kind): errors are counted elsewhere, and a fast refusal, a
# model listing, a tokenization or an embedding would drag the numbers down. A
# Responses stream is not timed either: vLLM opens it with events it sends before
# generating, so its first byte says nothing about the model.
#
# Two views of the same samples:
#   - GET /gateway/health: p50/p95 (nearest rank) over a sliding window, the newest
#     WINDOW_SAMPLES samples of each target and kind that are younger than WINDOW_S;
#     null with no sample in it;
#   - GET /metrics: Prometheus histograms, cumulative since the gateway started
#     (rate() makes the window there).
# Memory is bounded per target (a ring of samples and a row of bucket counters per
# kind), and a target's state goes with it when the fleet drops it.
#
# Goodput: each timed answer that reports how many tokens it generated is judged
# against two targets (Slo): its first token within `first_token_s`, and each later
# token within `token_s` on average. A streamed answer is judged on both: its first
# byte, then (its end - its first byte) / (its tokens - 1). A whole answer shows
# neither, so it is judged on its total against the same budget,
# first_token_s + (tokens - 1) * token_s. Answers cut off before their usage record,
# and answers that are not timed, are not judged. Two views again: per target, the
# answers that met both targets and those judged, over the same window as the
# latency (GET /gateway/health); and counters since the gateway started (/metrics).

from __future__ import annotations

import bisect
import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from panoengine.serve.gateway.routes import GENERATION_ROUTES

Kind = Literal["stream", "whole"]
KINDS: tuple[Kind, ...] = ("stream", "whole")

WINDOW_S = 300.0
WINDOW_SAMPLES = 1024
# Histogram bucket bounds in seconds: first bytes from tens of ms, whole answers
# up to the read timeout's minutes.
BUCKETS_S = (0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600)
_LE = (*(f"{b:g}" for b in BUCKETS_S), "+Inf")

# A first byte means a first token on these generation routes only.
_STREAM_ROUTES = GENERATION_ROUTES - {"/v1/responses"}
_WHOLE_ROUTES = GENERATION_ROUTES

METRIC = "panofabric_gateway_latency_seconds"
GOODPUT_METRIC = "panofabric_gateway_goodput_total"
# The health fields per kind: what the time measures, then the percentile.
_FIELD = {"stream": "ttfb_ms", "whole": "total_ms"}


@dataclass(eq=False)
class _Series:
    """One target's samples of one kind: (when, ms) newest last, and its histogram
    (per-bucket counts, the last one past every bound, and their sum in seconds)."""

    recent: deque[tuple[float, float]]
    buckets: list[int] = field(default_factory=lambda: [0] * len(_LE))
    total_s: float = 0.0


def answer_kind(path: str, status: int, content_type: str) -> Kind | None:
    """How an answer to a request for `path` is timed, or None when it is not (see
    the module comment)."""
    if not 200 <= status < 300:
        return None
    if content_type == "text/event-stream":
        return "stream" if path in _STREAM_ROUTES else None
    return "whole" if path in _WHOLE_ROUTES else None


def _nearest_rank(ordered: list[float], q: float) -> float:
    return ordered[math.ceil(q * len(ordered)) - 1]


class Latency:
    """Every target's latency samples (see the module comment). Used only from the
    event loop, so no lock."""

    def __init__(self, clock: Callable[[], float], *, window_s: float = WINDOW_S,
                 size: int = WINDOW_SAMPLES) -> None:
        self._clock = clock   # monotonic seconds: when a sample was taken
        self._window_s = window_s
        self._size = size
        self._series: dict[tuple[str, Kind], _Series] = {}

    def record(self, target: str, kind: Kind, seconds: float) -> None:
        """One answer from `target` took `seconds` (see the module comment)."""
        series = self._series.get((target, kind))
        if series is None:
            series = self._series[target, kind] = _Series(deque(maxlen=self._size))
        series.recent.append((self._clock(), seconds * 1000.0))
        series.buckets[bisect.bisect_left(BUCKETS_S, seconds)] += 1
        series.total_s += seconds

    def forget(self, target: str) -> None:
        for kind in KINDS:
            self._series.pop((target, kind), None)

    def report(self, target: str) -> dict[str, dict[str, float | int | None]]:
        """`target`'s block in /gateway/health: per kind, p50/p95 in ms over the
        window and how many samples they come from."""
        since = self._clock() - self._window_s
        out = {}
        for kind in KINDS:
            series = self._series.get((target, kind)) or _Series(deque())
            ordered = sorted(ms for at, ms in series.recent if at > since)
            name = _FIELD[kind]
            out[kind] = {
                f"{name}_p50": round(_nearest_rank(ordered, 0.5), 1) if ordered else None,
                f"{name}_p95": round(_nearest_rank(ordered, 0.95), 1) if ordered else None,
                "samples": len(ordered),
            }
        return out

    def exposition(self, labels: dict[str, str]) -> list[str]:
        """The histogram family for /metrics: a series per kind for every target
        in `labels` (target -> its replica label), zeros where it has no sample."""
        lines = [f"# HELP {METRIC} Successful generations' latency per replica, as the "
                 'gateway sees it: kind="stream" is the time to the first byte of a '
                 'streamed answer\'s body, kind="whole" the total time of a non-streamed '
                 "one.",
                 f"# TYPE {METRIC} histogram"]
        for target, label in labels.items():
            for kind in KINDS:
                series = self._series.get((target, kind)) or _Series(deque())
                tags = f'replica="{label}",kind="{kind}"'
                running = 0
                for le, n in zip(_LE, series.buckets, strict=True):
                    running += n
                    lines.append(f'{METRIC}_bucket{{{tags},le="{le}"}} {running}')
                lines.append(f"{METRIC}_sum{{{tags}}} {round(series.total_s, 6)}")
                lines.append(f"{METRIC}_count{{{tags}}} {running}")
        return lines


@dataclass(frozen=True)
class Slo:
    """What a good answer meets (see the module comment). The defaults: a first token
    within 2 s, which one replica of a 30B coding model on one GPU kept at p95 for 64
    clients with 1k-token prompts (1.8 s) and missed at 16 with 8k ones (3.2 s); and
    50 ms a token (20 tokens/s), about the per-request speed it fell to with 64
    clients at 8k (22 tokens/s)."""

    first_token_s: float = 2.0
    token_s: float = 0.05

    def __post_init__(self) -> None:
        if not (self.first_token_s > 0 and self.token_s > 0):
            raise ValueError("goodput targets must be positive")

    def met(self, kind: Kind, first_s: float, total_s: float, tokens: int) -> bool:
        """Whether an answer of `kind` that took `first_s` to its first byte and
        `total_s` in all, generating `tokens`, met both targets."""
        later = max(tokens - 1, 0)
        if kind == "whole":
            return total_s <= self.first_token_s + later * self.token_s
        per_token = (total_s - first_s) / later if later else 0.0
        return first_s <= self.first_token_s and per_token <= self.token_s


class Goodput:
    """Every target's judged answers (see the module comment): a window of (when,
    met) per target, and two counters since start. Used only from the event loop."""

    def __init__(self, clock: Callable[[], float], slo: Slo, *,
                 window_s: float = WINDOW_S, size: int = WINDOW_SAMPLES) -> None:
        self._clock = clock
        self.slo = slo
        self._window_s = window_s
        self._size = size
        self._recent: dict[str, deque[tuple[float, bool]]] = {}
        self._totals: dict[str, list[int]] = {}   # target -> [met, judged]

    def record(self, target: str, kind: Kind, first_s: float, total_s: float,
               tokens: int) -> None:
        met = self.slo.met(kind, first_s, total_s, tokens)
        recent = self._recent.setdefault(target, deque(maxlen=self._size))
        recent.append((self._clock(), met))
        totals = self._totals.setdefault(target, [0, 0])
        totals[0] += met
        totals[1] += 1

    def forget(self, target: str) -> None:
        self._recent.pop(target, None)
        self._totals.pop(target, None)

    def report(self, target: str) -> dict[str, int]:
        """`target`'s block in /gateway/health: the answers in the window that met
        both targets, and all it judged."""
        since = self._clock() - self._window_s
        window = [met for at, met in self._recent.get(target, ()) if at > since]
        return {"met": sum(window), "judged": len(window)}

    def targets_report(self) -> dict[str, float]:
        return {"first_token_ms": self.slo.first_token_s * 1000.0,
                "token_ms": self.slo.token_s * 1000.0}

    def exposition(self, labels: dict[str, str]) -> list[str]:
        """The counter for /metrics: answers judged per replica in `labels` (target ->
        its replica label), met="yes" or "no", zeros where it judged none."""
        lines = [f"# HELP {GOODPUT_METRIC} Answers judged against the gateway's goodput "
                 f"targets (first token within {self.slo.first_token_s:g} s, then "
                 f"{self.slo.token_s * 1000:g} ms a token), per replica: met=\"yes\" "
                 "when both were met.",
                 f"# TYPE {GOODPUT_METRIC} counter"]
        for target, label in labels.items():
            met, judged = self._totals.get(target, (0, 0))
            lines.append(f'{GOODPUT_METRIC}{{replica="{label}",met="yes"}} {met}')
            lines.append(f'{GOODPUT_METRIC}{{replica="{label}",met="no"}} {judged - met}')
        return lines
