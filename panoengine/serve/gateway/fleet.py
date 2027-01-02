# Copyright (c) Panocular AI.
#
# The targets a gateway routes to (a replica fleet): which are routable or
# draining, their health and the requests in flight to each, and which one takes
# a request.
#
# Health: each target's /health is polled in the background, over a connection
# pool of its own (so probes never wait behind live requests); unhealthy targets
# are skipped (and everything is eligible again if every target looks down, so a
# cold-starting deployment still converges instead of 503ing forever). A target
# that failed 3 probes in a row loses the requests that have heard nothing from it
# for 15 s (each gets a 502).
#
# Machines that come and go (a PC switched off, a laptop asleep): a target that
# answered its probes once and then fails one is AWAY. When that probe could not even
# connect (probes keep no connection open: app.py probe_http), its requests that have
# had no answer yet are ended at once if they have somewhere else to go (another healthy
# target, or for a fleet that `spills`, the model it spills to): the gateway sends them
# there (app.py), so nobody waits out the three probes. A probe that connects but is
# answered late or badly ends nothing early: a busy replica, or a short network hiccup,
# keeps its requests, and only the three-probe rule above applies. Like any unhealthy
# target it is not picked while another is healthy. One missed probe never turns a fleet away: only
# once every routable target that answered before has failed 3 probes in a row (GONE)
# does pick() find none, and the gateway answers 503 with Retry-After (sleep.py's
# `away`) instead of sending requests into machines that are not there, until a probe
# finds one back.
#
# Admission caps: the gateway's cap (--max-inflight-per-target) holds for every target,
# and a targets push may give a target one of its own (CAPS: a small card takes fewer).
#
# Routing: a request carrying `X-Session-ID` goes to the same replica while that
# replica stays healthy and has room (rendezvous hashing over the routable
# targets, so a fleet change moves only the sessions of the replica that left).
# A request with a prompt-prefix key (prefix.py) goes to its prefix's home: the
# key's rendezvous winner among the healthy routable targets, whatever their load,
# so its prefix cache hits, or the replica the key moved to (below). The home takes
# it when
#   - no other request with the same key is in flight: a conversation sends its
#     next turn only after the last one's answer, so a key with a request in flight
#     is a prefix several clients share (examples before the question, a shared
#     preamble), which every replica caches after one request; it gains nothing
#     from one home and would pile up there;
#   - and the home has room and at most PREFIX_SLACK more requests in flight than
#     the least-loaded target that has room (at pick time).
# Otherwise, and for every other request, the least-loaded one takes it, taking
# turns when equally loaded. A retry is never sent by prefix (its home just failed).
# A key whose home was passed over with nothing of its own in flight (the home too
# busy, full or unhealthy) moves to the replica that took it: that replica now holds
# the conversation's latest turn, so its next turn hits there, where going back would
# compute that turn again (and keep spilling from a home rendezvous made too busy).
# Up to MOVED_KEYS moves are remembered, least recently used forgotten first; a key
# whose replica left, or is unhealthy, goes back to its rendezvous home.
# Load is requests in flight, or with load by "size" the bytes of their bodies: the
# gateway does not tokenize, and a body's size stands in for its prompt's length (the
# prefill it may cost, the KV cache it holds while it runs). The slack is then
# PREFIX_SLACK times the request's own size: a longer prompt has more cache to lose by
# going elsewhere. The admission cap counts requests either way.
# `POST /gateway/targets` may name targets to DRAIN: they take no new requests and
# are dropped once their in-flight count reaches 0, or after 120 s (what is still
# in flight then is ended, as it is for a target a push leaves out).
# The same push may give targets WEIGHTS (default 1): a replica on a bigger GPU
# serves more. A target's share of sessions and prefix homes follows its weight
# (weighted rendezvous: score w / -ln(u), u its hash; with equal weights the winner
# is the one unweighted hashing picks), and load is compared per unit of weight: a
# weight-2 target with 4 requests in flight is as loaded as a weight-1 one with 2.
# The prefix slack stays in requests. The admission cap is per target, unweighted.
#
# GPU faults: each probe also reads the target's GET /gpu/health (serve/gpu_health.py;
# an older replica's 404 says nothing). A target that reports a fault is HELD: it takes
# no new requests, what it has in flight finishes, and what is still there after 120 s
# is ended. It stays in `targets` (the control plane's list is not this gateway's to
# change) and shows as draining with the fault's code in /gateway/health, so the
# control plane replaces it and then drains it as it drains any target. A hold is
# one-way: it ends only when the target is dropped. A faulty replica still answers
# better than none: the last healthy target is never held (it is, on a later probe,
# once another healthy one is there), and should every healthy target left be held,
# they take requests again, nothing ended at their deadline. One not held still shows
# its fault's code as `gpu_fault` in /gateway/health (until it is held or dropped), so
# the control plane can start another replica beside it before it takes it out.
#
# Upstream keys (serve/upstream_guard.py): a fleet that checks keys reads each healthy
# target's open GET /panoengine/upstream-key until it answers for sure, and again each
# time the target comes back up. A 200 `{"switch": true}` makes it `switchable`; a 401
# (a guard from before switching), 404 or 405 (no such route) makes it not. Any other
# answer, or none, says nothing: the last sure answer stands (none: not switchable),
# and the route is read again on the next probe. A gateway that replaces another,
# given the earlier gateways' keys (newest first), routes to a target only once it is
# KEYED: once a PUT of the route with body `{"key": <its own key>}` got a 204,
# authorized first by its own key (the target already switched), then by each earlier
# key in turn. A target that refuses them all stays out of rotation and is tried
# again with backoff (doubling from the probe interval to 60 s). A 401 to this
# gateway's key, on a request sent to a keyed target or on its /gpu/health probe,
# unkeys it until a probe keys it again (its guard restarted holding its launch key).
# A target that is not switchable (or whose PUT got 404 or 405, until it comes back
# up) is never sent a key. An answer that arrives after its target was dropped is
# ignored, even if the target was listed again meanwhile. Without earlier keys every
# target counts as keyed, and no key is sent.

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
from collections import Counter, OrderedDict
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass
from typing import Literal

import aiohttp

from panoengine.serve.gateway.latency import Goodput, Kind, Latency, Slo
from panoengine.serve.upstream_guard import SWITCH_PATH

logger = logging.getLogger(__name__)

# A backend that is wedged fails its health probes: once it failed this many in a
# row, each probe it fails ends the requests that have had no byte from it for
# _STALLED_S (a stream still flowing is left alone: its replica may just be busy).
_DEAD_AFTER_PROBES = 3
_STALLED_S = 15.0
PROBE_TIMEOUT_S = 4.0
# How long a probe may take to connect: a machine that is off never refuses one.
_PROBE_CONNECT_S = 3.0
# A probe that connects to nothing (refused, no route, or no answer in _PROBE_CONNECT_S).
_UNREACHABLE = (aiohttp.ClientConnectorError, aiohttp.ConnectionTimeoutError)
# Probes a pass runs at once: a machine that is off then delays no other target's answer.
_PROBES_AT_ONCE = 32
# The longest wait before a target that refused every key is tried again.
_KEY_BACKOFF_MAX_S = 60.0

DRAIN_S = 120.0
# The fault codes a replica's /gpu/health may report (serve/gpu_health.py); any other
# answer says nothing. A report bigger than this is not read.
GPU_FAULTS = frozenset({"gpu_lost", "gpu_ecc", "gpu_row_remap", "gpu_throttle"})
_GPU_REPORT_LIMIT = 64 * 1024
# How many more requests than the least-loaded target a prefix's home may have in
# flight and still take one (see the module comment).
PREFIX_SLACK = 4
# How many moved prefix keys a fleet remembers (see the module comment): a key's
# digest and a target's URL, about 200 bytes each.
MOVED_KEYS = 65_536
# What a target's load counts (see the module comment).
LoadBy = Literal["requests", "size"]


def _rendezvous(session: str, target: str, weight: float = 1.0) -> float:
    """A session's (or a prefix key's) score for a target (highest random weight
    hashing): the session sticks to its top-scoring target, and when targets come
    or go only the sessions whose winner changed move. A target wins a share of the
    keys proportional to its weight (w / -ln(u)); with equal weights the order is the
    hash's own (the score rises with u)."""
    digest = hashlib.sha256(f"{session}\0{target}".encode()).digest()
    u = (int.from_bytes(digest[:8], "big") + 1) / (2**64 + 1)   # in (0, 1)
    return weight / -math.log(u)


@contextmanager
def counted(counter: Counter[str], key: str) -> Iterator[None]:
    """`key` counts one more in `counter` inside this block; one that counts none is not
    in it."""
    counter[key] += 1
    try:
        yield
    finally:
        counter[key] -= 1
        if not counter[key]:
            del counter[key]


@dataclass(frozen=True)
class Held:
    """A target held for a GPU fault: its code, the replica's words, and when what
    it still has in flight is ended."""

    fault: str
    detail: str
    deadline: float


def gpu_report(body: bytes) -> dict:
    """A replica's /gpu/health body, {} for one this gateway cannot read."""
    try:
        report = json.loads(body)
    except (ValueError, RecursionError):
        return {}
    return report if isinstance(report, dict) else {}


# What a GPU's reading says of how hard it works (serve/gpu_health.py).
_GPU_LOAD = ("index", "load", "memory_used", "memory_total", "temperature_c", "power_w")
_MAX_GPUS = 64


def gpu_loads(report: dict) -> list[dict[str, float | None]]:
    """How hard each GPU of a replica works, from its /gpu/health report; none for a
    replica whose engine does not say (an older one, or no NVIDIA GPU)."""
    gpus = report.get("gpus")
    if not isinstance(gpus, list):
        return []
    loads = []
    for gpu in gpus[:_MAX_GPUS]:
        if not isinstance(gpu, dict):
            continue
        read = {k: v if isinstance(v := gpu.get(k), int | float) and math.isfinite(v)
                else None for k in _GPU_LOAD}
        if any(read[k] is not None for k in _GPU_LOAD[1:]):
            loads.append(read)
    return loads


def gpu_fault(report: dict) -> tuple[str, str] | None:
    """(fault code, detail) from a replica's /gpu/health report, or None when it
    reports none (healthy, or unknown)."""
    if report.get("state") != "unhealthy":
        return None
    fault, detail = report.get("fault"), report.get("detail")
    if fault not in GPU_FAULTS:
        return None
    return fault, (detail if isinstance(detail, str) else "")[:300]


@dataclass(eq=False)
class InFlight:
    """One request in flight to a target: the deadline that ends it early (see
    Fleet._end_requests), when it was sent, when its backend last sent it a byte (and
    its first body byte: None before one), its size (its body's bytes: see the
    module comment), whether its backend's answer has begun (its status line), and
    whether the fleet ended it because its target could not be reached (the gateway
    then sends it to another)."""

    target: str
    deadline: asyncio.Timeout
    started: float
    last_byte: float
    size: int = 0
    first_byte: float | None = None
    answered: bool = False
    unreachable: bool = False


class Fleet:
    """The targets one gateway routes to (see the module comment). Mutated only from
    the single aiohttp event loop (no awaits between read and write), so no locks."""

    def __init__(self, targets: list[str], *, drain_s: float, health_interval_s: float,
                 clock: Callable[[], float],
                 probe_http: Callable[[], aiohttp.ClientSession],
                 probe_headers: dict[str, str] | None = None,
                 load_by: LoadBy = "requests", slo: Slo = Slo(),
                 check_keys: bool = False, key_with: tuple[str, ...] = (),
                 may_empty: bool = False, spills: bool = False) -> None:
        self.drain_s = drain_s
        self._may_empty = may_empty   # an endpoint that may sleep (sleep.py)
        self._spills = spills   # its requests have another model to go to (model routing)
        self._proven: set[str] = set()   # targets that were healthy since they joined
        # Upstream keys (see the module comment): whether probes read the switch route,
        # and the keys a target is keyed with, the first its own (empty: none).
        self.check_keys = check_keys
        self._key_with = key_with
        self._can_switch: dict[str, bool] = {}   # its switch route's last sure answer
        self._settled: set[str] = set()   # answered for sure since it came up
        self._put_refused: set[str] = set()   # its PUT got 404 or 405 since it came up
        self._holding: set[str] = set()   # keyed targets
        self._key_wait: dict[str, float] = {}   # the last backoff, while refusing
        self._key_after: dict[str, float] = {}   # no keying before then
        # Bumped each time a target is dropped (see the module comment): an int per
        # address ever dropped.
        self._epochs: Counter[str] = Counter()
        self._probe_headers = probe_headers or {}   # /gpu/health sits behind the key guard
        self.load_by = load_by
        self.health_interval_s = health_interval_s
        self._clock = clock   # monotonic seconds: drain deadlines, last bytes
        self._probe_http = probe_http   # the gateway's session for probes
        self.targets: list[str] = []
        # Every known target, routable or draining: in-flight count, health.
        self.inflight: dict[str, int] = {}
        self.inflight_bytes: dict[str, int] = {}   # their bodies' bytes
        self.healthy: dict[str, bool] = {}
        self.weights: dict[str, float] = {}   # routable targets' weights (default 1)
        self.caps: dict[str, int] = {}   # routable targets' own admission caps
        # Draining target -> when it is dropped whatever is still in flight.
        self.draining: dict[str, float] = {}
        # Targets held for a GPU fault (see the module comment), and those a fault
        # could not hold because no other target could take their requests (their
        # fault's code).
        self.held: dict[str, Held] = {}
        self.spared: dict[str, str] = {}
        # How hard each target's GPUs work, by its last probe (gpu_loads).
        self.gpus: dict[str, list[dict[str, float | None]]] = {}
        self._turn = 0   # rotates picks among equally loaded targets
        # Picks by prefix that went to the prefix's home, and those that did not.
        self.prefix_hits = 0
        self.prefix_misses = 0
        self._keyed: Counter[str] = Counter()   # requests in flight per prefix key
        self._moved: OrderedDict[str, str] = OrderedDict()   # key -> where it moved
        # Requests in flight per target, and its failed health probes in a row.
        self._requests: dict[str, set[InFlight]] = {}
        self._misses: dict[str, int] = {}
        self.latency = Latency(clock)   # per target, kept while it is known
        self.goodput = Goodput(clock, slo)   # likewise
        self.retarget(targets)

    def retarget(self, targets: list[str],
                 draining: tuple[str, ...] | list[str] = (),
                 weights: Mapping[str, float] | None = None,
                 caps: Mapping[str, int] | None = None) -> None:
        """Atomically replace the backend set — the control plane pushes the
        REAL island addresses here once they're provisioned (plan-time
        targets are loopback placeholders on cloud launches) and re-points
        after a recovery moves an island to a new node. State for kept
        targets survives; new ones start unproven (health loop promotes).

        A known target named in `draining` takes no new requests and is
        dropped once its in-flight count reaches 0, or after drain_s. The
        gateway owns a drain from then on: a later push that leaves it out does
        not cut it short (pushes come from every fleet change, and one may land
        mid-drain), and only listing it in `targets` again brings it back. Any
        other target left out is dropped at once.

        `weights` gives targets theirs (see the module comment); a target it does not
        name, and every target of a push without it, weighs 1. `caps` gives targets
        admission caps of their own; one it does not name takes the gateway's."""
        clean = [t.rstrip("/") for t in targets]
        if not clean and not self._may_empty:
            raise ValueError("gateway needs at least one target")
        given = {t.rstrip("/"): float(w) for t, w in (weights or {}).items()}
        bad = [t for t, w in given.items() if not (math.isfinite(w) and w > 0)]
        if bad:
            raise ValueError(f"a target weight must be a positive number: {', '.join(bad)}")
        own = {t.rstrip("/"): c for t, c in (caps or {}).items()}
        if bad := [t for t, c in own.items() if type(c) is not int or c < 1]:
            raise ValueError(f"a target cap must be a whole number above 0: {', '.join(bad)}")
        drain = {d.rstrip("/") for d in draining} - set(clean)
        deadline = self._clock() + self.drain_s
        self.draining = {
            t: self.draining.get(t, deadline)
            for t in [*self.draining, *drain]
            if t not in clean and t in self.inflight
        }
        known = [*clean, *self.draining]
        gone = [t for t in self.inflight if t not in known]
        self.inflight = {t: self.inflight.get(t, 0) for t in known}
        self.inflight_bytes = {t: self.inflight_bytes.get(t, 0) for t in known}
        self.healthy = {t: self.healthy.get(t, False) for t in known}
        self.weights = {t: given.get(t, 1.0) for t in clean}
        self.caps = {t: own[t] for t in clean if t in own}
        self.targets = clean
        for t in gone:
            self._forget(t)
        self.finish_drains()

    def finish_drains(self) -> None:
        """Drop every draining target that has nothing in flight or ran out of time;
        end what a held target still has in flight past its deadline (unless it is
        all that is left to route to)."""
        now = self._clock()
        if self._serving_others():
            for t, held in self.held.items():
                if t in self.targets and now >= held.deadline:
                    self._end_requests(t, silent_s=0.0)
        for t, deadline in list(self.draining.items()):
            if self.inflight.get(t, 0) and now < deadline:
                continue
            del self.draining[t]
            self.inflight.pop(t, None)
            self.inflight_bytes.pop(t, None)
            self.healthy.pop(t, None)
            self._forget(t)
            logger.info("target %s drained", t)

    def _forget(self, target: str) -> None:
        """What is left of a dropped target: its requests can only hang now."""
        self._misses.pop(target, None)
        self._proven.discard(target)
        self.held.pop(target, None)
        self._can_switch.pop(target, None)
        self._settled.discard(target)
        self._put_refused.discard(target)
        self._holding.discard(target)
        self._key_wait.pop(target, None)
        self._key_after.pop(target, None)
        self._epochs[target] += 1
        self.spared.pop(target, None)
        self.gpus.pop(target, None)
        self.latency.forget(target)
        self.goodput.forget(target)
        self._end_requests(target, silent_s=0.0)

    @property
    def awake(self) -> bool:
        """Whether a routable target answered a health check since it joined: an endpoint
        that may sleep turns requests away until one did (sleep.py)."""
        return not self._proven.isdisjoint(self.targets)

    # ---------------------------- routing ---------------------------- #

    def pick(self, session: str | None = None, *, prefix: str | None = None,
             exclude: frozenset[str] = frozenset(), cap: int = 0,
             size: int = 0) -> str | None:
        """The target for a request: among the healthy routable targets not in
        `exclude` and not held (the held ones if no other is healthy; all of them
        if none is healthy — cold start, or every target
        flapped — so we forward and let the real error surface instead of
        synthesizing 503s), the ones under `cap` in-flight (0 = no cap); of
        those, a session's rendezvous-hash winner, else the `prefix` key's home
        while its load allows (counted as a hit or a miss), else the least-loaded,
        taking turns among equally loaded ones (an idle fleet would otherwise send
        every request to its first replica). `size` is the request's body's bytes
        (load by size). None when nothing is left to try or every candidate is full."""
        room = self._room(exclude, cap)
        if not room:
            return None
        if session:
            return max(room, key=lambda t: _rendezvous(session, t, self._weight(t)))
        if prefix:
            return self._by_prefix(prefix, room, size)
        return self._least_loaded(room)

    def _load(self, target: str) -> int:
        """`target`'s load (see the module comment)."""
        return self.inflight_bytes[target] if self.load_by == "size" else self.inflight[target]

    def _weight(self, target: str) -> float:
        """`target`'s weight (1 unless a push gave it one)."""
        return self.weights.get(target, 1.0)

    def _per_weight(self, target: str) -> float:
        """`target`'s load per unit of its weight: what least-loaded compares."""
        return self._load(target) / self._weight(target)

    def _by_prefix(self, prefix: str, room: list[str], size: int) -> str:
        """The prefix's home (its weighted rendezvous winner, or where it moved) when its
        key has nothing in flight and the home is in `room` within the slack of the
        least-loaded there; else the least-loaded, where the key then moves (see the
        module comment). A hit when the pick is the home."""
        routable = self._room(frozenset(), 0)
        natural = max(self.targets, key=lambda t: _rendezvous(prefix, t, self._weight(t)))
        home = self._moved.get(prefix, natural)
        if home not in routable:
            home = max(routable, key=lambda t: _rendezvous(prefix, t, self._weight(t)))
        low = min(self._per_weight(t) for t in room)
        slack = PREFIX_SLACK * (size if self.load_by == "size" else 1)
        shared = bool(self._keyed[prefix])
        # The home's load against what it would carry at the least-loaded's level.
        if (not shared and home in room
                and self._load(home) <= low * self._weight(home) + slack):
            pick = home
        else:
            pick = self._least_loaded(room)
        if pick == home:
            self.prefix_hits += 1
        else:
            self.prefix_misses += 1
        if not shared:   # where this conversation's latest turn is cached
            if pick == natural:
                self._moved.pop(prefix, None)
            else:
                self._moved[prefix] = pick
                self._moved.move_to_end(prefix)
                if len(self._moved) > MOVED_KEYS:
                    self._moved.popitem(last=False)
        return pick

    def keyed(self, prefix: str | None) -> AbstractContextManager[None]:
        """A request routed with key `prefix` is in flight inside this block (for
        the next pick of the same key, see the module comment)."""
        return counted(self._keyed, prefix) if prefix else nullcontext()

    def _least_loaded(self, room: list[str]) -> str:
        """The least-loaded target in `room` (per unit of weight), taking turns among
        equally loaded ones."""
        low = min(self._per_weight(t) for t in room)
        ties = [t for t in room if self._per_weight(t) == low]
        self._turn += 1
        return ties[self._turn % len(ties)]

    def _room(self, exclude: frozenset[str], cap: int) -> list[str]:
        """The targets pick() chooses from (see there); no side effects."""
        pool = [t for t in self.targets if t not in exclude and self.holds_key(t)]
        pool = ([t for t in pool if self.healthy[t] and t not in self.held]
                or [t for t in pool if self.healthy[t]]
                or [t for t in pool if not self._gone(t)])
        return [t for t in pool if not cap or self.inflight[t] < self._cap(t, cap)]

    def _cap(self, target: str, cap: int) -> int:
        """`target`'s admission cap: its own from a push, else the gateway's `cap`."""
        return self.caps.get(target, cap)

    def _away(self, target: str, misses: int = 1) -> bool:
        """Whether `target` answered its probes once and failed the last `misses` in a
        row (see the module comment)."""
        return target in self._proven and self._misses.get(target, 0) >= misses

    def _gone(self, target: str) -> bool:
        """Whether `target` is away for the last _DEAD_AFTER_PROBES probes."""
        return self._away(target, _DEAD_AFTER_PROBES)

    def all_gone(self) -> bool:
        """Whether every routable target is gone, so that pick() has none."""
        return bool(self.targets) and all(self._gone(t) for t in self.targets)

    def slots(self, cap: int) -> tuple[int, int]:
        """(free, in all): the requests the targets pick() would choose from may take now,
        at most `cap` in flight each (or a target's own cap)."""
        caps = {t: self._cap(t, cap) for t in self._room(frozenset(), 0)}
        return sum(max(0, c - self.inflight[t]) for t, c in caps.items()), sum(caps.values())

    # ------------------------ requests in flight ------------------------ #

    def begin(self, target: str, size: int = 0) -> InFlight:
        """A request of `size` bytes to `target` is in flight from now: counted
        against its cap."""
        self.inflight[target] = self.inflight.get(target, 0) + 1
        self.inflight_bytes[target] = self.inflight_bytes.get(target, 0) + size
        now = self._clock()
        return InFlight(target, asyncio.timeout(None), started=now, last_byte=now, size=size)

    def observe(self, flight: InFlight, kind: Kind) -> None:
        """`flight`'s answer took until its latest byte (see latency.py), unless its
        target was dropped meanwhile: a late answer must not leave a sample behind
        for when that target is added again."""
        if flight.target in self.inflight:
            self.latency.record(flight.target, kind, flight.last_byte - flight.started)

    def judge(self, flight: InFlight, kind: Kind, tokens: int) -> None:
        """`flight`'s answer, timed as `kind`, is done and generated `tokens`: judged
        for goodput (latency.py), with observe's guard against a dropped target."""
        if flight.target in self.inflight and flight.first_byte is not None:
            self.goodput.record(flight.target, kind, flight.first_byte - flight.started,
                                flight.last_byte - flight.started, tokens)

    def track(self, target: str, flight: InFlight) -> None:
        """List `flight` so _end_requests can end it: only once its deadline is
        live (entered)."""
        self._requests.setdefault(target, set()).add(flight)

    def end(self, target: str, flight: InFlight) -> None:
        """`flight` is over, however it ended. A retarget mid-request drops this
        target from the counters (the scheduler re-points the fleet after every
        recovery, which is exactly when requests to a dead island are in flight),
        so decrement defensively and never resurrect a removed key."""
        self._requests.get(target, set()).discard(flight)
        if target in self.inflight:
            self.inflight[target] = max(0, self.inflight[target] - 1)
            self.inflight_bytes[target] = max(0, self.inflight_bytes[target] - flight.size)
            self.finish_drains()

    # ---------------------------- health ----------------------------- #

    async def probe_once(self) -> None:
        # Draining targets too: one that dies must not hold its last requests.
        gate = asyncio.Semaphore(_PROBES_AT_ONCE)

        async def probe(target: str) -> None:
            async with gate:
                await self._probe(target)

        await asyncio.gather(*(probe(t) for t in [*self.targets, *self.draining]))

    async def _probe(self, t: str) -> None:
        """Ask target `t` whether it is healthy, and act on its answer."""
        unreachable = False
        try:
            async with self._probe_http().get(
                f"{t}/health",
                timeout=aiohttp.ClientTimeout(total=PROBE_TIMEOUT_S, connect=_PROBE_CONNECT_S),
            ) as resp:
                up = resp.status == 200
        except _UNREACHABLE:
            up, unreachable = False, True
        except (aiohttp.ClientError, asyncio.TimeoutError):
            up = False
        # a retarget during the await may have dropped this target: don't resurrect it
        if t not in self.healthy:
            return
        if up and not self.healthy[t]:   # perhaps a new process: asked again
            self._settled.discard(t)
            self._put_refused.discard(t)
        if up != self.healthy[t]:
            logger.info("target %s -> %s", t, "up" if up else "down")
        self.healthy[t] = up
        if up:
            self._proven.add(t)
        self._misses[t] = 0 if up else self._misses.get(t, 0) + 1
        # Every failed probe from the third on: a request sent to a target
        # that stays dead must not hang either.
        if self._misses[t] >= _DEAD_AFTER_PROBES:
            self._end_requests(t, silent_s=_STALLED_S)
        elif unreachable and self._away(t) and (self._spills or self._serving_others(t)):
            self._end_unanswered(t)
        elif up:
            report = await self._gpu_report(t)
            if t in self.healthy:   # not dropped while it was asked
                self.gpus[t] = gpu_loads(report)
            if t not in self.held and (fault := gpu_fault(report)):
                self._hold(t, *fault)
        if up and self.check_keys:
            await self._check_key(t)

    async def _gpu_report(self, target: str) -> dict:
        """What `target`'s /gpu/health answers, {} when it does not."""
        try:
            async with self._probe_http().get(
                f"{target}/gpu/health", headers=self._probe_headers,
                timeout=aiohttp.ClientTimeout(total=PROBE_TIMEOUT_S),
            ) as resp:
                if resp.status != 200:
                    if resp.status == 401:   # the route sits behind the key guard
                        self.key_refused(target)
                    return {}
                body = b""
                async for chunk in resp.content.iter_chunked(8192):
                    body += chunk
                    if len(body) > _GPU_REPORT_LIMIT:
                        return {}
        except (aiohttp.ClientError, asyncio.TimeoutError):
            return {}
        return gpu_report(body)

    # ------------------------- upstream keys -------------------------- #

    def holds_key(self, target: str) -> bool:
        """Whether `target` may be routed to as far as keys go (see the module comment)."""
        return not self._key_with or target in self._holding

    def key_refused(self, target: str) -> bool:
        """`target` answered this gateway's key with 401: unkeyed until a probe keys it
        again. Whether this fleet keys its targets (else nothing changes)."""
        if not self._key_with:
            return False
        if target in self._holding:
            self._holding.discard(target)
            logger.warning("target %s refused this gateway's upstream key: out of "
                           "rotation until it is keyed again", target)
        return True

    def can_switch(self, target: str) -> bool:
        """Whether `target`'s guard can switch keys, as far as this fleet knows."""
        return self._can_switch.get(target, False) and target not in self._put_refused

    async def _check_key(self, target: str) -> None:
        """Read `target`'s switch route unless it answered for sure since it came up; then,
        when it can switch and this fleet keys its targets, key it unless it holds the
        key already or is waiting out a backoff."""
        epoch = self._epochs[target]
        if target not in self._settled:
            answer = await self._switch_answer(target)
            if not self._same(target, epoch):
                return
            if answer is not None:
                self._can_switch[target] = answer
                self._settled.add(target)
        if (self.can_switch(target) and self._key_with and target not in self._holding
                and self._clock() >= self._key_after.get(target, 0.0)):
            await self._key(target, epoch)

    async def _switch_answer(self, target: str) -> bool | None:
        """What `target`'s open GET of the switch route says for sure, None when nothing
        (see the module comment)."""
        try:
            async with self._probe_http().get(
                f"{target}{SWITCH_PATH}", allow_redirects=False,
                timeout=aiohttp.ClientTimeout(total=PROBE_TIMEOUT_S),
            ) as resp:
                if resp.status in (401, 404, 405):
                    return False
                size = resp.content_length
                if (resp.status == 200 and size is not None and size <= 64
                        and json.loads(await resp.read()) == {"switch": True}):
                    return True
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError, RecursionError):
            pass
        return None

    def _same(self, target: str, epoch: int) -> bool:
        """Whether `target` is still the one that was there at `epoch` (not dropped)."""
        return target in self.healthy and self._epochs[target] == epoch

    async def _key(self, target: str, epoch: int) -> None:
        """PUT this gateway's key to `target`, authorized by each key in turn (see the
        module comment)."""
        own = self._key_with[0]
        for key in self._key_with:
            try:
                async with self._probe_http().put(
                    f"{target}{SWITCH_PATH}", json={"key": own},
                    headers={"Authorization": f"Bearer {key}"}, allow_redirects=False,
                    timeout=aiohttp.ClientTimeout(total=PROBE_TIMEOUT_S),
                ) as resp:
                    status = resp.status
            except (aiohttp.ClientError, asyncio.TimeoutError):
                status = 0
            if not self._same(target, epoch):
                return
            if status == 204:
                self._holding.add(target)
                self._key_wait.pop(target, None)
                logger.info("target %s keyed", target)
                return
            if status in (404, 405):   # until it comes back up
                self._put_refused.add(target)
            if status != 401:
                break
        last = self._key_wait.get(target)
        wait = self._key_wait[target] = min(_KEY_BACKOFF_MAX_S,
                                            2 * last if last else self.health_interval_s)
        self._key_after[target] = self._clock() + wait
        logger.warning("target %s not keyed (last answer: %s): out of rotation, tried "
                       "again in %.0f s", target, status or "no answer", wait)

    def _serving_others(self, but: str | None = None) -> bool:
        """Whether a healthy, keyed target (other than `but`) is not held."""
        return any(t != but and t not in self.held and self.healthy[t]
                   and self.holds_key(t) for t in self.targets)

    def _hold(self, target: str, fault: str, detail: str) -> None:
        """Take `target` out of rotation for a GPU fault (see the module comment)."""
        if target not in self.healthy:
            return   # dropped by a retarget during the probe
        if target in self.targets and not self._serving_others(target):
            if target not in self.spared:
                self.spared[target] = fault
                logger.warning("target %s reports a GPU fault (%s: %s), but no other "
                               "target can take its requests: not held", target, fault,
                               detail)
            return
        self.spared.pop(target, None)
        self.held[target] = Held(fault, detail, self._clock() + self.drain_s)
        logger.warning("target %s held: GPU fault %s (%s); %d request(s) in flight "
                       "finish", target, fault, detail, self.inflight.get(target, 0))

    def _end_requests(self, target: str, *, silent_s: float) -> None:
        """End what is in flight to `target` and has had no byte from it for
        `silent_s` (each gets a 502, see Gateway._forward): a wedged backend keeps its
        connections open and would pin those requests, and their in-flight
        slots, forever. A dropped target's requests all go (silent_s=0)."""
        flights = self._requests.get(target, set())
        now = self._clock()
        stalled = {f for f in flights if now - f.last_byte >= silent_s}
        if not stalled:
            return
        flights -= stalled   # each is ended once
        logger.warning("target %s: ending %d request(s) in flight", target, len(stalled))
        when = asyncio.get_running_loop().time()
        for f in stalled:
            f.deadline.reschedule(when)

    def _end_unanswered(self, target: str) -> None:
        """End what is in flight to `target`, which a probe could not reach, and has had no
        answer from it yet: those the gateway sends elsewhere (see the module comment)."""
        flights = self._requests.get(target, set())
        waiting = {f for f in flights if not f.answered}
        if not waiting:
            return
        flights -= waiting
        logger.warning("target %s is away: %d request(s) sent elsewhere", target, len(waiting))
        when = asyncio.get_running_loop().time()
        for f in waiting:
            f.unreachable = True
            f.deadline.reschedule(when)

    async def health_loop(self) -> None:
        while True:
            try:
                await self.probe_once()
                self.finish_drains()   # a drain whose time ran out
            except Exception:   # never let the prober die
                logger.exception("health probe failed")
            await asyncio.sleep(self.health_interval_s)
