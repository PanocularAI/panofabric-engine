# Copyright (c) Panocular AI.
#
# The rollout queue: a standalone CPU process buffering rollout batches
# between the generator workers (push) and the trainer replicas (pop), used
# by BOTH decoupled strategies:
#   - async_inference: one trainer pops (the queue used to be embedded in the
#     trainer process; standalone, a trainer stall can never back up worker
#     pushes and queue traffic never shares the trainer's event loop).
#   - heloco_async_inference: N trainers pop from the same queue (any trainer
#     consumes any worker's rollouts, at-most-once).
#
# Deliberately dumb: a bounded FIFO of ``(worker_id, version, payload)``
# batches, where ``payload`` is the workers' rollout groups in ROLLOUT_FORMAT
# (JSON and raw arrays: panoengine.train.rl.rollout_format). The server checks
# the format a payload names and stores the rest unread: only the workers and
# the trainers have the RL stack its classes come from, this process runs on a
# CPU-only box. Full -> push rejected (503); the worker waits and retries,
# which holds its generation to the trainer's pace. Empty -> pop returns 204
# (the trainer polls). ``GET /stats`` reports the depth and the push/pop
# counters, which the control plane polls to size the generator pool. Runs
# next to the relay
# process (relay.py) but separately from it, so multi-GB
# checkpoint traffic and rollout traffic never queue behind each other.
#
# The one thing it decides: how the pool's groups in flight are split between
# the workers (split_groups). Each push may carry the worker's pace (its own
# groups_per_round, the groups it ran while it measured, how long a group takes
# and the tokens it generates per second); the answer says how many groups that
# worker should keep in flight. One group at a time moves from the worker whose
# groups take longest to the quickest, so a slow GPU's groups finish with a fast
# one's. The pace is self-reported and the queue has no auth, as for the rest of
# the rollout traffic: it bounds each value, nothing more (see Pace).
#
# Run as:
#   python -m panoengine.decentralized.rollout_queue \
#     --port 8767

import argparse
import asyncio
import logging
import math
import time
from dataclasses import dataclass
from typing import Literal

import aiohttp
from aiohttp import web

from panoengine.decentralized.wire_format import WireFormatError, check_format

logger = logging.getLogger(__name__)

#: Batch metadata headers; the body is the rollout groups in ROLLOUT_FORMAT.
WORKER_ID_HEADER = "X-Rollout-Worker-Id"
VERSION_HEADER = "X-Rollout-Version"

#: A worker's pace, on a push (optional: see Pace), and the queue's answer to it: the
#: groups that worker should keep in flight.
GROUPS_HEADER = "X-Rollout-Groups"
IN_FLIGHT_HEADER = "X-Rollout-In-Flight"
SPEED_HEADER = "X-Rollout-Tokens-Per-S"
SECONDS_HEADER = "X-Rollout-Seconds"
SPLIT_HEADER = "X-Rollout-Split"
SHARE_HEADER = "X-Rollout-Share"

#: A group moves once the slowest worker's groups take this many times as long as the
#: quickest's. Closer than that they finish together already, and the noise in a
#: measured time must not move work around.
_UNEVEN = 1.25

#: A worker keeps at most this many times its own groups_per_round in flight, whatever
#: the queue answers.
SHARE_CAP = 2

#: Ceilings on a reported pace. A value past one is a bug or a lie, and is cut to it.
_MAX_GROUPS = 1024
_MAX_SPEED = 1e9
_MAX_SECONDS = 3600.0

#: A worker that has not pushed for this many times the longest it went between two
#: pushes, as the queue's own clock saw it, and at least _GONE_MIN_S, has left the pool:
#: its groups leave the split with it. Long enough for a slow worker's first gap.
_GONE_GAPS = 4
_GONE_MIN_S = 300.0

#: The one body format the queue takes and a trainer reads. Change the number with
#: any change panoengine.train.rl.rollout_format's older readers can't read.
ROLLOUT_FORMAT = "panoengine-rollouts/1"


@dataclass(frozen=True)
class Pace:
    """How fast a worker generates, as it reports with each batch. Self-reported: the
    queue only cuts each value to its ceiling, so a worker that lies within them can
    still push every other worker down to one group."""

    groups: int
    """Its own groups_per_round: what it adds to the pool's total."""
    speed: float
    """Tokens it generates per second, smoothed: for the stats only."""
    seconds: float
    """Seconds a group takes from its start to its end, smoothed: what the split
    steers on."""
    in_flight: int
    """The groups it kept in flight while it measured ``seconds``."""
    split: Literal["speed", "even"] = "speed"
    """Its work_split: "even" keeps it at its own groups, out of the split."""


def split_groups(paces: dict[int, Pace], shares: dict[int, int]) -> dict[int, int]:
    """Each worker's groups in flight: the queue's last split, ``shares``, moved by one
    group at most. The pool's total is the sum of the workers' own groups_per_round. A
    worker that joins starts at its own number, and one set to "even" always keeps
    it; when one leaves or changes its number, every worker goes back to its own.

    Once every worker has measured its current share (Pace.in_flight), one whole group
    moves from the worker whose groups take longest to the one whose groups are
    quickest, while the first takes _UNEVEN times as long or more; closer than that the
    split stays. A group takes longer the more groups its worker runs, so this settles
    where groups finish together. Tokens per second would not: a worker given fewer
    groups measures slower and would lose even more. A worker slow even with one group
    in flight keeps one, and its groups still take longer: only a shorter length
    budget would fix that, and that changes what is learned. At most SHARE_CAP times a
    worker's own number."""
    new = {w: shares.get(w, p.groups) if p.split == "speed" else p.groups
           for w, p in paces.items()}
    if sum(new.values()) != sum(p.groups for p in paces.values()):
        new = {w: p.groups for w, p in paces.items()}
    steered = [w for w, p in paces.items() if p.split == "speed"]
    if any(paces[w].in_flight != new[w] for w in steered):
        return new
    givers = [w for w in steered if new[w] > 1]
    takers = [w for w in steered if new[w] < SHARE_CAP * paces[w].groups]
    if givers and takers:
        slow = max(givers, key=lambda w: paces[w].seconds)
        fast = min(takers, key=lambda w: paces[w].seconds)
        if paces[slow].seconds >= _UNEVEN * paces[fast].seconds:
            new[slow] -= 1
            new[fast] += 1
    return new


def _read_pace(headers) -> Pace | None:
    """The pace a push reports, each value cut to its ceiling, or None: an older
    worker, one still measuring, or a value that is not a positive finite number."""
    try:
        groups, in_flight = int(headers[GROUPS_HEADER]), int(headers[IN_FLIGHT_HEADER])
        speed, seconds = float(headers[SPEED_HEADER]), float(headers[SECONDS_HEADER])
        split = headers.get(SPLIT_HEADER, "speed")
    except (KeyError, ValueError):
        return None
    if (
        min(groups, in_flight) < 1
        or not 0 < speed < math.inf
        or not 0 < seconds < math.inf
        or split not in ("speed", "even")
    ):
        return None
    groups = min(groups, _MAX_GROUPS)
    return Pace(groups, min(speed, _MAX_SPEED), min(seconds, _MAX_SECONDS),
                min(in_flight, SHARE_CAP * groups), split)


class RolloutQueueServer:
    """Bounded queue of ``(worker_id, version, payload)`` batches, ``payload``
    being the rollout groups in ROLLOUT_FORMAT.

    A push in any other format is refused (415, naming both formats). Its place in
    the queue holds the refusal's text instead, so the trainer learns why no batch
    arrives (409 on that pop) and need not wait for its stall timeout.

    Push (``POST /rollouts``: metadata headers + payload body) and pop (``POST
    /rollouts/pop``: the same, back) are both at-most-once: a popped batch is
    claimed and removed in one call
    -- a lost batch is cheaper than a trainer that stalls waiting on a wedged
    one, the same dropping philosophy the rest of this swarm uses. Safe under
    concurrent trainers despite no explicit lock: aiohttp's single-threaded
    event loop serializes handler bodies between awaits, and
    ``asyncio.Queue.get_nowait`` has no await in it, so two concurrent pops
    can't claim the same batch."""

    #: Small on purpose: everything queued ages while it waits, in trainer
    #: steps. At 256 a backlog built up early (generators briefly outran the
    #: trainer) and was consumed ~50 steps stale, then dropped -- 183 groups
    #: and a 354 s window in run 1bedef07b284. 32 single-group batches is
    #: ~6 steps of a 5-groups-per-step trainer, on top of its own buffer.
    DEFAULT_MAXSIZE = 32

    def __init__(self, maxsize: int = DEFAULT_MAXSIZE):
        self.queue: asyncio.Queue = asyncio.Queue(maxsize=maxsize)
        self.num_received = 0
        self.num_rejected = 0
        self.num_popped = 0
        # worker id -> (its latest pace, when it last pushed, the longest it went
        # between two pushes), by time.monotonic; and the split the queue answers.
        self._paces: dict[int, tuple[Pace, float, float]] = {}
        self._shares: dict[int, int] = {}

    def qsize(self) -> int:
        return self.queue.qsize()

    def routes(self) -> list:
        return [
            web.post("/rollouts", self._handle_push),
            web.post("/rollouts/pop", self._handle_pop),
            web.get("/stats", self._handle_stats),
        ]

    def app(self) -> web.Application:
        app = web.Application(client_max_size=1024**3)
        app.add_routes(self.routes())
        return app

    async def _handle_push(self, request: web.Request) -> web.Response:
        try:
            worker_id = int(request.headers[WORKER_ID_HEADER])
            version = int(request.headers[VERSION_HEADER])
        except (KeyError, ValueError) as exc:
            return web.Response(status=400, text=f"malformed rollout headers: {exc}")
        payload = await request.read()
        if not payload:
            return web.Response(status=400, text="empty rollout payload")
        try:
            check_format(payload, ROLLOUT_FORMAT)
        except WireFormatError as exc:
            refusal = f"the rollout queue refused a batch of worker {worker_id}: {exc}"
            logger.warning("%s", refusal)
            if not self.queue.full():
                self.queue.put_nowait((worker_id, version, refusal))
            return web.Response(status=415, text=refusal)
        # Before the full check: a worker waiting on a full queue is still in the pool,
        # and so is one whose push carries no pace (it is measuring a new share).
        now, pace = time.monotonic(), _read_pace(request.headers)
        if pace is not None or worker_id in self._paces:
            last, seen, gap = self._paces.get(worker_id, (pace, now, 0.0))
            self._paces[worker_id] = (pace or last, now, max(gap, now - seen))
        try:
            self.queue.put_nowait((worker_id, version, payload))
        except asyncio.QueueFull:
            self.num_rejected += 1
            return web.Response(status=503, text="rollout queue full; consumer stalled")
        self.num_received += 1
        if pace is None:
            return web.Response(status=204)
        return web.Response(status=204, headers={SHARE_HEADER: str(self.shares()[worker_id])})

    def shares(self) -> dict[int, int]:
        """The groups each worker that reports its pace should keep in flight
        (split_groups), after forgetting the workers that left. Safe to call at any
        time: a group moves only once every worker has measured its current share."""
        now = time.monotonic()
        self._paces = {
            w: (pace, seen, gap)
            for w, (pace, seen, gap) in self._paces.items()
            if now - seen <= max(_GONE_MIN_S, _GONE_GAPS * gap)
        }
        self._shares = split_groups(
            {w: pace for w, (pace, _, _) in self._paces.items()}, self._shares
        )
        return self._shares

    def stats(self) -> dict:
        """Depth and lifetime counters. ``rejected`` rising while ``qsize`` sits
        at ``maxsize`` means the generators are ahead of the trainers; an empty
        queue with a waiting trainer means they are behind. ``generators``: each
        worker that reports its pace, with its groups in flight, its seconds per
        group and its tokens per second."""
        shares = self.shares()
        return {
            "qsize": self.queue.qsize(),
            "maxsize": self.queue.maxsize,
            "received": self.num_received,
            "rejected": self.num_rejected,
            "popped": self.num_popped,
            "generators": {
                str(w): {
                    "share": shares[w],
                    "seconds": round(pace.seconds, 3),
                    "tokens_per_s": round(pace.speed, 1),
                }
                for w, (pace, _, _) in self._paces.items()
            },
        }

    async def _handle_stats(self, request: web.Request) -> web.Response:
        del request
        return web.json_response(self.stats())

    async def _handle_pop(self, request: web.Request) -> web.Response:
        del request
        try:
            worker_id, version, payload = self.queue.get_nowait()
        except asyncio.QueueEmpty:
            return web.Response(status=204)
        headers = {WORKER_ID_HEADER: str(worker_id), VERSION_HEADER: str(version)}
        if isinstance(payload, str):  # a refusal, see _handle_push
            return web.Response(status=409, text=payload, headers=headers)
        self.num_popped += 1
        return web.Response(
            body=payload, content_type="application/octet-stream", headers=headers
        )


class RolloutQueuePushClient:
    """The generator workers' side: one HTTP POST per batch, the groups
    encoded here and the ids in headers.

    A full queue (503) is backpressure, not failure: ``send`` waits and retries
    until the trainer has popped room, so the worker -- which awaits each send
    before starting new groups -- generates at the trainer's pace instead of
    racing ahead into rollouts that go stale in the queue. A queue that takes
    another format (415) raises: no later batch would be accepted either. Any
    other rejection or a transport failure is logged and the batch dropped: a
    dead or wedged queue must not stall the worker, and the trainer's
    max_staleness bound tolerates lost rollouts."""

    def __init__(self, queue_address: str, *, timeout_s: float = 30.0,
                 full_retry_s: float = 1.0):
        if not queue_address.strip():
            raise ValueError(
                "queue_address is required (set $ASYNC_INFERENCE_ROLLOUT_QUEUE_ADDR)"
            )
        self.queue_address = queue_address.rstrip("/")
        self._timeout_s = timeout_s
        self._full_retry_s = full_retry_s
        self.share: int | None = None
        """The groups the queue last asked this worker to keep in flight, in answer to
        its pace; None until it does (no pace sent yet, or an older queue)."""

    async def send(
        self, worker_id: int, version: int, groups: list, pace: Pace | None = None
    ) -> bool:
        """Returns True once the queue accepted the batch (waiting while it is
        full), False if it was rejected otherwise or is unreachable -- never
        raises on a transport failure. Raises WireFormatError when the queue
        takes another format than this worker writes. With ``pace``, an accepted
        batch also updates ``share``."""
        # Here, not at the top: the queue process has no RL stack to import.
        from panoengine.train.rl.rollout_format import encode

        payload = encode(groups)
        headers = {WORKER_ID_HEADER: str(worker_id), VERSION_HEADER: str(version)}
        if pace is not None:
            headers |= {
                GROUPS_HEADER: str(pace.groups),
                IN_FLIGHT_HEADER: str(pace.in_flight),
                SPEED_HEADER: f"{pace.speed:.3f}",
                SECONDS_HEADER: f"{pace.seconds:.3f}",
                SPLIT_HEADER: pace.split,
            }
        try:
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=self._timeout_s)
            ) as session:
                while True:
                    async with session.post(
                        f"{self.queue_address}/rollouts", data=payload, headers=headers
                    ) as resp:
                        status = resp.status
                        reason = await resp.text()
                        share = resp.headers.get(SHARE_HEADER)
                    if status != 503:
                        break
                    await asyncio.sleep(self._full_retry_s)
                if status == 204:
                    if share is not None:  # a push without a pace gets no answer
                        self.share = int(share)
                    return True
                if status == 415:
                    raise WireFormatError(reason)
                logger.warning(
                    "rollout push to %s rejected (status=%d): %s",
                    self.queue_address,
                    status,
                    reason,
                )
                return False
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            # TimeoutError too: aiohttp raises plain asyncio.TimeoutError (not
            # a ClientError) on a slow queue; a push must never raise.
            logger.warning("rollout push to %s failed: %s", self.queue_address, exc)
            return False


class RolloutQueuePopClient:
    """The trainer replicas' side: pops one batch at a time.

    A non-blocking poll: :meth:`pop` returns ``None`` immediately if the
    queue is empty or unreachable (the pure-learner consumer then waits
    ``queue_poll_interval_s`` and retries). It raises only when
    ``max_unreadable_in_a_row`` batches in a row can't be read: one is a
    corrupt batch, dropped; a run of them means the workers send something
    this trainer can't read (another version), and raising stops the trainer
    with that cause instead of a stall timeout blaming dead workers. Multiple trainer
    replicas pop from the SAME queue concurrently -- an at-most-once claim
    per call, so no two trainers ever consume the same batch."""

    def __init__(
        self,
        queue_address: str,
        *,
        timeout_s: float = 30.0,
        max_unreadable_in_a_row: int = 3,
    ):
        if not queue_address.strip():
            raise ValueError("queue_address is required (set $ROLLOUT_QUEUE_ADDR)")
        self.queue_address = queue_address.rstrip("/")
        self._timeout_s = timeout_s
        self._max_unreadable = max_unreadable_in_a_row
        self._unreadable_in_a_row = 0

    async def pop(self):
        """Returns ``(worker_id, version, groups)`` or ``None`` (empty queue,
        unreachable/slow server, or a batch that can't be read or that the queue
        refused, which is dropped). Raises RuntimeError with the reason once
        ``max_unreadable_in_a_row`` can't."""
        from panoengine.train.rl.rollout_format import decode

        try:
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=self._timeout_s)
            ) as session:
                async with session.post(f"{self.queue_address}/rollouts/pop") as resp:
                    if resp.status == 204:
                        return None
                    if resp.status not in (200, 409):
                        logger.warning(
                            "rollout pop from %s failed (status=%d)",
                            self.queue_address,
                            resp.status,
                        )
                        return None
                    worker_id = int(resp.headers[WORKER_ID_HEADER])
                    version = int(resp.headers[VERSION_HEADER])
                    data = await resp.read()
                    refused = resp.status == 409
        except (aiohttp.ClientError, asyncio.TimeoutError, KeyError, ValueError) as exc:
            # TimeoutError too: one slow response must not kill the consumer.
            logger.warning("rollout pop from %s failed: %s", self.queue_address, exc)
            return None
        try:
            if refused:
                raise WireFormatError(data.decode())
            groups = decode(data)
        except Exception as exc:  # whatever a broken batch makes the reader raise
            self._unreadable_in_a_row += 1
            if self._unreadable_in_a_row >= self._max_unreadable:
                raise RuntimeError(
                    f"{self._unreadable_in_a_row} rollout batches in a row could not "
                    f"be read (latest from worker {worker_id}, v{version}: {exc}) -- "
                    "are the workers running the same engine version as this trainer?"
                ) from exc
            logger.warning(
                "dropped an unreadable rollout batch from worker %d (v%d): %s",
                worker_id, version, exc,
            )
            return None
        self._unreadable_in_a_row = 0
        return worker_id, version, groups

    async def generator_metrics(self) -> dict[str, float]:
        """The generator pool's split, for a window's metrics line: each worker's
        part of the pool's groups in flight (``generator_share/<worker id>``), and
        how many seconds longer the slowest worker's groups take than the fastest's
        (``finish_spread_s``). Empty when no worker reports its pace, or the queue
        can't be reached: a missing metric must not stop training."""
        try:
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=self._timeout_s)
            ) as session:
                async with session.get(f"{self.queue_address}/stats") as resp:
                    stats = await resp.json()
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
            logger.warning("rollout queue stats from %s failed: %s", self.queue_address, exc)
            return {}
        generators = stats.get("generators") or {}  # none from an older queue
        if not generators:
            return {}
        total = sum(g["share"] for g in generators.values())
        seconds = [g["seconds"] for g in generators.values()]
        return {
            **{f"generator_share/{w}": round(g["share"] / total, 3) for w, g in generators.items()},
            "finish_spread_s": round(max(seconds) - min(seconds), 3),
        }


async def _serve(*, host: str, port: int, advertise_host: str, maxsize: int) -> None:
    server = RolloutQueueServer(maxsize=maxsize)
    runner = web.AppRunner(server.app())
    await runner.setup()
    await web.TCPSite(runner, host, port).start()
    # `host` is the bind interface (often "0.0.0.0"); remote trainers/workers
    # need a real, connectable hostname/IP, so this is printed separately.
    print(f"ROLLOUT_QUEUE_ADDR=http://{advertise_host}:{port}", flush=True)
    logger.info(
        "rollout queue listening on %s:%d, advertised as %s (maxsize=%d)",
        host,
        port,
        advertise_host,
        maxsize,
    )
    await asyncio.Event().wait()  # serve until killed


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="standalone rollout queue")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument(
        "--advertise_host",
        type=str,
        default=None,
        help="hostname/IP trainers and workers use to reach this process "
        "(default: $TORCHFT_PS_ADVERTISE_HOST if set, else this machine's "
        "hostname -- NOT --host, which is only the local bind interface)",
    )
    parser.add_argument("--maxsize", type=int, default=RolloutQueueServer.DEFAULT_MAXSIZE)
    args = parser.parse_args()

    from torchft.parameter_server import _resolve_advertise_host

    try:
        asyncio.run(
            _serve(
                host=args.host,
                port=args.port,
                advertise_host=_resolve_advertise_host(args.advertise_host),
                maxsize=args.maxsize,
            )
        )
    except KeyboardInterrupt:
        logger.info("rollout queue shutting down")


if __name__ == "__main__":
    main()
