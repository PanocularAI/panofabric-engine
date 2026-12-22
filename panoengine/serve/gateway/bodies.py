# Copyright (c) Panocular AI.
#
# Request bodies: how long one may take to arrive, and how much of them the gateway holds
# in memory at once. A client's body is read whole (its images are checked, its model and
# usage options read) and kept while a replica may still need it, a retry included.
#
# Time: over any WINDOW_S a body must bring WINDOW_BYTES (4 KiB/s, slower than a dial-up
# modem) or its end, else the client gets 408. One that is counted (below) must also bring
# a twentieth of what it counts for, so that it gives its memory back within some 10
# minutes: 5 MB may come at 9 KB/s, the largest body needs 112 KB/s.
#
# Memory: bodies share one budget (`--body-memory-mb`). A body is counted by its declared
# length before it is read, so the ones let in can finish. One that declares none, or is
# compressed, is counted as it arrives, by its size in memory: at first for a 256th of
# the budget, for which it waits like any other, then for more as it outgrows that. It
# does not wait for more (it gets 503), or such bodies would wait for each other. A body
# of up to SMALL bytes is never counted, dropped or made to wait (the cap on open
# connections bounds how many there are: connections.py), so large bodies never hold up
# ordinary chats.
#
# With no room left, the bodies of requests a replica has in full are dropped first, the
# oldest first. They are kept only for a retry: such a request is not retried if its
# replica then answers 502 or 503. Else the request waits up to WAIT_S for room, then gets
# 503 + Retry-After; at most MAX_WAITING wait at once.
#
# Shares: the memory is shared between owners, the keys (without keys, the clients'
# addresses). The next body let in is the first of the owner that holds and waits for the
# least, and while it does not fit nothing else is let in: were smaller ones, room for it
# might never come. Several bodies of one owner on their way in may hold at most three
# quarters of the memory together, and half while another owner waits. One owner has at
# most OWNER_WAITING of the places to wait.

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import AsyncIterator
from contextlib import suppress

from aiohttp import hdrs, web

MAX_BODY = 64 * 1024 * 1024
BODY_MEMORY = 256 * 1024 * 1024
SMALL = 64 * 1024
WINDOW_S = 30.0
WINDOW_BYTES = 120 * 1024
_WINDOWS = 20   # a counted body is in within that many
WAIT_S = 10.0
MAX_WAITING = 1536
OWNER_WAITING = 1024
# What aiohttp buffers of a body nobody reads yet, before it stops reading the socket.
READ_BUFFER = 64 * 1024
# How much of a body goes to a replica's connection at a time.
_PIECE = 256 * 1024


class BodyRefused(Exception):
    """A request whose body is not read (any further): the answer's status and message."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status, self.message = status, message


class Body:
    """One request's body, counted against `memory` for `owner` until it is dropped."""

    def __init__(self, memory: BodyMemory, owner: str = "") -> None:
        self._memory = memory
        self.owner = owner
        self.data = b""
        self.size = 0
        self.counted = 0   # its share of the memory
        self.dropped = False
        self.keep = False   # needed after a replica has it: not dropped then

    def set(self, data: bytes) -> None:
        """`data` is the body from now on: as it was read, or as it was rewritten."""
        self.data, self.size = data, len(data)
        self._memory.count(self, self.size if self.size > SMALL else 0)

    def drop(self) -> None:
        self.data, self.dropped = b"", True
        self._memory.count(self, 0)

    def hold(self) -> None:
        """A replica is about to get it: it can't be dropped until one has it in full."""
        self._memory.unsent(self)

    def outgoing(self, end: bytes = b"") -> tuple[dict[str, str], bytes | AsyncIterator[bytes]]:
        """What a request to a replica sends, and the headers that needs: a counted body
        goes in pieces, so that nothing but this object holds it. `end`, when given, goes
        in place of the body's last byte (a JSON object's closing brace)."""
        size = self.size - bool(end)
        if not self.counted:
            return {}, self.data[:size] + end
        return {hdrs.CONTENT_LENGTH: str(size + len(end))}, self._pieces(size, end)

    async def _pieces(self, size: int, end: bytes) -> AsyncIterator[bytes]:
        for at in range(0, size, _PIECE):
            yield self.data[at:min(size, at + _PIECE)]
        if end:
            yield end
        if not self.keep:
            self._memory.sent(self)


class BodyMemory:
    """The request bodies one gateway holds, at most `limit` bytes of them (see the
    module comment). Used only from the event loop, so no lock."""

    def __init__(self, limit: int = BODY_MEMORY, *, wait_s: float = WAIT_S,
                 window_s: float = WINDOW_S) -> None:
        if limit < MAX_BODY:
            raise ValueError("the memory for request bodies must be at least "
                             f"{MAX_BODY // 1024**2} MB, the largest body taken")
        self.limit = limit
        self.wait_s = wait_s
        self.window_s = window_s
        self.held = 0
        self.refused: Counter[str] = Counter({"body_size": 0, "body_timeout": 0,
                                              "body_memory": 0})
        self._sent: dict[Body, None] = {}   # a replica has them, the oldest first
        self._owned: Counter[str] = Counter()   # by owner, what the others hold
        # By owner, the bodies waiting for room, the first come first, and what they are
        # to count for.
        self._waiting: dict[str, dict[asyncio.Future[None], tuple[Body, int]]] = {}
        self._wanted: Counter[str] = Counter()   # by owner, the sum of those

    async def read(self, request: web.Request, body: Body) -> None:
        """Read `request`'s body into `body`. Raises BodyRefused when it is too large, too
        slow, or there is no room for it."""
        declared = request.content_length or 0
        if declared > MAX_BODY:
            raise self._too_large()
        if declared > SMALL and hdrs.CONTENT_ENCODING not in request.headers:
            await self._take(body, declared)
        loop = asyncio.get_running_loop()
        data, mark, due = bytearray(), 0, WINDOW_BYTES
        try:
            async with asyncio.timeout(self.window_s) as window:
                while chunk := await request.content.readany():
                    data += chunk
                    if len(data) > MAX_BODY:
                        raise self._too_large()
                    due = max(WINDOW_BYTES, body.counted // _WINDOWS)
                    on_time = len(data) - mark >= due
                    if body.counted and len(data) > body.counted:
                        self._grow(body, len(data))
                    elif not body.counted and len(data) > SMALL:
                        window.reschedule(None)   # waiting for room is not the client's time
                        await self._take(body, max(len(data), self.limit // 256))
                        on_time = True
                    if on_time:
                        mark = len(data)
                        window.reschedule(loop.time() + self.window_s)
        except TimeoutError:
            raise self._refuse(
                "body_timeout", 408, "The request's body arrived too slowly: less than "
                f"{due // 1024} KiB in {self.window_s:g} s.") from None
        body.set(bytes(data))

    def _refuse(self, reason: str, status: int, message: str) -> BodyRefused:
        self.refused[reason] += 1
        return BodyRefused(status, message)

    def _too_large(self) -> BodyRefused:
        return self._refuse("body_size", 413,
                            f"A request body may be at most {MAX_BODY // 1024**2} MiB.")

    def _no_room(self) -> BodyRefused:
        return self._refuse("body_memory", 503, "This endpoint is holding as many large "
                            "requests as it has memory for; retry shortly.")

    # ------------------------------ letting in ------------------------------ #

    async def _take(self, body: Body, size: int) -> None:
        """Count `body`, which counts for nothing yet, for `size` bytes, once it is its
        turn and there is room for it."""
        if (len(self._waiting.get(body.owner, ())) >= OWNER_WAITING
                or sum(map(len, self._waiting.values())) >= MAX_WAITING):
            raise self._no_room()
        ready = asyncio.get_running_loop().create_future()
        self._waiting.setdefault(body.owner, {})[ready] = body, size
        self._wanted[body.owner] += size
        self._wake()
        try:
            with suppress(TimeoutError):
                async with asyncio.timeout(self.wait_s):
                    await ready   # counted by _wake
                    return
        finally:
            if self._leave_queue(body.owner, ready):
                self._wake()   # it may have been others' turn to wait for it
        raise self._no_room()

    def _grow(self, body: Body, size: int) -> None:
        """Count `body`, which is counted already, for `size` bytes, now or never."""
        if not (self._in_share(body, size, self.limit * 3 // 4)
                and self._make_room(size - body.counted)):
            raise self._no_room()
        self._recount(body, size)

    def _in_share(self, body: Body, size: int, share: int) -> bool:
        """Whether `body` may count for `size` bytes within its owner's `share`: any size
        when it is the owner's only one on its way in."""
        others = self._owned[body.owner] - body.counted
        return not others or others + size <= share

    def _wake(self) -> None:
        """Let in waiting bodies, in turn, while there is room (see the module comment)."""
        while self._waiting:
            share = self.limit // 2 if len(self._waiting) > 1 else self.limit * 3 // 4
            turn = []
            for owner, own in self._waiting.items():
                ready, (body, size) = next(iter(own.items()))
                if self._in_share(body, size, share):
                    turn.append((self._owned[owner] + self._wanted[owner], len(turn),
                                 ready, body, size))
            if not turn:
                return
            _, _, ready, body, size = min(turn)
            if not ready.done():   # else it gave up
                if not self._make_room(size):
                    return
                self._recount(body, size)
                ready.set_result(None)
            self._leave_queue(body.owner, ready)

    def _leave_queue(self, owner: str, ready: asyncio.Future[None]) -> bool:
        """Whether `ready` was still waiting."""
        own = self._waiting.get(owner, {})
        if ready not in own:
            return False
        self._wanted[owner] -= own.pop(ready)[1]
        if not own:
            del self._waiting[owner], self._wanted[owner]
        return True

    def _make_room(self, size: int) -> bool:
        """Whether `size` more bytes fit, sent bodies dropped if that makes them fit."""
        over = self.held + size - self.limit
        if over <= 0:
            return True
        if over > sum(b.counted for b in self._sent):
            return False
        while self.held + size > self.limit:
            old = next(iter(self._sent))
            self._recount(old, 0)
            old.data, old.dropped = b"", True
            del self._sent[old]
        return True

    # ------------------------------ counting ------------------------------ #

    def count(self, body: Body, size: int) -> None:
        """`body` counts for `size` bytes from now on, room or not."""
        freed = size < body.counted
        self._recount(body, size)
        if not size:
            self._sent.pop(body, None)
        if freed:
            self._wake()

    def unsent(self, body: Body) -> None:
        if body in self._sent:
            del self._sent[body]
            self._own(body.owner, body.counted)

    def sent(self, body: Body) -> None:
        """A replica has `body` in full: only a retry would still need it."""
        if body.counted and body not in self._sent:
            self._sent[body] = None
            self._own(body.owner, -body.counted)
            self._wake()

    def _recount(self, body: Body, size: int) -> None:
        self.held += size - body.counted
        if body not in self._sent:
            self._own(body.owner, size - body.counted)
        body.counted = size

    def _own(self, owner: str, size: int) -> None:
        self._owned[owner] += size
        if not self._owned[owner]:
            del self._owned[owner]
