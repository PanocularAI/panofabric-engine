# Copyright (c) Panocular AI.
#
# The client connections a gateway holds open: how many, and for how long one may go
# without a request. Each is watched from its accept on (Connections.protocol wraps
# aiohttp's own protocol, for every site of the app's runner):
#
#   - HEAD_S for its first request's headers to be in, the TLS handshake included, and
#     for a later request's, from that request's first byte (or from the end of the answer
#     before it, when that byte came earlier). Past it, a client that sent part of a
#     request gets 408; one that sent nothing is just closed.
#   - KEEPALIVE_S idle between two requests (aiohttp's setting).
#   - at most `cap()` open. One more closes the connection that went longest without a
#     request; with a request in progress on every one of them, the new one gets 503.
#   - MAX_HEAD_BYTES of a request's headers (431), and of what a client sends behind a
#     request still being answered (the connection is closed: no client in common use
#     does).
#
# A connection whose request is being answered is never closed to make room, and no limit
# of time runs on it, however long its answer streams. One that is closed gets _CLOSE_S to
# take what it was sent. A request's body has limits of its own (bodies.py).

from __future__ import annotations

import asyncio
import json
import ssl
from collections import Counter
from collections.abc import Callable
from contextlib import suppress

from aiohttp import web

HEAD_S = 20.0
# Longer than the 600 s some load balancers keep an idle connection to use again: the
# side that sends the next request should be the one that closes.
KEEPALIVE_S = 620.0
MAX_HEAD_BYTES = 64 * 1024
# How long a closed connection gets for its client to take what it was sent, and how many
# get that time at once (past that, they are closed at once). They are not in the cap.
_CLOSE_S = 5.0
_CLOSING = 256

_HEAD_END = b"\r\n\r\n"


def _answer(status: str, message: str, *headers: str) -> bytes:
    """A whole HTTP answer, for a connection no request handler will answer on."""
    body = json.dumps({"error": {"message": message, "type": (
        "server_error" if status.startswith("5") else "invalid_request_error")}}).encode()
    head = [f"HTTP/1.1 {status}", "Content-Type: application/json; charset=utf-8",
            f"Content-Length: {len(body)}", "Connection: close", *headers]
    return "\r\n".join(head).encode() + _HEAD_END + body


_FULL = _answer("503 Service Unavailable",
                "This endpoint has as many connections open as it can hold; retry shortly.",
                "Retry-After: 1")
_LATE = _answer("408 Request Timeout",
                f"The request's headers did not arrive within {HEAD_S:g} s.")
_LONG = _answer("431 Request Header Fields Too Large",
                f"The request's headers are over {MAX_HEAD_BYTES // 1024} KiB.")


class Connections:
    """The connections one gateway has open (see the module comment), and how many it
    closed or refused, by reason."""

    def __init__(self, cap: Callable[[], int], *, head_s: float = HEAD_S) -> None:
        self.cap = cap
        self.head_s = head_s
        self.closed: Counter[str] = Counter(
            {"full": 0, "idle": 0, "header_timeout": 0, "header_size": 0})
        self.open: set[_Connection] = set()   # held to the cap
        # Those of them without a request in progress, the longest without one first.
        self.idle: dict[_Connection, None] = {}
        self.closing: set[_Connection] = set()   # refused, or closed: see _CLOSING
        self.serving: dict[asyncio.BaseProtocol, _Connection] = {}   # by aiohttp's protocol

    def __len__(self) -> int:
        return len(self.open) + len(self.closing)

    def protocol(self, http: Callable[[], asyncio.Protocol],
                 tls: ssl.SSLContext | None) -> Callable[[], asyncio.Protocol]:
        """The protocol factory of a listening socket: aiohttp's (`http`), watched, and
        behind TLS with `tls`."""
        return lambda: _Connection(self, http, tls)

    @web.middleware
    async def middleware(self, request: web.Request, handler) -> web.StreamResponse:
        """Marks the request's connection as busy until it is answered."""
        conn = self.serving.get(request.protocol)
        if conn is None:   # not accepted through `protocol`
            return await handler(request)
        conn.began(request)
        try:
            return await handler(request)
        finally:
            conn.ended()

    def close(self) -> None:
        """Drop the connections aiohttp does not know (a handshake under way, a refused
        one): it closes the others itself."""
        for conn in (self.open | self.closing) - set(self.serving.values()):
            conn.drop()


class Runner(web.AppRunner):
    """An app's runner whose sites accept through `connections`, and serve `tls`."""

    def __init__(self, app: web.Application, connections: Connections,
                 tls: ssl.SSLContext | None, **kwargs) -> None:
        super().__init__(app, keepalive_timeout=KEEPALIVE_S, **kwargs)
        self._connections = connections
        self._tls = tls

    @property
    def server(self) -> Callable[[], asyncio.Protocol] | None:
        """What a site listens with (None before setup)."""
        http = super().server
        return None if http is None else self._connections.protocol(http, self._tls)


class _Connection(asyncio.Protocol):
    """One accepted connection: aiohttp's protocol for it, once its TLS is up, behind the
    limits of `all_`."""

    def __init__(self, all_: Connections, http: Callable[[], asyncio.Protocol],
                 tls: ssl.SSLContext | None) -> None:
        self._all = all_
        self._new_http = http
        self._tls = tls
        self._http: asyncio.Protocol | None = None
        self._socket: asyncio.Transport | None = None
        self._transport: asyncio.Transport | None = None   # `_socket`, or the TLS over it
        self._handshake: asyncio.Task[None] | None = None
        self._timer: asyncio.TimerHandle | None = None
        self._refused = False
        self._ending = False   # only its end is awaited
        self._early: list[bytes] = []   # received before `_http` was there
        # What is still to come of the last request's body: its bytes, or while it is
        # chunked (aiohttp knows its end) its reader.
        self._left = 0
        self._chunks: asyncio.StreamReader | None = None
        # The requests behind it: the bytes received, and the end of those, from before
        # the end of the first one's headers on.
        self._ahead = 0
        self._next = bytearray()

    # ------------------------------ the socket ------------------------------ #

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        self._socket = self._transport = transport
        all_ = self._all
        while len(all_.open) >= all_.cap() and all_.idle:
            all_.closed["idle"] += 1
            next(iter(all_.idle)).leave()
        if len(all_.open) >= all_.cap():
            all_.closed["full"] += 1
            if len(all_.closing) >= _CLOSING:
                self.drop()
                return
            self._refused = True
            all_.closing.add(self)
            self._start_timer(_CLOSE_S, self.drop)
        else:
            all_.open.add(self)
            all_.idle[self] = None
            self._start_timer(all_.head_s, self._late)
        if self._tls is None:
            self._serve(transport)
        else:
            transport.pause_reading()   # until the handshake reads
            self._handshake = asyncio.create_task(self._shake_hands(transport, self._tls))

    async def _shake_hands(self, transport: asyncio.Transport, tls: ssl.SSLContext) -> None:
        secured = None
        with suppress(OSError):   # ssl.SSLError is one: a client that speaks no TLS, or left
            secured = await asyncio.get_running_loop().start_tls(
                transport, self, tls, server_side=True)
        if secured is None or not (self in self._all.open or self in self._all.closing):
            self._gone()
        else:
            self._serve(secured)

    def _serve(self, transport: asyncio.Transport) -> None:
        """Hand the connection to aiohttp, or refuse it."""
        self._transport = transport
        if self._refused:
            self.leave(_FULL)
            return
        self._http = self._new_http()
        self._all.serving[self._http] = self
        self._http.connection_made(transport)
        early, self._early = self._early, []
        for data in early:
            self.data_received(data)

    def data_received(self, data: bytes) -> None:
        if self._ending:
            return
        if self._http is None:   # came with the end of the TLS handshake
            self._early.append(data)
            return
        if following := self._past_the_body(data):
            idle = self in self._all.idle
            # With its headers in, a request begins (`began`) an event or two later: what
            # comes until then is its body.
            if self._ahead > MAX_HEAD_BYTES and not (idle and _HEAD_END in self._next):
                self._all.closed["header_size"] += 1
                if idle:
                    self.leave(_LONG)
                else:
                    self.drop()
                return
            self._ahead += len(following)
            self._next += following
            if _HEAD_END not in self._next:
                del self._next[:-3]
            if self._timer is None and idle:
                self._start_timer(self._all.head_s, self._late)
        self._http.data_received(data)

    def _past_the_body(self, data: bytes) -> bytes:
        """What of `data` is not the last request's body: the requests behind it."""
        if self._left:
            data, self._left = data[self._left:], max(0, self._left - len(data))
        elif self._chunks is not None:
            if not self._chunks.is_eof():
                return b""
            self._chunks = None
        # Blank lines before a request are allowed, and are none of it.
        return data if self._ahead else data.lstrip(b"\r\n")

    def eof_received(self) -> bool | None:
        return self._http.eof_received() if self._http is not None else None

    def pause_writing(self) -> None:
        if self._http is not None:
            self._http.pause_writing()

    def resume_writing(self) -> None:
        if self._http is not None:
            self._http.resume_writing()

    def connection_lost(self, exc: Exception | None) -> None:
        self._gone()
        if self._http is not None:
            self._http.connection_lost(exc)

    # ------------------------------ its requests ------------------------------ #

    def began(self, request: web.Request) -> None:
        """A request's headers are in: no limit of this module runs until it ended."""
        self._stop_timer()
        self._all.idle.pop(self, None)
        rest = self._next.partition(_HEAD_END)[2]
        size = request.content_length
        if size is None and request.body_exists:
            self._chunks, rest = request.content, bytearray()
        else:
            self._left = max(0, (size or 0) - len(rest))
            rest = rest[size or 0:].lstrip(b"\r\n")  # a blank line is no request
        self._next, self._ahead = rest, len(rest)

    def ended(self) -> None:
        if self in self._all.open:
            self._all.idle[self] = None
            if self._ahead:
                self._start_timer(self._all.head_s, self._late)

    # ------------------------------ its end ------------------------------ #

    def _late(self) -> None:
        self._all.closed["header_timeout"] += 1
        if self._http is not None and self._ahead:
            self.leave(_LATE)
        else:
            self.drop()

    def leave(self, answer: bytes = b"") -> None:
        """Close the connection once its client took what it was sent, `answer` last, or
        in _CLOSE_S. Closed at once, what the client is still sending would reset it, and
        the client might never see that answer."""
        self._gone()
        self._ending = True
        if answer:
            self._transport.write(answer)
        unsent = self._socket.get_write_buffer_size() or self._transport.get_write_buffer_size()
        if not (answer or unsent) or len(self._all.closing) >= _CLOSING:
            self.drop()
            return
        self._all.closing.add(self)
        if answer and self._transport.can_write_eof():
            self._transport.write_eof()
        else:   # TLS says goodbye, and waits for the client's
            self._transport.close()
        self._start_timer(_CLOSE_S, self.drop)

    def drop(self) -> None:
        """Close the connection at once."""
        self._gone()
        if self._handshake is not None:
            self._handshake.cancel()
        self._transport.abort()

    def _gone(self) -> None:
        self._stop_timer()
        self._all.open.discard(self)
        self._all.idle.pop(self, None)
        self._all.closing.discard(self)
        self._all.serving.pop(self._http, None)

    def _start_timer(self, seconds: float, then: Callable[[], None]) -> None:
        self._stop_timer()
        self._timer = asyncio.get_running_loop().call_later(seconds, then)

    def _stop_timer(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
