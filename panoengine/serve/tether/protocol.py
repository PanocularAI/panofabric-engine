# Copyright (c) Panocular AI.
"""The tether's wire protocol, v1: what the edge and the agent share.

Control lines are UTF-8 JSON objects ending in a newline, at most MAX_LINE bytes. The
one exception is the edge's answer to `status`: a single JSON line of any length, ended
by the edge closing the connection. A registration authenticates with an HMAC of the
route, run and generation (`token`); a status read with an HMAC of a fixed string
(`status_token`).

The edge routes a raw client connection by the server name in its TLS ClientHello
(`client_hello`). It takes the hello off the client's socket and sends it to an idle agent
connection right behind `go`, in the same write. The agent dials its target, answers
`ready` and passes the hello on, or answers `fail` and closes; on `fail`, or an end
before `ready`, the edge sends its copy to the next connection. A ClientHello alone
delivers no request, and a client sends nothing more until a ServerHello answers it, so
a retry never repeats one. After `ready`, both copy bytes (`pipe`).
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import socket
import urllib.parse

VERSION = 1
MAX_LINE = 4096
# The most bytes a ClientHello may take on the wire, record headers included.
MAX_HELLO = 16 * 1024
_CHUNK = 64 * 1024
# A writer's buffer high-water mark: past it, a copy waits for the reader.
WRITE_HIGH = 256 * 1024


def _mac(secret_hex: str, text: str) -> str:
    return hmac.new(bytes.fromhex(secret_hex), text.encode(), hashlib.sha256).hexdigest()


def token(secret_hex: str, name: str, run: str, gen: int) -> str:
    """The registration token for route `name`, run `run`, generation `gen`."""
    return _mac(secret_hex, f"tether/v{VERSION}|{name}|{run}|{gen}")


def status_token(secret_hex: str) -> str:
    """The token that reads an edge's status."""
    return _mac(secret_hex, f"tether/v{VERSION}|status")


def line(msg: dict) -> bytes:
    return json.dumps(msg, separators=(",", ":")).encode() + b"\n"


def send(writer: asyncio.StreamWriter, msg: dict) -> None:
    writer.write(line(msg))


async def recv(reader: asyncio.StreamReader) -> dict | None:
    """The next control line, None at the end of the stream. Raises ValueError for a
    line over MAX_LINE bytes, cut short, or not a JSON object with a string `op`."""
    line = await reader.readline()  # ValueError past the reader's own (larger) limit
    if not line:
        return None
    if len(line) > MAX_LINE or not line.endswith(b"\n"):
        raise ValueError("bad control line")
    msg = json.loads(line)
    if not isinstance(msg, dict) or not isinstance(msg.get("op"), str):
        raise ValueError("bad control line")
    return msg


def hostport(text: str, default_port: int | None = None) -> tuple[str, int]:
    """("host", port) from `HOST:PORT` (`[v6]:PORT` for IPv6), or from a bare HOST
    when `default_port` is given. Raises ValueError otherwise."""
    u = urllib.parse.urlsplit(f"//{text}")  # ValueError for a bad port or bracket
    port = default_port if u.port is None else u.port
    if not u.hostname or port is None or u.netloc != text or "@" in text:
        raise ValueError(f"{text!r} is not HOST:PORT")
    return u.hostname, port


def show(host: str, port: int) -> str:
    return f"[{host}]:{port}" if ":" in host else f"{host}:{port}"


KEEPIDLE_S, KEEPINTVL_S, KEEPCNT = 30, 10, 3


def tune(sock, *, agent_leg: bool = False) -> None:
    """No Nagle delay, and TCP keepalive so a dead peer of a quiet connection is found
    in about a minute (where the platform has the knobs). On the edge-agent leg also
    TCP_USER_TIMEOUT (Linux), so a peer that dies while data is unacknowledged, which
    keepalive does not probe, is dropped in the same time."""
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    opts = [("TCP_KEEPIDLE", KEEPIDLE_S), ("TCP_KEEPINTVL", KEEPINTVL_S), ("TCP_KEEPCNT", KEEPCNT)]
    if agent_leg:
        opts.append(("TCP_USER_TIMEOUT", (KEEPIDLE_S + KEEPINTVL_S * KEEPCNT) * 1000))
    for opt, value in opts:
        if hasattr(socket, opt):
            sock.setsockopt(socket.IPPROTO_TCP, getattr(socket, opt), value)


def run(main):
    """asyncio.run, on uvloop when it is installed: optional, and not a dependency."""
    try:
        from uvloop import run as runner
    except ImportError:
        runner = asyncio.run
    return runner(main)


# ------------------------------------------------------------- SNI -- #

class Incomplete(Exception):
    """The ClientHello is cut short: `need` bytes from the stream's start are needed."""

    def __init__(self, need: int) -> None:
        super().__init__(need)
        self.need = need


class _Cursor:
    def __init__(self, data: bytes) -> None:
        self.data, self.at = data, 0

    def take(self, n: int) -> bytes:
        if self.at + n > len(self.data):
            raise ValueError("truncated ClientHello")
        self.at += n
        return self.data[self.at - n:self.at]

    def int(self, n: int) -> int:
        return int.from_bytes(self.take(n))

    def sub(self, n: int) -> _Cursor:
        return _Cursor(self.take(n))

    def __bool__(self) -> bool:  # bytes left
        return self.at < len(self.data)


def client_hello(data: bytes) -> tuple[str | None, int]:
    """The TLS ClientHello at the start of `data`: the server name (SNI) it asks for, in
    lower case (None when it names none), and the bytes its records take. The hello may
    span several TLS records. Raises Incomplete when `data` holds only part of it,
    ValueError when it is not a ClientHello or would take more than MAX_HELLO bytes."""
    hello, at = b"", 0
    while True:
        if at + 5 > MAX_HELLO:
            raise ValueError("ClientHello over the size limit")
        if at + 5 > len(data):
            raise Incomplete(at + 5)
        kind, major, size = data[at], data[at + 1], int.from_bytes(data[at + 3:at + 5])
        if kind != 22 or major != 3 or size == 0:  # 22: a handshake record
            raise ValueError("not a TLS handshake")
        end = at + 5 + size
        if end > MAX_HELLO:
            raise ValueError("ClientHello over the size limit")
        if end > len(data):
            raise Incomplete(end)
        hello, at = hello + data[at + 5:end], end
        if len(hello) >= 4:
            if hello[0] != 1:  # 1: ClientHello
                raise ValueError("not a ClientHello")
            whole = 4 + int.from_bytes(hello[1:4])
            if whole > MAX_HELLO:
                raise ValueError("ClientHello over the size limit")
            if len(hello) >= whole:
                return _sni(_Cursor(hello[4:whole])), at


def _sni(body: _Cursor) -> str | None:
    body.take(2 + 32)          # legacy version, random
    body.take(body.int(1))     # session id
    body.take(body.int(2))     # cipher suites
    body.take(body.int(1))     # compression methods
    if not body:
        return None            # no extensions
    exts = body.sub(body.int(2))
    while exts:
        kind, ext = exts.int(2), exts.sub(exts.int(2))
        if kind != 0:          # 0: server_name
            continue
        names = ext.sub(ext.int(2))
        while names:
            name_type, name = names.int(1), names.take(names.int(2))
            if name_type == 0:  # host_name
                try:
                    return name.decode("ascii").rstrip(".").lower() or None
                except UnicodeDecodeError:
                    raise ValueError("server name is not ASCII") from None
        return None
    return None


# ------------------------------------------------------------ pipe -- #

async def pipe(a_reader: asyncio.StreamReader, a_writer: asyncio.StreamWriter,
               b_reader: asyncio.StreamReader, b_writer: asyncio.StreamWriter) -> None:
    """Copy bytes both ways until both directions end, then close both connections.

    An end of stream is passed on as a half-close when both connections can carry one
    (plain TCP). asyncio's TLS transport has no half-close, so on a pipe with a TLS
    side (every tether pipe: the edge-agent leg) the first end of stream, or an error
    either side, flushes what is buffered and closes both. Tethered clients speak TLS,
    whose own close_notify travels in-band, so none of them depends on a TCP half-close.
    """
    writers = (a_writer, b_writer)
    half_close = all(w.can_write_eof() for w in writers)
    for w in writers:
        w.transport.set_write_buffer_limits(high=WRITE_HIGH)

    def close() -> None:
        for w in writers:
            w.close()

    async def one_way(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        # ponytail: a Python byte-copy loop, and TLS on the edge-agent leg on top of the
        # client's own; splice(2) and kernel TLS, or a compiled edge, if tether CPU matters.
        try:
            while data := await reader.read(_CHUNK):
                writer.write(data)
                await writer.drain()
            if half_close:
                writer.write_eof()
                return
        except OSError:
            pass
        close()

    try:
        await asyncio.gather(one_way(a_reader, b_writer), one_way(b_reader, a_writer))
    finally:
        close()
