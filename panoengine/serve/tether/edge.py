# Copyright (c) Panocular AI.
"""The tether edge: one public port that hands clients to agents, routed by TLS SNI.

    PANOFABRIC_TETHER_SECRETS=<hex>[,<hex>...] python -m panoengine.serve.tether.edge \\
        --listen 0.0.0.0:443 --name tether.example.com --cert edge.pem --key edge.key \\
        --route-suffix .example.com

Every connection's ClientHello is peeked first, and routes it:
- SNI == --name: an agent (or the status reader). The hello stays in the socket for the
  edge's own TLS (--cert/--key), and control lines follow (protocol.py).
- SNI of a registered route under a --route-suffix: a client. The edge takes the hello
  off the socket, sends it to an idle agent connection of that route behind `go`, and
  then passes bytes through without ever decrypting them: the client's TLS ends at the
  agent's target. A connection that never answers its `go` takes every idle
  connection of the same agent with it: that agent's host is gone.
- anything else, no SNI, a hello over 16 KiB or slower than 5 s: closed.

Registrations are checked against the secrets in PANOFABRIC_TETHER_SECRETS (current
first, then older ones during a rotation), so the edge never calls anyone. Its status
says which one each route last registered with (`secret`: 0 is the current one), so a
rotation can tell when no route needs an older one. Per route the highest generation
wins; a route with no connection for 10 minutes is forgotten.

Per source address, failures at the edge's own name (a failed TLS handshake, a missing
or bad first line, a registration or status read refused for its version, name or
token) and hellos slower than 5 s draw on a token bucket (--rate-per-ip,
--burst-per-ip). While it is empty, that address's new connections to the edge's own
name are closed. Its open connections, and its clients of live routes (capped by
--max-active-per-route), are left alone. Unknown names, and anything that is not a
ClientHello, are closed with no charge. Connections that still owe their hello or first
control line are capped in all (--max-pending) and per address (--max-pending-per-ip).
Once every such slot is taken, a new connection from an address that owes fewer than the
address owing the most takes that one's oldest slot: the slots are shared fairly between
addresses. A connection ended that way is charged only when it owed its first control
line, like any silent one. After its hello a client takes a slot of its own route only
(--max-active-per-route), and waits for that route's agent connections only.
On SIGTERM the edge drains: it stops listening, tells idle agents `bye draining`, lets
active clients finish up to --drain-timeout, and exits 0.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hmac
import os
import resource
import signal
import socket
import ssl
import time
from collections import deque
from dataclasses import dataclass, field

from panoengine.serve.tether.protocol import (
    MAX_HELLO,
    VERSION,
    Incomplete,
    client_hello,
    hostport,
    line,
    pipe,
    recv,
    run,
    send,
    status_token,
    token,
    tune,
)

SECRETS_ENV = "PANOFABRIC_TETHER_SECRETS"

HELLO_TIMEOUT_S = 5.0
CONTROL_TIMEOUT_S = 10.0  # an agent's TLS handshake, then its first line
PING_S = 20.0
PONG_TIMEOUT_S = 45.0
IDLE_WAIT_S = 3.0         # a client waits this long for an idle connection, per try
READY_TIMEOUT_S = 6.0     # the agent dials its target within 5 s
TRIES = 3                 # connections tried per client
ROUTE_TTL_S = 600.0       # a route with no connection this long is forgotten
PRUNE_EVERY_S = 60.0
# Control refusals a peer without the tether secret can cause, charged to its address.
_CHARGED = {"version", "bad-name", "bad-token", "unknown"}


@dataclass(eq=False)
class _Conn:
    """A registered agent connection."""

    reader: asyncio.StreamReader
    writer: asyncio.StreamWriter
    gen: int
    agent: str = ""  # the agent's id (hostname/pid): its connections share its fate
    keepalive: asyncio.Task | None = None


@dataclass(eq=False)
class _Route:
    """One name's agent connections. Kept for ROUTE_TTL_S after its last one ends, and
    its generation with it. An agent told `superseded` stops for good, so after that
    only an older one that never heard of the newer generation could take the name."""

    gen: int
    registered_at: float
    agent: str = ""
    secret: int = 0  # which secret its last registration was made with: 0, the current one
    idle: deque[_Conn] = field(default_factory=deque)
    active: int = 0
    waiters: deque[asyncio.Future] = field(default_factory=deque)
    empty_since: float | None = None


class _Buckets:
    """A token bucket per source address: `rate` tokens a second, at most `burst`. The
    table keeps the `size` addresses charged most recently."""

    # ponytail: one bucket per address, so an IPv6 client rotating through its /64 gets
    # many; key IPv6 by prefix if that matters. --max-pending bounds a wide flood.
    def __init__(self, rate: float, burst: float, size: int = 65536) -> None:
        self.rate, self.burst, self.size = rate, burst, size
        self._table: dict[str, tuple[float, float]] = {}  # address: (tokens, when)

    def ok(self, addr: str) -> bool:
        tokens, at = self._table.get(addr, (self.burst, 0.0))
        return tokens + (time.monotonic() - at) * self.rate >= 1

    def take(self, addr: str) -> None:
        now = time.monotonic()
        tokens, at = self._table.pop(addr, (self.burst, now))
        self._table[addr] = (min(self.burst, tokens + (now - at) * self.rate) - 1, now)
        if len(self._table) > self.size:
            del self._table[next(iter(self._table))]  # the least recently charged


async def _accepted(sock: socket.socket, ctx: ssl.SSLContext | None = None
                    ) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    """Streams over an accepted socket; with `ctx`, after the server's TLS handshake."""
    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader()
    protocol = asyncio.StreamReaderProtocol(reader)
    transport, _ = await loop.connect_accepted_socket(
        lambda: protocol, sock, ssl=ctx,
        ssl_handshake_timeout=CONTROL_TIMEOUT_S if ctx else None)
    return reader, asyncio.StreamWriter(transport, protocol, reader, loop)


async def peek_name(sock: socket.socket) -> tuple[str | None, int]:
    """The server name in the ClientHello waiting on `sock` and the hello's size, peeked:
    every byte stays in the socket for whoever reads it next. Between peeks SO_RCVLOWAT
    holds back the wake-up until the bytes the hello still needs are in, so a hello in
    pieces costs one wake-up per piece, never a spin. Raises ConnectionError when the peer closes first,
    ValueError for something that is not a ClientHello."""
    loop = asyncio.get_running_loop()
    fd, need, seen = sock.fileno(), 5, 0
    try:
        while True:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVLOWAT, need)
            readable = loop.create_future()
            loop.add_reader(fd, lambda f=readable: f.done() or f.set_result(None))
            try:
                await readable
            finally:
                loop.remove_reader(fd)
            data = sock.recv(MAX_HELLO, socket.MSG_PEEK)
            if len(data) <= seen:  # readable with nothing new: closed or reset
                raise ConnectionError("closed before its ClientHello")
            seen = len(data)
            try:
                return client_hello(data)
            except Incomplete as more:
                need = more.need
    finally:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVLOWAT, 1)


class Edge:
    """The edge's routes and connections. `start` listens, `drain` ends."""

    def __init__(self, name: str, ctx: ssl.SSLContext, suffixes: list[str],
                 secrets: list[str], *, max_active: int = 4096, max_idle: int = 512,
                 max_pending: int = 1024, max_pending_per_ip: int = 64,
                 rate_per_ip: float = 20.0, burst_per_ip: float = 100.0) -> None:
        self.name = name.rstrip(".").lower()
        self.ctx = ctx
        self.suffixes = tuple("." + s.strip(".").lower() for s in suffixes)
        self.secrets = secrets
        self.max_active = max_active
        self.max_idle = max_idle
        self.max_pending = max_pending
        self.max_pending_per_ip = max_pending_per_ip
        self.pending = 0
        # address: its pending connections, oldest first
        self._owing: dict[str, dict[socket.socket, None]] = {}
        # n: the addresses with n pending connections, in the order they got there
        self._owing_n: dict[int, dict[str, None]] = {}
        self.failures = _Buckets(rate_per_ip, burst_per_ip)
        self.routes: dict[str, _Route] = {}
        self.draining = False
        self._tasks: set[asyncio.Task] = set()
        self._clients: set[asyncio.Task] = set()

    async def start(self, host: str, port: int) -> tuple[str, int]:
        """Listen on host:port (0: any free port); returns the address bound."""
        self._lsock = socket.create_server(
            (host, port), family=socket.AF_INET6 if ":" in host else socket.AF_INET,
            backlog=4096)
        self._lsock.setblocking(False)
        self._accepting = self._spawn(self._accept())
        self._spawn(self._prune())
        return self._lsock.getsockname()[:2]

    async def drain(self, timeout: float) -> None:
        """Stop listening, tell idle agents `bye draining`, wait up to `timeout` for
        active clients, then close everything."""
        self.draining = True
        self._accepting.cancel()
        await asyncio.wait({self._accepting})
        self._lsock.close()
        for route in self.routes.values():
            for conn in list(route.idle):
                self._evict(route, conn, "draining")
        if self._clients:
            await asyncio.wait(self._clients, timeout=timeout)
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def _spawn(self, coro) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def _accept(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            try:
                sock, addr = await loop.sock_accept(self._lsock)
            except OSError:  # out of file descriptors, say: don't spin
                await asyncio.sleep(0.1)
                continue
            if (len(self._owing.get(addr[0], ())) >= self.max_pending_per_ip
                    or self.pending >= self.max_pending and not self._evict_for(addr[0])):
                sock.close()
                continue
            self._owe(addr[0], sock)  # counted here: a burst is accepted before any task runs
            self._spawn(self._handle(sock, addr[0]))

    def _owe(self, addr: str, sock: socket.socket) -> None:
        """`sock`, from `addr`, owes its hello or first control line."""
        socks = self._owing.setdefault(addr, {})
        self._recount(addr, len(socks), len(socks) + 1)
        socks[sock] = None
        self.pending += 1

    def _paid(self, addr: str, sock: socket.socket) -> bool:
        """`sock` owes nothing more. False when it was evicted (or paid) before."""
        socks = self._owing.get(addr)
        if socks is None or sock not in socks:
            return False
        del socks[sock]
        self.pending -= 1
        self._recount(addr, len(socks) + 1, len(socks))
        if not socks:
            del self._owing[addr]
        return True

    def _recount(self, addr: str, was: int, now: int) -> None:
        if was:
            addrs = self._owing_n[was]
            del addrs[addr]
            if not addrs:
                del self._owing_n[was]
        if now:
            self._owing_n.setdefault(now, {})[addr] = None

    def _evict_for(self, addr: str) -> bool:
        """Every pending slot is taken: free one for a connection from `addr` by ending
        the oldest pending connection of the address that owes the most, if `addr` owes
        fewer. False when it does not: its new connection is refused."""
        most = max(self._owing_n, default=0)
        if len(self._owing.get(addr, ())) >= most:
            return False
        busiest = next(iter(self._owing_n[most]))
        oldest = next(iter(self._owing[busiest]))
        self._paid(busiest, oldest)
        with contextlib.suppress(OSError):
            oldest.shutdown(socket.SHUT_RDWR)  # its task sees the end and closes it
        return True

    async def _prune(self) -> None:
        while True:
            await asyncio.sleep(PRUNE_EVERY_S)
            now = time.monotonic()
            for name, route in list(self.routes.items()):
                if route.idle or route.active:
                    route.empty_since = None
                elif route.empty_since is None:
                    route.empty_since = now
                elif now - route.empty_since >= ROUTE_TTL_S:
                    del self.routes[name]

    def _routable(self, name: str) -> bool:
        return name != self.name and any(
            name.endswith(s) and len(name) > len(s) for s in self.suffixes)

    async def _handle(self, sock: socket.socket, addr: str) -> None:
        """Route an accepted connection, pending (see _accept) until its hello is in."""
        try:
            tune(sock)
            async with asyncio.timeout(HELLO_TIMEOUT_S):
                name, size = await peek_name(sock)
        except TimeoutError:  # it held a pending slot all along
            self.failures.take(addr)
            name = size = None
        except (OSError, ValueError):  # an evicted one included: it reads an end
            name = size = None
        finally:
            paid = self._paid(addr, sock)
        if not paid:  # evicted: a peek can still see what came in before its end
            sock.close()
            return
        route = self.routes.get(name)
        if name == self.name and self.failures.ok(addr):
            await self._control(sock, addr)
        elif route is not None and not self.draining:
            await self._client(sock, route, size)
        else:  # no route, no hello, or an address that keeps failing at the edge's name
            sock.close()

    # ------------------------------------------------------ agents -- #

    async def _control(self, sock: socket.socket, addr: str) -> None:
        self._owe(addr, sock)  # until its first line is in
        try:
            try:
                tune(sock, agent_leg=True)
                reader, writer = await _accepted(sock, self.ctx)
            except OSError:  # the handshake failed, or the connection was evicted
                sock.close()
                self.failures.take(addr)
                return
            try:
                async with asyncio.timeout(CONTROL_TIMEOUT_S):
                    msg = await recv(reader)
            except (OSError, ValueError, TimeoutError):
                msg = None
        finally:
            paid = self._paid(addr, sock)
        if not paid:  # evicted: charged like a silent one; a line already in stays unread
            self.failures.take(addr)
            writer.close()
            return
        op = msg["op"] if msg else None
        if op == "register":
            refusal = self._register(msg, reader, writer)
            if refusal is None:
                return  # stays open, idle
        elif op == "status":
            refusal = self._status(msg, writer)
        else:
            refusal = "unknown"
        if refusal in _CHARGED:
            self.failures.take(addr)
        writer.close()

    def _secret(self, given: object, expected) -> int | None:
        """Which secret `given` was made with (0: the current one), None: none of them."""
        if isinstance(given, str):
            for n, s in enumerate(self.secrets):
                if hmac.compare_digest(expected(s).encode(), given.encode()):
                    return n
        return None

    def _register(self, msg: dict, reader: asyncio.StreamReader,
                  writer: asyncio.StreamWriter) -> str | None:
        """Answer a registration: None when it was accepted (the connection is idle),
        else why not."""
        name, run, gen = msg.get("name"), msg.get("run"), msg.get("gen")
        route = self.routes.get(name.lower()) if isinstance(name, str) else None
        if self.draining:
            send(writer, {"op": "bye", "reason": "draining"})
            return "draining"
        if msg.get("v") != VERSION:
            refusal = "version"
        elif not isinstance(name, str) or not self._routable(name.lower()):
            refusal = "bad-name"
        elif not (isinstance(run, str) and type(gen) is int) or (
                secret := self._secret(msg.get("token"), lambda s: token(s, name, run, gen))
        ) is None:
            refusal = "bad-token"
        elif route is not None and gen < route.gen:
            refusal = "superseded"
        else:
            if route is None:
                route = self.routes[name.lower()] = _Route(gen, time.time())
            elif gen > route.gen:
                for conn in [c for c in route.idle if c.gen < gen]:
                    self._evict(route, conn, "superseded")
                route.gen, route.registered_at = gen, time.time()
            refusal = "limit" if len(route.idle) >= self.max_idle else None
        if refusal:
            send(writer, {"op": "refused", "reason": refusal})
            return refusal
        route.agent, route.secret = str(msg.get("agent", ""))[:200], secret
        conn = _Conn(reader, writer, gen, route.agent)
        route.idle.append(conn)
        conn.keepalive = self._spawn(self._keepalive(route, conn))
        send(writer, {"op": "registered"})
        while route.waiters:  # wake one waiting client
            waiter = route.waiters.popleft()
            if not waiter.done():
                waiter.set_result(None)
                break
        return None

    def _evict(self, route: _Route, conn: _Conn, reason: str) -> None:
        route.idle.remove(conn)
        conn.keepalive.cancel()
        send(conn.writer, {"op": "bye", "reason": reason})
        conn.writer.close()

    async def _keepalive(self, route: _Route, conn: _Conn) -> None:
        """Ping an idle connection every PING_S; drop it after PONG_TIMEOUT_S without a
        pong, at its end, or on anything else it sends. Cancelled when it is taken."""
        loop = asyncio.get_running_loop()
        pinged = ponged = loop.time()
        try:
            while True:
                now = loop.time()
                if now - ponged >= PONG_TIMEOUT_S:
                    break
                if now - pinged >= PING_S:
                    send(conn.writer, {"op": "ping"})
                    pinged = now
                due = min(pinged + PING_S, ponged + PONG_TIMEOUT_S)
                try:  # not wait_for: on 3.11 it can swallow the cancel of a take
                    async with asyncio.timeout_at(due):
                        msg = await recv(conn.reader)
                except TimeoutError:
                    continue
                if msg is None or msg["op"] != "pong":
                    break
                ponged = loop.time()
        except (OSError, ValueError):
            pass
        route.idle.remove(conn)
        conn.writer.close()

    def _status(self, msg: dict, writer: asyncio.StreamWriter) -> str | None:
        """Answer a status read: None when it was answered, else why not. The answer is
        one line of any length (MAX_LINE does not apply), ended by the close."""
        if msg.get("v") != VERSION:
            refusal = "version"
        elif self._secret(msg.get("token"), status_token) is None:
            refusal = "bad-token"
        else:
            send(writer, {"routes": [
                {"name": name, "gen": r.gen, "idle": len(r.idle), "active": r.active,
                 "registered_at": r.registered_at, "agent": r.agent, "secret": r.secret}
                for name, r in sorted(self.routes.items())], "draining": self.draining})
            return None
        send(writer, {"op": "refused", "reason": refusal})
        return refusal

    # ----------------------------------------------------- clients -- #

    async def _client(self, sock: socket.socket, route: _Route, size: int) -> None:
        if route.active >= self.max_active:
            sock.close()
            return
        route.active += 1
        task = asyncio.current_task()
        self._clients.add(task)
        handed = False  # the socket belongs to a transport from then on
        try:
            hello = sock.recv(size)  # peeked whole: all there. Kept for a retry
            for _ in range(TRIES):
                conn = await self._take(route)
                if conn is None:
                    return
                try:
                    answer = await self._go(conn, hello)
                    if answer:
                        handed = True
                        reader, writer = await _accepted(sock)
                        await pipe(reader, writer, conn.reader, conn.writer)
                        return
                    if answer is None:
                        self._gone(route, conn)
                finally:
                    conn.writer.close()
        except OSError:
            pass
        finally:
            route.active -= 1
            self._clients.discard(task)
            if not handed:
                sock.close()

    async def _take(self, route: _Route) -> _Conn | None:
        """The newest idle connection of `route`, out of its pool, or None when none
        comes within IDLE_WAIT_S."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + IDLE_WAIT_S
        while not route.idle:
            waiter = loop.create_future()
            route.waiters.append(waiter)
            try:
                async with asyncio.timeout_at(deadline):
                    await waiter
            except TimeoutError:
                return None
            finally:
                if waiter in route.waiters:
                    route.waiters.remove(waiter)
        return route.idle.pop()

    async def _go(self, conn: _Conn, hello: bytes) -> bool | None:
        """Hand the client's hello to the agent: True once it is `ready` (it dialed its
        target and passed the hello on), None when it says nothing in READY_TIMEOUT_S
        (or its connection times out), False when it fails or ends."""
        conn.keepalive.cancel()
        await asyncio.wait({conn.keepalive})  # it reads no more lines
        try:
            conn.writer.write(line({"op": "go"}) + hello)
            async with asyncio.timeout(READY_TIMEOUT_S):
                while (msg := await recv(conn.reader)) is not None:
                    if msg["op"] != "pong":  # one may be under way
                        return msg["op"] == "ready"
        except TimeoutError:  # before OSError: it is one
            return None
        except (OSError, ValueError):
            pass
        return False

    def _gone(self, route: _Route, silent: _Conn) -> None:
        """`silent` never answered its `go`: its agent's host is gone without closing
        anything, and each of that agent's idle connections would cost the next clients
        READY_TIMEOUT_S too. Drop them all at once, without a word."""
        silent.writer.transport.abort()
        for conn in [c for c in route.idle if silent.agent and c.agent == silent.agent]:
            route.idle.remove(conn)
            conn.keepalive.cancel()
            conn.writer.transport.abort()


def _raise_open_files_limit() -> None:
    """Two descriptors per tethered client: take the hard limit when allowed."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))
    except (ValueError, OSError):
        pass


async def _serve(edge: Edge, host: str, port: int, drain_timeout: float) -> None:
    host, port = await edge.start(host, port)
    print(f"TETHER_EDGE_ADDR={host}:{port}", flush=True)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stop.set)
    await stop.wait()
    await edge.drain(drain_timeout)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m panoengine.serve.tether.edge",
                                description="tether edge: routes TLS clients to agents by SNI")
    p.add_argument("--listen", required=True, help="HOST:PORT")
    p.add_argument("--name", required=True,
                   help="the edge's own name: agents connect with it as SNI")
    p.add_argument("--cert", required=True, help="PEM chain for --name")
    p.add_argument("--key", required=True, help="PEM key for --cert")
    p.add_argument("--route-suffix", action="append", required=True,
                   help="names under it are routes (repeatable), e.g. .example.com")
    p.add_argument("--drain-timeout", type=float, default=120.0)
    p.add_argument("--max-active-per-route", type=int, default=4096)
    p.add_argument("--max-idle-per-route", type=int, default=512)
    p.add_argument("--max-pending", type=int, default=1024,
                   help="connections that may still owe their hello or first control line; "
                        "when all are taken, a new one from an address owing fewer takes "
                        "the oldest slot of the address owing the most")
    p.add_argument("--max-pending-per-ip", type=int, default=64,
                   help="the same, per source address")
    p.add_argument("--rate-per-ip", type=float, default=20.0,
                   help="failures at the edge's own name, and hello timeouts, a second per "
                        "source address, over --burst-per-ip, before its new connections "
                        "to the edge's own name are closed")
    p.add_argument("--burst-per-ip", type=float, default=100.0,
                   help="keep it above --max-pending-per-ip: connections evicted from a "
                        "full pending pool are charged, and an address that shares many "
                        "agents should not run out in one round of evictions")
    args = p.parse_args(argv)
    secrets = [s.strip() for s in os.environ.get(SECRETS_ENV, "").split(",") if s.strip()]
    if not secrets:
        p.error(f"{SECRETS_ENV} is not set")
    try:
        for s in secrets:
            bytes.fromhex(s)
    except ValueError:
        p.error(f"{SECRETS_ENV} must be comma-separated hex")  # never echo a secret
    try:
        host, port = hostport(args.listen)
    except ValueError as err:
        p.error(str(err))
    ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    ctx.load_cert_chain(args.cert, args.key)
    _raise_open_files_limit()
    edge = Edge(args.name, ctx, args.route_suffix, secrets,
                max_active=args.max_active_per_route, max_idle=args.max_idle_per_route,
                max_pending=args.max_pending, max_pending_per_ip=args.max_pending_per_ip,
                rate_per_ip=args.rate_per_ip, burst_per_ip=args.burst_per_ip)
    run(_serve(edge, host, port, args.drain_timeout))


if __name__ == "__main__":
    main()
