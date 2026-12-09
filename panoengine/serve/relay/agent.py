# Copyright (c) Panocular AI.
"""The relay agent: keeps idle connections registered at every relay edge, and on `go`
dials its local target and copies bytes, so a machine that only dials out can serve.
The client's ClientHello arrives right behind `go`; it waits in the connection's buffer
while the target is dialed and goes to the target first after `ready`.

    python -m panoengine.serve.relay.agent --target 127.0.0.1:8800

It runs as a task inside the gateway too (`Agent(...).run()`). Settings come from the
environment only (see `config_from`), never argv.

Per relay address (each address the relay host resolves to, re-resolved every 5 minutes,
or PANOFABRIC_RELAY_ADDRS) it keeps K = clamp(2 x connections taken in the last 10 s,
16, 256) connections idle and replaces each as soon as it is taken. A new address gets
one connection first and, once that is accepted, the rest at once. An idle connection
answers the edge's pings, is dropped after 60 s without one, and is recycled after
about 10 minutes. A failing address is retried one connection at a time, backing off
1 s -> 60 s (300 s after `bad-token`/`bad-name`). An address whose edge says it is
draining is left alone until the next re-resolve (a name the proxy resolves is dialed
on: its next connection may reach another edge). `superseded` ends the agent's work: a
newer generation of the route registered, so it stops dialing (a gateway it runs in
keeps serving its own port).

It honors HTTPS_PROXY/https_proxy and NO_PROXY with HTTP CONNECT, and verifies the edge
against the relay CA only, with SNI = the relay host. Behind a proxy it still looks the
relay host up itself and CONNECTs to each address; when the lookup fails (a proxied
machine may have no outside DNS), the proxy resolves the name, and one pool dials it.
Its log lines go to stderr and start with `relay: `; they never carry the token.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import ipaddress
import os
import random
import signal
import socket
import ssl
import sys
import urllib.parse
import urllib.request
from collections import deque
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass, field

from panoengine.serve.relay.protocol import VERSION, hostport, pipe, recv, run, send, show, tune

HOST_ENV = "PANOFABRIC_RELAY_HOST"
PORT_ENV = "PANOFABRIC_RELAY_PORT"
CA_ENV = "PANOFABRIC_RELAY_CA"
NAME_ENV = "PANOFABRIC_RELAY_NAME"
RUN_ENV = "PANOFABRIC_RELAY_RUN"
GEN_ENV = "PANOFABRIC_RELAY_GEN"
TOKEN_ENV = "PANOFABRIC_RELAY_TOKEN"
ADDRS_ENV = "PANOFABRIC_RELAY_ADDRS"

DIAL_TIMEOUT_S = 10.0      # to the edge: TCP (and proxy), TLS, its answer
LOOKUP_TIMEOUT_S = 5.0     # a proxied machine's own lookup of the relay host
TARGET_TIMEOUT_S = 5.0     # to the local target on `go`
PING_TIMEOUT_S = 60.0
RECYCLE_S = 600.0
RESOLVE_S = 300.0
TAKEN_WINDOW_S = 10.0
K_PER_TAKE, K_MIN, K_MAX = 2, 16, 256  # K = clamp(K_PER_TAKE x taken, K_MIN, K_MAX)
BACKOFF_MIN_S, BACKOFF_MAX_S = 1.0, 60.0
REFUSED_S = 300.0          # bad-token, bad-name: only a new launch fixes these
_WAIT_AFTER = {"bad-token": REFUSED_S, "bad-name": REFUSED_S}


def _say(line: str) -> None:
    print(f"relay: {line}", file=sys.stderr, flush=True)


def _reason(err: BaseException) -> str:
    return str(err) or type(err).__name__


@dataclass(frozen=True)
class Proxy:
    host: str
    port: int
    auth: str = field(default="", repr=False)  # a Proxy-Authorization header line


@dataclass(frozen=True)
class Config:
    host: str
    port: int
    ca: str = field(repr=False)
    name: str
    run: str
    gen: int
    token: str = field(repr=False)
    addrs: tuple[tuple[str, int], ...] = ()
    proxy: Proxy | None = None


def _proxy(env: Mapping[str, str], host: str) -> Proxy | None:
    url = env.get("https_proxy") or env.get("HTTPS_PROXY")
    no_proxy = env.get("no_proxy") or env.get("NO_PROXY") or ""
    if not url or urllib.request.proxy_bypass_environment(host, {"no": no_proxy}):
        return None
    u = urllib.parse.urlsplit(url if "://" in url else f"http://{url}")
    if u.scheme != "http" or not u.hostname:
        raise ValueError(f"HTTPS_PROXY: only http:// proxies are supported, not {u.scheme}://")
    auth = ""
    if u.username is not None:
        cred = f"{urllib.parse.unquote(u.username)}:{urllib.parse.unquote(u.password or '')}"
        auth = f"Proxy-Authorization: Basic {base64.b64encode(cred.encode()).decode()}\r\n"
    return Proxy(u.hostname, u.port or 80, auth)


def config_from(env: Mapping[str, str]) -> Config | None:
    """The agent's settings, None when relay mode is off (none of HOST, NAME, TOKEN set).
    Raises ValueError naming what is missing or unreadable, never a value."""
    switches = (HOST_ENV, NAME_ENV, TOKEN_ENV)
    if not any(env.get(n) for n in switches):
        return None
    if missing := [n for n in switches if not env.get(n)]:
        raise ValueError(f"relay mode needs {', '.join(switches)} all set; "
                         f"missing {', '.join(missing)}")
    if missing := [n for n in (RUN_ENV, GEN_ENV, CA_ENV) if not env.get(n)]:
        raise ValueError(f"relay mode needs {', '.join(missing)} too")
    if not env[GEN_ENV].isdigit():
        raise ValueError(f"{GEN_ENV} must be a whole number")
    port = env.get(PORT_ENV) or "443"
    if not port.isdigit():
        raise ValueError(f"{PORT_ENV} must be a port number")
    try:
        ssl.create_default_context(cadata=env[CA_ENV])
    except (ssl.SSLError, ValueError) as err:
        raise ValueError(f"{CA_ENV} is not a PEM certificate: {err}") from None
    try:
        addrs = tuple(hostport(a.strip(), int(port))
                      for a in env.get(ADDRS_ENV, "").split(",") if a.strip())
    except ValueError as err:
        raise ValueError(f"{ADDRS_ENV}: {err}") from None
    return Config(host=env[HOST_ENV], port=int(port), ca=env[CA_ENV], name=env[NAME_ENV],
                  run=env[RUN_ENV], gen=int(env[GEN_ENV]), token=env[TOKEN_ENV],
                  addrs=addrs, proxy=_proxy(env, env[HOST_ENV]))


@dataclass(eq=False)
class _Pool:
    """The connections to one relay address."""

    addr: tuple[str, int]
    idle: int = 0
    dialing: int = 0
    taken: deque[float] = field(default_factory=deque)
    up: bool = False           # the last registration was accepted
    draining: bool = False     # its edge said so: no dials until the next re-resolve
    delay: float = BACKOFF_MIN_S
    retry_at: float = 0.0
    said: str = ""             # the last line logged for it
    wake: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task | None = None


class Agent:
    def __init__(self, cfg: Config, target: tuple[str, int]) -> None:
        self.cfg, self.target = cfg, target
        self._ctx = ssl.create_default_context(cadata=cfg.ca)  # the relay CA only
        self._id = f"{socket.gethostname()}/{os.getpid()}"
        self._pools: dict[tuple[str, int], _Pool] = {}
        self._tasks: set[asyncio.Task] = set()
        self._superseded = asyncio.Event()

    def _spawn(self, coro) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._ended)
        return task

    def _ended(self, task: asyncio.Task) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and task.exception() is not None:  # never die silently
            _say(f"internal error: {_reason(task.exception())}")

    async def run(self) -> None:
        """Keep a pool per relay address until cancelled or superseded."""
        cfg, delay = self.cfg, BACKOFF_MIN_S
        try:
            while not self._superseded.is_set():
                try:
                    addrs = await self._addresses()
                except Exception as err:  # never die silently: say why, retry
                    _say(f"cannot reach {show(cfg.host, cfg.port)}: {_reason(err)}")
                    await self._unless_superseded(delay * random.uniform(0.8, 1.2))
                    delay = min(2 * delay, BACKOFF_MAX_S)
                    continue
                delay = BACKOFF_MIN_S
                for addr in addrs - self._pools.keys():
                    pool = self._pools[addr] = _Pool(addr)
                    pool.task = self._spawn(self._supervise(pool))
                for addr in self._pools.keys() - addrs:  # its connections live out their time
                    self._pools.pop(addr).task.cancel()
                for pool in self._pools.values():  # a drained edge may be back
                    if pool.draining:
                        pool.draining = False
                        pool.wake.set()
                await self._unless_superseded(RESOLVE_S)
        finally:
            tasks = list(self._tasks)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _unless_superseded(self, seconds: float) -> None:
        with suppress(TimeoutError):
            async with asyncio.timeout(seconds):
                await self._superseded.wait()

    def _supersede(self, where: str) -> None:
        if not self._superseded.is_set():
            self._superseded.set()
            _say(f"superseded at {where}: a newer generation of {self.cfg.name} "
                 "registered; relaying stops")

    async def _addresses(self) -> set[tuple[str, int]]:
        cfg = self.cfg
        if cfg.addrs:
            return set(cfg.addrs)
        try:
            async with asyncio.timeout(LOOKUP_TIMEOUT_S if cfg.proxy else None):
                infos = await asyncio.get_running_loop().getaddrinfo(
                    cfg.host, cfg.port, type=socket.SOCK_STREAM)
        except (OSError, TimeoutError):
            if cfg.proxy is None:
                raise
            return {(cfg.host, cfg.port)}  # no outside DNS, say: the proxy resolves
        return {(info[4][0], info[4][1]) for info in infos}

    # --------------------------------------------------------- pools -- #

    def _log(self, pool: _Pool, line: str) -> None:
        """Log `line` for `pool` unless it is what was logged last: one line per change."""
        if line != pool.said:
            pool.said = line
            _say(line)

    def _down(self, pool: _Pool, line: str, wait: float | None = None) -> None:
        """`pool` failed: back off one step (or `wait`) and say why. The dials a pool that
        was up had under way fail together when its edge goes (all of its K): only the
        first counts, or the backoff would reach its maximum at once."""
        now = asyncio.get_running_loop().time()
        if pool.draining or (wait is None and not pool.up and now < pool.retry_at):
            return  # a dial the drain refused, or one more of a failing burst: no news
        pool.up = False
        if wait is None:
            wait, pool.delay = pool.delay, min(2 * pool.delay, BACKOFF_MAX_S)
        pool.retry_at = now + wait * random.uniform(0.8, 1.2)
        self._log(pool, line)

    def _drain(self, pool: _Pool) -> None:
        """`pool`'s edge is draining: leave its address until the next re-resolve. A
        name (the proxy resolves it) is not left: its next dial may reach another edge."""
        self._log(pool, f"{show(*pool.addr)} is draining")
        try:
            ipaddress.ip_address(pool.addr[0])
        except ValueError:
            return
        pool.up, pool.draining = False, True

    async def _supervise(self, pool: _Pool) -> None:
        """Keep `pool` at K idle connections; one dial at a time while it fails."""
        loop = asyncio.get_running_loop()
        while not self._superseded.is_set():
            now = loop.time()
            while pool.taken and pool.taken[0] < now - TAKEN_WINDOW_S:
                pool.taken.popleft()
            if now >= pool.retry_at and not pool.draining:
                lacking = (min(max(K_PER_TAKE * len(pool.taken), K_MIN), K_MAX) - pool.idle
                           if pool.up else 1)
                for _ in range(lacking - pool.dialing):
                    pool.dialing += 1
                    self._spawn(self._connection(pool))
            pool.wake.clear()
            wait = pool.retry_at - now if now < pool.retry_at else TAKEN_WINDOW_S
            with suppress(TimeoutError):
                async with asyncio.timeout(wait):
                    await pool.wake.wait()

    async def _connection(self, pool: _Pool) -> None:
        """One connection's life: register, idle, and serve a client if it is taken."""
        try:
            try:
                streams = await self._register(pool)
            finally:
                pool.dialing -= 1
                pool.wake.set()
            if streams is None:
                return
            reader, writer = streams
            pool.idle += 1
            try:
                taken = await self._idle(pool, reader, writer)
            finally:
                pool.idle -= 1
                pool.wake.set()
            if taken:
                await self._serve(reader, writer)
            else:
                writer.close()
        except Exception as err:  # never die silently: back off and say why
            self._down(pool, f"internal error with {show(*pool.addr)}: {_reason(err)}")

    async def _dial(self, addr: tuple[str, int]
                    ) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        cfg, proxy = self.cfg, self.cfg.proxy
        if proxy is None:
            reader, writer = await asyncio.open_connection(*addr, ssl=self._ctx,
                                                           server_hostname=cfg.host)
            tune(writer.get_extra_info("socket"), agent_leg=True)
            return reader, writer
        reader, writer = await asyncio.open_connection(proxy.host, proxy.port)
        try:
            tune(writer.get_extra_info("socket"), agent_leg=True)
            where = show(*addr)
            writer.write(f"CONNECT {where} HTTP/1.1\r\nHost: {where}\r\n"
                         f"{proxy.auth}\r\n".encode())
            status = await reader.readline()
            while (await reader.readline()).strip():  # the answer's headers
                pass
            if status.split()[1:2] != [b"200"]:
                raise ConnectionError(f"the proxy answered "
                                      f"{status.decode(errors='replace').strip()[:100]!r}")
            await writer.start_tls(self._ctx, server_hostname=cfg.host)
        except BaseException:
            writer.close()
            raise
        return reader, writer

    async def _register(self, pool: _Pool
                        ) -> tuple[asyncio.StreamReader, asyncio.StreamWriter] | None:
        cfg, writer = self.cfg, None
        where = show(*pool.addr)
        via = f" through the proxy {show(cfg.proxy.host, cfg.proxy.port)}" if cfg.proxy else ""
        try:
            async with asyncio.timeout(DIAL_TIMEOUT_S):
                reader, writer = await self._dial(pool.addr)
                send(writer, {"op": "register", "v": VERSION, "name": cfg.name,
                              "run": cfg.run, "gen": cfg.gen, "token": cfg.token,
                              "agent": self._id})
                msg = await recv(reader)
        except (OSError, ValueError, TimeoutError) as err:
            if writer is not None:
                writer.close()
            self._down(pool, f"cannot reach {where}{via}: {_reason(err)}")
            return None
        if msg is not None and msg["op"] == "registered":
            pool.up, pool.delay, pool.retry_at = True, BACKOFF_MIN_S, 0.0
            self._log(pool, f"registered with {where} as {cfg.name} (generation {cfg.gen})")
            return reader, writer
        writer.close()
        if msg is None:
            self._down(pool, f"cannot reach {where}{via}: closed before answering")
        elif msg["op"] == "bye" and msg.get("reason") == "draining":
            self._drain(pool)
            self._down(pool, f"refused by {where}: draining")  # by name: back off, dial on
        elif msg.get("reason") == "superseded":
            self._supersede(where)
        else:
            reason = str(msg.get("reason", msg["op"]))[:100]
            self._down(pool, f"refused by {where}: {reason}", _WAIT_AFTER.get(reason))
        return None

    async def _idle(self, pool: _Pool, reader: asyncio.StreamReader,
                    writer: asyncio.StreamWriter) -> bool:
        """Answer pings until `go` (True) or the connection's end (False): a `bye`, no
        ping for PING_TIMEOUT_S, its recycling time, or anything unexpected."""
        loop = asyncio.get_running_loop()
        recycle = loop.time() + RECYCLE_S * random.uniform(0.9, 1.1)
        try:
            while (left := recycle - loop.time()) > 0:
                try:
                    async with asyncio.timeout(min(PING_TIMEOUT_S, left)):
                        msg = await recv(reader)
                except TimeoutError:
                    return False  # no ping (a dead NAT mapping, say), or recycling
                if msg is None:
                    return False
                if msg["op"] == "ping":
                    send(writer, {"op": "pong"})
                elif msg["op"] == "go":
                    pool.taken.append(loop.time())
                    return True
                else:
                    bye = msg.get("reason") if msg["op"] == "bye" else None
                    if bye == "superseded":
                        self._supersede(show(*pool.addr))
                    elif bye == "draining":
                        self._drain(pool)
                    return False
        except (OSError, ValueError):
            pass
        return False

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        """A client is waiting, its hello in `reader`'s buffer: dial the target, say
        `ready` and copy bytes (the hello first), or say `fail` and drop the hello."""
        try:
            async with asyncio.timeout(TARGET_TIMEOUT_S):
                target = await asyncio.open_connection(*self.target)
            tune(target[1].get_extra_info("socket"))
        except (OSError, TimeoutError) as err:
            send(writer, {"op": "fail", "reason": _reason(err)[:200]})
            writer.close()
            return
        send(writer, {"op": "ready"})
        await pipe(reader, writer, *target)


async def _until_signalled(agent: Agent) -> None:
    task = asyncio.create_task(agent.run())
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, task.cancel)
    with suppress(asyncio.CancelledError):
        await task


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        prog="python -m panoengine.serve.relay.agent",
        description="relay agent: serves --target to clients of a relay edge "
                    f"(settings from {HOST_ENV}, {NAME_ENV}, {TOKEN_ENV}, {RUN_ENV}, "
                    f"{GEN_ENV}, {CA_ENV}, optional {PORT_ENV} and {ADDRS_ENV})")
    p.add_argument("--target", required=True, help="HOST:PORT relayed clients reach")
    args = p.parse_args(argv)
    try:
        cfg, target = config_from(os.environ), hostport(args.target)
    except ValueError as err:
        p.error(str(err))
    if cfg is None:
        p.error(f"set {HOST_ENV}, {NAME_ENV} and {TOKEN_ENV}")
    run(_until_signalled(Agent(cfg, target)))


if __name__ == "__main__":
    main()
