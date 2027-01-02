# Copyright (c) Panocular AI.
#
# The tether (panoengine/serve/tether): the protocol's tokens and SNI parsing, the edge's
# routing, generations, dispatch, keepalive, limits, pruning and drain, the agent's pools,
# proxy and refusals, the gateway's tether mode, and the tethered replica wrapper, all on
# loopback. The edge and agent need only the standard library; the gateway tests need aiohttp.

from __future__ import annotations

import asyncio
import base64
import contextlib
import importlib.util
import json
import os
import re
import secrets
import signal
import socket
import ssl
import subprocess
import sys
import time
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web

from panoengine.serve import replica_tls
from panoengine.serve.gateway import Gateway
from panoengine.serve.gateway.app import bind
from panoengine.serve.gateway.cli import _serve, launch_from
from panoengine.serve.gateway.colocated import serve_with_backend
from panoengine.serve.gateway.tls import (
    TETHER_DIAL_ENV,
    TETHER_SUFFIX_ENV,
    UPSTREAM_CA_ENV,
    TetherTargets,
    ServedCert,
    server_context,
    upstream_context,
)
from panoengine.serve.tether import agent as tether_agent
from panoengine.serve.tether import edge as tether_edge
from panoengine.serve.tether.agent import (
    ADDRS_ENV,
    CA_ENV,
    GEN_ENV,
    HOST_ENV,
    NAME_ENV,
    PORT_ENV,
    RUN_ENV,
    TOKEN_ENV,
    Agent,
    config_from,
)
from panoengine.serve.tether.edge import Edge, _Buckets, peek_name
from panoengine.serve.tether.protocol import (
    _CHUNK,
    MAX_HELLO,
    WRITE_HIGH,
    Incomplete,
    client_hello,
    pipe,
    recv,
    run,
    send,
    status_token,
    token,
    tune,
)
from panoengine.serve.tests.test_gateway_colocated import _free_port, _listening, _stub
from panoengine.serve.tests.tls_fixtures import (
    CA,
    CHAIN,
    KEY,
    NAME,
    TETHER_CA,
    TETHER_CHAIN,
    TETHER_KEY,
    TETHER_NAME,
    REPLICA_CHAIN,
    REPLICA_KEY,
)

SECRET = secrets.token_hex(32)
SUFFIX = ".example.test"
REPO = Path(__file__).resolve().parents[3]


def _leaf_der(chain: str) -> bytes:
    end = "-----END CERTIFICATE-----"
    return ssl.PEM_cert_to_DER_cert(chain.split(end)[0] + end + "\n")


def _hello(name: str | None) -> bytes:
    """A real ClientHello for `name` (None: no SNI), from the ssl module."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    out = ssl.MemoryBIO()
    tls = ctx.wrap_bio(ssl.MemoryBIO(), out, server_hostname=name)
    with pytest.raises(ssl.SSLWantReadError):
        tls.do_handshake()
    return out.read()


async def _until(cond, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < deadline, "timed out"
        await asyncio.sleep(0.01)


@contextlib.asynccontextmanager
async def _running(coro):
    task = asyncio.create_task(coro)
    try:
        yield task
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@contextlib.asynccontextmanager
async def _edge(secrets_=(SECRET,), host="127.0.0.1", port=0, suffixes=(SUFFIX,), **kw):
    edge = Edge(TETHER_NAME, server_context(TETHER_KEY, TETHER_CHAIN), list(suffixes),
                list(secrets_), **kw)
    _, port = await edge.start(host, port)
    try:
        yield edge, port
    finally:
        await edge.drain(0)


@contextlib.asynccontextmanager
async def _backend():
    """A TLS echo server holding the endpoint's certificate."""
    async def echo(r, w):
        with contextlib.suppress(OSError):
            while data := await r.read(65536):
                w.write(data)
                await w.drain()
        w.close()

    srv = await asyncio.start_server(echo, "127.0.0.1", 0, ssl=server_context(KEY, CHAIN))
    try:
        yield srv.sockets[0].getsockname()[1]
    finally:
        srv.close()


def _env(port: int, *, name: str = NAME, gen: int = 1, secret: str = SECRET, **extra) -> dict:
    return {HOST_ENV: TETHER_NAME, PORT_ENV: str(port), CA_ENV: TETHER_CA, NAME_ENV: name,
            RUN_ENV: "r1", GEN_ENV: str(gen), TOKEN_ENV: token(secret, name, "r1", gen),
            ADDRS_ENV: f"127.0.0.1:{port}", **extra}


def _register_msg(name: str = NAME, gen: int = 1, secret: str = SECRET, **over) -> dict:
    return {"op": "register", "v": 1, "name": name, "run": "r1", "gen": gen,
            "token": token(secret, name, "r1", gen), "agent": "test", **over}


async def _control(port: int, msg: dict):
    """A control connection to the edge: (reader, writer, its answer to `msg`)."""
    r, w = await asyncio.open_connection(
        "127.0.0.1", port, ssl=ssl.create_default_context(cadata=TETHER_CA),
        server_hostname=TETHER_NAME)
    send(w, msg)
    return r, w, json.loads(await asyncio.wait_for(r.readline(), 5))


async def _registered(port: int, **reg):
    """A registered connection: (reader, writer). Hold on to them: a writer that is
    garbage-collected closes its connection."""
    r, w, answer = await _control(port, _register_msg(**reg))
    assert answer == {"op": "registered"}
    return r, w


async def _hello_behind_go(r) -> bytes:
    """The ClientHello the edge sends right behind `go`, read to its last byte only."""
    data = b""
    while True:
        try:
            return data[:client_hello(data)[1]]
        except Incomplete as more:
            data += await r.readexactly(more.need - len(data))


async def _act(r, w, answer: str) -> bytes | None:
    """Be an agent connection for one `go`: answer `ready` (then echo everything, the
    hello first), `fail`, or `close`. Returns the ClientHello that came behind `go`,
    None if the connection ended first."""
    with contextlib.suppress(OSError):
        while (msg := await recv(r)) is not None:
            if msg["op"] == "ping":
                send(w, {"op": "pong"})
                continue
            assert msg["op"] == "go"
            hello = await _hello_behind_go(r)
            if answer == "ready":
                send(w, {"op": "ready"})
                w.write(hello)
                while data := await r.read(65536):
                    w.write(data)
                    await w.drain()
            elif answer == "fail":
                send(w, {"op": "fail", "reason": "nothing there"})
            w.close()
            return hello
    return None


async def _raw_client(port: int, payload: bytes = b"payload"):
    """A client that sends a ClientHello and then `payload` as plain bytes, for a
    hand-driven agent that echoes them: (reader, writer, the bytes sent)."""
    r, w = await asyncio.open_connection("127.0.0.1", port)
    sent = _hello(NAME) + payload
    w.write(sent)
    return r, w, sent


async def _said(capfd, text: str) -> str:
    """stderr, read until it holds `text`."""
    err = []

    def seen() -> bool:
        err.append(capfd.readouterr().err)
        return text in "".join(err)

    await _until(seen)
    return "".join(err)


async def _closed(r) -> bool:
    try:
        return await asyncio.wait_for(r.read(), 5) == b""
    except ConnectionResetError:
        return True


async def _tls_client(port: int):
    return await asyncio.open_connection(
        "127.0.0.1", port, ssl=ssl.create_default_context(cadata=CA), server_hostname=NAME)


# ------------------------------------------------------------ protocol -- #

def test_tokens_match_known_vectors():
    secret = "00" * 32
    assert token(secret, "ep-test.example.com", "r1", 1) == (
        "f7fd143b38441274f0a25056314082fb9c46d2f7bfccd748148c80f4784c9b70")
    assert status_token(secret) == (
        "ea1bed8211edd33677e819df48d4fd364499a70e30fc9fc5ad28fe849dd6e886")


@pytest.mark.parametrize("name, read", [(NAME, NAME), ("EP-X.Example.Test", "ep-x.example.test")])
def test_the_server_name_of_a_real_client_hello(name, read):
    assert client_hello(_hello(name))[0] == read


@pytest.mark.parametrize("name", [None, "127.0.0.1"])  # an address is never sent as SNI
def test_a_client_hello_without_a_server_name(name):
    hello = _hello(name)
    assert client_hello(hello) == (None, len(hello))


def test_a_cut_short_client_hello_asks_for_the_bytes_it_needs():
    hello = _hello(NAME)
    for cut in range(len(hello)):
        with pytest.raises(Incomplete) as more:
            client_hello(hello[:cut])
        assert cut < more.value.need <= len(hello)


def test_a_client_hello_over_two_records():
    hello = _hello(NAME)
    body = hello[5:]
    split = b"".join(hello[:3] + len(part).to_bytes(2) + part
                     for part in (body[:30], body[30:]))
    assert client_hello(split + b"more") == (NAME, len(split))
    with pytest.raises(Incomplete):
        client_hello(split[:40])


def _bad_hellos() -> dict[str, bytes]:
    hello = _hello(NAME)
    return {
        "http": b"GET / HTTP/1.1\r\nHost: x\r\n\r\n",
        "alert record": bytes([21]) + hello[1:],
        "server hello": hello[:5] + bytes([2]) + hello[6:],
        "record over the limit": hello[:3] + (MAX_HELLO).to_bytes(2) + hello[5:],
        "hello over the limit": hello[:6] + (MAX_HELLO).to_bytes(3) + hello[9:],
        "fields past the hello's end": hello[:6] + (40).to_bytes(3) + hello[9:],
        "name not ascii": hello.replace(NAME.encode(), b"\xff" + NAME.encode()[1:]),
    }


@pytest.mark.parametrize("case", sorted(_bad_hellos()))
def test_what_is_not_a_client_hello_is_refused(case):
    with pytest.raises(ValueError):
        client_hello(_bad_hellos()[case])


def test_tune_turns_on_keepalive_and_a_user_timeout_on_the_agent_leg():
    with socket.socket() as sock, socket.socket() as leg:
        tune(sock)
        tune(leg, agent_leg=True)
        assert sock.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE)
        assert sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY)
        if hasattr(socket, "TCP_KEEPIDLE"):
            assert sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE) == 30
        if hasattr(socket, "TCP_USER_TIMEOUT"):
            assert sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_USER_TIMEOUT) == 0
            assert leg.getsockopt(socket.IPPROTO_TCP, socket.TCP_USER_TIMEOUT) == 60_000


def test_the_commands_run_on_uvloop_only_when_it_is_installed(monkeypatch):
    async def loop_module() -> str:
        return type(asyncio.get_running_loop()).__module__

    installed = importlib.util.find_spec("uvloop") is not None
    assert run(loop_module()).startswith("uvloop" if installed else "asyncio")
    monkeypatch.setitem(sys.modules, "uvloop", None)  # not installed
    assert run(loop_module()).startswith("asyncio")


def test_the_edge_peeks_a_hello_sent_in_pieces_without_consuming_or_spinning():
    hello = _hello(NAME)

    async def main():
        with socket.create_server(("127.0.0.1", 0)) as lsock, \
                socket.create_connection(lsock.getsockname()) as client:
            sock, _ = lsock.accept()
            sock.setblocking(False)
            with sock:
                peek = asyncio.create_task(peek_name(sock))
                client.sendall(hello[:3])
                cpu = time.process_time()
                await asyncio.sleep(0.3)
                client.sendall(hello[3:100])
                await asyncio.sleep(0.05)
                assert not peek.done()
                client.sendall(hello[100:])
                assert await asyncio.wait_for(peek, 5) == (NAME, len(hello))
                assert time.process_time() - cpu < 0.2  # waited, did not spin
                sock.setblocking(True)
                sock.settimeout(5)
                got = b""
                while len(got) < len(hello):
                    got += sock.recv(65536)
                assert got == hello  # every byte still there for the next reader

    asyncio.run(main())


def test_the_edge_fails_a_peek_the_client_closes():
    async def main():
        with socket.create_server(("127.0.0.1", 0)) as lsock:
            client = socket.create_connection(lsock.getsockname())
            sock, _ = lsock.accept()
            sock.setblocking(False)
            with sock:
                client.sendall(_hello(NAME)[:50])
                client.close()
                with pytest.raises(ConnectionError):
                    await asyncio.wait_for(peek_name(sock), 5)

    asyncio.run(main())


# ---------------------------------------------------------------- edge -- #

@pytest.mark.parametrize("first", ["no name", "unknown suffix", "no such route", "http",
                                   "silence"])
def test_the_edge_closes_what_it_cannot_route(first, monkeypatch):
    monkeypatch.setattr(tether_edge, "HELLO_TIMEOUT_S", 0.2)
    data = {"no name": _hello(None), "unknown suffix": _hello("ep-x.example.org"),
            "no such route": _hello("ep-none.example.test"), "http": b"GET / HTTP/1.1\r\n\r\n",
            "silence": b""}[first]

    async def main():
        async with _edge() as (_, port):
            r, w = await asyncio.open_connection("127.0.0.1", port)
            w.write(data)
            assert await _closed(r)
            w.close()

    asyncio.run(main())


@pytest.mark.parametrize("case", ["version", "outside the suffix", "the edge's own name",
                                  "wrong secret", "gen as text", "limit"])
def test_registrations_the_edge_refuses(case):
    reason, msg = {
        "version": ("version", _register_msg(v=2)),
        "outside the suffix": ("bad-name", _register_msg(name="ep-x.example.org")),
        "the edge's own name": ("bad-name", _register_msg(name=TETHER_NAME)),
        "wrong secret": ("bad-token", _register_msg(secret=secrets.token_hex(32))),
        "gen as text": ("bad-token", {**_register_msg(), "gen": "1"}),
        "limit": ("limit", _register_msg()),
    }[case]

    async def main():
        async with _edge(max_idle=1) as (_, port):
            held = await _registered(port) if case == "limit" else None
            r, w, answer = await _control(port, msg)
            assert answer == {"op": "refused", "reason": reason}
            assert await _closed(r)

    asyncio.run(main())


def test_the_edge_accepts_its_previous_secret_and_says_which_each_route_used():
    new, old = secrets.token_hex(32), secrets.token_hex(32)
    moved = "ep-moved.example.test"

    async def main():
        async with _edge(secrets_=(new, old)) as (_, port):
            _held = [await _registered(port, secret=old),
                     await _registered(port, name=moved, secret=old),
                     await _registered(port, name=moved, gen=2, secret=new)]
            _, _, answer = await _control(port, {"op": "status", "v": 1,
                                                 "token": status_token(old)})
            assert {r["name"]: r["secret"] for r in answer["routes"]} == {NAME: 1, moved: 0}

    asyncio.run(main())


def test_the_status_lists_routes_for_the_status_token_only():
    async def main():
        async with _edge() as (_, port):
            held = await _registered(port, gen=3)
            _, _, answer = await _control(port, {"op": "status", "v": 1,
                                                 "token": status_token(SECRET)})
            (route,) = answer["routes"]
            assert answer["draining"] is False
            assert route["registered_at"] > 0
            assert {k: v for k, v in route.items() if k != "registered_at"} == {
                "name": NAME, "gen": 3, "idle": 1, "active": 0, "agent": "test", "secret": 0}
            _, _, answer = await _control(port, {"op": "status", "v": 1,
                                                 "token": status_token("22" * 32)})
            assert answer == {"op": "refused", "reason": "bad-token"}

    asyncio.run(main())


def test_a_higher_generation_supersedes_a_lower_one():
    async def main():
        async with _edge() as (edge, port):
            busy = asyncio.create_task(_act(*await _registered(port, gen=1), "ready"))
            client_r, client_w, sent = await _raw_client(port, b"one")
            assert await client_r.readexactly(len(sent)) == sent
            idle_r, idle_w = await _registered(port, gen=1)
            held = [await _registered(port, gen=2)]
            assert await recv(idle_r) == {"op": "bye", "reason": "superseded"}
            assert await _closed(idle_r)
            client_w.write(b"two")  # a connection in use finishes
            assert await client_r.readexactly(3) == b"two"
            _, _, answer = await _control(port, _register_msg(gen=1))
            assert answer == {"op": "refused", "reason": "superseded"}
            held.append(await _registered(port, gen=2))  # the same generation: a requeue
            assert edge.routes[NAME].gen == 2 and len(edge.routes[NAME].idle) == 2
            client_w.close()
            await busy

    asyncio.run(main())


@pytest.mark.parametrize("first", ["fail", "close"])
def test_a_client_is_handed_to_the_next_connection_with_the_same_hello(first):
    async def main():
        async with _edge() as (_, port):
            good = asyncio.create_task(_act(*await _registered(port), "ready"))
            bad = asyncio.create_task(_act(*await _registered(port), first))  # newest: tried first
            r, w, sent = await _raw_client(port)
            assert await r.readexactly(len(sent)) == sent  # what the client sent, exactly
            hello = sent[:client_hello(sent)[1]]
            assert await bad == hello
            w.close()
            assert await good == hello

    asyncio.run(main())


def test_a_client_is_closed_after_three_connections_fail():
    async def main():
        async with _edge() as (edge, port):
            untried = asyncio.create_task(_act(*await _registered(port), "ready"))
            failing = [asyncio.create_task(_act(*await _registered(port), "fail"))
                       for _ in range(3)]
            r, w, _ = await _raw_client(port)
            assert await _closed(r)
            hellos = await asyncio.gather(*failing)
            assert hellos[0] and hellos == [hellos[0]] * 3
            assert len(edge.routes[NAME].idle) == 1
            untried.cancel()

    asyncio.run(main())


def test_a_silent_agent_costs_a_client_one_try_not_three(monkeypatch):
    """An agent's host is gone without closing anything: its connections take bytes and
    never answer. The first `go` to one times out, the edge drops that agent's other
    idle connections with it, and the client goes to another agent next."""
    monkeypatch.setattr(tether_edge, "READY_TIMEOUT_S", 0.3)

    async def main():
        async with _edge() as (edge, port):
            spare = await _registered(port)  # the live agent, "test"
            live = asyncio.create_task(_act(*await _registered(port), "ready"))
            dead = [await _registered(port, agent="gone/1") for _ in range(3)]  # newest
            started = time.monotonic()
            r, w, sent = await _raw_client(port)
            assert await r.readexactly(len(sent)) == sent
            assert time.monotonic() - started < 2 * 0.3  # one timeout
            assert [c.agent for c in edge.routes[NAME].idle] == ["test"] and spare
            for dead_r, _ in dead:  # dropped: each ends (the first holds its `go`)
                with contextlib.suppress(ConnectionResetError):
                    await asyncio.wait_for(dead_r.read(), 5)
            w.close()
            assert await live

    asyncio.run(main())


def test_a_client_waits_for_an_idle_connection_then_is_closed(monkeypatch):
    monkeypatch.setattr(tether_edge, "IDLE_WAIT_S", 0.3)

    async def main():
        async with _edge() as (edge, port):
            _, w = await _registered(port)
            w.close()
            await _until(lambda: not edge.routes[NAME].idle)
            started = time.monotonic()
            r, w, _ = await _raw_client(port)
            assert await _closed(r)
            assert time.monotonic() - started >= 0.3

    asyncio.run(main())


def test_a_waiting_client_gets_a_connection_that_registers_meanwhile():
    async def main():
        async with _edge() as (edge, port):
            _, w = await _registered(port)
            w.close()
            await _until(lambda: not edge.routes[NAME].idle)
            r, w, sent = await _raw_client(port)
            await asyncio.sleep(0.1)
            agent = asyncio.create_task(_act(*await _registered(port), "ready"))
            assert await r.readexactly(len(sent)) == sent
            w.close()
            assert await agent

    asyncio.run(main())


def test_the_edge_drops_an_agent_that_answers_no_ping(monkeypatch):
    monkeypatch.setattr(tether_edge, "PING_S", 0.05)
    monkeypatch.setattr(tether_edge, "PONG_TIMEOUT_S", 0.3)

    async def main():
        async with _edge() as (edge, port):
            answering = asyncio.create_task(_act(*await _registered(port), "ready"))
            silent_r, silent_w = await _registered(port)
            assert await recv(silent_r) == {"op": "ping"}
            await _until(lambda: len(edge.routes[NAME].idle) == 1)
            while (msg := await recv(silent_r)) is not None:
                assert msg == {"op": "ping"}
            await asyncio.sleep(0.4)
            assert len(edge.routes[NAME].idle) == 1 and not answering.done()

    asyncio.run(main())


def test_drain_says_bye_to_idle_agents_and_lets_active_clients_finish():
    async def main():
        async with _edge() as (edge, port):
            busy = asyncio.create_task(_act(*await _registered(port), "ready"))
            r, w, sent = await _raw_client(port, b"a")
            assert await r.readexactly(len(sent)) == sent
            idle_r, idle_w = await _registered(port)
            drain = asyncio.create_task(edge.drain(10))
            assert await recv(idle_r) == {"op": "bye", "reason": "draining"}
            with pytest.raises(ConnectionRefusedError):
                await asyncio.open_connection("127.0.0.1", port)
            w.write(b"b")
            assert await r.readexactly(1) == b"b"
            assert not drain.done()
            w.close()
            await asyncio.wait_for(drain, 5)
            assert await busy

    asyncio.run(main())


def test_drain_ends_active_clients_after_its_timeout():
    async def main():
        async with _edge() as (edge, port):
            busy = asyncio.create_task(_act(*await _registered(port), "ready"))
            r, _, sent = await _raw_client(port)
            await r.readexactly(len(sent))
            started = time.monotonic()
            await edge.drain(0.3)
            assert 0.29 <= time.monotonic() - started < 3  # uvloop timers: whole ms
            assert await _closed(r)
            await busy

    asyncio.run(main())


def test_a_bucket_per_address_refills_and_its_table_is_bounded():
    buckets = _Buckets(rate=10.0, burst=2, size=2)
    buckets.take("a")
    assert buckets.ok("a")
    buckets.take("a")
    assert not buckets.ok("a") and buckets.ok("b")
    time.sleep(0.15)
    assert buckets.ok("a")
    buckets.take("b")
    buckets.take("c")
    assert sorted(buckets._table) == ["b", "c"]  # the least recently charged went


def test_an_address_that_keeps_failing_loses_only_the_edges_own_name():
    async def main():
        async with _edge(rate_per_ip=0.01, burst_per_ip=2) as (_, port):
            for _ in range(5):  # an unknown name costs a peek and a close, no charge
                r, w = await asyncio.open_connection("127.0.0.1", port)
                w.write(_hello("ep-none.example.test"))
                assert await _closed(r)
            agent = asyncio.create_task(_act(*await _registered(port), "ready"))  # free
            for _ in range(2):
                _, _, answer = await _control(port, _register_msg(secret=secrets.token_hex(32)))
                assert answer == {"op": "refused", "reason": "bad-token"}
            with pytest.raises(OSError):  # the edge's own name: closed before its handshake
                await _control(port, _register_msg())
            r, w, sent = await _raw_client(port)  # a live route, an open connection: untouched
            assert await r.readexactly(len(sent)) == sent
            w.close()
            assert await agent

    asyncio.run(main())


def test_a_hello_that_never_comes_is_charged(monkeypatch):
    monkeypatch.setattr(tether_edge, "HELLO_TIMEOUT_S", 0.1)

    async def main():
        async with _edge(rate_per_ip=0.01, burst_per_ip=1) as (_, port):
            r, w = await asyncio.open_connection("127.0.0.1", port)  # says nothing
            assert await _closed(r)
            with pytest.raises(OSError):
                await _control(port, _register_msg())

    asyncio.run(main())


async def _connect_from(port: int, source: str):
    return await asyncio.open_connection("127.0.0.1", port, local_addr=(source, 0))


def test_connections_that_owe_their_hello_are_capped_in_all_and_per_address():
    async def main():
        async with _edge(max_pending=2, max_pending_per_ip=1) as (edge, port):
            _, gone = await _registered(port)
            gone.close()
            await _until(lambda: not edge.routes[NAME].idle)
            waiting = await _raw_client(port)  # its hello is in: it waits for a connection
            await _until(lambda: edge.routes[NAME].active == 1)
            assert edge.pending == 0
            oldest = await _connect_from(port, "127.0.0.1")
            await _until(lambda: edge.pending == 1)
            started = time.monotonic()
            r, refused = await _connect_from(port, "127.0.0.1")  # over its address's cap
            assert await _closed(r)
            silent = [await _connect_from(port, "127.0.0.2")]
            await _until(lambda: edge.pending == 2)
            # All taken: an address owing none takes the oldest slot of one owing the most.
            silent.append(await _connect_from(port, "127.0.0.3"))
            assert await _closed(oldest[0])
            assert edge.pending == 2
            r, _ = over = await _connect_from(port, "127.0.0.3")  # owes as much as any
            assert await _closed(r) and time.monotonic() - started < 1
            assert edge.pending == 2
            for _, w in [oldest, *silent, over]:
                w.close()
            refused.close()
            await _until(lambda: edge.pending == 0)
            await _control(port, {"op": "status", "v": 1, "token": status_token(SECRET)})
            waiting[1].close()

    asyncio.run(main())


def test_a_client_of_a_new_address_is_served_while_pending_slots_are_full():
    async def main():
        async with _edge(max_pending=4, max_pending_per_ip=2) as (edge, port):
            agent = asyncio.create_task(_act(*await _registered(port), "ready"))
            flood = [await _connect_from(port, f"127.0.0.{n}") for n in (2, 2, 3, 3)]
            await _until(lambda: edge.pending == 4)
            r, w = await _connect_from(port, "127.0.0.4")
            sent = _hello(NAME) + b"payload"
            w.write(sent)
            assert await r.readexactly(len(sent)) == sent
            w.close()
            assert await agent
            assert await _closed(flood[0][0])  # the oldest of an address owing the most
            assert edge.pending == 3
            for _, fw in flood:
                fw.close()

    asyncio.run(main())


def test_an_evicted_control_connection_is_charged():
    async def main():
        async with _edge(max_pending=1, rate_per_ip=0.01, burst_per_ip=1) as (edge, port):
            r, w = await asyncio.open_connection(  # says nothing after its handshake
                "127.0.0.1", port, ssl=ssl.create_default_context(cadata=TETHER_CA),
                server_hostname=TETHER_NAME)
            assert edge.pending == 1
            _, evictor = await _connect_from(port, "127.0.0.2")
            assert await _closed(r)
            w.close()
            evictor.close()
            await _until(lambda: edge.pending == 0)
            with pytest.raises(OSError):  # like any silent one: the bucket of one is empty
                await _control(port, _register_msg())

    asyncio.run(main())


def test_an_evicted_connection_with_its_hello_in_is_not_passed_on():
    async def main():
        async with _edge(max_pending=1, rate_per_ip=0.01, burst_per_ip=1) as (edge, port):
            s = socket.create_connection(("127.0.0.1", port))
            await _until(lambda: edge.pending == 1)
            s.sendall(_hello(TETHER_NAME))  # in the edge's socket, not yet peeked
            assert edge._evict_for("127.0.0.2")  # a newcomer is accepted first
            await asyncio.sleep(0.5)
            assert edge.pending == 0
            s.close()
            assert edge.failures.ok("127.0.0.1")  # it owed its hello: no charge

    asyncio.run(main())


def test_an_evicted_client_with_its_hello_in_takes_no_agent_connection():
    async def main():
        async with _edge(max_pending=1) as (edge, port):
            agent = asyncio.create_task(_act(*await _registered(port), "ready"))
            await _until(lambda: edge.pending == 0)
            s = socket.create_connection(("127.0.0.1", port))
            await _until(lambda: edge.pending == 1)
            s.sendall(_hello(NAME) + b"payload")
            assert edge._evict_for("127.0.0.2")
            await asyncio.sleep(0.5)
            s.close()
            assert edge.routes[NAME].idle
            agent.cancel()

    asyncio.run(main())


def test_a_route_without_connections_is_forgotten(monkeypatch):
    monkeypatch.setattr(tether_edge, "PRUNE_EVERY_S", 0.05)
    monkeypatch.setattr(tether_edge, "ROUTE_TTL_S", 0.3)
    busy, gone = "ep-a.example.test", "ep-b.example.test"

    async def main():
        async with _edge() as (edge, port):
            held = [await _registered(port, name=busy)]
            _, w = await _registered(port, name=gone, gen=5)
            w.close()
            await _until(lambda: gone not in edge.routes)
            await asyncio.sleep(0.4)
            assert busy in edge.routes
            held.append(await _registered(port, name=gone, gen=1))  # its generation went too

    asyncio.run(main())


def _edge_command(tmp_path: Path, listen: str = "127.0.0.1:0"
                  ) -> tuple[subprocess.Popen, int]:
    """`python -m panoengine.serve.tether.edge`, listening: (the process, its port)."""
    (tmp_path / "chain.pem").write_text(TETHER_CHAIN)
    (tmp_path / "key.pem").write_text(TETHER_KEY)
    proc = subprocess.Popen(
        [sys.executable, "-m", "panoengine.serve.tether.edge", "--listen", listen,
         "--name", TETHER_NAME, "--cert", str(tmp_path / "chain.pem"),
         "--key", str(tmp_path / "key.pem"), "--route-suffix", SUFFIX],
        env={**os.environ, "PYTHONPATH": str(REPO), tether_edge.SECRETS_ENV: SECRET},
        stdout=subprocess.PIPE, text=True)
    line = proc.stdout.readline()
    assert line.startswith("TETHER_EDGE_ADDR=127.0.0.1:"), line
    return proc, int(line.strip().rpartition(":")[2])


def test_the_edge_command_drains_on_sigterm(tmp_path):
    proc, port = _edge_command(tmp_path)
    try:
        async def main():
            r, w = await _registered(port)
            proc.send_signal(signal.SIGTERM)
            assert await recv(r) == {"op": "bye", "reason": "draining"}

        asyncio.run(main())
        assert proc.wait(10) == 0
    finally:
        proc.kill()


def test_the_tether_needs_only_the_standard_library():
    code = ("import sys, panoengine.serve.tether.edge, panoengine.serve.tether.agent\n"
            "bad = {'aiohttp', 'torch', 'numpy'} & set(sys.modules)\n"
            "assert not bad, bad\n")
    subprocess.run([sys.executable, "-c", code], check=True,
                   env={**os.environ, "PYTHONPATH": str(REPO)})


# --------------------------------------------------------------- agent -- #

def test_a_client_reaches_the_backend_through_the_tether_with_tls_end_to_end(capfd):
    async def main():
        async with _edge() as (edge, port), _backend() as backend:
            cfg = config_from(_env(port))
            async with _running(Agent(cfg, ("127.0.0.1", backend)).run()):
                await _until(lambda: NAME in edge.routes
                             and len(edge.routes[NAME].idle) == tether_agent.K_MIN)
                r, w = await _tls_client(port)
                seen = w.get_extra_info("ssl_object").getpeercert(binary_form=True)
                assert seen == _leaf_der(CHAIN) != _leaf_der(TETHER_CHAIN)
                data = os.urandom(1 << 20)
                w.write(data)
                assert await r.readexactly(len(data)) == data
                assert edge.routes[NAME].active == 1
                await _until(lambda: len(edge.routes[NAME].idle) == tether_agent.K_MIN)  # replaced
                w.close()
                await _until(lambda: edge.routes[NAME].active == 0)
        return cfg.token

    tok = asyncio.run(main())
    out, err = capfd.readouterr()
    assert "tether: registered with 127.0.0.1:" in err
    assert f"as {NAME} (generation 1)" in err
    assert tok not in out + err


def test_every_byte_arrives_when_the_backend_closes_first():
    """The backend writes 4 MiB and closes before the client reads any: the end of
    stream closes the pipe only once all of it is through."""
    data = os.urandom(4 << 20)

    async def main():
        async def write_and_close(r, w):
            w.write(data)
            await w.drain()
            w.close()

        backend = await asyncio.start_server(write_and_close, "127.0.0.1", 0,
                                             ssl=server_context(KEY, CHAIN))
        async with _edge() as (edge, port):
            target = ("127.0.0.1", backend.sockets[0].getsockname()[1])
            async with _running(Agent(config_from(_env(port)), target).run()):
                await _until(lambda: NAME in edge.routes and edge.routes[NAME].idle)
                r, w = await _tls_client(port)
                await asyncio.sleep(0.5)  # the backend has closed; its bytes are in flight
                assert await asyncio.wait_for(r.read(), 10) == data
                w.close()
        backend.close()

    asyncio.run(main())


def test_the_target_gets_the_hello_then_the_rest_unchanged():
    async def main():
        async def echo(r, w):
            while data := await r.read(65536):
                w.write(data)
            w.close()

        target = await asyncio.start_server(echo, "127.0.0.1", 0)
        async with _edge() as (edge, port):
            addr = ("127.0.0.1", target.sockets[0].getsockname()[1])
            async with _running(Agent(config_from(_env(port)), addr).run()):
                await _until(lambda: NAME in edge.routes and edge.routes[NAME].idle)
                r, w, sent = await _raw_client(port, os.urandom(1 << 16))
                assert await r.readexactly(len(sent)) == sent
                w.close()
        target.close()

    asyncio.run(main())


def _counting(edge: Edge) -> list[dict]:
    """The registrations `edge` gets from now on."""
    calls = []
    register = edge._register
    edge._register = lambda msg, r, w: calls.append(msg) or register(msg, r, w)
    return calls


@pytest.mark.parametrize("reason", ["bad-token", "bad-name"])
def test_the_agent_backs_off_after_a_refusal(reason, capfd):
    async def main():
        async with _edge() as (edge, port):
            calls = _counting(edge)
            env = {"bad-token": _env(port, secret=secrets.token_hex(32)),
                   "bad-name": _env(port, name="ep-x.example.org")}[reason]
            ours = lambda: [c for c in calls if c["agent"] != "test"]  # noqa: E731
            async with _running(Agent(config_from(env), ("127.0.0.1", 1)).run()):
                await _until(ours)
                await asyncio.sleep(0.5)
            return len(ours()), port

    attempts, port = asyncio.run(main())
    assert attempts == 1
    err = capfd.readouterr().err
    assert err.count(f"tether: refused by 127.0.0.1:{port}: {reason}\n") == 1


def test_a_superseded_agent_stops_after_one_attempt(capfd):
    async def main():
        async with _edge() as (edge, port):
            calls = _counting(edge)
            held = await _registered(port, gen=2)
            await asyncio.wait_for(Agent(config_from(_env(port)), ("127.0.0.1", 1)).run(), 5)
            await asyncio.sleep(0.2)
            assert held
            return len([c for c in calls if c["agent"] != "test"]), port

    attempts, port = asyncio.run(main())
    assert attempts == 1
    assert capfd.readouterr().err == (
        f"tether: superseded at 127.0.0.1:{port}: a newer generation of {NAME} registered; "
        "tethering stops\n")


def test_the_agent_trusts_only_the_tether_ca(capfd):
    async def main():
        async with _edge() as (edge, port):
            cfg = config_from({**_env(port), CA_ENV: CA})  # a TLS-inspecting proxy, say
            async with _running(Agent(cfg, ("127.0.0.1", 1)).run()):
                await _said(capfd, f"tether: cannot reach 127.0.0.1:{port}: "
                                   "[SSL: CERTIFICATE_VERIFY_FAILED]")
            assert NAME not in edge.routes

    asyncio.run(main())


def test_the_agent_reports_an_edge_it_cannot_reach_once(capfd, monkeypatch):
    monkeypatch.setattr(tether_agent, "BACKOFF_MIN_S", 0.01)
    monkeypatch.setattr(tether_agent, "BACKOFF_MAX_S", 0.02)
    port = _free_port()

    async def main():
        async with _running(Agent(config_from(_env(port)), ("127.0.0.1", 1)).run()):
            err = await _said(capfd, "\n")
            await asyncio.sleep(0.3)  # a few more failed attempts
        return err + capfd.readouterr().err

    err = asyncio.run(main())
    assert err.startswith(f"tether: cannot reach 127.0.0.1:{port}: ")
    assert err.count("\n") == 1  # one line per change, not per attempt


def test_a_go_with_nothing_at_the_target_answers_fail():
    async def main():
        async with _edge() as (edge, port):
            cfg = config_from(_env(port))
            async with _running(Agent(cfg, ("127.0.0.1", _free_port())).run()):
                await _until(lambda: NAME in edge.routes and edge.routes[NAME].idle)
                r, w, _ = await _raw_client(port)
                assert await _closed(r)

    asyncio.run(main())


def test_the_agent_drops_connections_that_see_no_ping_and_keeps_pinged_ones(monkeypatch):
    monkeypatch.setattr(tether_agent, "PING_TIMEOUT_S", 0.2)
    monkeypatch.setattr(tether_agent, "K_MIN", 1)

    async def registrations(ping_s: float) -> int:
        monkeypatch.setattr(tether_edge, "PING_S", ping_s)
        async with _edge() as (edge, port):
            calls = _counting(edge)
            async with _running(Agent(config_from(_env(port)), ("127.0.0.1", 1)).run()):
                if ping_s > 1:
                    await _until(lambda: len(calls) >= 3)  # each dropped after 0.2 s, replaced
                else:
                    await asyncio.sleep(0.9)
            return len(calls)

    assert asyncio.run(registrations(100.0)) >= 3
    assert asyncio.run(registrations(0.05)) == 1


def test_the_agent_recycles_idle_connections(monkeypatch):
    monkeypatch.setattr(tether_agent, "RECYCLE_S", 0.2)
    monkeypatch.setattr(tether_agent, "K_MIN", 1)

    async def main():
        async with _edge() as (edge, port):
            calls = _counting(edge)
            async with _running(Agent(config_from(_env(port)), ("127.0.0.1", 1)).run()):
                await _until(lambda: len(calls) >= 3)

    asyncio.run(main())


def test_the_agent_grows_its_pool_with_demand():
    async def main():
        async with _edge() as (edge, port), _backend() as backend:
            async with _running(Agent(config_from(_env(port)), ("127.0.0.1", backend)).run()):
                await _until(lambda: NAME in edge.routes
                             and len(edge.routes[NAME].idle) == tether_agent.K_MIN)
                n = tether_agent.K_MIN  # enough taken to lift K over its minimum
                clients = [await _tls_client(port) for _ in range(n)]
                await _until(lambda: len(edge.routes[NAME].idle) >= tether_agent.K_PER_TAKE * n)
                for _, w in clients:
                    w.close()

    asyncio.run(main())


@contextlib.asynccontextmanager
async def _proxy(answer: bytes = b""):
    """An HTTP CONNECT proxy that sends a CONNECT to the address it names, a name to
    127.0.0.1 (the test has no DNS for the tether name), or answers `answer` instead.
    Yields (its port, request heads)."""
    heads = []

    async def handle(r, w):
        head = await r.readuntil(b"\r\n\r\n")
        heads.append(head.decode())
        if answer:
            w.write(answer)
            w.close()
            return
        host, _, port = head.split()[1].decode().rpartition(":")
        up_r, up_w = await asyncio.open_connection(
            "127.0.0.1" if host == TETHER_NAME else host, int(port))
        w.write(b"HTTP/1.1 200 Connection established\r\nVia: test\r\n\r\n")
        await pipe(r, w, up_r, up_w)

    srv = await asyncio.start_server(handle, "127.0.0.1", 0)
    try:
        yield srv.sockets[0].getsockname()[1], heads
    finally:
        srv.close()


def _resolving(monkeypatch, *addresses: str) -> None:
    """The tether name resolves to `addresses` (none: the lookup fails); other names as
    they do."""
    real = socket.getaddrinfo

    def getaddrinfo(host, port, *args, **kw):
        if host != TETHER_NAME:
            return real(host, port, *args, **kw)
        if not addresses:
            raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (a, port)) for a in addresses]

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)


def test_the_agent_registers_through_an_http_connect_proxy(monkeypatch):
    _resolving(monkeypatch)  # no DNS here: the proxy resolves the name

    async def main():
        async with _edge() as (edge, port), _backend() as backend, _proxy() as (pport, heads):
            env = {**_env(port), ADDRS_ENV: "",
                   "HTTPS_PROXY": f"http://us%40er:p%3Ass@127.0.0.1:{pport}"}
            async with _running(Agent(config_from(env), ("127.0.0.1", backend)).run()):
                await _until(lambda: NAME in edge.routes and edge.routes[NAME].idle)
                r, w = await _tls_client(port)
                w.write(b"through")
                assert await r.readexactly(7) == b"through"
                w.close()
            first = heads[0].split("\r\n")
            assert first[0] == f"CONNECT {TETHER_NAME}:{port} HTTP/1.1"
            cred = base64.b64encode(b"us@er:p:ss").decode()
            assert f"Proxy-Authorization: Basic {cred}" in first

    asyncio.run(main())


def test_behind_a_proxy_the_agent_keeps_a_pool_per_address_it_resolves(monkeypatch):
    async def main():
        async with _edge() as (one, port), _edge(host="127.0.0.2", port=port) as (two, _), \
                _proxy() as (pport, heads):
            _resolving(monkeypatch, "127.0.0.1", "127.0.0.2")
            env = {**_env(port), ADDRS_ENV: "", "HTTPS_PROXY": f"http://127.0.0.1:{pport}"}
            async with _running(Agent(config_from(env), ("127.0.0.1", 1)).run()):
                await _until(lambda: all(NAME in e.routes and e.routes[NAME].idle
                                         for e in (one, two)))
            assert {h.split("\r\n")[0] for h in heads} == {
                f"CONNECT 127.0.0.1:{port} HTTP/1.1", f"CONNECT 127.0.0.2:{port} HTTP/1.1"}

    asyncio.run(main())


def test_a_proxy_that_refuses_is_the_reason(capfd, monkeypatch):
    _resolving(monkeypatch)

    async def main():
        async with _proxy(b"HTTP/1.1 407 Proxy Authentication Required\r\n\r\n") as (pport, _):
            env = {**_env(1), ADDRS_ENV: "", "https_proxy": f"http://127.0.0.1:{pport}"}
            async with _running(Agent(config_from(env), ("127.0.0.1", 1)).run()):
                await _said(capfd, f"tether: cannot reach {TETHER_NAME}:1 through the proxy "
                                   f"127.0.0.1:{pport}: the proxy answered "
                                   "'HTTP/1.1 407 Proxy Authentication Required'")

    asyncio.run(main())


def test_an_edge_that_answers_draining_is_left_alone(capfd, monkeypatch):
    monkeypatch.setattr(tether_agent, "BACKOFF_MIN_S", 0.01)

    async def main():
        async with _edge() as (edge, port):
            edge.draining = True  # still listening: a registration gets `bye draining`
            calls = _counting(edge)
            async with _running(Agent(config_from(_env(port)), ("127.0.0.1", 1)).run()):
                await _said(capfd, f"tether: 127.0.0.1:{port} is draining\n")
                await asyncio.sleep(0.3)
            return len(calls)

    assert asyncio.run(main()) == 1  # not dialed again before the next re-resolve


def test_a_pool_the_proxy_resolves_dials_on_when_its_edge_drains(capfd, monkeypatch):
    """Dialed by name, the next connection may reach another edge behind it."""
    _resolving(monkeypatch)
    monkeypatch.setattr(tether_agent, "K_MIN", 2)

    async def main():
        async with _edge() as (edge, port), _proxy() as (pport, _):
            env = {**_env(port), ADDRS_ENV: "", "HTTPS_PROXY": f"http://127.0.0.1:{pport}"}
            async with _running(Agent(config_from(env), ("127.0.0.1", 1)).run()):
                await _until(lambda: NAME in edge.routes and len(edge.routes[NAME].idle) == 2)
                calls, route = _counting(edge), edge.routes[NAME]
                for conn in list(route.idle):  # this edge drains, still listening
                    edge._evict(route, conn, "draining")
                await _said(capfd, f"tether: {TETHER_NAME}:{port} is draining\n")
                await _until(lambda: len(calls) == 2 and len(route.idle) == 2)

    asyncio.run(main())


def test_a_drained_edge_is_dialed_again_only_after_its_hold(capfd, monkeypatch):
    monkeypatch.setattr(tether_agent, "K_MIN", 2)
    monkeypatch.setattr(tether_agent, "DRAIN_HOLD_S", 1.0)  # 0.8 to 1.2 s with jitter

    async def main():
        async with _edge() as (a, aport), _edge() as (b, bport):
            env = {**_env(aport), ADDRS_ENV: f"127.0.0.1:{aport},127.0.0.1:{bport}"}
            async with _running(Agent(config_from(env), ("127.0.0.1", 1)).run()):
                await _until(lambda: all(NAME in e.routes and len(e.routes[NAME].idle) == 2
                                         for e in (a, b)))
                b_calls = _counting(b)
                await a.drain(0)
                drained = time.monotonic()
                async with _edge(port=aport) as (again, _):  # back at once, same address
                    calls = _counting(again)
                    await _said(capfd, f"tether: 127.0.0.1:{aport} is draining\n")
                    await asyncio.sleep(0.3)
                    assert not calls  # left alone while it holds
                    await _until(lambda: NAME in again.routes
                                 and len(again.routes[NAME].idle) == 2)
                    assert time.monotonic() - drained >= 0.8
                assert not b_calls and len(b.routes[NAME].idle) == 2  # the other pool stays

    asyncio.run(main())
    err = capfd.readouterr().err
    assert "cannot reach" not in err


# --------------------------------------------------------------- chaos -- #

async def _idle_at(port: int) -> int:
    """The idle connections an edge (in another process) holds for NAME; 0 when it is
    not reachable."""
    try:
        _, _, answer = await _control(port, {"op": "status", "v": 1,
                                             "token": status_token(SECRET)})
    except OSError:
        return 0
    return sum(r["idle"] for r in answer["routes"] if r["name"] == NAME)


def test_an_edge_killed_mid_stream_ends_its_clients_and_its_agents_come_back(tmp_path):
    """SIGKILL, not a drain: the client sees its stream end at once, never a hang, and
    the agent registers with the edge restarted on the same port within its backoff
    (1 s, 2 s, 4 s... with jitter, so seconds, never the 60 s maximum): its
    connections all fail together, and must not count as one failure each."""
    async def main():
        async with _backend() as backend:
            proc, port = await asyncio.to_thread(_edge_command, tmp_path)
            try:
                async with _running(Agent(config_from(_env(port)),
                                          ("127.0.0.1", backend)).run()):
                    while await _idle_at(port) < tether_agent.K_MIN:
                        await asyncio.sleep(0.05)
                    r, w = await _tls_client(port)
                    w.write(os.urandom(4 << 20))  # echoed back as it goes
                    await r.readexactly(1 << 16)  # mid-stream
                    proc.kill()
                    await asyncio.to_thread(proc.wait)
                    killed = time.monotonic()
                    with contextlib.suppress(OSError):  # a reset, or an end of stream
                        async with asyncio.timeout(5):
                            while await r.read(1 << 16):
                                pass
                    ended = time.monotonic() - killed
                    w.close()
                    proc, _ = await asyncio.to_thread(_edge_command, tmp_path,
                                                      f"127.0.0.1:{port}")
                    while await _idle_at(port) < tether_agent.K_MIN:
                        assert time.monotonic() - killed < 15, "not back"
                        await asyncio.sleep(0.05)
                    r, w = await _tls_client(port)
                    w.write(b"again")
                    assert await r.readexactly(5) == b"again"
                    w.close()
            finally:
                proc.kill()
                proc.wait()
            return ended

    assert asyncio.run(main()) < 2


def test_an_agent_killed_while_idle_leaves_the_edge_at_once():
    """Its process killed: the edge drops its idle connections as their ends arrive,
    and the next client goes to the other agent of the route and generation, though
    the killed one's connections were the newest."""
    async def main():
        async with _edge() as (edge, port), _backend() as backend:
            async with _running(Agent(config_from(_env(port)), ("127.0.0.1", backend)).run()):
                await _until(lambda: NAME in edge.routes
                             and len(edge.routes[NAME].idle) == tether_agent.K_MIN)
                staying = list(edge.routes[NAME].idle)
                proc = await asyncio.create_subprocess_exec(
                    sys.executable, "-m", "panoengine.serve.tether.agent",
                    "--target", f"127.0.0.1:{backend}",
                    env={**os.environ, "PYTHONPATH": str(REPO), **_env(port)},
                    stderr=subprocess.DEVNULL)
                try:
                    await _until(lambda: len(edge.routes[NAME].idle) == 2 * tether_agent.K_MIN,
                                 20)
                    proc.kill()
                    await proc.wait()
                    await _until(lambda: list(edge.routes[NAME].idle) == staying, 1)
                finally:
                    if proc.returncode is None:
                        proc.kill()
                        await proc.wait()
                r, w = await _tls_client(port)
                w.write(b"served")
                assert await r.readexactly(6) == b"served"
                w.close()

    asyncio.run(main())


def test_a_slow_reader_of_a_large_answer_keeps_the_edges_buffers_bounded(monkeypatch):
    """The backend sends 8 MiB at once to a client that reads slowly through a small
    receive buffer: the edge holds at most its high-water mark and a chunk per write
    buffer (it stops reading the agent meanwhile), and every byte arrives."""
    data = os.urandom(8 << 20)
    writers = []
    pipe_ = tether_edge.pipe

    async def watched(a_reader, a_writer, b_reader, b_writer):
        writers.extend((a_writer, b_writer))
        await pipe_(a_reader, a_writer, b_reader, b_writer)

    monkeypatch.setattr(tether_edge, "pipe", watched)

    async def main():
        async def send_all(r, w):
            w.write(data)
            await w.drain()
            w.close()

        backend = await asyncio.start_server(send_all, "127.0.0.1", 0,
                                             ssl=server_context(KEY, CHAIN))
        target = ("127.0.0.1", backend.sockets[0].getsockname()[1])
        peak = 0

        async def watch():
            nonlocal peak
            while True:
                peak = max(peak, *(w.transport.get_write_buffer_size() for w in writers))
                await asyncio.sleep(0.001)

        async with _edge() as (edge, port):
            async with _running(Agent(config_from(_env(port)), target).run()):
                await _until(lambda: NAME in edge.routes and edge.routes[NAME].idle)
                sock = socket.socket()
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 16 << 10)
                sock.setblocking(False)
                await asyncio.get_running_loop().sock_connect(sock, ("127.0.0.1", port))
                r, w = await asyncio.open_connection(
                    sock=sock, ssl=ssl.create_default_context(cadata=CA),
                    server_hostname=NAME)
                got = bytearray()
                async with _running(watch()):
                    while chunk := await asyncio.wait_for(r.read(16 << 10), 10):
                        got += chunk
                        await asyncio.sleep(0.001)
                w.close()
        backend.close()
        return bytes(got), peak

    got, peak = asyncio.run(main())
    assert got == data
    assert 0 < peak <= WRITE_HIGH + _CHUNK, peak


# ----------------------------------------------------------- settings -- #

def test_settings_from_the_environment():
    cfg = config_from({**_env(443), ADDRS_ENV: "10.0.0.1,[2001:db8::1]:8443",
                       "HTTPS_PROXY": "http://u:p@proxy.example.test:3128",
                       "NO_PROXY": "localhost"})
    assert cfg.addrs == (("10.0.0.1", 443), ("2001:db8::1", 8443))
    assert (cfg.proxy.host, cfg.proxy.port) == ("proxy.example.test", 3128)
    shown = repr(cfg)
    assert cfg.token not in shown and "BEGIN" not in shown and "Basic" not in shown
    assert config_from({**_env(443), "HTTPS_PROXY": "http://proxy:3128",
                        "NO_PROXY": ".example.test"}).proxy is None
    assert config_from({}) is None


@pytest.mark.parametrize("env, says", [
    ({HOST_ENV: TETHER_NAME}, f"missing {NAME_ENV}, {TOKEN_ENV}"),
    ({**_env(443), RUN_ENV: ""}, f"needs {RUN_ENV} too"),
    ({**_env(443), CA_ENV: "not a certificate"}, f"{CA_ENV} is not a PEM certificate"),
    ({**_env(443), GEN_ENV: "two"}, f"{GEN_ENV} must be a whole number"),
    ({**_env(443), ADDRS_ENV: "[::1"}, ADDRS_ENV),
    ({**_env(443), "HTTPS_PROXY": "https://proxy:3128"}, "only http:// proxies"),
])
def test_settings_that_do_not_read(env, says):
    with pytest.raises(ValueError, match=re.escape(says)):
        config_from(env)


def test_the_agent_command_needs_its_settings():
    out = subprocess.run(
        [sys.executable, "-m", "panoengine.serve.tether.agent", "--target", "127.0.0.1:1"],
        env={**os.environ, "PYTHONPATH": str(REPO), HOST_ENV: TETHER_NAME,
             TOKEN_ENV: "secret-value"}, capture_output=True, text=True)
    assert out.returncode == 2
    assert NAME_ENV in out.stderr and "secret-value" not in out.stderr


# ------------------------------------------------------- gateway mode -- #

_TLS_ENV = {"PANOFABRIC_GATEWAY_TLS_KEY": KEY, "PANOFABRIC_GATEWAY_TLS_CHAIN": CHAIN}
_ARGV = ["--host", "0.0.0.0", "--port", "8800", "--targets", "http://127.0.0.1:8801"]


@pytest.mark.parametrize("only", [(HOST_ENV,), (NAME_ENV, TOKEN_ENV), (HOST_ENV, TOKEN_ENV)])
def test_tether_mode_needs_host_name_and_token_together(only, capsys):
    env = {**_TLS_ENV, **{k: v for k, v in _env(443).items() if k in only}}
    with pytest.raises(SystemExit) as stop:
        launch_from(_ARGV, env)
    assert stop.value.code == 2
    err = capsys.readouterr().err
    assert "tether mode needs" in err
    assert TOKEN_ENV not in env or env[TOKEN_ENV] not in err


def test_tether_mode_binds_loopback_and_reports_tether():
    launch = launch_from(_ARGV, {**_TLS_ENV, **_env(443)})
    assert launch.host == "127.0.0.1" and launch.tether.name == NAME
    assert "tether" in launch.gateway.capabilities
    plain = launch_from(_ARGV, _TLS_ENV)
    assert plain.host == "0.0.0.0" and plain.tether is None
    assert "tether" not in plain.gateway.capabilities


def test_tether_mode_needs_the_gateways_tls(capsys):
    with pytest.raises(SystemExit):
        launch_from(_ARGV, _env(443))
    assert "tether mode needs the gateway's TLS" in capsys.readouterr().err


async def _https_get(port: int, path: str) -> tuple[int, dict]:
    """GET `path` from the endpoint through the edge, with the gateway's admin token."""
    r, w = await _tls_client(port)
    w.write(f"GET {path} HTTP/1.1\r\nHost: {NAME}\r\nAuthorization: Bearer adm\r\n"
            "Connection: close\r\n\r\n".encode())
    raw = await asyncio.wait_for(r.read(), 10)
    w.close()
    head, _, body = raw.partition(b"\r\n\r\n")
    return int(head.split()[1]), json.loads(body)


def test_a_tethered_gateway_is_reached_only_through_the_edge():
    async def main():
        async with _edge() as (edge, eport):
            port = _free_port()
            launch = launch_from(["--port", str(port), "--targets", "http://127.0.0.1:1",
                                  "--admin-token", "adm"], {**_TLS_ENV, **_env(eport)})
            async with _running(_serve(launch.host, port, launch.gateway, launch.tether)):
                await _until(lambda: _listening(port) and NAME in edge.routes
                             and edge.routes[NAME].idle)
                status, health = await _https_get(eport, "/gateway/health")
                assert status == 200 and "tether" in health["capabilities"]
                with pytest.raises(ConnectionRefusedError):  # bound to 127.0.0.1 alone
                    socket.create_connection(("127.0.0.2", port), timeout=2).close()

    asyncio.run(main())


def test_a_superseded_gateway_stops_tethering_and_keeps_serving(capfd):
    async def main():
        async with _edge() as (edge, eport):
            calls = _counting(edge)
            port = _free_port()
            launch = launch_from(["--port", str(port), "--targets", "http://127.0.0.1:1"],
                                 {**_TLS_ENV, **_env(eport)})
            async with _running(_serve(launch.host, port, launch.gateway, launch.tether)):
                await _until(lambda: _listening(port) and NAME in edge.routes
                             and len(edge.routes[NAME].idle) == tether_agent.K_MIN)
                held = await _registered(eport, gen=2)  # a newer replica
                await _said(capfd, "tethering stops")
                tried = len(calls)
                await asyncio.sleep(0.5)
                assert len(calls) == tried  # no more dials
                assert [c.gen for c in edge.routes[NAME].idle] == [2] and held
                assert _listening(port)  # the gateway still serves

    asyncio.run(main())


def test_a_tethered_colocated_gateway_registers_before_its_backend_is_healthy(tmp_path):
    async def main():
        async with _edge() as (edge, eport):
            port, backend_port = _free_port(), _free_port()
            gw = Gateway([f"http://127.0.0.1:{backend_port}"], admin_token="adm",
                         tls=ServedCert(KEY, CHAIN))
            async with _running(serve_with_backend(
                    "127.0.0.1", port, gw, _stub(tmp_path, backend_port), poll_s=0.05,
                    tether=config_from(_env(eport)))):
                await _until(lambda: NAME in edge.routes and edge.routes[NAME].idle)
                assert not _listening(port)
                with pytest.raises(OSError):  # handed to the agent, `fail`, closed
                    await _tls_client(eport)
                (tmp_path / "healthy").touch()
                await _until(lambda: _listening(port))
                status, _ = await _https_get(eport, "/gateway/health")
                assert status == 200

    asyncio.run(main())


# ------------------------------------------------------ replica wrapper -- #

ROUTE = "rr-0123456789abcdef.example.test"  # a fleet replica's route

# vLLM, as far as the wrapper can tell: serves HTTPS on --port with the files it is
# handed, and answers GET with its own environment.
_REPLICA_STUB = """
import json, os, ssl, sys
from http.server import BaseHTTPRequestHandler, HTTPServer

args = sys.argv[1:]
flag = lambda name: args[args.index(name) + 1]


class Environment(BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps(dict(os.environ)).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


server = HTTPServer(("127.0.0.1", int(flag("--port"))), Environment)
ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
ctx.load_cert_chain(flag("--ssl-certfile"), flag("--ssl-keyfile"))
server.socket = ctx.wrap_socket(server.socket, server_side=True)
server.serve_forever()
"""


def test_a_tethered_replica_serves_through_the_edge_and_its_command_never_sees_the_token(
        tmp_path):
    (tmp_path / "vllm.py").write_text(_REPLICA_STUB)

    async def main():
        async with _edge() as (edge, eport):
            port, settings = _free_port(), _env(eport, name=ROUTE)
            proc = await asyncio.create_subprocess_exec(
                sys.executable, "-m", "panoengine.serve.replica_tls", "--",
                sys.executable, str(tmp_path / "vllm.py"), "--port", str(port),
                env={**os.environ, "PYTHONPATH": str(REPO), **settings,
                     replica_tls.REPLICA_KEY_ENV: REPLICA_KEY,
                     replica_tls.REPLICA_CERT_ENV: REPLICA_CHAIN},
                stderr=subprocess.PIPE)
            try:
                await _until(lambda: ROUTE in edge.routes and edge.routes[ROUTE].idle
                             and _listening(port), 30)
                # as the fleet's gateway dials it: SNI = the route, the run's CA only
                r, w = await asyncio.open_connection("127.0.0.1", eport,
                                                     ssl=upstream_context(CA),
                                                     server_hostname=ROUTE)
                w.write(b"GET / HTTP/1.1\r\nHost: replica\r\n\r\n")
                head = await asyncio.wait_for(r.readuntil(b"\r\n\r\n"), 10)
                size = int(re.search(rb"Content-Length: (\d+)", head)[1])
                seen = json.loads(await r.readexactly(size))
                w.close()
                proc.send_signal(signal.SIGTERM)  # forwarded to the command, as without the tether
                code = await asyncio.wait_for(proc.wait(), 10)
            finally:
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()
            return head, seen, code, (await proc.stderr.read()).decode(), settings, eport

    head, seen, code, err, settings, eport = asyncio.run(main())
    assert head.startswith(b"HTTP/1.0 200")
    assert not [k for k in seen if k.startswith("PANOFABRIC_TETHER_")]
    assert not [k for k, v in seen.items() if settings[TOKEN_ENV] in v]
    assert code == 128 + signal.SIGTERM
    assert f"tether: registered with 127.0.0.1:{eport} as {ROUTE} (generation 1)" in err
    assert settings[TOKEN_ENV] not in err


@pytest.mark.parametrize("port", [["--port", "8001"], ["--port=9", "--port=8001"]])
def test_the_replica_agent_serves_the_commands_port_and_takes_every_tether_setting(port):
    env = {**_env(443, name=ROUTE), "OTHER": "1"}
    agent = replica_tls.tether_agent(["--", "vllm", "serve", *port], env)
    assert agent.target == ("127.0.0.1", 8001) and agent.cfg.name == ROUTE
    assert env == {"OTHER": "1"}
    assert replica_tls.tether_agent(["--", "vllm", "--port", "8001"], env) is None


@pytest.mark.parametrize("argv, env, says", [
    (["--", "vllm", "--port", "8001"], {HOST_ENV: TETHER_NAME}, "tether mode needs"),
    (["--", "vllm"], _env(443), "tether mode needs the command's --port"),
])
def test_a_replica_with_unusable_tether_settings_starts_nothing(argv, env, says, monkeypatch,
                                                               tmp_path):
    for name, value in {**env, replica_tls.REPLICA_KEY_ENV: "KEY",
                        replica_tls.REPLICA_CERT_ENV: "CERT"}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    started = []
    with pytest.raises(SystemExit, match=re.escape(says)):
        replica_tls.main(argv, popen=started.append)
    assert not started and list(tmp_path.iterdir()) == []  # no TLS files written


# ------------------------------------------------- gateway tether targets -- #

FLEET_SUFFIX = ".example.com"  # the routes of a fleet's replicas


@pytest.mark.parametrize("env, says", [
    ({TETHER_SUFFIX_ENV: FLEET_SUFFIX}, "go together"),
    ({TETHER_DIAL_ENV: "192.0.2.1:443"}, "go together"),
    ({TETHER_SUFFIX_ENV: FLEET_SUFFIX, TETHER_DIAL_ENV: "192.0.2.1"}, TETHER_DIAL_ENV),
    ({TETHER_SUFFIX_ENV: FLEET_SUFFIX, TETHER_DIAL_ENV: "192.0.2.1:443"},
     f"needs {UPSTREAM_CA_ENV}"),
])
def test_tether_targets_need_a_suffix_a_dial_list_and_the_replica_ca(env, says, capsys):
    with pytest.raises(SystemExit) as stop:
        launch_from(_ARGV, env)
    assert stop.value.code == 2 and says in capsys.readouterr().err


def test_tether_targets_are_a_capability_and_go_with_tether_mode():
    env = {UPSTREAM_CA_ENV: CA, TETHER_SUFFIX_ENV: "Example.com",
           TETHER_DIAL_ENV: "192.0.2.1:443, 198.51.100.1:8443"}
    gw = launch_from(_ARGV, env).gateway
    assert gw._tether_targets == TetherTargets(
        FLEET_SUFFIX, (("192.0.2.1", 443), ("198.51.100.1", 8443)))
    assert "tether-targets" in gw.capabilities and "tether" not in gw.capabilities
    named = launch_from(_ARGV, {**env, TETHER_DIAL_ENV: "tether.example.com:443"}).gateway
    assert named._tether_targets.dial == (("tether.example.com", 443),)
    both = launch_from(_ARGV, {**env, **_TLS_ENV, **_env(443)})
    assert {"tether", "tether-targets"} <= set(both.gateway.capabilities)
    assert both.tether is not None
    assert "tether-targets" not in launch_from(_ARGV, {}).gateway.capabilities


@contextlib.asynccontextmanager
async def _replica(name: str):
    """A fleet replica as vLLM serves it: HTTPS with the run's certificate for its
    internal name. Its /v1/models answers `name`. Yields its port."""
    async def health(_request):
        return web.Response()

    async def models(_request):
        return web.json_response({"replica": name})

    app = web.Application()
    app.add_routes([web.get("/health", health), web.get("/v1/models", models)])
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0,
                      ssl_context=server_context(REPLICA_KEY, REPLICA_CHAIN)).start()
    try:
        yield runner.addresses[0][1]
    finally:
        await runner.cleanup()


@contextlib.asynccontextmanager
async def _agents(eport: int, routes: dict[str, int]):
    """A tether agent per route, serving its port; yields once each has registered."""
    async with contextlib.AsyncExitStack() as stack:
        for route, port in routes.items():
            agent = Agent(config_from(_env(eport, name=route)), ("127.0.0.1", port))
            await stack.enter_async_context(_running(agent.run()))
        yield


@contextlib.asynccontextmanager
async def _fleet_gateway(targets: list[str], dial, *, probing: bool = True):
    """A fleet's gateway that reaches its targets under FLEET_SUFFIX at `dial`, checking
    them by the run's CA only. Yields (it, its base URL)."""
    gw = Gateway(targets, upstream_tls=upstream_context(CA),
                 tether_targets=TetherTargets(FLEET_SUFFIX, tuple(dial)))
    if not probing:  # the test sets each target's health itself
        gw.fleet.health_loop = asyncio.Event().wait
    runner = await bind("127.0.0.1", 0, gw)
    try:
        yield gw, f"http://127.0.0.1:{runner.addresses[0][1]}"
    finally:
        await runner.cleanup()


async def _models(base: str) -> tuple[int, dict]:
    async with aiohttp.ClientSession() as http, http.get(f"{base}/v1/models") as resp:
        return resp.status, await resp.json()


def test_a_fleet_gateway_reaches_a_tethered_replica_through_the_edge():
    route = "rr-x.example.com"
    target = f"https://{route}:443"  # the tether's port is DIAL's, not the URL's

    async def main():
        async with _edge(suffixes=[FLEET_SUFFIX]) as (edge, eport), _replica("x") as port, \
                _agents(eport, {route: port}):
            await _until(lambda: route in edge.routes and edge.routes[route].idle)
            async with _fleet_gateway([target], [("127.0.0.1", eport)]) as (gw, base):
                await _until(lambda: gw.healthy[target])  # probed through the tether too
                assert await _models(base) == (200, {"replica": "x"})
                assert "tether-targets" in gw.capabilities

    asyncio.run(main())


@pytest.mark.parametrize("failing", ["fail", "empty pool"])
def test_a_tethered_replica_that_cannot_take_the_request_is_retried_on_another(
        failing, monkeypatch):
    """Its agent answers `fail` (its vLLM is not up), or its route has no idle
    connection: either way the edge closes the gateway's connection before the TLS
    handshake, a connect error, which the gateway retries on another replica."""
    monkeypatch.setattr(tether_edge, "IDLE_WAIT_S", 0.3)
    good, bad = "rr-good.example.com", "rr-bad.example.com"

    async def main():
        async with _edge(suffixes=[FLEET_SUFFIX]) as (edge, eport), _replica("good") as port:
            routes = {good: port, **({bad: _free_port()} if failing == "fail" else {})}
            async with _agents(eport, routes):
                if failing == "empty pool":
                    _, w = await _registered(eport, name=bad)
                    w.close()
                await _until(lambda: edge.routes.get(good) and bad in edge.routes
                             and bool(edge.routes[bad].idle) == (failing == "fail"))
                targets = [f"https://{good}:443", f"https://{bad}:443"]
                async with _fleet_gateway(targets, [("127.0.0.1", eport)],
                                          probing=False) as (gw, base):
                    gw.healthy.update({targets[0]: False, targets[1]: True})  # bad first
                    assert await _models(base) == (200, {"replica": "good"})
                    assert gw.num_retries == 1 and not gw.healthy[targets[1]]

    asyncio.run(main())


@pytest.mark.parametrize("dead_first", [True, False])
def test_a_dead_tether_address_falls_through_to_the_next(dead_first):
    route = "rr-x.example.com"

    async def main():
        async with _edge(suffixes=[FLEET_SUFFIX]) as (edge, eport), _replica("x") as port, \
                _agents(eport, {route: port}):
            await _until(lambda: route in edge.routes and edge.routes[route].idle)
            dial = [("127.0.0.1", _free_port()), ("127.0.0.1", eport)]
            async with _fleet_gateway([f"https://{route}:443"],
                                      dial if dead_first else dial[::-1]) as (_, base):
                assert await _models(base) == (200, {"replica": "x"})

    asyncio.run(main())
