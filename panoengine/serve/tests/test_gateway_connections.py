# Copyright (c) Panocular AI.
#
# How many client connections the gateway holds open, and for how long one may go
# without a request (gateway/connections.py): real sockets on loopback, plain and TLS,
# with the limits set short.

from __future__ import annotations

import asyncio
import json
import resource
import socket
import ssl

import aiohttp
import pytest

from panoengine.serve.gateway import Gateway, connections
from panoengine.serve.gateway.app import MIN_CONNECTIONS
from panoengine.serve.gateway.cli import launch_from
from panoengine.serve.gateway.tls import ServedCert
from panoengine.serve.tests.test_gateway_routing import ADMIN, KEY, Backend, _health, _run
from panoengine.serve.tests.tls_fixtures import CA, CHAIN, KEY as TLS_KEY, NAME

HEAD_S = 0.3
HALF = b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
PING = b"GET /health HTTP/1.1\r\nHost: x\r\n\r\n"
STREAM = (b"POST /v1/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer k\r\n"
          b"Content-Length: 2\r\n\r\n{}")

both = pytest.mark.parametrize("tls", [False, True], ids=["plain", "tls"])


def _gateway(scenario, *, tls: bool = False, **kw) -> None:
    """Run `scenario(connect, gw, backend)` against a gateway whose headers are due in
    HEAD_S; `connect()` opens a connection to it."""
    async def main_scenario(s, base, gw, fleet):
        gw.connections.head_s = HEAD_S
        port = int(base.rsplit(":", 1)[1])
        ctx = ssl.create_default_context(cadata=CA) if tls else None

        async def connect(*, secure: bool = tls, receive_buffer: int = 0):
            sock = socket.socket()
            if receive_buffer:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, receive_buffer)
            sock.setblocking(False)
            await asyncio.get_running_loop().sock_connect(sock, ("127.0.0.1", port))
            return await asyncio.open_connection(
                sock=sock, **({"ssl": ctx, "server_hostname": NAME} if secure else {}))

        try:
            async with asyncio.timeout(20):   # so that it fails, not hangs
                await scenario(connect, gw, fleet[0])
        finally:   # and leaves nothing the gateway would wait for
            fleet[0].tick.set()

    _run(main_scenario, lambda: [Backend("b")],
         tls=ServedCert(TLS_KEY, CHAIN) if tls else None, **kw)


async def _rest(reader: asyncio.StreamReader) -> bytes:
    async with asyncio.timeout(5):
        try:
            return await reader.read()
        except OSError:   # reset
            return b""


def _error(answer: bytes) -> tuple[int, dict, bytes]:
    """(status, the error, the headers) of a whole raw answer."""
    head, _, body = answer.partition(b"\r\n\r\n")
    assert f"Content-Length: {len(body)}".encode() in head
    return int(head.split()[1]), json.loads(body)["error"], head


async def _answered(reader: asyncio.StreamReader) -> int:
    """The status of the next answer, read whole."""
    async with asyncio.timeout(5):
        head = await reader.readuntil(b"\r\n\r\n")
        size = int(head.lower().split(b"content-length: ")[1].split(b"\r\n")[0])
        await reader.readexactly(size)
        return int(head.split()[1])


# ---------------------------------------------------------- time without a request -- #


@both
def test_a_request_whose_headers_never_end_gets_408(tls):
    async def scenario(connect, gw, backend):
        reader, writer = await connect()
        writer.write(HALF)
        status, error, head = _error(await _rest(reader))
        assert (status, error["type"]) == (408, "invalid_request_error")
        assert "headers did not arrive" in error["message"]
        assert b"Connection: close" in head
        writer.close()
        assert gw.connections.closed["header_timeout"] == 1
        await _until_open(gw, 0)

    _gateway(scenario, tls=tls)


async def _until_open(gw, n: int) -> None:
    async with asyncio.timeout(5):
        while len(gw.connections) != n:
            await asyncio.sleep(0.01)


@both
def test_a_connection_that_sends_nothing_is_closed(tls):
    """With TLS: one that never starts its handshake too."""
    async def scenario(connect, gw, backend):
        reader, _writer = await connect(secure=False)
        async with asyncio.timeout(5):
            await _until_open(gw, 1)   # counted from its accept on
        assert await _rest(reader) == b""
        assert len(gw.connections) == 0

    _gateway(scenario, tls=tls)


def test_a_failed_handshake_leaves_nothing_behind():
    async def scenario(connect, gw, backend):
        reader, writer = await connect(secure=False)
        writer.write(PING)   # not TLS
        await _rest(reader)
        await _until_open(gw, 0)
        assert gw.connections.closed["header_timeout"] == 0

    _gateway(scenario, tls=True)


@both
def test_a_later_requests_headers_are_due_too_but_an_idle_connection_stays(tls):
    async def scenario(connect, gw, backend):
        reader, writer = await connect()
        writer.write(PING)
        assert await _answered(reader) == 200
        await asyncio.sleep(2 * HEAD_S)   # idle between two requests
        writer.write(PING)
        assert await _answered(reader) == 200
        writer.write(HALF)
        assert _error(await _rest(reader))[0] == 408

    _gateway(scenario, tls=tls)


@pytest.mark.parametrize("whole", [PING, STREAM], ids=["no-body", "body"])
def test_headers_begun_right_behind_a_request_are_due_once_it_is_answered(whole):
    """Both in one write, so nothing more arrives after the answer."""
    async def scenario(connect, gw, backend):
        reader, writer = await connect()
        writer.write(whole + HALF)
        answers = await _rest(reader)
        assert answers.startswith(b"HTTP/1.1 200")
        assert _error(answers[answers.rindex(b"HTTP/1.1"):])[0] == 408

    _gateway(scenario)


@pytest.mark.parametrize("together", [True, False], ids=["one-write", "after"])
def test_a_blank_line_behind_a_request_is_no_request(together):
    async def scenario(connect, gw, backend):
        reader, writer = await connect()
        writer.write(PING + b"\r\n" if together else PING)
        assert await _answered(reader) == 200
        if not together:
            writer.write(b"\r\n")
        await asyncio.sleep(2 * HEAD_S)
        writer.write(PING)
        assert await _answered(reader) == 200

    _gateway(scenario)


def test_an_idle_connection_is_closed_in_the_end(monkeypatch):
    monkeypatch.setattr(connections, "KEEPALIVE_S", 0.2)

    async def scenario(connect, gw, backend):
        reader, writer = await connect()
        writer.write(PING)
        assert await _answered(reader) == 200
        assert await _rest(reader) == b""
        await _until_open(gw, 0)

    _gateway(scenario)


@both
def test_no_limit_ends_a_request_being_answered(tls):
    """A stream that lasts, and pauses, longer than every limit of time gets through
    whole."""
    async def scenario(connect, gw, backend):
        gw.bodies.window_s = 0.1
        backend.tick.clear()
        reader, writer = await connect()
        writer.write(STREAM)
        async with asyncio.timeout(5):
            await reader.readuntil(b"data: 1\n\n")
            await asyncio.sleep(3 * HEAD_S)
            backend.tick.set()
            await reader.readuntil(b"data: [DONE]\n\n")
            await reader.readuntil(b"0\r\n\r\n")
        writer.write(PING)   # and its connection serves on
        assert await _answered(reader) == 200
        assert not any(gw.connections.closed.values())

    _gateway(scenario, tls=tls)


# ---------------------------------------------------------------------- how many -- #


@both
def test_at_the_cap_the_connection_idle_the_longest_makes_room(tls):
    async def scenario(connect, gw, backend):
        backend.tick.clear()
        busy_reader, busy = await connect()
        busy.write(STREAM)
        async with asyncio.timeout(5):
            await busy_reader.readuntil(b"data: 1\n\n")
        old_reader, old = await connect()
        old.write(PING)
        assert await _answered(old_reader) == 200
        kept_reader, kept = await connect()
        kept.write(PING)
        assert await _answered(kept_reader) == 200
        reader, writer = await connect()   # a fourth, past the cap of 3
        writer.write(PING)
        assert await _answered(reader) == 200
        assert await _rest(old_reader) == b""
        kept.write(PING)
        assert await _answered(kept_reader) == 200
        backend.tick.set()   # the oldest of all, but it was being answered
        async with asyncio.timeout(5):
            await busy_reader.readuntil(b"data: [DONE]\n\n")
        assert gw.connections.closed["idle"] == 1
        assert len(gw.connections) == 3

    _gateway(scenario, tls=tls, max_connections=3)


@both
def test_past_the_cap_with_every_connection_busy_a_new_one_gets_503(tls):
    async def scenario(connect, gw, backend):
        backend.tick.clear()
        busy_reader, busy = await connect()
        busy.write(STREAM)
        async with asyncio.timeout(5):
            await busy_reader.readuntil(b"data: 1\n\n")
        reader, writer = await connect()
        writer.write(PING)
        async with asyncio.timeout(5):
            answer = await reader.readuntil(b"}}")
        status, error, head = _error(answer)
        assert (status, error["type"]) == (503, "server_error")
        assert b"Retry-After: 1" in head
        writer.close()
        await _until_open(gw, 1)
        assert gw.connections.closed["full"] == 1
        backend.tick.set()
        async with asyncio.timeout(5):
            await busy_reader.readuntil(b"data: [DONE]\n\n")

    _gateway(scenario, tls=tls, max_connections=1)


def test_a_refused_connection_takes_no_place_from_the_next_one():
    async def scenario(connect, gw, backend):
        backend.tick.clear()
        busy = [await connect() for _ in range(2)]
        for reader, writer in busy:
            writer.write(STREAM)
            async with asyncio.timeout(5):
                await reader.readuntil(b"data: 1\n\n")
        refused, _writer = await connect()   # kept open by its client
        async with asyncio.timeout(5):
            assert _error(await refused.readuntil(b"}}"))[0] == 503
        backend.tick.set()
        for reader, _ in busy:   # both answered: idle now
            async with asyncio.timeout(5):
                await reader.readuntil(b"0\r\n\r\n")
        reader, writer = await connect()
        writer.write(PING)
        assert await _answered(reader) == 200
        assert gw.connections.closed["idle"] == 1   # one of the two made room
        busy[1][1].write(PING)
        assert await _answered(busy[1][0]) == 200

    _gateway(scenario, max_connections=2)


def test_only_so_many_refused_connections_are_told_why(monkeypatch):
    monkeypatch.setattr(connections, "_CLOSING", 1)

    async def scenario(connect, gw, backend):
        backend.tick.clear()
        busy_reader, busy = await connect()
        busy.write(STREAM)
        async with asyncio.timeout(5):
            await busy_reader.readuntil(b"data: 1\n\n")
        told, _writer = await connect()
        async with asyncio.timeout(5):
            assert _error(await told.readuntil(b"}}"))[0] == 503
        not_told, _writer2 = await connect()
        assert await _rest(not_told) == b""
        assert gw.connections.closed["full"] == 2
        assert len(gw.connections) == 2

    _gateway(scenario, max_connections=1)


@both
def test_a_connection_closed_to_make_room_first_gets_what_it_was_sent(tls):
    """Its request is answered, but the client is still taking the answer: more of it
    than the sockets between them hold."""
    lines = 40_000

    async def scenario(connect, gw, backend):
        text = "a" * 200
        backend.metrics = "".join(f'm{{n="{i}{text}"}} {i}\n' for i in range(lines))
        reader, writer = await connect(receive_buffer=4096)
        writer.write(b"GET /metrics HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer k\r\n\r\n")
        async with asyncio.timeout(10):
            head = await reader.readuntil(b"\r\n\r\n")
            other_reader, other = await connect()   # past the cap of 1
            other.write(PING)
            assert await _answered(other_reader) == 200
            size = int(head.lower().split(b"content-length: ")[1].split(b"\r\n")[0])
            body = await reader.readexactly(size)
        assert body.count(text.encode()) == lines
        assert gw.connections.closed["idle"] == 1

    _gateway(scenario, tls=tls, max_connections=1)


def test_the_cap_has_room_for_every_request_admission_lets_in():
    replicas = [f"http://127.0.0.1:{i}" for i in range(1, 9)]
    assert Gateway(replicas[:1], max_inflight=512).connection_cap() == MIN_CONNECTIONS
    assert Gateway(replicas, max_inflight=2048).connection_cap() > 8 * 2048
    gw = Gateway(replicas[:1], max_inflight=2048)
    gw.retarget(replicas)   # a fleet that grew
    assert gw.connection_cap() > 8 * 2048
    assert Gateway(replicas, max_inflight=2048, max_connections=100).connection_cap() == 100


def test_the_cap_stays_within_the_open_file_limit(monkeypatch):
    monkeypatch.setattr(resource, "getrlimit", lambda _: (1024, 1024))
    assert Gateway(["http://127.0.0.1:1"], max_inflight=2048).connection_cap() < 512


# ---------------------------------------------------------------- sizes of headers -- #


def test_headers_without_an_end_get_431():
    async def scenario(connect, gw, backend):
        gw.connections.head_s = 5.0
        reader, writer = await connect()
        writer.write(HALF)
        for i in range(12):
            writer.write(b"X-%d: " % i + b"a" * 8000 + b"\r\n")
            await writer.drain()
            await asyncio.sleep(0.01)
        status, error, _ = _error(await _rest(reader))
        assert (status, error["type"]) == (431, "invalid_request_error")
        assert gw.connections.closed["header_size"] == 1

    _gateway(scenario)


def test_a_client_that_sends_on_behind_an_unanswered_request_is_closed():
    async def scenario(connect, gw, backend):
        backend.tick.clear()
        reader, writer = await connect()
        writer.write(STREAM)
        async with asyncio.timeout(5):
            await reader.readuntil(b"data: 1\n\n")
        for _ in range(4):
            writer.write(connections.MAX_HEAD_BYTES * b"a")
            await asyncio.sleep(0.02)
        await _until_open(gw, 0)
        async with asyncio.timeout(5):
            while not backend.ended:   # and its request ended with it
                await asyncio.sleep(0.01)

    _gateway(scenario)


def test_two_requests_sent_at_once_are_both_answered():
    async def scenario(connect, gw, backend):
        reader, writer = await connect()
        writer.write(PING + PING)
        assert [await _answered(reader), await _answered(reader)] == [200, 200]
        assert len(gw.connections) == 1

    _gateway(scenario)


# ------------------------------------------------------------------- the reports -- #


def test_health_and_metrics_report_the_connections():
    async def scenario(s, base, gw, fleet):
        gw.connections.closed["header_timeout"] = 2
        report = (await _health(s, base))["connections"]
        assert report == {"open": 1, "max": 7, "closed": {
            "full": 0, "idle": 0, "header_timeout": 2, "header_size": 0}}
        async with s.get(f"{base}/metrics", headers=ADMIN) as r:
            text = await r.text()
        assert "panofabric_gateway_connections 1\n" in text
        assert ('panofabric_gateway_connections_closed_total{reason="header_timeout"} 2'
                in text)

    _run(scenario, lambda: [Backend("b")], max_connections=7)


def test_the_cap_is_set_by_flag_or_environment():
    argv = ["--targets", "http://127.0.0.1:1"]
    assert launch_from(argv, {}).gateway.connection_cap() == MIN_CONNECTIONS
    assert launch_from([*argv, "--max-connections", "50"], {}).gateway.connection_cap() == 50
    env = {"PANOFABRIC_GATEWAY_MAX_CONNECTIONS": "60"}
    assert launch_from([*argv, "--max-connections", "50"], env).gateway.connection_cap() == 60


@pytest.mark.parametrize("raw", ["-1", "many", "1.5"])
def test_a_cap_that_is_not_a_whole_number_stops_the_launch(raw, capsys):
    with pytest.raises(SystemExit):
        launch_from(["--targets", "http://127.0.0.1:1"],
                    {"PANOFABRIC_GATEWAY_MAX_CONNECTIONS": raw})
    assert "PANOFABRIC_GATEWAY_MAX_CONNECTIONS must be a whole number" in capsys.readouterr().err


def test_a_client_that_keeps_its_connection_uses_it_again():
    """aiohttp's own client, as SDKs do: many requests, one connection."""
    async def scenario(s, base, gw, fleet):
        for _ in range(5):
            async with s.post(f"{base}/v1/chat/completions", json={}, headers=KEY) as r:
                assert r.status == 200
        assert len(gw.connections) == 1
        async with aiohttp.ClientSession() as other, other.get(f"{base}/health") as r:
            assert r.status == 200
        await _until_open(gw, 1)

    _run(scenario, lambda: [Backend("b")])
