# Copyright (c) Panocular AI.
"""The splice stage link handshake: each side proves it holds the run's link token
without sending it, an old engine on either side fails fast and says so, and a
listener survives (and caps) what is not a stage."""

from __future__ import annotations

import asyncio
import json
import logging
import socket
import threading
import time

import pytest

pytest.importorskip("torch")

from panoengine.serve import engine_stage as es  # noqa: E402
from panoengine.serve import link_auth  # noqa: E402
from panoengine.serve import stage_transport as st  # noqa: E402

TOKEN = "this-runs-link-token"


@pytest.fixture(autouse=True)
def _short_waits(monkeypatch):
    monkeypatch.setattr(es, "_LINK_TIMEOUT_S", 5)
    monkeypatch.setattr(link_auth, "HANDSHAKE_TIMEOUT_S", 2.0)


def _free_port() -> int:
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        return sk.getsockname()[1]


def _listen(port: int, *, want_ring: bool = False, ack: str = "mid"):
    """A stage's listener running as at boot: (link, thread, errors, ring box)."""
    link, errors, ring = es.SyncLink(), [], {}

    def run():
        try:
            link.listen_classify(port, ack, want_ring,
                                 lambda lk, loop: ring.update(link=lk))
        except Exception as exc:   # the tests assert there were none
            errors.append(exc)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return link, t, errors, ring


def _dial(port: int, role: str = "up"):
    """(SyncLink, ack or the exception), within 15 s."""
    link, got = es.SyncLink(), []

    def run():
        try:
            got.append(link.dial_hello("127.0.0.1", port, role))
        except Exception as exc:
            got.append(exc)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(timeout=15)
    return link, (got[0] if got else None)


def test_a_tokened_up_and_ring_hello_are_both_classified(monkeypatch):
    monkeypatch.setenv(link_auth.LINK_TOKEN_ENV, TOKEN)
    port = _free_port()
    _listener, thread, errors, ring = _listen(port, want_ring=True, ack="last")
    up, ack = _dial(port, "up")
    assert ack == "last"
    thread.join(timeout=10)
    _ring_dialer, ring_ack = _dial(port, "ring")
    assert ring_ack == "last"
    deadline = time.monotonic() + 5
    while "link" not in ring and time.monotonic() < deadline:
        time.sleep(0.01)
    assert "link" in ring and errors == []


def test_a_dialer_with_another_token_is_refused_and_says_why(monkeypatch, caplog):
    monkeypatch.setenv(link_auth.LINK_TOKEN_ENV, TOKEN)
    port = _free_port()
    _listener, thread, errors, _ = _listen(port)
    time.sleep(0.2)   # the listener reads its token when it starts
    monkeypatch.setenv(link_auth.LINK_TOKEN_ENV, "another-runs-token")
    with caplog.at_level(logging.WARNING):
        _, outcome = _dial(port)
    assert isinstance(outcome, link_auth.LinkAuthError)
    assert "token mismatch" in str(outcome)
    monkeypatch.setenv(link_auth.LINK_TOKEN_ENV, TOKEN)
    _, ack = _dial(port)              # the real neighbour still gets in
    assert ack == "mid"
    thread.join(timeout=10)
    assert errors == []
    assert TOKEN not in caplog.text and "another-runs-token" not in caplog.text


def test_a_rejected_hello_is_logged_by_peer_without_its_token(monkeypatch, caplog):
    monkeypatch.setenv(link_auth.LINK_TOKEN_ENV, TOKEN)
    port = _free_port()
    _listen(port)

    async def impostor():   # knows the protocol, not the token
        link = await st.dial("127.0.0.1", port, retry_s=10)
        await link.send("hello2:up:00ff")
        await link.recv()                     # the listener's challenge
        await link.send("auth2:" + "0" * 64)
        with pytest.raises(asyncio.IncompleteReadError):
            await asyncio.wait_for(link.recv(), 5)
        await link.close()

    with caplog.at_level(logging.WARNING):
        asyncio.run(impostor())
        time.sleep(0.1)
    assert "rejected hello from" in caplog.text
    assert "bad role/token" in caplog.text
    assert TOKEN not in caplog.text


def _fake_downstream(port: int, reply: str, heard: list[bytes]):
    """A listener that is not a current stage: records what it hears and answers
    the first frame with `reply`."""
    loop = asyncio.new_event_loop()

    async def on_conn(reader, writer):
        data = await reader.read(4096)
        heard.append(data)
        header = json.dumps({"tag": reply, "tensors": []}).encode()
        writer.write(len(header).to_bytes(4, "big") + header)
        await writer.drain()
        await asyncio.sleep(1)
        writer.close()

    def run():
        asyncio.set_event_loop(loop)
        loop.run_until_complete(asyncio.start_server(on_conn, "127.0.0.1", port))
        loop.run_forever()

    threading.Thread(target=run, daemon=True).start()


def test_a_port_squatter_learns_nothing_and_the_stage_fails_fast(monkeypatch):
    """Something answering at the neighbour's address (a squatter on a shared node,
    before the real stage binds) can't prove the token: the dialer stops at once,
    having sent only its nonce."""
    monkeypatch.setenv(link_auth.LINK_TOKEN_ENV, TOKEN)
    port, heard = _free_port(), []
    _fake_downstream(port, "challenge2:mid:abcd:" + "0" * 64, heard)
    t0 = time.monotonic()
    _, outcome = _dial(port)
    assert isinstance(outcome, link_auth.LinkAuthError)
    assert "could not prove the run's link token" in str(outcome)
    assert time.monotonic() - t0 < 5
    assert TOKEN.encode() not in b"".join(heard)


def test_an_older_downstream_engine_fails_fast_and_says_so(monkeypatch):
    """An old listener acks any hello at once (and would adopt a new-format hello
    as a ring link): the new dialer must stop, not wait out the boot window."""
    monkeypatch.setenv(link_auth.LINK_TOKEN_ENV, TOKEN)
    port = _free_port()
    _fake_downstream(port, "hello-ack:mid", [])
    t0 = time.monotonic()
    _, outcome = _dial(port)
    assert isinstance(outcome, link_auth.LinkAuthError)
    assert "older engine" in str(outcome)
    assert time.monotonic() - t0 < 5


def test_an_older_upstream_engine_is_refused_and_logged(caplog):
    port = _free_port()
    _listener, thread, errors, _ = _listen(port)

    async def old_dialer():
        link = await st.dial("127.0.0.1", port, retry_s=10)
        await link.send("hello:up")   # the pre-handshake hello
        with pytest.raises(asyncio.IncompleteReadError):
            await asyncio.wait_for(link.recv(), 5)
        await link.close()

    with caplog.at_level(logging.WARNING):
        asyncio.run(old_dialer())
        time.sleep(0.1)
    assert "older engine" in caplog.text
    _, ack = _dial(port)
    assert ack == "mid"
    thread.join(timeout=10)
    assert errors == []


def test_failed_accepts_are_logged_rate_limited(caplog):
    """asyncio reports each failed accept (EMFILE) with a traceback; a flood made
    tens of thousands of lines."""
    async def scenario():
        server = await st.listen("127.0.0.1", 0, handshake=lambda link: None)
        loop = asyncio.get_running_loop()
        for _ in range(50):
            loop.call_exception_handler({
                "message": "socket.accept() out of system resource",
                "exception": OSError(24, "Too many open files")})
        await server.close()

    with caplog.at_level(logging.WARNING):
        asyncio.run(scenario())
    assert caplog.text.count("could not accept a connection") == 1


def test_handshakes_in_flight_are_capped(monkeypatch):
    """A flood of silent connections must not exhaust the stage's file descriptors:
    past the cap a new connection is closed at once."""
    monkeypatch.setattr(st, "MAX_PENDING_HANDSHAKES", 4)
    port = _free_port()
    _listen(port)
    held = []
    deadline = time.monotonic() + 10
    while not held:   # the listener binds in its own thread
        try:
            held.append(socket.create_connection(("127.0.0.1", port), timeout=5))
        except OSError:
            assert time.monotonic() < deadline
            time.sleep(0.05)
    for _ in range(3):
        held.append(socket.create_connection(("127.0.0.1", port), timeout=5))
    time.sleep(0.2)
    extra = socket.create_connection(("127.0.0.1", port), timeout=5)
    extra.settimeout(2)
    assert extra.recv(16) == b""      # closed without a word
    for s in (*held, extra):
        s.close()
