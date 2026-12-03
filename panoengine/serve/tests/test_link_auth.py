# Copyright (c) Panocular AI.
"""The splice stage link handshake: each side proves it holds the run's link token
without sending it, an old engine on either side fails fast and says so, and a
listener survives (and caps) what is not a stage."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import random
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


def _listen(port: int, *, want_ring: bool = False, ack: str = "mid", stage: int = 1):
    """A stage's listener running as at boot: (link, thread, errors, ring box). By
    default stage 1 of a longer splice; the last stage of 3 is stage 2."""
    link, errors, ring = es.SyncLink(), [], {}

    def run():
        try:
            link.listen_classify(port, ack, want_ring,
                                 lambda lk, loop: ring.update(link=lk), stage=stage)
        except Exception as exc:   # the tests assert there were none
            errors.append(exc)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return link, t, errors, ring


def _dial(port: int, role: str = "up", stage: int = 0):
    """(SyncLink, ack or the exception) of stage `stage`'s dial, within 15 s."""
    link, got = es.SyncLink(), []

    def run():
        try:
            got.append(link.dial_hello("127.0.0.1", port, role, stage=stage))
        except Exception as exc:
            got.append(exc)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(timeout=15)
    return link, (got[0] if got else None)


def test_a_tokened_up_and_ring_hello_are_both_classified(monkeypatch):
    monkeypatch.setenv(link_auth.LINK_TOKEN_ENV, TOKEN)
    port = _free_port()
    _listener, thread, errors, ring = _listen(port, want_ring=True, ack="last", stage=2)
    up, ack = _dial(port, "up", stage=1)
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
        await link.send("hello2:up:0:" + "ab" * 16)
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
    _fake_downstream(port, "challenge2:mid:1:" + "ab" * 16 + ":" + "0" * 64, heard)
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


def _connect_when_up(port: int, source: str = "127.0.0.1") -> socket.socket:
    """A plain TCP client from `source`, retried while the listener binds."""
    deadline = time.monotonic() + 10
    while True:
        try:
            return socket.create_connection(("127.0.0.1", port), timeout=5,
                                            source_address=(source, 0))
        except OSError:
            assert time.monotonic() < deadline
            time.sleep(0.05)


def _hello_frame() -> bytes:
    """A well-formed hello: the connection has spoken, and waits for its challenge."""
    header = json.dumps({"tag": "hello2:up:0:" + "ab" * 16, "tensors": []}).encode()
    return len(header).to_bytes(4, "big") + header


@pytest.mark.parametrize("sources", [["127.0.0.1"] * 4, [f"127.0.0.{i}" for i in range(2, 6)]],
                         ids=["one-source", "many-sources"])
def test_past_a_cap_the_oldest_silent_connection_makes_room(monkeypatch, sources):
    """A flood of silent connections must not exhaust the stage's descriptors, nor
    keep the real dialer out: past the per-source or the overall cap, the OLDEST
    connection that has said nothing is closed, not the new one."""
    monkeypatch.setattr(st, "MAX_PENDING_HANDSHAKES", 4)
    monkeypatch.setattr(link_auth, "FIRST_FRAME_TIMEOUT_S", 30.0)  # only room-making closes
    port = _free_port()
    _listen(port)
    held = [_connect_when_up(port, src) for src in sources]
    time.sleep(0.2)
    newest = _connect_when_up(port, "127.0.0.6" if len(set(sources)) > 1 else sources[0])
    held[0].settimeout(2)
    assert held[0].recv(16) == b""        # the oldest silent one made room
    newest.settimeout(0.3)
    with pytest.raises(TimeoutError):      # the new one still waits for its hello
        newest.recv(16)
    for s in (*held, newest):
        s.close()


def _spoken(port: int, n: int) -> list[socket.socket]:
    """`n` connections that each sent a well-formed hello and then say nothing."""
    held = [_connect_when_up(port) for _ in range(n)]
    for s in held:
        s.sendall(_hello_frame())
    time.sleep(0.2)
    return held


def test_past_the_cap_a_new_connection_waits_until_the_oldest_quiet_one_makes_room(
        monkeypatch):
    """Every pending connection from the address has spoken: the new one is not
    refused (a client that is refused could just reconnect and take the next free
    slot first) but waits its turn, and the oldest connection that has gone quiet
    makes room."""
    monkeypatch.setattr(link_auth, "CHALLENGE_TIMEOUT_S", 30.0)   # only room-making closes
    port = _free_port()
    _listen(port)
    held = _spoken(port, st.MAX_PENDING_PER_SOURCE)
    waiting = _connect_when_up(port)
    waiting.settimeout(0.5)
    with pytest.raises(TimeoutError):     # still open: waiting, not refused
        waiting.recv(16)
    held[0].settimeout(st.STALLED_S + 2)
    assert held[0].recv(1 << 16)          # its challenge
    assert held[0].recv(16) == b""        # then closed to make room
    held[1].settimeout(0.2)
    held[1].recv(1 << 16)                 # its challenge; it is still open
    with pytest.raises(TimeoutError):
        held[1].recv(16)
    for s in (*held, waiting):
        s.close()


def test_a_new_connection_is_closed_at_once_when_too_many_already_wait(monkeypatch):
    monkeypatch.setattr(link_auth, "CHALLENGE_TIMEOUT_S", 30.0)
    monkeypatch.setattr(st, "MAX_PARKED_PER_SOURCE", 1)
    port = _free_port()
    _listen(port)
    held = _spoken(port, st.MAX_PENDING_PER_SOURCE)
    waiting = _connect_when_up(port)
    time.sleep(0.2)
    extra = _connect_when_up(port)
    extra.settimeout(1)
    assert extra.recv(16) == b""          # closed without a word
    for s in (*held, waiting, extra):
        s.close()


def _relay(to_port: int) -> int:
    """Something at one stage's address that forwards every byte, both ways, to
    another stage's listener. Returns its port."""
    port, loop = _free_port(), asyncio.new_event_loop()

    async def pump(reader, writer):
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
        writer.close()

    async def on_conn(reader, writer):
        up_reader, up_writer = await asyncio.open_connection("127.0.0.1", to_port)
        await asyncio.gather(pump(reader, up_writer), pump(up_reader, writer))

    def run():
        asyncio.set_event_loop(loop)
        loop.run_until_complete(asyncio.start_server(on_conn, "127.0.0.1", port))
        loop.run_forever()

    threading.Thread(target=run, daemon=True).start()
    return port


def test_a_hello_meant_for_another_stage_is_refused(monkeypatch):
    """Regression: the MACs did not say which link a handshake was for, so in a
    3-stage splice stage 0's hello to stage 1, forwarded to stage 2's listener,
    passed on both sides."""
    monkeypatch.setenv(link_auth.LINK_TOKEN_ENV, TOKEN)
    port = _free_port()
    _listener, thread, errors, _ = _listen(port, ack="last", stage=2)
    _, outcome = _dial(_relay(port), stage=0)
    assert isinstance(outcome, link_auth.LinkAuthError)
    assert "stage 2" in str(outcome)
    _, ack = _dial(port, stage=1)     # the real upstream neighbour
    assert ack == "last"
    thread.join(timeout=10)
    assert errors == []


def test_a_listener_adopts_one_up_link_and_refuses_another(monkeypatch, caplog):
    """Regression: `ok2` went out before anything took a link off the queue, so a
    second dialer was told it had a link that no one would ever use."""
    monkeypatch.setenv(link_auth.LINK_TOKEN_ENV, TOKEN)
    port = _free_port()
    _listener, thread, errors, ring = _listen(port, want_ring=True, ack="last", stage=2)
    _, ack = _dial(port, stage=1)
    assert ack == "last"
    thread.join(timeout=10)
    with caplog.at_level(logging.WARNING):
        _, second = _dial(port, stage=1)
        time.sleep(0.1)
    assert isinstance(second, link_auth.LinkAuthError)
    assert "has its up link already" in caplog.text
    _, ring_ack = _dial(port, "ring")
    assert ring_ack == "last"
    deadline = time.monotonic() + 5
    while "link" not in ring and time.monotonic() < deadline:
        time.sleep(0.01)
    assert "link" in ring and errors == []
    # every link this stage takes is adopted: the port no longer accepts
    with pytest.raises(ConnectionRefusedError):
        socket.create_connection(("127.0.0.1", port), timeout=2).close()


def test_a_real_dialer_gets_in_under_a_connection_flood(monkeypatch):
    """Silent connections from one host, each reopened the moment the listener
    closes it, must not keep the real upstream neighbour out (before the per-source
    cap it stayed out for as long as the flood went on)."""
    monkeypatch.setattr(link_auth, "HANDSHAKE_TIMEOUT_S", 10.0)   # the shipped wait
    monkeypatch.setattr(es, "_LINK_TIMEOUT_S", 30)   # room for a few redials
    port = _free_port()
    _listener, thread, errors, _ = _listen(port)
    stop, opened = threading.Event(), [0]

    async def silent_client():
        while not stop.is_set():
            try:
                reader, writer = await asyncio.open_connection("127.0.0.1", port)
            except OSError:
                await asyncio.sleep(0.01)
                continue
            opened[0] += 1
            await reader.read(1)          # returns once the listener closed it
            writer.close()

    async def flood():
        await asyncio.gather(*(silent_client() for _ in range(64)))

    threading.Thread(target=lambda: asyncio.run(flood()), daemon=True).start()
    deadline = time.monotonic() + 10
    while opened[0] < 200:
        assert time.monotonic() < deadline
        time.sleep(0.01)
    t0 = time.monotonic()
    _, ack = _dial(port)
    took = time.monotonic() - t0
    stop.set()
    assert ack == "mid"
    assert took < 10
    thread.join(timeout=10)
    assert errors == []


def _rewriting_relay(to_port: int, rewrites: list[tuple[bytes, bytes]]) -> int:
    """A relay that also rewrites bytes in each direction (same length, so frame
    lengths still hold). Returns its port."""
    port, loop = _free_port(), asyncio.new_event_loop()

    async def pump(reader, writer):
        while data := await reader.read(65536):
            for old, new in rewrites:
                data = data.replace(old, new)
            writer.write(data)
            await writer.drain()
        writer.close()

    async def on_conn(reader, writer):
        up_reader, up_writer = await asyncio.open_connection("127.0.0.1", to_port)
        await asyncio.gather(pump(reader, up_writer), pump(up_reader, writer))

    def run():
        asyncio.set_event_loop(loop)
        loop.run_until_complete(asyncio.start_server(on_conn, "127.0.0.1", port))
        loop.run_forever()

    threading.Thread(target=run, daemon=True).start()
    return port


def test_rewritten_stage_indices_break_the_macs(monkeypatch):
    """The stage indices are bound into both MACs: a relay that makes stage 0's hello
    read as stage 1's, and stage 2's challenge as stage 1's, gets no link."""
    monkeypatch.setenv(link_auth.LINK_TOKEN_ENV, TOKEN)
    port = _free_port()
    _listen(port, ack="last", stage=2)
    relay = _rewriting_relay(port, [(b"hello2:up:0:", b"hello2:up:1:"),
                                    (b"challenge2:last:2:", b"challenge2:last:1:")])
    _, outcome = _dial(relay, stage=0)
    assert isinstance(outcome, link_auth.LinkAuthError)
    assert "could not prove the run's link token" in str(outcome)


async def _handshake_by_hand(port: int, role: str, stage: int) -> str | None:
    """A dialer holding the token that proves it for whatever link it claims;
    returns the listener's last word ("ok2"), or None when it closed instead."""
    link = await st.dial("127.0.0.1", port, retry_s=10)
    nonce = "ab" * 16
    await link.send(f"hello2:{role}:{stage}:{nonce}")
    tag, _ = await asyncio.wait_for(link.recv(), 5)
    _, ack, their_stage, their_nonce, _ = tag.split(":")
    fields = (role, str(stage), their_stage, ack)
    await link.send("auth2:" + link_auth._mac(TOKEN, "D", *fields, their_nonce, nonce))
    try:
        tag, _ = await asyncio.wait_for(link.recv(), 5)
    except asyncio.IncompleteReadError:
        tag = None
    await link.close()
    return tag


@pytest.mark.parametrize(("role", "stage", "listener", "ack"), [
    ("up", 0, 2, "last"),     # stage 0's up link belongs at stage 1
    ("ring", 0, 1, "mid"),    # the ring belongs at the last stage
    ("ring", 1, 2, "last"),   # only stage 0 closes the ring
], ids=["up-to-the-wrong-stage", "ring-to-a-middle-stage", "ring-from-a-middle-stage"])
def test_a_listener_refuses_a_proven_handshake_for_another_link(
        monkeypatch, caplog, role, stage, listener, ack):
    monkeypatch.setenv(link_auth.LINK_TOKEN_ENV, TOKEN)
    port = _free_port()
    _listen(port, want_ring=ack == "last", ack=ack, stage=listener)
    with caplog.at_level(logging.WARNING):
        assert asyncio.run(_handshake_by_hand(port, role, stage)) is None
        time.sleep(0.1)
    assert f"does not end at stage {listener}" in caplog.text


def test_a_real_dialer_gets_in_past_stalled_hellos_from_its_own_address(monkeypatch):
    """Connections from the dialer's own address that send a well-formed hello (it
    needs no token) and then never answer the challenge, each refreshed at a random
    moment, must not keep the real upstream neighbour out: it answers its challenge
    one round trip after it."""
    monkeypatch.setattr(link_auth, "HANDSHAKE_TIMEOUT_S", 10.0)   # the shipped wait
    monkeypatch.setattr(es, "_LINK_TIMEOUT_S", 30)
    port = _free_port()
    _listener, thread, errors, _ = _listen(port)
    stop, opened, rng = threading.Event(), [0], random.Random(0)

    async def stalling_client():
        while not stop.is_set():
            try:
                reader, writer = await asyncio.open_connection("127.0.0.1", port)
            except OSError:
                await asyncio.sleep(0.01)
                continue
            opened[0] += 1
            writer.write(_hello_frame())
            with contextlib.suppress(TimeoutError, OSError):   # OSError: made room
                await asyncio.wait_for(reader.read(1 << 16), 0.5)    # the challenge
                await asyncio.wait_for(reader.read(1), rng.uniform(1, 9))   # hold
            writer.close()

    async def flood():
        await asyncio.gather(*(stalling_client() for _ in range(8)))

    threading.Thread(target=lambda: asyncio.run(flood()), daemon=True).start()
    deadline = time.monotonic() + 10
    while opened[0] < 8:
        assert time.monotonic() < deadline
        time.sleep(0.01)
    time.sleep(1)   # every slot from this address is held by a stalled hello
    t0 = time.monotonic()
    _, ack = _dial(port)
    took = time.monotonic() - t0
    stop.set()
    assert ack == "mid"
    assert took < 5
    thread.join(timeout=10)
    assert errors == []


def test_a_non_ascii_mac_is_a_handshake_failure(monkeypatch):
    monkeypatch.setenv(link_auth.LINK_TOKEN_ENV, TOKEN)
    port = _free_port()
    _fake_downstream(port, "challenge2:mid:1:" + "ab" * 16 + ":" + "é" * 64, [])
    _, outcome = _dial(port)
    assert isinstance(outcome, link_auth.LinkAuthError)


def _raw_reply(header: bytes) -> bytes:
    return len(header).to_bytes(4, "big") + header


@pytest.mark.parametrize("reply", [
    b"not json",
    b"[]",
    b"[" * 5000 + b"]" * 5000,
    json.dumps({"tag": "challenge2:mid:x:y"}).encode(),
    json.dumps({"tag": 7, "tensors": []}).encode(),
    json.dumps({"tag": "challenge2:mid", "tensors": [
        {"dtype": "float16", "shape": [0], "nbytes": 0}]}).encode(),
], ids=["not-json", "not-an-object", "nested-too-deep", "no-tensors", "tag-not-text",
        "tensors-in-a-handshake"])
def test_a_malformed_reply_is_a_handshake_failure(monkeypatch, reply):
    """Whatever answers at the neighbour's address, the dialer fails with a
    LinkAuthError that says why, never a raw parse error."""
    monkeypatch.setenv(link_auth.LINK_TOKEN_ENV, TOKEN)
    port, loop = _free_port(), asyncio.new_event_loop()

    async def on_conn(reader, writer):
        await reader.read(4096)
        writer.write(_raw_reply(reply))
        await writer.drain()
        await asyncio.sleep(1)
        writer.close()

    def run():
        asyncio.set_event_loop(loop)
        loop.run_until_complete(asyncio.start_server(on_conn, "127.0.0.1", port))
        loop.run_forever()

    threading.Thread(target=run, daemon=True).start()
    _, outcome = _dial(port)
    assert isinstance(outcome, link_auth.LinkAuthError)
    assert str(outcome)


def test_a_header_only_frame_carrying_tensors_is_refused_unparsed():
    """A header-only read (a handshake frame) must not interpret a peer's tensor
    descriptors at all: `_from_wire` would look its dtype up on torch."""
    async def scenario():
        reader = asyncio.StreamReader()
        header = json.dumps({"tag": "hello2", "tensors": [
            {"dtype": "no_such_dtype", "shape": [0], "nbytes": 0}]}).encode()
        reader.feed_data(_raw_reply(header))
        link = st.StageLink(reader, None)
        with pytest.raises(ValueError, match="header-only"):
            await link.recv(max_tensor_bytes=0)

    asyncio.run(scenario())


def test_mac_fields_are_unambiguous():
    assert link_auth._mac("k", "a:b", "c") != link_auth._mac("k", "a", "b:c")
    assert link_auth._mac("k", "a|b", "c") != link_auth._mac("k", "a", "b|c")


def _bare_stage(index: int, stages: int) -> es.EngineStage:
    """An EngineStage with only what `connect` reads (no engine, no GPU)."""
    stage = es.EngineStage.__new__(es.EngineStage)
    stage.rank, stage.info = 0, {"stage": index}
    stage.is_first, stage.is_last = index == 0, index == stages - 1
    stage.up = stage.down = stage.ring = None
    stage.next_is_last = False
    return stage


@pytest.mark.parametrize("n", [2, 3, 4])
def test_a_splice_wires_each_stage_to_its_neighbours(monkeypatch, n):
    """Every stage's `connect`, as at boot: each link ends where it should, and frames
    cross it (a 2-stage splice has no ring)."""
    import torch

    monkeypatch.setenv(link_auth.LINK_TOKEN_ENV, TOKEN)
    ports = [_free_port() for _ in range(n)]
    stages = [_bare_stage(i, n) for i in range(n)]
    threads = []
    for i, stage in enumerate(stages):
        kwargs = {"listen_port": ports[i] if i else None,
                  "next_addr": f"127.0.0.1:{ports[i + 1]}" if i < n - 1 else None,
                  "ring_addr": f"127.0.0.1:{ports[-1]}" if i == 0 and n >= 3 else None}
        threads.append(threading.Thread(target=stage.connect, kwargs=kwargs, daemon=True))
        threads[-1].start()
    for t in threads:
        t.join(timeout=20)
    assert not any(t.is_alive() for t in threads)
    first, last = stages[0], stages[-1]
    assert first.next_is_last is (n == 2)
    for here, there in zip(stages, stages[1:]):
        here.down.send("hr", torch.ones(2))
        assert torch.equal(there.up.recv("hr")[0], torch.ones(2))
    if n == 2:
        assert first.ring is None and last.ring is None
        return
    deadline = time.monotonic() + 5
    while last.ring is None and time.monotonic() < deadline:
        time.sleep(0.01)
    last.ring.send("tok", torch.tensor([7]))
    assert torch.equal(first.ring.recv("tok")[0], torch.tensor([7]))
