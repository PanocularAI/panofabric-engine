# Copyright (c) Panocular AI.
#
# How slowly a request's body may arrive, and how many bytes of bodies the gateway holds
# at once (gateway/bodies.py): real sockets on loopback, with the limits set small.

from __future__ import annotations

import asyncio
import gzip
import json
import time

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from panoengine.serve.gateway import app, bodies, key_digest
from panoengine.serve.gateway.bodies import SMALL, Body, BodyMemory, BodyRefused
from panoengine.serve.gateway.cli import launch_from
from panoengine.serve.tests.test_gateway_routing import (
    ADMIN,
    KEY,
    Backend,
    _health,
    _run,
    _serve,
    _until,
)

CHAT = "/v1/chat/completions"
BIG = 300_000


def _body(size: int, **more) -> bytes:
    """A chat request of `size` bytes."""
    empty = len(json.dumps({**more, "text": ""}))
    return json.dumps({**more, "text": "a" * (size - empty)}).encode()


class Reader:
    """A fake replica that reads each request whole, then answers with its size once
    `hold` is set, with `status`."""

    def __init__(self, status: int = 200) -> None:
        self.status = status
        self.got: list[bytes] = []
        self.hold = asyncio.Event()
        self.hold.set()
        app = web.Application(client_max_size=bodies.MAX_BODY * 2)
        app.add_routes([web.get("/health", self._health),
                        web.post("/{path:.*}", self._chat)])
        self.server = TestServer(app)

    async def _health(self, _request: web.Request) -> web.Response:
        return web.Response()

    async def _chat(self, request: web.Request) -> web.Response:
        body = await request.read()
        assert request.content_length == len(body)   # never chunked
        self.got.append(body)
        await self.hold.wait()
        return web.json_response({"size": len(body)}, status=self.status)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.port}"


async def _reading(scenario, *statuses: int, **kw) -> None:
    """Run `scenario(s, base, gw, readers)` on a gateway over a Reader per status."""
    readers = [Reader(status) for status in statuses or (200,)]
    for r in readers:
        await r.server.start_server()

    async def run(s, base, gw, _):
        try:
            async with asyncio.timeout(20):   # so that it fails, not hangs
                await scenario(s, base, gw, readers)
        finally:   # and leaves nothing the gateway would wait for
            for r in readers:
                r.hold.set()

    try:
        await _serve(run, [], extra=[r.url for r in readers], **kw)
    finally:
        for r in readers:
            await r.server.close()


def _with_readers(scenario, *statuses: int, **kw) -> None:
    asyncio.run(_reading(scenario, *statuses, **kw))


async def _post(s: aiohttp.ClientSession, base: str, body, headers=KEY) -> tuple[int, dict]:
    async with s.post(f"{base}{CHAT}", data=body, headers=headers) as r:
        answer = await r.json()
        return r.status, {**answer, "retry": r.headers.get("Retry-After")}


# --------------------------------------------------------------------------- time -- #


def test_a_body_that_stops_arriving_gets_408():
    async def scenario(s, base, gw, readers):
        gw.bodies.window_s = 0.2
        reader, writer = await asyncio.open_connection("127.0.0.1", int(base.split(":")[2]))
        writer.write(f"POST {CHAT} HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer k\r\n"
                     f"Content-Length: {BIG}\r\n\r\n".encode() + b"a" * 1000)
        async with asyncio.timeout(5):
            answer = await reader.readuntil(b"}}")
        assert answer.startswith(b"HTTP/1.1 408")
        error = json.loads(answer.partition(b"\r\n\r\n")[2])["error"]
        assert error["type"] == "invalid_request_error"
        assert "arrived too slowly" in error["message"]
        assert gw.bodies.held == 0
        assert gw.bodies.refused["body_timeout"] == 1
        snap = gw.meter.snapshot()["counters"][0]
        assert (snap["requests"], snap["errors"]) == (1, 1)
        writer.close()

    _with_readers(scenario)


@pytest.mark.parametrize("chunked", [False, True])
def test_a_slow_body_that_keeps_arriving_is_read_however_long_it_takes(chunked, monkeypatch):
    monkeypatch.setattr(bodies, "WINDOW_BYTES", 20_000)
    body = _body(BIG)

    async def slowly():
        for at in range(0, BIG, 30_000):
            yield body[at:at + 30_000]
            await asyncio.sleep(0.1)   # 1 s in all

    async def scenario(s, base, gw, readers):
        gw.bodies.window_s = 0.3
        headers = KEY if chunked else {**KEY, "Content-Length": str(BIG)}
        status, answer = await _post(s, base, slowly(), headers)
        assert (status, answer["size"]) == (200, BIG)
        assert readers[0].got == [body]

    _with_readers(scenario)


def test_a_body_that_declares_more_than_it_sends_gives_its_memory_back_soon(monkeypatch):
    """It arrives fast enough for a small body, not for the memory it holds."""
    monkeypatch.setattr(bodies, "WINDOW_BYTES", 1000)

    async def slowly():
        while True:
            yield b"a" * 2000   # each window brings some 4000 bytes, not BIG / 20
            await asyncio.sleep(0.1)

    async def scenario(s, base, gw, readers):
        gw.bodies.window_s = 0.2
        async with asyncio.timeout(2):
            status, answer = await _post(s, base, slowly(), {**KEY, "Content-Length": str(BIG)})
        assert status == 408
        assert f"less than {BIG // 20 // 1024} KiB" in answer["error"]["message"]
        assert gw.bodies.held == 0

    _with_readers(scenario)


def test_a_chunked_body_is_held_to_the_same_speed(monkeypatch):
    monkeypatch.setattr(bodies, "WINDOW_BYTES", 1000)

    async def slowly():
        yield b"a" * (SMALL + 1)   # counted from here on
        while True:
            yield b"a"
            await asyncio.sleep(0.05)

    async def scenario(s, base, gw, readers):
        gw.bodies.window_s = 0.2
        async with asyncio.timeout(2):
            assert (await _post(s, base, slowly()))[0] == 408

    _with_readers(scenario)


def test_waiting_for_room_is_not_the_clients_time():
    async def pieces():
        yield _body(BIG)

    async def scenario(s, base, gw, readers):
        gw.bodies.limit = BIG + SMALL
        done = asyncio.Event()
        first = asyncio.create_task(_slow_upload(s, base, BIG, done))
        await _until(lambda: gw.bodies.held == BIG)
        gw.bodies.window_s = 0.1
        second = asyncio.create_task(_post(s, base, pieces()))
        await asyncio.sleep(0.4)
        done.set()
        assert [(await first)[0], (await second)[0]] == [200, 200]

    _with_readers(scenario)


# --------------------------------------------------------------------------- size -- #


@pytest.mark.parametrize("chunked", [False, True])
def test_a_body_over_the_limit_gets_413(chunked, monkeypatch):
    monkeypatch.setattr(bodies, "MAX_BODY", BIG)

    async def pieces():
        yield _body(BIG + 1)

    async def scenario(s, base, gw, readers):
        status, answer = await _post(s, base, pieces() if chunked else _body(BIG + 1))
        assert (status, answer["error"]["type"]) == (413, "invalid_request_error")
        assert gw.bodies.refused["body_size"] == 1
        assert (await _post(s, base, _body(BIG)))[0] == 200
        assert gw.bodies.held == 0
        assert len(readers[0].got) == 1

    _with_readers(scenario)


@pytest.mark.parametrize("size", [BIG, BIG + 1])
def test_a_compressed_body_counts_by_its_size_unpacked(size, monkeypatch):
    monkeypatch.setattr(bodies, "MAX_BODY", BIG)

    async def scenario(s, base, gw, readers):
        packed = gzip.compress(_body(size))
        assert len(packed) < SMALL
        readers[0].hold.clear()
        sent = asyncio.create_task(
            _post(s, base, packed, {**KEY, "Content-Encoding": "gzip"}))
        if size == BIG:
            await _until(lambda: len(readers[0].got) == 1)
            assert gw.bodies.held == len(readers[0].got[0]) == BIG
        readers[0].hold.set()
        assert (await sent)[0] == (200 if size == BIG else 413)

    _with_readers(scenario)


# ------------------------------------------------------------------------- memory -- #


async def _slow_upload(s, base, size: int, done: asyncio.Event):
    """A request whose body's end is sent only once `done` is set."""
    body = _body(size)

    async def pieces():
        yield body[:-10]
        await done.wait()
        yield body[-10:]

    return await _post(s, base, pieces(), {**KEY, "Content-Length": str(size)})


def test_a_large_request_waits_for_room_then_is_served():
    async def scenario(s, base, gw, readers):
        gw.bodies.limit = BIG + SMALL
        done = asyncio.Event()
        first = asyncio.create_task(_slow_upload(s, base, BIG, done))
        await _until(lambda: gw.bodies.held == BIG)   # counted before it is all here
        second = asyncio.create_task(_post(s, base, _body(BIG)))
        await asyncio.sleep(0.1)
        assert not second.done()
        done.set()
        assert [(await first)[0], (await second)[0]] == [200, 200]
        assert gw.bodies.held == 0

    _with_readers(scenario)


@pytest.mark.parametrize("chunked", [False, True])
def test_a_large_request_there_is_no_room_for_gets_503_and_small_ones_go_on(chunked):
    async def pieces():
        yield _body(BIG)

    async def scenario(s, base, gw, readers):
        gw.bodies.limit, gw.bodies.wait_s = BIG + SMALL, 0.2
        done = asyncio.Event()
        first = asyncio.create_task(_slow_upload(s, base, BIG, done))
        await _until(lambda: gw.bodies.held == BIG)
        second = asyncio.create_task(_post(s, base, pieces() if chunked else _body(BIG)))
        await asyncio.sleep(0.05)
        assert (await _post(s, base, _body(SMALL)))[0] == 200
        assert not second.done()   # which did not wait behind it
        status, answer = await second
        assert (status, answer["error"]["type"], answer["retry"]) == (503, "server_error", "1")
        assert gw.bodies.refused["body_memory"] == 1
        done.set()
        assert (await first)[0] == 200
        assert gw.bodies.held == 0

    _with_readers(scenario)


def test_only_so_many_wait_at_once(monkeypatch):
    monkeypatch.setattr(bodies, "MAX_WAITING", 1)

    async def scenario(s, base, gw, readers):
        gw.bodies.limit = BIG
        done = asyncio.Event()
        first = asyncio.create_task(_slow_upload(s, base, BIG, done))
        await _until(lambda: gw.bodies.held == BIG)
        second = asyncio.create_task(_post(s, base, _body(BIG)))
        await _until(lambda: len(gw.bodies._waiting) == 1)
        assert (await _post(s, base, _body(BIG)))[0] == 503   # at once
        done.set()
        assert [(await first)[0], (await second)[0]] == [200, 200]

    _with_readers(scenario)


def test_requests_a_replica_has_make_room_for_new_ones():
    """Ten long answers at once, with memory for two of their requests."""
    async def scenario(s, base, gw, readers):
        (replica,) = readers
        gw.bodies.limit, gw.bodies.wait_s = 2 * BIG, 2.0
        replica.hold.clear()
        sent = [asyncio.create_task(_post(s, base, _body(BIG))) for _ in range(10)]
        await _until(lambda: len(replica.got) == 10)
        assert gw.bodies.held <= 2 * BIG
        replica.hold.set()
        assert [status for status, _ in await asyncio.gather(*sent)] == [200] * 10
        assert {len(b) for b in replica.got} == {BIG}
        assert gw.bodies.held == 0

    _with_readers(scenario)


@pytest.mark.parametrize("dropped", [False, True])
def test_a_request_is_retried_while_its_body_is_held(dropped):
    async def scenario(s, base, gw, readers):
        failing, other = readers
        gw.inflight[other.url] = 1   # least-loaded picks the failing one first
        gw.bodies.limit = BIG + SMALL
        failing.hold.clear()
        first = asyncio.create_task(_post(s, base, _body(BIG)))
        await _until(lambda: len(failing.got) == 1)
        if dropped:
            gw.inflight[other.url] = 0
            gw.inflight[failing.url] = 5
            assert (await _post(s, base, _body(BIG)))[0] == 200   # needs its room
        failing.hold.set()
        status, answer = await first
        assert (status, answer["size"]) == ((503 if dropped else 200), BIG)
        assert len(other.got) == 1
        assert gw.bodies.held == 0

    _with_readers(scenario, 503, 200)


def test_a_body_about_to_be_sent_again_is_not_dropped():
    async def scenario():
        memory = BodyMemory()
        memory.limit, memory.wait_s = BIG, 0.01
        body = Body(memory)
        body.set(b"a" * BIG)
        assert b"".join([piece async for piece in body.outgoing()[1]]) == body.data
        body.hold()   # for a retry, which first connects to its replica
        again = body.outgoing()[1]
        with pytest.raises(BodyRefused):
            await memory._take(Body(memory), BIG)
        assert b"".join([piece async for piece in again]) == body.data
        await memory._take(Body(memory), BIG)
        assert body.dropped

    asyncio.run(scenario())


def test_a_client_that_hangs_up_gives_its_memory_back():
    async def scenario(s, base, gw, readers):
        upload = asyncio.create_task(_slow_upload(s, base, BIG, asyncio.Event()))
        await _until(lambda: gw.bodies.held == BIG)
        upload.cancel()
        await _until(lambda: gw.bodies.held == 0)

    _with_readers(scenario)


def test_a_rewritten_body_reaches_the_replica_whole_and_is_counted_as_it_goes_out():
    """The gateway asks a stream for its usage, and writes the text's accents as JSON
    escapes: the body grows."""
    async def scenario(s, base, gw, readers):
        (replica,) = readers
        body = json.dumps({"stream": True, "text": "é" * SMALL}, ensure_ascii=False).encode()
        replica.hold.clear()
        sent = asyncio.create_task(_post(s, base, body))
        await _until(lambda: len(replica.got) == 1)
        assert gw.bodies.held == len(replica.got[0]) > 2 * len(body)
        assert json.loads(replica.got[0])["stream_options"]["include_usage"] is True
        replica.hold.set()
        assert (await sent)[0] == 200
        assert gw.bodies.held == 0

    _with_readers(scenario)


def test_bodies_of_unknown_length_do_not_wait_for_each_other():
    """Twelve at once, with memory for eight: those let in must be able to finish."""
    async def scenario(s, base, gw, readers):
        gw.bodies.limit, gw.bodies.wait_s = 8 * BIG, 1.0
        body = _body(BIG)

        async def pieces():
            for at in range(0, BIG, 30_000):
                yield body[at:at + 30_000]
                await asyncio.sleep(0.01)   # all grow side by side

        started = asyncio.get_running_loop().time()
        got = await asyncio.gather(*(_post(s, base, pieces()) for _ in range(12)))
        statuses = [status for status, _ in got]
        assert statuses.count(200) >= 5
        assert set(statuses) == {200, 503}
        assert asyncio.get_running_loop().time() - started < 1.0
        assert gw.bodies.held == 0

    _with_readers(scenario)


def test_a_burst_of_bodies_of_unknown_length_is_let_in_as_it_can_finish():
    """More at once than there is memory for: the rest wait their turn at the start."""
    async def scenario(s, base, gw, readers):
        size = 100_000
        gw.bodies.limit = 256 * size
        body = _body(size)

        async def pieces():
            for at in range(0, size, 20_000):
                yield body[at:at + 20_000]
                await asyncio.sleep(0.05)   # all grow side by side

        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as many:
            async def one(i: int):
                await asyncio.sleep(i // 100 * 0.02)   # a listening socket's queue holds 128
                return await _post(many, base, pieces())

            got = await asyncio.gather(*(one(i) for i in range(400)))
        assert {status for status, _ in got} == {200}
        assert gw.bodies.held == 0

    _with_readers(scenario)


async def _counted(memory: BodyMemory, owner: str, size: int) -> Body:
    body = Body(memory, owner)
    async with asyncio.timeout(1):
        await memory._take(body, size)
    return body


async def _queued(memory: BodyMemory, owner: str, *sizes: int) -> list[Body]:
    """Bodies that wait for room."""
    bodies = [Body(memory, owner) for _ in sizes]
    for body, size in zip(bodies, sizes, strict=True):
        asyncio.create_task(memory._take(body, size))
    await asyncio.sleep(0)
    return bodies


def _shared(scenario, limit: int = 400) -> None:
    async def main():
        memory = BodyMemory()
        memory.limit = limit
        await scenario(memory)

    asyncio.run(main())


def test_one_owners_uploads_leave_memory_for_anothers():
    async def scenario(memory):
        first = [await _counted(memory, "a", 100) for _ in range(3)]
        (fourth,) = await _queued(memory, "a", 100)
        assert not fourth.counted   # three quarters are the most
        await _counted(memory, "b", 100)
        memory.sent(first[0])   # on its way no more
        await asyncio.sleep(0)
        assert fourth.counted and first[0].dropped

    _shared(scenario)


def test_a_body_that_grows_leaves_memory_for_anothers_too():
    async def scenario(memory):
        first = [await _counted(memory, "a", 100) for _ in range(2)]
        memory._grow(first[0], 200)   # 300 in all
        with pytest.raises(BodyRefused):
            memory._grow(first[0], 201)
        first[1].drop()
        memory._grow(first[0], 400)   # its owner's only one

    _shared(scenario)


def test_an_owner_alone_may_send_one_body_as_large_as_the_memory():
    async def scenario(memory):
        await _counted(memory, "a", 400)

    _shared(scenario)


def test_room_goes_to_the_owner_that_holds_and_waits_for_the_least():
    async def scenario(memory):
        held = [await _counted(memory, "a", 100) for _ in range(3)]
        await _counted(memory, "b", 100)
        busy = await _queued(memory, "a", 100, 100, 100)
        (other,) = await _queued(memory, "c", 100)   # the last to ask
        held[0].drop()
        assert other.counted
        assert not any(b.counted for b in busy)

    _shared(scenario)


def test_room_builds_up_for_a_large_body_whose_turn_it_is():
    """Smaller ones would fit all along: they wait behind it, new ones too."""
    async def scenario(memory):
        held = [await _counted(memory, "a", 60) for _ in range(5)]
        small = await _queued(memory, "a", *[60] * 6)
        (large,) = await _queued(memory, "b", 300)
        for body in held[:3]:
            body.drop()
            small += await _queued(memory, "a", 60)
            assert not large.counted
            assert not any(b.counted for b in small)
        held[3].drop()
        assert large.counted

    _shared(scenario)


def test_an_owner_holds_at_most_half_while_another_waits():
    async def scenario(memory):
        held = [await _counted(memory, "a", 100) for _ in range(3)]
        (large,) = await _queued(memory, "b", 390)   # needs nearly all of it
        (more,) = await _queued(memory, "a", 80)     # wants less, so it is its turn
        held[0].drop()
        assert not more.counted
        held[1].drop()
        assert more.counted   # 100 + 80
        assert not large.counted

    _shared(scenario)


def test_those_behind_a_body_that_gives_up_get_their_turn():
    async def scenario(memory):
        memory.wait_s = 0.05
        for owner, size in (("a", 90), ("a", 90), ("c", 50)):
            await _counted(memory, owner, size)
        (large,) = await _queued(memory, "b", 200)   # 170 are left
        memory.wait_s = 5.0
        more = await _queued(memory, "a", 90, 90)
        assert not any(b.counted for b in more)
        await asyncio.sleep(0.1)
        assert not large.counted
        assert [bool(b.counted) for b in more] == [True, False]

    _shared(scenario)


def test_one_owner_leaves_places_to_wait(monkeypatch):
    monkeypatch.setattr(bodies, "OWNER_WAITING", 2)
    monkeypatch.setattr(bodies, "MAX_WAITING", 3)

    async def scenario(memory):
        held = await _counted(memory, "a", 400)
        await _queued(memory, "a", 100, 100)
        with pytest.raises(BodyRefused):
            await memory._take(Body(memory, "a"), 100)
        (other,) = await _queued(memory, "b", 100)
        with pytest.raises(BodyRefused):
            await memory._take(Body(memory, "c"), 100)
        held.drop()
        assert other.counted

    _shared(scenario)


@pytest.mark.parametrize("owner", ["ik_1", "address 127.0.0.1"])
def test_memory_is_shared_by_key_or_by_address_without_keys(owner):
    async def scenario(s, base, gw, readers):
        gw.auth.legacy_keys.clear()
        gw.auth.auth_required = owner == "ik_1"
        done = asyncio.Event()
        sent = asyncio.create_task(_slow_upload(s, base, BIG, done))
        await _until(lambda: gw.bodies.held == BIG)
        assert dict(gw.bodies._owned) == {owner: BIG}
        done.set()
        assert (await sent)[0] == 200
        assert not gw.bodies._owned

    _with_readers(scenario, key_set={"keys": [{"key_id": "ik_1", "sha256": key_digest("k")}]})


class Prefiller(Reader):
    """A fake prefill server: it answers with transfer parameters."""

    PARAMS = {"remote_host": "h", "remote_block_ids": [1]}

    async def _chat(self, request: web.Request) -> web.Response:
        await super()._chat(request)
        return web.json_response({"kv_transfer_params": self.PARAMS})


def _with_a_prefiller(scenario, *statuses: int) -> None:
    """Run `scenario(s, base, gw, prefiller, readers)` with a prefill server."""
    async def main():
        prefiller = Prefiller()
        await prefiller.server.start_server()

        async def run(s, base, gw, readers):
            gw.prefill.fleet.retarget([prefiller.url])
            try:
                async with asyncio.timeout(15):
                    await scenario(s, base, gw, prefiller, readers)
            finally:
                prefiller.hold.set()

        try:
            await _reading(run, *statuses, prefill_targets=["http://127.0.0.1:9"])
        finally:
            await prefiller.server.close()

    asyncio.run(main())


def test_a_prefilled_requests_body_makes_room_too():
    """Twelve long answers at once behind a prefill server, with memory for three
    requests: each copy sent, the decode server's included, can make room."""
    async def scenario(s, base, gw, prefiller, readers):
        (decode,) = readers
        gw.bodies.limit, gw.bodies.wait_s = 6 * BIG, 3.0
        decode.hold.clear()
        sent = [asyncio.create_task(_post(s, base, _body(BIG, max_tokens=9)))
                for _ in range(12)]
        await _until(lambda: len(decode.got) == 12)
        decode.hold.set()
        assert {status for status, _ in await asyncio.gather(*sent)} == {200}
        assert gw.bodies.held == 0
        for body in map(json.loads, decode.got):
            assert (body.pop("kv_transfer_params"), body["max_tokens"]) == (prefiller.PARAMS, 9)
        prefilled = [json.loads(b) for b in prefiller.got]
        assert {b["max_tokens"] for b in prefilled} == {1}
        assert {b["text"] for b in prefilled} == {body["text"]}

    _with_a_prefiller(scenario, 200)


def test_a_body_that_is_sent_again_makes_no_room_before_it_is():
    """A retry is prefilled again first; another request asks for its room meanwhile."""
    async def scenario(s, base, gw, prefiller, readers):
        failing, other = readers
        gw.inflight[other.url] = 1   # least-loaded picks the failing one first
        gw.bodies.limit, gw.bodies.wait_s = 2 * BIG + SMALL, 0.2
        failing.hold.clear()
        first = asyncio.create_task(_post(s, base, _body(BIG)))
        await _until(lambda: len(failing.got) == 1)
        prefiller.hold.clear()
        failing.hold.set()
        await _until(lambda: len(prefiller.got) == 2)
        assert (await _post(s, base, _body(2 * BIG)))[0] == 503
        prefiller.hold.set()
        assert (await first)[0] == 200
        assert json.loads(other.got[0])["text"] == json.loads(_body(BIG))["text"]

    _with_a_prefiller(scenario, 503, 200)


def test_big_bodies_are_parsed_and_checked_one_at_a_time(monkeypatch):
    steps = []
    parse, look = app.parse_json, app.refused_part

    def parsed(body, **kw):
        steps.append("parse")
        return parse(body, **kw)

    def looked(req, **kw):
        time.sleep(0.05)   # in the check thread: the event loop runs on
        steps.append("check")
        return look(req, **kw)

    monkeypatch.setattr(app, "_THREAD_BODY", 1000)
    monkeypatch.setattr(app, "parse_json", parsed)
    monkeypatch.setattr(app, "refused_part", looked)

    async def scenario(s, base, gw, readers):
        got = await asyncio.gather(*(_post(s, base, _body(5000)) for _ in range(3)))
        assert [status for status, _ in got] == [200] * 3
        assert steps == ["parse", "check"] * 3

    _with_readers(scenario)


def test_a_request_there_is_no_memory_for_spends_none_of_its_keys_rate_limit():
    limited = {"set_hash": "h", "keys": [
        {"key_id": "ik_1", "sha256": key_digest("k1"), "rpm_limit": 1}]}

    async def scenario(s, base, gw, readers):
        gw.bodies.limit, gw.bodies.wait_s = BIG - 1, 0.05
        k1 = {"Authorization": "Bearer k1"}
        assert (await _post(s, base, _body(BIG), k1))[0] == 503
        assert (await _post(s, base, _body(100), k1))[0] == 200

    _with_readers(scenario, key_set=limited)


def test_the_small_models_requests_keep_their_body_for_the_large_one():
    async def scenario(s, base, gw, readers):
        small, large = readers
        gw.bodies.limit = 2 * BIG
        gw.small.retarget([small.url])
        gw.small.healthy[small.url] = True
        gw.retarget([large.url])
        gw.healthy[large.url] = True
        small.hold.clear()
        first = asyncio.create_task(_post(s, base, _body(BIG)))
        await _until(lambda: len(small.got) == 1)
        gw.bodies.limit, gw.bodies.wait_s = BIG, 0.05
        assert (await _post(s, base, _body(BIG)))[0] == 503   # it makes no room
        small.hold.set()
        assert (await first)[0] == 200   # escalated: the small one answered 500
        assert [len(large.got[0]), len(large.got)] == [BIG, 1]

    _with_readers(scenario, 500, 200, small_targets=["http://127.0.0.1:9"],
                  small_max_bytes=2 * BIG)


# --------------------------------------------------------------------- the reports -- #


def test_health_and_metrics_report_the_bodies():
    async def scenario(s, base, gw, fleet):
        gw.bodies.refused["body_memory"] = 3
        assert (await _health(s, base))["bodies"] == {
            "held_bytes": 0, "max_bytes": 100 * 1024**2,
            "refused": {"body_size": 0, "body_timeout": 0, "body_memory": 3}}
        async with s.get(f"{base}/metrics", headers=ADMIN) as r:
            text = await r.text()
        assert 'panofabric_gateway_rejected_total{reason="body_memory"} 3' in text
        assert "panofabric_gateway_body_bytes 0" in text

    _run(scenario, lambda: [Backend("b")], body_memory=100 * 1024**2)


def test_the_memory_is_set_by_flag_or_environment(capsys):
    argv = ["--targets", "http://127.0.0.1:1"]
    assert launch_from(argv, {}).gateway.bodies.limit == bodies.BODY_MEMORY
    assert launch_from([*argv, "--body-memory-mb", "64"], {}).gateway.bodies.limit == 64 * 1024**2
    env = {"PANOFABRIC_GATEWAY_BODY_MEMORY_MB": "1000"}
    assert launch_from(argv, env).gateway.bodies.limit == 1000 * 1024**2
    with pytest.raises(SystemExit):   # the largest body would never fit
        launch_from(argv, {"PANOFABRIC_GATEWAY_BODY_MEMORY_MB": "63"})
    assert "PANOFABRIC_GATEWAY_BODY_MEMORY_MB must be a whole number, 64 or more" \
        in capsys.readouterr().err
