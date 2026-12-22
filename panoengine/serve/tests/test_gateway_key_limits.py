# Copyright (c) Panocular AI.
#
# How keys share an endpoint: a key's limits on requests in progress and on tokens a
# minute (gateway/keys.py), and what one key may take of a full endpoint without any
# (Gateway._over_share; its memory for large bodies: bodies.py).

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, suppress
import time

import aiohttp
import pytest

from panoengine.serve.gateway import Gateway, key_digest, parse_key_set
from panoengine.serve.gateway.answers import AnswerCheck
from panoengine.serve.gateway.app import SHARING_S, _relay_body
from panoengine.serve.gateway.keys import KeyTokenLimiter, answer_text, prompt_text
from panoengine.serve.metering import Counts
from panoengine.serve.tests.test_gateway import ADMIN, _chat, _run, _usage
from panoengine.serve.tests.test_gateway_body_limits import _body, _post, _with_readers
from panoengine.serve.tests.test_gateway_routing import Backend, Clock, _until
from panoengine.serve.tests.test_gateway_routing import _run as _run_fleet


def _keys(**limits: dict) -> dict:
    """A key set of one key per name, its raw key the name, with the fields given."""
    return {"set_hash": "h", "keys": [
        {"key_id": f"ik_{raw}", "sha256": key_digest(raw), "expires_at": None, **fields}
        for raw, fields in limits.items()]}


def _auth(raw: str) -> dict:
    return {"Authorization": f"Bearer {raw}"}


async def _stream(s, base: str, raw: str) -> tuple[int, dict, str]:
    """(status, headers, body) of a streamed completion, read to its end."""
    async with s.post(f"{base}/v1/completions", json={}, headers=_auth(raw)) as r:
        return r.status, dict(r.headers), await r.text()


# ---------------------------------------------------------------- the pushed fields -- #


@pytest.mark.parametrize("field", ["inflight_limit", "tpm_limit"])
@pytest.mark.parametrize("value", [0, -1, 1.5, "60", True])
def test_a_key_set_with_a_bad_limit_is_refused(field, value):
    with pytest.raises(ValueError, match=field):
        parse_key_set(_keys(a={field: value}))


def test_a_key_without_the_limits_has_none():
    _, keys = parse_key_set(_keys(a={}, b={"inflight_limit": None, "tpm_limit": None},
                                  c={"inflight_limit": 3, "tpm_limit": 1000}))
    assert [(keys[key_digest(k)].inflight_limit, keys[key_digest(k)].tpm_limit)
            for k in "abc"] == [(None, None), (None, None), (3, 1000)]


# --------------------------------------------------------------------- in progress -- #


def test_a_key_at_its_requests_in_progress_gets_429_until_one_ends():
    async def scenario(s, base, gw, fleet):
        (b,) = fleet
        b.hold.clear()
        held = [asyncio.create_task(_stream(s, base, "a")) for _ in range(2)]
        await _until(lambda: b.seen == 2)
        async with s.post(f"{base}/v1/completions", json={}, headers=_auth("a")) as r:
            assert (r.status, r.headers["Retry-After"]) == (429, "1")
            error = (await r.json())["error"]
        assert error["type"] == "rate_limit_error"
        assert "at most 2 of its requests in progress" in error["message"]
        other = asyncio.create_task(_stream(s, base, "b"))   # another key's own count
        await _until(lambda: b.seen == 3)
        held.pop().cancel()   # a client that hangs up ends its request
        await _until(lambda: gw.key_inflight["ik_a"] == 1)
        held.append(asyncio.create_task(_stream(s, base, "a")))
        await _until(lambda: b.seen == 4)
        b.hold.set()
        assert {r[0] for r in await asyncio.gather(*held, other)} == {200}
        assert not gw.key_inflight
        # The refused one spent none of the key's two requests a minute left.
        assert (await _stream(s, base, "a"))[0] == 200
        assert gw.num_key_inflight == 1

    _run_fleet(scenario, lambda: [Backend("m")],
               key_set=_keys(a={"inflight_limit": 2, "rpm_limit": 4}, b={}))


# -------------------------------------------------------------------------- tokens -- #


def test_tokens_refill_with_time_and_may_be_overdrawn():
    clock = Clock()
    limiter = KeyTokenLimiter(clock)
    assert limiter.wait("a", 600, used=0) == 0.0
    assert limiter.wait("a", 600, used=599) == 0.0        # one left
    assert limiter.wait("a", 600, used=699) == pytest.approx(10.0)   # 99 over, 10 a second
    clock.now += 9.0
    assert limiter.wait("a", 600, used=699) == pytest.approx(1.0)
    clock.now += 1.0
    assert limiter.wait("a", 600, used=699) == 0.0
    clock.now += 3600.0   # never more than a minute's worth
    assert limiter.wait("a", 600, used=699) == 0.0
    assert limiter.wait("a", 600, used=1299) > 0


def test_a_changed_token_limit_starts_a_full_bucket():
    limiter = KeyTokenLimiter(Clock())
    assert limiter.wait("a", 60, used=0) == 0.0
    assert limiter.wait("a", 60, used=500) > 0
    assert limiter.wait("a", 120, used=500) == 0.0
    # What it used while it had no limit does not count once it has one again.
    assert limiter.wait("a", None, used=500) == 0.0
    assert limiter.wait("a", 120, used=9000) == 0.0


def test_a_key_that_used_its_tokens_gets_429_until_they_refill():
    """The fake replica's answers, streamed or not, use 10 tokens each."""
    clock = Clock()

    async def scenario(s, base, gw, seen):
        assert (await _chat(s, base, "a"))[0] == 200
        assert (await _chat(s, base, "a", stream=True))[0] == 200   # 5 left: may overdraw
        async with s.post(f"{base}/v1/chat/completions", json={}, headers=_auth("a")) as r:
            assert r.status == 429
            assert r.headers["Retry-After"] == "24"   # 5 over, one needed, 15 a minute
            assert (await r.json())["error"] == {
                "message": "This key may use 15 tokens a minute here and has none left; "
                           "retry in 24 s.", "type": "rate_limit_error"}
        async with s.get(f"{base}/v1/models", headers=_auth("a")) as r:
            assert r.status == 200   # it uses none
        assert (await _chat(s, base, "b"))[0] == 200
        assert len(seen) == 3
        row = (await _usage(s, base))[("ik_a", "served")]
        assert (row["errors"], row["input_tokens"] + row["output_tokens"]) == (1, 20)
        clock.now += 24.0
        assert (await _chat(s, base, "a"))[0] == 200

    _run(scenario, key_set=_keys(a={"tpm_limit": 15}, b={}), clock=clock)


def test_the_text_of_a_request_leaves_its_inline_media_out():
    assert prompt_text({"messages": [{"role": "user", "content": "x" * 400}]}) == 404
    image = {"image_url": {"url": "data:image/png;base64," + "A" * 10_000}}
    source = {"type": "base64", "data": "A" * 10_000}
    assert prompt_text([image, source]) == len("base64")
    assert prompt_text({"prompt": [1, 2, 3]}) == 12   # token ids: three tokens
    assert prompt_text("\u00e9\ud800") == 5


@pytest.mark.parametrize(("event", "text"), [
    (b'data: {"choices":[{"delta":{"content":"four"}}]}\n\n', 4),
    (b'data: {"type":"response.output_text.delta","delta":"a \\"b\\""}\n\n', 7),
    (b'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"hey"}}\n\n',
     3),
    (b"data: [DONE]\n\n", 0),
])
def test_the_text_of_a_streams_events(event, text):
    assert answer_text(event) == text


@pytest.mark.parametrize("answer", ["stream", "whole"])
def test_the_limit_counts_an_estimate_for_an_answer_without_its_usage(answer):
    """The client leaves a stream after its first event, or while it waits for a whole
    answer."""
    async def scenario(s, base, gw, fleet):
        (b,) = fleet
        b.hold.clear()
        path = "/v1/completions" if answer == "stream" else "/v1/chat/completions"
        with suppress(TimeoutError):
            async with s.post(f"{base}{path}", json={"prompt": "x" * 400}, headers=_auth("a"),
                              timeout=aiohttp.ClientTimeout(total=0.2)) as r:
                await r.read()
        await _until(lambda: not gw.key_inflight)
        async with s.post(f"{base}/v1/completions", json={}, headers=_auth("a")) as r:
            assert r.status == 429   # 100 tokens, of 50 a minute
            assert r.headers["Retry-After"] == "62"   # one more than what it is over
        row = (await _usage(s, base))[("ik_a", "m")]
        assert (row["input_tokens"], row["output_tokens"], row["incomplete"]) == (0, 0, 1)

    _run_fleet(scenario, lambda: [Backend("m")], key_set=_keys(a={"tpm_limit": 50}),
               clock=Clock())
@pytest.mark.parametrize(("check", "sent"), [
    (AnswerCheck("/v1/chat/completions", frozenset()), 8),
    (None, 0),   # an embedding's numbers are no text
])
def test_a_whole_answer_cut_off_reports_the_text_it_sent(check, sent):
    async def chunks():
        yield b'{"a":"bc'
        raise ConnectionResetError

    class Client:
        async def write(self, chunk):
            pass

    told = []
    with pytest.raises(ConnectionResetError):
        asyncio.run(_relay_body(chunks(), Client(), Counts(), content_type="application/json",
                                usage=None, check=check, unreported=told.append))
    assert told == [sent]


# --------------------------------------------------------------------- fair shares -- #


def _asked(gw: Gateway, *keys: str) -> None:
    """The keys asked for an answer just now."""
    for key in keys:
        gw._asks(key)


def test_a_busy_key_leaves_room_for_another_key():
    """Every request held open: nothing frees a slot while the other key asks."""
    async def scenario(s, base, gw, fleet):
        b, c = fleet
        assert (await _stream(s, base, "b"))[0] == 200   # so there are two to share
        b.seen = c.seen = 0
        for backend in fleet:
            backend.hold.clear()
        busy = [asyncio.create_task(_stream(s, base, "a")) for _ in range(100)]
        await _until(lambda: sum(t.done() for t in busy) == 100 - 14)
        await _until(lambda: b.seen + c.seen == 14)   # of 16 slots
        refused = [t.result() for t in busy if t.done()]
        assert {status for status, _, _ in refused} == {429}
        assert {headers["Retry-After"] for _, headers, _ in refused} == {"1"}
        assert all('"rate_limit_error"' in body for _, _, body in refused)
        started = time.monotonic()
        async with s.post(f"{base}/v1/completions", json={}, headers=_auth("b")) as r:
            assert r.status == 200
            assert await r.content.readuntil(b"\n\n") == b"data: 1\n\n"
        assert time.monotonic() - started < 1.0
        assert gw.num_over_share == 86
        for backend in fleet:
            backend.hold.set()
        assert sum(r[0] == 200 for r in await asyncio.gather(*busy)) == 14

    _run_fleet(scenario, lambda: [Backend("x"), Backend("y")], max_inflight=8,
               key_set=_keys(a={}, b={}))


def test_a_burst_from_another_key_gets_the_slots_kept_for_it():
    """More at once than its share: what counts is the slots it holds, not what it asks."""
    async def scenario(s, base, gw, fleet):
        (backend,) = fleet
        _asked(gw, "ik_b")
        backend.hold.clear()
        busy = [asyncio.create_task(_stream(s, base, "a")) for _ in range(14)]
        await _until(lambda: backend.seen == 14)
        burst = [asyncio.create_task(_stream(s, base, "b")) for _ in range(30)]
        await _until(lambda: sum(t.done() for t in burst) == 28)
        await _until(lambda: backend.seen == 16)
        backend.hold.set()
        await asyncio.gather(*busy, *burst)
        assert not gw.key_slots and not gw.key_inflight

    _run_fleet(scenario, lambda: [Backend("m")], max_inflight=16,
               key_set=_keys(a={}, b={}))


@asynccontextmanager
async def _busy(s, base: str, send, *, workers: int):
    """`send()` over and over, that many at once, retried at once whatever the answer:
    yields the statuses it got so far."""
    stop, got = asyncio.Event(), set()

    async def work():
        while not stop.is_set():
            got.add(await send())

    running = [asyncio.create_task(work()) for _ in range(workers)]
    try:
        yield got
    finally:
        stop.set()
        await asyncio.gather(*running)


def test_another_keys_requests_start_at_once_while_one_key_is_busy():
    async def scenario(s, base, gw, seen):
        async def send():
            return (await _chat(s, base, "a", stream=True, slow=True))[0]

        assert (await _chat(s, base, "b"))[0] == 200
        async with _busy(s, base, send, workers=30) as got:
            await _until(lambda: 429 in got)
            took = []
            for _ in range(20):
                started = time.monotonic()
                assert (await _chat(s, base, "b"))[0] == 200   # at the first try
                took.append(time.monotonic() - started)
            assert sorted(took)[10] < 0.5
        assert got == {200, 429}   # and the busy key is served too

    _run(scenario, key_set=_keys(a={}, b={}), max_inflight=8)


def test_another_keys_large_requests_get_through_while_one_key_sends_many():
    """Memory for the bodies of four of the busy key's requests, or one of the other's."""
    async def scenario(s, base, gw, readers):
        size = 100_000
        gw.bodies.limit, gw.bodies.wait_s = 4 * size, 2.0

        async def slowly():
            for _ in range(10):
                yield b" " * (size // 10 - 1) + b"1"
                await asyncio.sleep(0.01)

        async def send():
            return (await _post(s, base, slowly(), {**_auth("a"), "Content-Length": str(size)}))[0]

        async with _busy(s, base, send, workers=30):
            await _until(lambda: gw.bodies.held > 2 * size)
            for _ in range(3):
                assert (await _post(s, base, _body(4 * size), _auth("b")))[0] == 200

    _with_readers(scenario, key_set=_keys(a={}, b={}))


def test_slots_that_free_up_go_to_the_key_below_its_share():
    async def scenario(s, base, gw, fleet):
        (backend,) = fleet
        _asked(gw, "ik_b", "ik_c")
        backend.hold.clear()
        a = [asyncio.create_task(_stream(s, base, "a")) for _ in range(14)]
        await _until(lambda: backend.seen == 14)
        b: list[asyncio.Task] = []
        for _ in range(5):   # its share: 16 slots over the two keys and one to come
            b.append(asyncio.create_task(_stream(s, base, "b")))
            await _until(lambda: backend.seen == 14 + len(b))
            a.pop().cancel()   # one of the busy key's ends, and it asks again
            await _until(lambda: gw.key_inflight["ik_a"] == len(a))
            assert (await _stream(s, base, "a"))[0] == 429
        assert (await _stream(s, base, "b"))[0] == 429   # the last two are a third key's
        c = asyncio.create_task(_stream(s, base, "c"))
        await _until(lambda: backend.seen == 14 + len(b) + 1)
        b.append(c)
        backend.hold.set()
        assert {r[0] for r in await asyncio.gather(*a, *b)} == {200}

    _run_fleet(scenario, lambda: [Backend("m")], max_inflight=16,
               key_set=_keys(a={}, b={}, c={}))


@pytest.mark.parametrize("cap", [1, 2, 4, 16])
def test_a_key_that_is_alone_in_asking_has_every_slot(cap):
    """Other keys that only read the model list, or asked long ago, take none from it."""
    clock = Clock()

    async def scenario(s, base, gw, fleet):
        (backend,) = fleet
        assert (await _stream(s, base, "b"))[0] == 200
        clock.now += SHARING_S + 1
        async with s.get(f"{base}/v1/models", headers=_auth("c")) as r:
            assert r.status == 200
        backend.seen = 0
        backend.hold.clear()
        a = [asyncio.create_task(_stream(s, base, "a")) for _ in range(cap)]
        await _until(lambda: backend.seen == cap)
        assert (await _stream(s, base, "a"))[0] == 429   # full, for whoever asks
        assert gw.num_over_share == 0
        backend.hold.set()
        assert {r[0] for r in await asyncio.gather(*a)} == {200}

    _run_fleet(scenario, lambda: [Backend("m")], max_inflight=cap, clock=clock,
               key_set=_keys(a={}, b={}, c={}))


@pytest.mark.parametrize(("slots", "used", "mine", "others", "asked", "over"), [
    (16, 13, 13, 0, 2, False),   # three slots are free
    (16, 14, 14, 0, 2, True),    # the last two are another key's
    (16, 14, 0, 1, 2, False),    # which holds less than its share
    (16, 15, 7, 1, 2, False),    # of a half: no third key asks
    (16, 15, 8, 1, 2, True),
    (16, 15, 4, 1, 3, False),    # of a third
    (16, 15, 5, 1, 3, True),
    (2, 1, 1, 0, 2, True),       # the smallest endpoint that can keep a slot
    (2, 1, 0, 1, 2, False),
    (1, 0, 0, 0, 2, False),      # one slot: whoever comes first
    (16, 15, 15, 0, 1, False),   # nobody to share with
])
def test_the_last_slots_go_to_keys_below_their_share(slots, used, mine, others, asked, over):
    gw = Gateway(["http://127.0.0.1:1"], max_inflight=slots)
    (target,) = gw.targets
    gw.inflight[target] = used
    gw.key_slots.update({"ik_a": mine} if mine else {})
    gw.key_slots.update({"ik_b": used - mine} if others else {})
    _asked(gw, *["ik_a", "ik_b", "ik_c"][:asked])
    assert gw._over_share("ik_a", slots) is over


def test_without_an_inflight_cap_nothing_is_shared_out():
    gw = Gateway(["http://127.0.0.1:1"])
    _asked(gw, "ik_a", "ik_b")
    gw.key_slots["ik_a"] = 10_000
    assert not gw._over_share("ik_a", 0)




# --------------------------------------------------------------------- the reports -- #


def test_health_and_metrics_count_what_the_limits_refused():
    async def scenario(s, base, gw, seen):
        gw.num_key_inflight, gw.num_key_tokens, gw.num_over_share = 1, 2, 3
        async with s.get(f"{base}/gateway/health", headers=ADMIN) as r:
            report = await r.json()
        assert (report["key_inflight_limited"], report["key_tokens_limited"],
                report["over_share"]) == (1, 2, 3)
        async with s.get(f"{base}/metrics", headers=ADMIN) as r:
            text = await r.text()
        for reason, n in (("key_inflight", 1), ("key_tokens", 2), ("over_share", 3)):
            assert f'panofabric_gateway_rejected_total{{reason="{reason}"}} {n}\n' in text

    _run(scenario)
