# Copyright (c) Panocular AI.
#
# Prefix-aware routing: requests that share a prompt prefix go to the same replica
# (so its prefix cache hits) while its load allows. The key's extraction and the
# pick rule are pure; the rest runs against fake backends over real sockets (the
# harness of test_gateway_routing.py).

from __future__ import annotations

import asyncio
import base64
import contextlib
import json

import aiohttp
import pytest

from panoengine.serve.gateway import Gateway
from panoengine.serve.gateway import fleet as fleet_module
from panoengine.serve.gateway.cli import launch_from
from panoengine.serve.gateway.fleet import PREFIX_SLACK
from panoengine.serve.gateway.prefix import PREFIX_CHARS, prefix_key
from panoengine.serve.tests.test_gateway_routing import (
    ADMIN,
    KEY,
    Backend,
    _health,
    _run,
    _until,
)

CHAT = "/v1/chat/completions"
MESSAGES = "/v1/messages"
RESPONSES = "/v1/responses"
# The routes keyed by a conversation's opening.
CONVERSATIONS = [CHAT, MESSAGES, RESPONSES]
SYSTEM = "You are a careful assistant. " * 10


def _turns(turns: tuple[str | list, ...]) -> list[dict]:
    return [{"role": ("user", "assistant")[i % 2], "content": t} for i, t in enumerate(turns)]


def _messages(*turns: str | list, system: str | list = SYSTEM) -> list[dict]:
    """A conversation: the system prompt, then user and assistant turns in order."""
    return [{"role": "system", "content": system}, *_turns(turns)]


def _body(path: str, *turns: str | list, system: str | list = SYSTEM) -> dict:
    """A conversation as a request to `path` carries it: chat's system message,
    the Messages API's top-level `system`, the Responses API's `instructions`."""
    if path == CHAT:
        return {"messages": _messages(*turns, system=system)}
    if path == MESSAGES:
        return {"system": system, "messages": _turns(turns)}
    return {"instructions": system, "input": _turns(turns)}


def _key(body: dict, path: str = CHAT, chars: int = PREFIX_CHARS) -> str | None:
    return prefix_key(path, body, chars=chars)


# --------------------------------------------------------------- the key -- #


@pytest.mark.parametrize("path", CONVERSATIONS)
def test_later_turns_of_a_conversation_share_its_key(path):
    first = _key(_body(path, "What is a cat?"), path)
    later = _key({**_body(path, "What is a cat?", "A small mammal.", "And a dog?"),
                  "stream": True, "temperature": 0.2}, path)
    assert first is not None and first == later


@pytest.mark.parametrize("path", CONVERSATIONS)
def test_conversations_that_share_a_long_system_prompt_differ_by_their_first_question(path):
    """The cut is per message: a system prompt longer than it still leaves the
    first user message in the key."""
    long_system = "x" * (3 * PREFIX_CHARS)
    one = _key(_body(path, "What is a cat?", system=long_system), path)
    two = _key(_body(path, "What is a dog?", system=long_system), path)
    assert one != two


@pytest.mark.parametrize("path", CONVERSATIONS)
def test_another_system_prompt_makes_another_key(path):
    one = _key(_body(path, "What is a cat?"), path)
    assert one != _key(_body(path, "What is a cat?", system="Answer in French."), path)


@pytest.mark.parametrize("path", CONVERSATIONS)
def test_each_message_counts_by_its_head_and_its_tail(path):
    head, tail = "same opening " * 10, " same ending!" * 10   # 130 characters each
    one = _key(_body(path, head + "X" * 50 + tail), path, chars=len(head))
    two = _key(_body(path, head + "Y" * 50 + tail), path, chars=len(head))
    assert one == two   # only the middle differs
    assert _key(_body(path, "a"), path) != _key(_body(path, "b"), path)


@pytest.mark.parametrize("path", CONVERSATIONS)
def test_a_first_message_that_opens_with_a_long_shared_template_is_keyed_by_its_end(path):
    """A shared template or retrieved context longer than the cut, then the
    question: conversations differ, and each one keeps its key over its turns."""
    template = "Context: the store opens at nine. " * 200
    cats = _key(_body(path, template + "Q: what is a cat?"), path)
    dogs = _key(_body(path, template + "Q: what is a dog?"), path)
    cats_later = _key(_body(path, template + "Q: what is a cat?", "A pet.", "More?"), path)
    assert cats != dogs
    assert cats == cats_later


def _image(path: str, data: str) -> list[dict]:
    """A content list holding one image, as `path` takes it."""
    if path == CHAT:
        return [{"type": "image_url", "image_url": {"url": data}}]
    if path == MESSAGES:
        return [{"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                             "data": data}}]
    return [{"type": "input_image", "image_url": f"data:image/png;base64,{data}"}]


@pytest.mark.parametrize("path", CONVERSATIONS)
def test_a_messages_images_are_part_of_its_key(path):
    one, other = _image(path, "A" * 9000), _image(path, "B" * 9000)
    assert _key(_body(path, one), path) != _key(_body(path, other), path)
    assert _key(_body(path, one), path) == _key(_body(path, one, "A cat.", "Sure?"), path)
    described = [{"type": "text", "text": "Describe this."}, *one]
    assert _key(_body(path, described), path) != _key(_body(path, one), path)


def test_a_messages_image_by_url_is_part_of_its_key():
    def image(url: str) -> list[dict]:
        return [{"type": "image", "source": {"type": "url", "url": url}}]

    one = _key(_body(MESSAGES, image("https://example.com/a.png")), MESSAGES)
    assert one != _key(_body(MESSAGES, image("https://example.com/b.png")), MESSAGES)


def test_a_messages_system_and_blocks_count_by_their_text_only():
    """Clients move `cache_control` to the newest blocks every turn: it must not
    move the conversation."""
    def blocks(text: str, *, cached: bool) -> list[dict]:
        return [{"type": "text", "text": text,
                 **({"cache_control": {"type": "ephemeral"}} if cached else {})}]

    first = _key(_body(MESSAGES, blocks("What is a cat?", cached=True),
                       system=blocks(SYSTEM, cached=True)), MESSAGES)
    later = _key(_body(MESSAGES, blocks("What is a cat?", cached=False), "A pet.",
                       blocks("More?", cached=True), system=blocks(SYSTEM, cached=True)),
                 MESSAGES)
    assert first is not None and first == later


def test_a_responses_string_input_shares_the_key_of_the_turns_that_resend_it():
    first = _key({"instructions": SYSTEM, "input": "What is a cat?"}, RESPONSES)
    later = _key({"instructions": SYSTEM, "input": [
        {"type": "message", "role": "user",
         "content": [{"type": "input_text", "text": "What is a cat?"}]},
        {"type": "message", "role": "assistant",
         "content": [{"type": "output_text", "text": "A pet."}]},
        {"type": "message", "role": "user", "content": "More?"}]}, RESPONSES)
    assert first is not None and first == later


@pytest.mark.parametrize(("path", "body"), [
    (MESSAGES, {"messages": [{"role": "user", "content": "What is a cat?"}]}),
    (RESPONSES, {"input": "What is a cat?"}),
])
def test_a_conversation_without_a_system_prompt_has_a_key(path, body):
    assert _key(body, path) is not None


def _opening_with_context(prompt: str) -> list[dict]:
    """A conversation that opens with the same context message as every other one
    (project instructions, the environment); its request is the second user item."""
    return [{"role": "user", "content": "<context>Run make check. cwd: /repo</context>"},
            {"role": "user", "content": prompt}]


@pytest.mark.parametrize("path", [CHAT, RESPONSES])
def test_a_prompt_cache_key_per_conversation_separates_conversations_that_open_alike(path):
    field = "messages" if path == CHAT else "input"

    def key(prompt: str, cache_key: str) -> str | None:
        return _key({field: _opening_with_context(prompt), "prompt_cache_key": cache_key}, path)

    assert key("Fix foo.", "session-1") != key("Add tests.", "session-2")
    assert key("Fix foo.", "session-1") == key("Fix foo. Then?", "session-1")
    # without one, conversations that open alike share a key
    assert _key({field: _opening_with_context("Fix foo.")}, path) == _key(
        {field: _opening_with_context("Add tests.")}, path)


@pytest.mark.parametrize("path", [CHAT, RESPONSES])
def test_conversations_that_open_differently_keep_their_own_keys_under_one_prompt_cache_key(
        path):
    """One value for a whole user or app, not one per conversation."""
    def key(question: str) -> str | None:
        return _key({**_body(path, question), "prompt_cache_key": "user-42"}, path)

    assert key("Summarise report A.") != key("Translate letter B.")
    assert key("Summarise report A.") == _key(
        {**_body(path, "Summarise report A.", "Done.", "Shorter?"), "prompt_cache_key": "user-42"},
        path)


def test_a_prompt_cache_key_alone_keys_a_body_with_no_opening():
    alone = _key({"input": [], "prompt_cache_key": "s"}, RESPONSES)
    assert alone is not None and alone == _key({"prompt_cache_key": "s"})
    assert alone != _key({"input": [], "prompt_cache_key": "t"}, RESPONSES)


def test_a_prompt_cache_key_makes_a_key_of_its_own_and_of_bounded_length():
    body = {"messages": [{"role": "user", "content": "Hi"}]}
    short = _key({**body, "prompt_cache_key": "s"})
    long = _key({**body, "prompt_cache_key": "s" * 1_000_000})
    assert short is not None and long is not None and len(short) == len(long) < 100
    assert short != _key(body)


def test_a_messages_request_is_keyed_by_its_content_even_with_a_prompt_cache_key():
    body = _body(MESSAGES, "What is a cat?")
    assert _key({**body, "prompt_cache_key": "s"}, MESSAGES) == _key(body, MESSAGES)


def test_a_lone_surrogate_in_a_message_still_makes_a_key():
    body = json.loads(b'{"messages": [{"role": "user", "content": "\\ud800"}]}')
    assert prefix_key(CHAT, body, chars=PREFIX_CHARS) is not None


@pytest.mark.parametrize("prompt", ["Once upon a time", ["Once upon a time"]])
def test_a_completions_key_is_its_prompts_head(prompt):
    key = _key({"prompt": prompt}, path="/v1/completions", chars=9)
    assert key is not None
    assert key == _key({"prompt": "Once upon another"}, path="/v1/completions", chars=9)


@pytest.mark.parametrize(("path", "body"), [
    ("/v1/embeddings", {"input": "x"}),
    (CHAT, {"model": "m"}),
    (CHAT, None),
    (CHAT, [1, 2]),
    (CHAT, {"messages": "hi"}),
    (CHAT, {"messages": ["hi"]}),
    (CHAT, {"messages": []}),
    ("/v1/completions", {"prompt": ["a", "b"]}),
    ("/v1/completions", {"prompt": [1, 2, 3]}),
    ("/v1/completions", {"prompt": ""}),
    (MESSAGES, {"system": "s"}),
    (MESSAGES, {"system": "s", "messages": []}),
    (MESSAGES, {"messages": "hi"}),
    (MESSAGES, {"messages": [None]}),
    (RESPONSES, {"instructions": "s"}),
    (RESPONSES, {"input": ""}),
    (RESPONSES, {"input": []}),
    (RESPONSES, {"input": 3}),
    (RESPONSES, {"input": ["hi"]}),
    (RESPONSES, {"input": [], "prompt_cache_key": ""}),
    (CHAT, {"prompt_cache_key": 7}),
])
def test_a_request_with_no_usable_prefix_has_no_key(path, body):
    assert prefix_key(path, body, chars=PREFIX_CHARS) is None


# -------------------------------------------------------------- the pick -- #


def _fleet(n: int = 3) -> Gateway:
    gw = Gateway([f"http://r{i}" for i in range(n)])
    gw.healthy.update(dict.fromkeys(gw.targets, True))
    return gw


def test_a_prefix_goes_to_one_replica_and_different_prefixes_spread():
    gw = _fleet()
    assert len({gw.fleet.pick(prefix="p") for _ in range(10)}) == 1
    assert len({gw.fleet.pick(prefix=f"p{i}") for i in range(30)}) == 3
    assert (gw.fleet.prefix_hits, gw.fleet.prefix_misses) == (40, 0)


def test_a_home_busier_than_the_least_loaded_by_more_than_the_slack_is_passed_over():
    gw = _fleet()
    home = gw.fleet.pick(prefix="p")
    gw.inflight[home] = PREFIX_SLACK   # within the slack of the idle others
    assert gw.fleet.pick(prefix="p") == home
    gw.inflight[home] = PREFIX_SLACK + 1
    assert gw.fleet.pick(prefix="p") != home
    assert (gw.fleet.prefix_hits, gw.fleet.prefix_misses) == (2, 1)


def test_a_full_home_is_passed_over_for_the_least_loaded():
    gw = _fleet()
    home = gw.fleet.pick(prefix="p")
    others = [t for t in gw.targets if t != home]
    gw.inflight.update({home: 2, others[0]: 1, others[1]: 0})
    assert gw.fleet.pick(prefix="p", cap=2) == others[1]
    assert gw.fleet.prefix_misses == 1


def test_a_key_with_a_request_in_flight_is_routed_least_loaded_until_it_ends():
    """A conversation sends its next turn only after the last one's answer: a key
    with a request already in flight is a prefix many clients share, which every
    replica caches after one request, so it gains nothing from one home."""
    gw = _fleet()
    home = gw.fleet.pick(prefix="p")
    with gw.fleet.keyed("p"):
        gw.inflight[home] = 1   # that request, in flight on its home
        assert gw.fleet.pick(prefix="p") != home
        gw.inflight[home] = 0
    assert gw.fleet.pick(prefix="p") == home
    assert (gw.fleet.prefix_hits, gw.fleet.prefix_misses) == (2, 1)


def test_an_unhealthy_home_hands_its_prefix_to_a_replica_that_keeps_it():
    """The stand-in holds the conversation's turns since, its old home does not."""
    gw = _fleet()
    home = gw.fleet.pick(prefix="p")
    gw.healthy[home] = False
    stand_in = gw.fleet.pick(prefix="p")
    assert stand_in != home
    assert gw.fleet.pick(prefix="p") == stand_in
    gw.healthy[home] = True
    assert gw.fleet.pick(prefix="p") == stand_in


def test_a_key_that_spills_stays_where_it_went():
    gw = _fleet()
    home = gw.fleet.pick(prefix="p")
    gw.inflight[home] = PREFIX_SLACK + 1
    moved = gw.fleet.pick(prefix="p")
    assert moved != home
    gw.inflight[home] = 0
    assert gw.fleet.pick(prefix="p") == moved   # not back to a home that missed a turn
    assert (gw.fleet.prefix_hits, gw.fleet.prefix_misses) == (2, 1)


def test_a_key_that_spills_back_to_its_rendezvous_home_is_forgotten():
    gw = _fleet(2)
    home = gw.fleet.pick(prefix="p")
    other = next(t for t in gw.targets if t != home)
    gw.inflight[home] = PREFIX_SLACK + 1
    assert gw.fleet.pick(prefix="p") == other
    gw.inflight.update({home: 0, other: PREFIX_SLACK + 1})
    assert gw.fleet.pick(prefix="p") == home
    assert "p" not in gw.fleet._moved


def test_a_moved_key_whose_replica_leaves_goes_back_to_its_rendezvous_home():
    gw = _fleet()
    home = gw.fleet.pick(prefix="p")
    gw.inflight[home] = PREFIX_SLACK + 1
    moved = gw.fleet.pick(prefix="p")
    gw.inflight[home] = 0
    gw.fleet.retarget([t for t in gw.targets if t != moved])
    assert gw.fleet.pick(prefix="p") == home


def test_a_shared_prefix_routed_least_loaded_does_not_move_its_key():
    gw = _fleet()
    home = gw.fleet.pick(prefix="p")
    with gw.fleet.keyed("p"):
        gw.inflight[home] = 1
        assert gw.fleet.pick(prefix="p") != home
        gw.inflight[home] = 0
    assert not gw.fleet._moved


def test_the_fleet_remembers_a_bounded_number_of_moves(monkeypatch):
    monkeypatch.setattr(fleet_module, "MOVED_KEYS", 2)
    gw = _fleet(2)
    for key in ("a", "b", "c"):
        home = gw.fleet.pick(prefix=key)
        gw.inflight[home] = PREFIX_SLACK + 1
        gw.fleet.pick(prefix=key)
        gw.inflight[home] = 0
    assert list(gw.fleet._moved) == ["b", "c"]


# ------------------------------------------------------------- end to end -- #


async def _send(s, base: str, body: dict, *, headers: dict | None = None,
                path: str = CHAT) -> str:
    async with s.post(f"{base}{path}", json=body, headers=headers or KEY) as r:
        assert r.status == 200
        return (await r.json())["backend"]


async def _prefix_counts(s, base: str) -> tuple[int, int]:
    async with s.get(f"{base}/metrics", headers=ADMIN) as r:
        lines = (await r.text()).splitlines()
    counts = [next(line for line in lines
                   if line.startswith(f'panofabric_gateway_prefix_routing_total{{result="{x}"}}'))
              for x in ("hit", "miss")]
    return int(counts[0].rsplit(" ", 1)[1]), int(counts[1].rsplit(" ", 1)[1])


def _three() -> list[Backend]:
    return [Backend(f"b{i}") for i in range(3)]


@pytest.mark.parametrize("path", CONVERSATIONS)
def test_every_turn_of_a_conversation_lands_on_one_replica(path):
    async def scenario(s, base, gw, fleet):
        turns = ["Hi.", "Hello!", "What is a cat?", "A mammal.", "And a dog?"]
        served = {await _send(s, base, _body(path, *turns[:n]), path=path)
                  for n in (1, 3, 5)}
        assert len(served) == 1
        assert await _prefix_counts(s, base) == (3, 0)

    _run(scenario, _three)


def _held_burst(fleet: list[Backend]):
    """Hold every backend; on exit release them (so a failure ends fast)."""
    class Held:
        def __enter__(self):
            for b in fleet:
                b.hold.clear()

        def __exit__(self, *exc):
            for b in fleet:
                b.hold.set()

    return Held()


@pytest.mark.parametrize("shape", ["few-shot chat", "completions preamble",
                                   "one prompt_cache_key for every client"])
def test_concurrent_requests_sharing_one_key_spread_evenly(shape):
    """Shapes whose requests all share one key (examples before the question, a
    shared prompt preamble, one opening and one application-wide `prompt_cache_key`):
    six at once on three replicas go two to each, not piled on the key's home."""
    examples = ["2+2?", "4", "3+3?", "6"]

    def body(i: int) -> tuple[str, dict]:
        if shape == "few-shot chat":
            return CHAT, {"messages": _messages(*examples, f"{i}+{i}?")}
        if shape == "completions preamble":
            return "/v1/completions", {"prompt": "Translate to French. " * 200 + f"item {i}"}
        return RESPONSES, {"input": _opening_with_context(f"Question {i}?"),
                           "prompt_cache_key": "my-app"}

    async def scenario(s, base, gw, fleet):
        async def send(i: int) -> int:
            path, b = body(i)
            async with s.post(f"{base}{path}", json=b, headers=KEY) as r:
                return r.status

        with _held_burst(fleet):
            calls = [asyncio.ensure_future(send(i)) for i in range(6)]
            await _until(lambda: sum(b.seen for b in fleet) == 6)
        assert {await c for c in calls} == {200}
        assert [b.seen for b in fleet] == [2, 2, 2]

    _run(scenario, _three)


def test_conversations_opening_with_one_long_template_spread_and_each_sticks():
    async def scenario(s, base, gw, fleet):
        template = "Context: the store opens at nine. " * 200
        homes = []
        for i in range(12):
            opening = template + f"Q: question {i}?"
            first = await _send(s, base, {"messages": _messages(opening)})
            assert await _send(s, base, {"messages": _messages(opening, "A.", "And?")}) == first
            homes.append(first)
        assert len(set(homes)) > 1

    _run(scenario, _three)


def test_conversations_that_open_with_only_an_image_spread():
    async def scenario(s, base, gw, fleet):
        # each a PNG's first bytes (images.py), then its own
        pngs = [base64.b64encode(b"\x89PNG\r\n\x1a\n%04d" % i).decode() for i in range(12)]
        homes = {await _send(s, base, {"messages": _messages(
            [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png}"}}])})
            for png in pngs}
        assert len(homes) > 1

    _run(scenario, _three)


def test_a_retry_is_not_routed_by_prefix_nor_counted():
    """Its home just failed: the retry goes least-loaded, and the request counts
    once, as the hit its first pick was."""
    async def scenario(s, base, gw, fleet):
        body = {"messages": _messages("What is a cat?")}
        served = await _send(s, base, body)
        home = next(b for b in fleet if b.name == served)
        home.status = 503
        assert await _send(s, base, body) != home.name
        assert gw.num_retries == 1
        assert await _prefix_counts(s, base) == (2, 0)

    _run(scenario, _three)


@pytest.mark.parametrize("outcome", ["answered", "backend error", "client hung up"])
def test_a_finished_request_leaves_its_key_free_for_the_next(outcome):
    """However a request ends, its key no longer counts as in flight: the next
    request with that key goes to its home again (a hit)."""
    async def scenario(s, base, gw, fleet):
        body = {"messages": _messages("What is a cat?")}
        served = await _send(s, base, body)
        home = next(b for b in fleet if b.name == served)
        if outcome == "backend error":
            home.status = 500
            async with s.post(f"{base}{CHAT}", json=body, headers=KEY) as r:
                assert r.status == 500
            home.status = 200
        elif outcome == "client hung up":
            home.hold.clear()
            with contextlib.suppress(asyncio.TimeoutError):
                async with s.post(f"{base}{CHAT}", json=body, headers=KEY,
                                  timeout=aiohttp.ClientTimeout(total=0.2)) as r:
                    await r.read()
            home.hold.set()
            await _until(lambda: gw.inflight[home.url] == 0)
        hits, misses = await _prefix_counts(s, base)
        assert await _send(s, base, body) == home.name
        assert await _prefix_counts(s, base) == (hits + 1, misses)

    _run(scenario, _three)


def test_conversations_with_one_system_prompt_still_spread():
    async def scenario(s, base, gw, fleet):
        long_system = "Follow the house style. " * 500
        served = {await _send(s, base, {"messages": _messages(f"Question {i}",
                                                              system=long_system)})
                  for i in range(20)}
        assert len(served) > 1

    _run(scenario, _three)


def test_a_session_header_wins_over_the_prefix_and_is_not_counted():
    async def scenario(s, base, gw, fleet):
        body = {"messages": _messages("What is a cat?")}
        served = {await _send(s, base, body, headers={**KEY, "X-Session-ID": f"user-{i}"})
                  for i in range(20)}
        assert len(served) > 1
        assert await _prefix_counts(s, base) == (0, 0)

    _run(scenario, _three)


def test_a_busy_home_spills_over_and_counts_a_miss():
    async def scenario(s, base, gw, fleet):
        body = {"messages": _messages("What is a cat?")}
        home = await _send(s, base, body)
        by_name = {b.name: b for b in fleet}
        gw.inflight[by_name[home].url] = PREFIX_SLACK + 1
        assert await _send(s, base, body) != home
        assert await _prefix_counts(s, base) == (1, 1)

    _run(scenario, _three)


def test_requests_without_a_prefix_are_routed_least_loaded_and_not_counted():
    async def scenario(s, base, gw, fleet):
        served = [await _send(s, base, {"m": 1}) for _ in range(6)]
        assert sorted(served) == ["b0", "b0", "b1", "b1", "b2", "b2"]
        assert await _prefix_counts(s, base) == (0, 0)

    _run(scenario, _three)


def test_with_prefix_routing_off_requests_are_routed_least_loaded_as_before():
    async def scenario(s, base, gw, fleet):
        body = {"messages": _messages("What is a cat?")}
        served = [await _send(s, base, body) for _ in range(4)]
        assert sorted(served) == ["a", "a", "b", "b"]
        assert "prefix-routing" not in (await _health(s, base))["capabilities"]
        async with s.get(f"{base}/metrics", headers=ADMIN) as r:
            assert "prefix_routing" not in await r.text()

    _run(scenario, lambda: [Backend("a"), Backend("b")], prefix_chars=0)


def test_a_burst_sharing_a_prefix_takes_only_the_slots_there_are():
    """The body is read before the pick, and nothing awaits between the pick and
    the slot it takes: a burst whose bodies trail their headers spills from the
    prefix's full home to the other replica, then gets 429s."""
    body = json.dumps({"messages": _messages("What is a cat?")}).encode()

    async def call(base: str) -> int:
        reader, writer = await asyncio.open_connection("127.0.0.1",
                                                       int(base.rsplit(":", 1)[1]))
        writer.write(b"POST /v1/chat/completions HTTP/1.1\r\nHost: gw\r\n"
                     b"Authorization: Bearer k\r\nContent-Type: application/json\r\n"
                     b"Content-Length: %d\r\nConnection: close\r\n\r\n" % len(body))
        await writer.drain()
        await asyncio.sleep(0.05)   # the body trails the headers
        writer.write(body)
        await writer.drain()
        status = int((await reader.readline()).split()[1])
        await reader.read()
        writer.close()
        return status

    async def scenario(s, base, gw, fleet):
        for b in fleet:
            b.hold.clear()
        burst = [asyncio.ensure_future(call(base)) for _ in range(6)]
        try:
            await _until(lambda: sum(f.done() for f in burst) == 2)
        finally:   # a failure must not leave requests held
            for b in fleet:
                b.hold.set()
        assert sorted([await f for f in burst]) == [200] * 4 + [429] * 2
        assert [b.seen for b in fleet] == [2, 2]
        assert await _prefix_counts(s, base) == (2, 2)

    _run(scenario, lambda: [Backend("a"), Backend("b")], max_inflight=2)


# ------------------------------------------------------------------- config -- #


TARGETS = ["--targets", "http://a,http://b"]
MODE_ENV = "PANOFABRIC_GATEWAY_PREFIX_ROUTING"
CHARS_ENV = "PANOFABRIC_GATEWAY_PREFIX_ROUTING_CHARS"


@pytest.mark.parametrize(("argv", "env", "expected"), [
    ([], {}, PREFIX_CHARS),
    (["--prefix-routing", "off"], {}, 0),
    (["--prefix-routing-chars", "100"], {}, 100),
    (["--prefix-routing", "on"], {MODE_ENV: "off"}, 0),   # the environment wins
    (["--prefix-routing", "off"], {MODE_ENV: "on"}, PREFIX_CHARS),
    (["--prefix-routing-chars", "100"], {CHARS_ENV: "50"}, 50),
    ([], {MODE_ENV: "off", CHARS_ENV: "lots"}, 0),   # off: the length is not read
    (["--prefix-routing", "off", "--prefix-routing-chars", "0"], {}, 0),
])
def test_the_command_line_sets_prefix_routing_with_the_environment_first(argv, env, expected):
    assert launch_from([*TARGETS, *argv], env).gateway.prefix_chars == expected


@pytest.mark.parametrize(("argv", "env", "named"), [
    (["--prefix-routing", "yes"], {}, "--prefix-routing"),
    ([], {MODE_ENV: "yes"}, MODE_ENV),
    (["--prefix-routing-chars", "0"], {}, "--prefix-routing-chars"),
    ([], {CHARS_ENV: "lots"}, CHARS_ENV),
    ([], {CHARS_ENV: "-3"}, CHARS_ENV),
])
def test_a_bad_prefix_routing_setting_exits_2_naming_it(argv, env, named, capsys):
    with pytest.raises(SystemExit) as exit_:
        launch_from([*TARGETS, *argv], env)
    assert exit_.value.code == 2
    assert named in capsys.readouterr().err
