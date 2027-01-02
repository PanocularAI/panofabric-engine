# Copyright (c) Panocular AI.
#
# Cut answers (continuation.py): a chat stream whose replica fails after the answer
# began goes on at another replica, in the same stream, when the endpoint opted in.
# Fake vLLM-like replicas over real sockets (the harness of test_gateway_routing.py).

from __future__ import annotations

import asyncio
import contextlib
import json
from types import SimpleNamespace

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from panoengine.serve.gateway.cli import launch_from
from panoengine.serve.gateway.continuation import CONTINUE_ENV, Sent, continuable
from panoengine.serve.tests.test_gateway_routing import KEY, _serve, _until

CHAT = "/v1/chat/completions"
PROMPT = 11
ASK = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": True,
       "temperature": 0, "max_tokens": 10}


def _event(obj: dict) -> bytes:
    return b"data: " + json.dumps(obj, separators=(",", ":")).encode() + b"\n\n"


class Replica:
    """A vLLM-like chat replica named `name` (its answers' id; `created` is its number):
    a role chunk, then a chunk per word with running usage, a finish chunk and the usage
    as asked. After `cut_after` words it waits for `go`, then drops the connection.
    `delta` replaces the first word's delta (a tool call, reasoning). Each request's body
    is kept in `asked`."""

    def __init__(self, name: str, words: list[str], *, created: int = 1,
                 prompt: int = PROMPT, cut_after: int | None = None, status: int = 200,
                 delta: dict | None = None) -> None:
        self.name, self.words, self.created, self.prompt = name, words, created, prompt
        self.cut_after, self.status, self.delta = cut_after, status, delta
        self.go = asyncio.Event()
        self.asked: list[dict] = []
        app = web.Application()
        app.add_routes([web.post(CHAT, self.chat)])
        self.server = TestServer(app)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.port}"

    def _chunk(self, delta: dict, done: int, *, finish: str | None = None) -> dict:
        return {"id": self.name, "object": "chat.completion.chunk", "created": self.created,
                "model": "m",
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                "usage": {"prompt_tokens": self.prompt, "completion_tokens": done,
                          "total_tokens": self.prompt + done}}

    async def chat(self, request: web.Request) -> web.StreamResponse:
        self.asked.append(await request.json())
        if self.status != 200:
            return web.json_response({"error": "no"}, status=self.status)
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        with contextlib.suppress(ConnectionError):
            await resp.write(_event(self._chunk({"role": "assistant", "content": ""}, 0)))
            for i, word in enumerate(self.words):
                if i == self.cut_after:
                    await self.go.wait()
                    request.transport.abort()
                    return resp
                delta = self.delta if i == 0 and self.delta else {"content": word}
                await resp.write(_event(self._chunk(delta, i + 1)))
            n = len(self.words)
            await resp.write(_event(self._chunk({"content": ""}, n, finish="stop")))
            await resp.write(_event({**self._chunk({}, n), "choices": []}))
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
        return resp


def _run(replicas: list[Replica], scenario, **gateway_kw) -> None:
    gateway_kw.setdefault("continue_answers", True)

    async def main() -> None:
        for r in replicas:
            await r.server.start_server()
        try:
            await _serve(scenario, [], extra=[r.url for r in replicas], prefix_chars=0,
                         **gateway_kw)
        finally:
            for r in replicas:
                r.go.set()
                await r.server.close()

    asyncio.run(main())


async def _ask(s: aiohttp.ClientSession, base: str,
               cuts: dict[bytes, Replica | SimpleNamespace], *,
               body: dict | None = None) -> list[dict | str]:
    """The events a client gets for `body` (ASK), each replica of `cuts` told to fail
    (its `go` set) once its bytes reached the client."""
    got = b""
    async with s.post(f"{base}{CHAT}", json=body or ASK, headers=KEY) as r:
        assert r.status == 200
        with contextlib.suppress(aiohttp.ClientPayloadError):
            async for line in r.content:
                got += line
                for when, replica in cuts.items():
                    if when in line:
                        replica.go.set()
    return [json.loads(e[6:]) if e != b"data: [DONE]" else "[DONE]"
            for e in got.split(b"\n\n") if e]


def _text(events: list[dict | str]) -> str:
    return "".join(e["choices"][0]["delta"].get("content", "") for e in events
                   if isinstance(e, dict) and e["choices"])


def _counts(gw) -> dict:
    return gw.meter.snapshot()["counters"][0]


def _first_on(gw, replica: Replica) -> None:
    """The next pick goes to `replica`: every other one looks busy."""
    for t in gw.targets:
        gw.inflight[t] = 0 if t == replica.url else 1


# --------------------------------------------------------------- continued -- #


def test_a_stream_cut_off_mid_answer_is_finished_on_another_replica():
    a = Replica("a", ["t1", "t2", "t3", "t4"], cut_after=2)
    b = Replica("b", ["t3", "t4"], created=2, prompt=PROMPT + 2)

    async def scenario(s, base, gw, _fleet):
        _first_on(gw, a)
        events = await _ask(s, base, {b'"t2"': a})
        assert _text(events) == "t1t2t3t4"
        assert events[-1] == "[DONE]" and events.count("[DONE]") == 1
        assert {(e["id"], e["created"]) for e in events if isinstance(e, dict)} == {("a", 1)}
        # Once: the OpenAI SDK's stream helper joins every delta's role into one string.
        assert [e["choices"][0]["delta"].get("role") for e in events
                if isinstance(e, dict) and e["choices"]].count("assistant") == 1
        assert not any("usage" in e for e in events if isinstance(e, dict))   # not asked
        cont = b.asked[0]
        assert cont["messages"] == [*ASK["messages"],
                                    {"role": "assistant", "content": "t1t2"}]
        assert (cont["continue_final_message"], cont["add_generation_prompt"]) == (True, False)
        assert cont["max_tokens"] == ASK["max_tokens"] - 2
        assert cont["stream_options"] == {"include_usage": True, "continuous_usage_stats": True}
        counts = _counts(gw)   # one answer: the prompt once, every token sent
        assert (counts["requests"], counts["input_tokens"], counts["output_tokens"],
                counts["incomplete"], counts["errors"]) == (1, PROMPT, 4, 0, 0)
        assert gw.num_retries == 1 and gw.healthy[a.url] is False
        assert gw.fleet.goodput.report(b.url)["judged"] == 0   # two replicas' times
        await _until(lambda: gw.inflight[b.url] == 1)   # b's one is _first_on's
        assert gw.inflight[a.url] == 0

    _run([a, b], scenario)


def test_a_client_that_asked_for_usage_gets_the_whole_answers_usage():
    a = Replica("a", ["t1", "t2", "t3"], cut_after=1)
    b = Replica("b", ["t2", "t3"], created=2, prompt=PROMPT + 1)
    body = {**ASK, "stream_options": {"include_usage": True}}

    async def scenario(s, base, gw, _fleet):
        _first_on(gw, a)
        events = await _ask(s, base, {b'"t1"': a}, body=body)
        assert events[-2]["choices"] == []
        assert events[-2]["usage"] == {"prompt_tokens": PROMPT, "completion_tokens": 3,
                                       "total_tokens": PROMPT + 3}

    _run([a, b], scenario)


@pytest.mark.parametrize("end", ["silent", "dropped"])
def test_an_answer_the_fleet_ends_is_finished_on_another_replica(end):
    a = Replica("a", ["t1", "t2", "t3"], cut_after=1)   # silent after t1, no reset
    b = Replica("b", ["t2", "t3"], created=2, prompt=PROMPT + 1)
    seen = SimpleNamespace(go=asyncio.Event())   # the client has t1

    async def scenario(s, base, gw, _fleet):
        _first_on(gw, a)

        async def end_it() -> None:
            await seen.go.wait()
            if end == "silent":   # failed probes, then no byte for long enough
                gw.fleet._end_requests(a.url, silent_s=0.0)
            else:   # a target push left it out
                gw.retarget([b.url])

        ender = asyncio.create_task(end_it())
        events = await _ask(s, base, {b'"t1"': seen})
        await ender
        assert _text(events) == "t1t2t3" and events[-1] == "[DONE]"
        assert len(b.asked) == 1 and gw.num_retries == 1
        assert _counts(gw)["incomplete"] == 0

    _run([a, b], scenario)


def test_a_replica_that_fails_before_any_text_gets_the_request_again_as_it_was():
    a = Replica("a", ["t1", "t2"], cut_after=0)
    b = Replica("b", ["t1", "t2"], created=2)

    async def scenario(s, base, gw, _fleet):
        _first_on(gw, a)
        events = await _ask(s, base, {b'"role"': a})
        assert _text(events) == "t1t2"
        assert b.asked[0]["messages"] == ASK["messages"]
        assert "continue_final_message" not in b.asked[0]
        assert b.asked[0]["max_tokens"] == ASK["max_tokens"]
        assert (_counts(gw)["output_tokens"], _counts(gw)["incomplete"]) == (2, 0)

    _run([a, b], scenario)


# ----------------------------------------------------------- not continued -- #


def _cut_as_before(a: Replica, b: Replica, *, body: dict | None = None,
                   when: bytes = b'"t1"', **gateway_kw) -> None:
    async def scenario(s, base, gw, _fleet):
        _first_on(gw, a)
        events = await _ask(s, base, {when: a}, body=body)
        assert "[DONE]" not in events
        assert b.asked == [] and gw.num_retries == 0
        assert _counts(gw)["incomplete"] == 1

    _run([a, b], scenario, **gateway_kw)


def test_off_by_default():
    _cut_as_before(Replica("a", ["t1", "t2"], cut_after=1), Replica("b", ["t2"]),
                   continue_answers=False)


@pytest.mark.parametrize("extra", [
    {"n": 2}, {"logprobs": True}, {"top_logprobs": 2}, {"echo": True},
    {"response_format": {"type": "json_object"}},
    {"response_format": {"type": "json_schema", "json_schema": {"name": "x"}}},
    {"structured_outputs": {"json": {"type": "object"}}}, {"guided_json": {}},
    {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "a"}],
     "continue_final_message": True, "add_generation_prompt": False},
])
def test_a_request_it_cannot_continue_exactly_is_cut_as_before(extra):
    _cut_as_before(Replica("a", ["t1", "t2"], cut_after=1), Replica("b", ["t2"]),
                   body={**ASK, **extra})


@pytest.mark.parametrize("delta", [
    {"tool_calls": [{"index": 0, "id": "c", "function": {"name": "f", "arguments": "{"}}]},
    {"reasoning": "hmm"}, {"reasoning_content": "hmm"},
])
def test_an_answer_that_had_a_tool_call_or_reasoning_is_cut_as_before(delta):
    _cut_as_before(Replica("a", ["t1", "t2"], cut_after=1, delta=delta),
                   Replica("b", ["t2"]), when=b'"index":0,"delta":{"' + next(iter(delta)).encode())


def test_no_other_healthy_replica_cuts_it_as_before():
    a, b = Replica("a", ["t1", "t2"], cut_after=1), Replica("b", ["t2"])

    async def scenario(s, base, gw, _fleet):
        _first_on(gw, a)
        gw.healthy[b.url] = False
        events = await _ask(s, base, {b'"t1"': a})
        assert "[DONE]" not in events and b.asked == []

    _run([a, b], scenario)


def test_a_continuation_is_tried_once():
    a = Replica("a", ["t1", "t2", "t3"], cut_after=1)
    b = Replica("b", ["t2", "t3"], created=2, cut_after=1)
    c = Replica("c", ["t3"], created=3)

    async def scenario(s, base, gw, _fleet):
        _first_on(gw, a)
        gw.inflight[c.url] = 5   # b continues it
        events = await _ask(s, base, {b'"t1"': a, b'"t2"': b})
        assert _text(events) == "t1t2" and "[DONE]" not in events
        assert c.asked == [] and gw.num_retries == 1
        assert _counts(gw)["incomplete"] == 1

    _run([a, b, c], scenario)


def test_a_continuation_the_fleet_ends_is_cut():
    a = Replica("a", ["t1", "t2", "t3"], cut_after=1)
    b = Replica("b", ["t2", "t3"], created=2, cut_after=1)   # silent after t2
    seen = SimpleNamespace(go=asyncio.Event())   # the client has t2

    async def scenario(s, base, gw, _fleet):
        _first_on(gw, a)

        async def end_it() -> None:
            await seen.go.wait()
            gw.fleet._end_requests(b.url, silent_s=0.0)

        ender = asyncio.create_task(end_it())
        events = await _ask(s, base, {b'"t1"': a, b'"t2"': seen})
        await ender
        assert _text(events) == "t1t2" and "[DONE]" not in events
        assert gw.num_retries == 1 and _counts(gw)["incomplete"] == 1

    _run([a, b], scenario)


def test_no_other_replica_with_room_cuts_it_as_before():
    # _first_on leaves every other replica at one in flight: the cap.
    _cut_as_before(Replica("a", ["t1", "t2"], cut_after=1), Replica("b", ["t2"]),
                   max_inflight=1)


def test_a_continuation_the_other_replica_refuses_is_cut():
    a, b = Replica("a", ["t1", "t2"], cut_after=1), Replica("b", ["t2"], status=400)

    async def scenario(s, base, gw, _fleet):
        _first_on(gw, a)
        events = await _ask(s, base, {b'"t1"': a})
        assert _text(events) == "t1" and "[DONE]" not in events
        assert len(b.asked) == 1 and _counts(gw)["incomplete"] == 1

    _run([a, b], scenario)


# ------------------------------------------------------- the request itself -- #


def _sent(*texts: str, usage: bool = True) -> Sent:
    sent = Sent()
    sent.see(_event({"id": "x", "created": 1, "model": "m",
                     "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}],
                     "usage": {"prompt_tokens": PROMPT, "completion_tokens": 0}}))
    for i, text in enumerate(texts, 1):
        chunk = {"choices": [{"index": 0, "delta": {"content": text}}]}
        if usage:
            chunk["usage"] = {"prompt_tokens": PROMPT, "completion_tokens": i}
        sent.see(_event(chunk))
    return sent


@pytest.mark.parametrize(("limits", "left"), [
    ({"max_tokens": 10, "min_tokens": 2}, {"max_tokens": 7, "min_tokens": 0}),
    ({"max_completion_tokens": 5, "min_tokens": 9}, {"max_completion_tokens": 2,
                                                     "min_tokens": 6}),
    ({}, {}),
])
def test_the_continuation_has_the_tokens_the_answer_had_left(limits, left):
    body = json.dumps({**ASK, **limits}).encode()
    cont = json.loads(_sent("a", "\"b\"\n", "ü").request(body))
    assert cont["messages"][-1] == {"role": "assistant", "content": "a\"b\"\nü"}
    assert {k: cont[k] for k in limits} == left


def test_an_answer_at_its_limit_is_not_continued():
    body = json.dumps({**ASK, "max_tokens": 3}).encode()
    assert _sent("a", "b", "c").request(body) is None


@pytest.mark.parametrize(("texts", "rest", "got"), [
    (["Para one.\n", "\n"], ["\n\n", "Para two."], ["", "Para two."]),
    (["def f():\n", "    "], ["\n   ", " return 1"], ["", "return 1"]),
    (["One.\n"], ["\n\nTwo"], ["\nTwo"]),   # only as far as it matches
    (["One."], [" Two"], [" Two"]),
])
def test_trailing_whitespace_is_kept_out_of_the_message_and_not_sent_twice(texts, rest, got):
    # Templates that trim the final message (`content | trim`) would drop it.
    sent = _sent(*texts)
    cont = json.loads(sent.request(json.dumps(ASK).encode()))
    assert cont["messages"][-1]["content"] == "".join(texts).rstrip()
    out = [sent.resumed(_event({"choices": [{"index": 0, "delta": {"content": t}}]}))
           for t in rest]
    assert [json.loads(e[6:])["choices"][0]["delta"]["content"] for e in out] == got


@pytest.mark.parametrize(("text", "ok"), [
    ("<think>Let me", False), ("<think>\nb</think><think>c", False),
    ("<think>a</think>\n\nSo", True), ("Plain.", True),
])
def test_an_answer_cut_mid_thinking_in_its_text_is_not_continued(text, ok):
    assert (_sent(text).request(json.dumps(ASK).encode()) is not None) is ok


def test_an_answer_whose_tokens_were_not_counted_is_not_continued():
    assert _sent("a", usage=False).request(json.dumps(ASK).encode()) is None


@pytest.mark.parametrize(("req", "ok"), [
    (ASK, True), ({**ASK, "n": 1, "response_format": {"type": "text"}}, True),
    ({**ASK, "guided_json": None, "logprobs": False}, True),
    ({"prompt": "x"}, False), ([], False),
])
def test_what_may_be_continued(req, ok):
    assert continuable(req) is ok


@pytest.mark.parametrize(("value", "on"), [("on", True), ("off", False), ("", False)])
def test_the_environment_turns_it_on(value, on):
    gw = launch_from(["--targets", "http://127.0.0.1:1"], {CONTINUE_ENV: value}).gateway
    assert gw.continue_answers is on
    assert ("continue-answers" in gw.capabilities) is on
