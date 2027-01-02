# Copyright (c) Panocular AI.
#
# Trace capture (gateway/capture.py): chat and Messages answers saved as fine-tuning
# lines. vLLM 0.34.0's own answers (answers/, see test_gateway_answers.py) are replayed
# through the gateway by a fake backend over real sockets (the harness of
# test_gateway_routing.py), and the trace file is read back the way the fine-tuning
# example reads it (one json.loads per str.splitlines() line).

from __future__ import annotations

import asyncio
import datetime
import errno
import json
import os
import pathlib
import stat
import threading
from collections.abc import Mapping

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from multidict import CIMultiDict

from panoengine.serve.gateway import capture as capture_module
from panoengine.serve.gateway.answers import AnswerCheck
from panoengine.serve.gateway.capture import (
    MAX_LINE,
    Capture,
    Record,
    chat_messages,
    chat_tools,
)
from panoengine.serve.gateway.cli import launch_from
from panoengine.serve.tests.test_gateway_routing import ADMIN, KEY, _serve, _until

ANSWERS = pathlib.Path(__file__).parent / "answers"
CHAT = "/v1/chat/completions"
MESSAGES = "/v1/messages"
ROUTES = (CHAT, MESSAGES, "/v1/completions", "/v1/responses", "/v1/embeddings")
SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
}
CHAT_TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "parameters": SCHEMA}}
]
MESSAGES_REQ = {
    "model": "m",
    "max_tokens": 64,
    "system": "Answer briefly.",
    "messages": [{"role": "user", "content": "Weather in Paris?"}],
    "tools": [
        {"name": "get_weather", "description": "The weather.", "input_schema": SCHEMA}
    ],
    "tool_choice": {"type": "auto"},
}
PARIS = {
    "role": "assistant",
    "content": None,
    "tool_calls": [
        {
            "type": "function",
            "function": {"name": "get_weather", "arguments": {"city": "Paris"}},
        }
    ],
}
STATUS_KEYS = [
    "available",
    "enabled",
    "state",
    "reason",
    "path",
    "bytes",
    "cap_bytes",
    "captured",
    "skipped_opt_out",
    "skipped_route",
    "skipped_failed",
    "skipped_multi",
    "dropped",
    "set_hash",
]


class Replica:
    """A fake replica: every route answers with the saved answer `answer`, or `status`;
    with `cut`, a stream stops halfway and the connection drops. `bodies` keeps what
    each request sent it."""

    def __init__(self) -> None:
        self.answer = "chat_stream_text.sse"
        self.status = 200
        self.cut = False
        self.bodies: list[dict] = []

    async def health(self, request: web.Request) -> web.Response:
        return web.Response()

    async def reply(self, request: web.Request) -> web.StreamResponse:
        self.bodies.append(await request.json())
        raw = (ANSWERS / self.answer).read_bytes()
        if self.status != 200:
            return web.json_response({"error": "no"}, status=self.status)
        if not self.answer.endswith(".sse"):
            return web.Response(body=raw, content_type="application/json")
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        if self.cut:
            await resp.write(raw[: len(raw) // 2])
            request.transport.abort()
            return resp
        await resp.write(raw)
        await resp.write_eof()
        return resp


def _run(directory: pathlib.Path | None, scenario, *, small: bool = False) -> None:
    """Serve a gateway capturing into `directory` (None: no directory) over a Replica
    (with `small`, model routing's small model too), and run
    `scenario(s, base, gw, replica)`."""

    async def main() -> None:
        replica = Replica()
        app = web.Application()
        app.add_routes([web.post(p, replica.reply) for p in ROUTES])
        app.add_routes([web.get("/health", replica.health)])
        server = TestServer(app)
        await server.start_server()
        url = f"http://127.0.0.1:{server.port}"
        routing = {"small_targets": [url], "small_max_bytes": 1 << 20} if small else {}

        async def scenario_(s, base, gw, fleet):
            if small:
                gw.small.healthy[url] = True
            await scenario(s, base, gw, replica)

        try:
            await _serve(
                scenario_,
                [],
                extra=[url],
                capture_dir=str(directory) if directory else None,
                **routing,
            )
        finally:
            await server.close()

    asyncio.run(main())


async def _push(
    s, base, *, enabled: bool = True, cap: int = 1 << 30, set_hash: str = "h1"
) -> tuple[int, dict]:
    body = {"enabled": enabled, "cap_bytes": cap, "set_hash": set_hash}
    async with s.put(f"{base}/gateway/capture", json=body, headers=ADMIN) as r:
        return r.status, await r.json()


async def _send(
    s, base, body: dict, *, path: str = CHAT, headers: dict | None = None
) -> tuple[int, bytes, Mapping[str, str]]:
    async with s.post(
        f"{base}{path}", json=body, headers={**KEY, **(headers or {})}
    ) as r:
        return r.status, await r.read(), r.headers.copy()


def _seen(gw) -> int:
    """The answers capture accounted for (written, skipped or dropped)."""
    c = gw.capture
    return (
        c.captured
        + c.skipped_opt_out
        + c.skipped_route
        + c.skipped_failed
        + c.skipped_multi
        + c.dropped
    )


def _lines(directory: pathlib.Path) -> list[dict]:
    return [
        json.loads(line)
        for line in (directory / "traces.jsonl").read_text().splitlines()
        if line.strip()
    ]


def _captured(
    directory: pathlib.Path, answer: str, body: dict, *, path: str = CHAT
) -> tuple[dict, dict]:
    """The status after one request answered with `answer`, and the lines written."""
    got = {}

    async def scenario(s, base, gw, replica):
        replica.answer = answer
        assert (await _push(s, base))[0] == 200
        status, _, headers = await _send(s, base, body, path=path)
        assert status == 200
        await _until(lambda: _seen(gw) == 1)
        got["status"], got["id"] = gw.capture.status(), headers["X-Request-Id"]
        got["key_id"] = gw.meter.snapshot()["counters"][0]["key_id"]
        got["sent"] = replica.bodies[-1]

    _run(directory, scenario)
    got["lines"] = _lines(directory)
    return got["status"], got


# ------------------------------------------------------------------ chat -- #


@pytest.mark.parametrize(
    ("answer", "text"),
    [
        ("chat_stream_text.sse", "Hi! How can I assist you?"),
        ("chat_whole_text.json", "Hello!"),
    ],
)
def test_a_chat_answer_is_the_last_turn_of_its_conversation(tmp_path, answer, text):
    stream = answer.endswith(".sse")
    req = {
        "model": "m",
        "messages": [
            {"role": "system", "content": "Be kind."},
            {"role": "user", "content": "Hi"},
        ],
        **({"stream": True} if stream else {}),
    }
    status, got = _captured(tmp_path, answer, req)
    assert (status["state"], status["captured"]) == ("capturing", 1)
    (line,) = got["lines"]
    assert line["messages"] == [
        *req["messages"],
        {"role": "assistant", "content": text},
    ]
    assert "tools" not in line
    meta = line["meta"]
    assert (meta["route"], meta["model"], meta["stream"], meta["finish_reason"]) == (
        CHAT,
        "m",
        stream,
        "stop",
    )
    assert meta["key_id"] == got["key_id"] == "legacy"
    assert meta["usage"]["completion_tokens"] == (9 if stream else 3)
    assert isinstance(meta["latency_ms"], int) and meta["latency_ms"] >= 0
    assert datetime.datetime.fromisoformat(
        meta["ts"]
    ).utcoffset() == datetime.timedelta(0)
    # the backend's own request id (a fresh one: the client sent none)
    assert meta["id"] == got["id"] and len(meta["id"]) == 32
    assert "model_route" not in meta  # no model routing


def test_a_line_says_which_model_answered_when_model_routing_did(tmp_path):
    async def scenario(s, base, gw, replica):
        replica.answer = "chat_whole_text.json"
        await _push(s, base)
        status, _, headers = await _send(
            s, base, {"messages": [{"role": "user", "content": "Hi"}]}
        )
        assert (status, headers["X-Model-Route"]) == (200, "small")
        await _until(lambda: gw.capture.captured == 1)

    _run(tmp_path, scenario, small=True)
    assert _lines(tmp_path)[0]["meta"]["model_route"] == "small"


def test_the_line_holds_the_clients_own_request_not_the_rewritten_one(tmp_path):
    """The gateway asks a stream for its usage on the client's behalf: the backend got
    stream_options, the line has the request as the client sent it."""
    req = {
        "model": "m",
        "stream": True,
        "temperature": 0.2,
        "messages": [{"role": "user", "content": "Hi"}],
    }
    _, got = _captured(tmp_path, "chat_stream_text.sse", req)
    assert got["sent"]["stream_options"] == {
        "include_usage": True,
        "continuous_usage_stats": True,
    }
    assert got["lines"][0]["meta"]["request"] == {
        "model": "m",
        "stream": True,
        "temperature": 0.2,
    }


def test_a_clients_request_id_leads_to_the_backends_unique_one(tmp_path):
    async def scenario(s, base, gw, replica):
        replica.answer = "chat_whole_text.json"
        await _push(s, base)
        for _ in range(2):
            await _send(
                s,
                base,
                {"messages": [{"role": "user", "content": "Hi"}]},
                headers={"X-Request-Id": "abc"},
            )
        await _until(lambda: gw.capture.captured == 2)

    _run(tmp_path, scenario)
    ids = [line["meta"]["id"] for line in _lines(tmp_path)]
    assert all(i.startswith("abc-") for i in ids) and len(set(ids)) == 2


@pytest.mark.parametrize("answer", ["chat_stream_tool.sse", "chat_whole_tool.json"])
def test_a_chat_tool_call_is_the_answer_with_its_tools(tmp_path, answer):
    req = {
        "messages": [{"role": "user", "content": "Weather in Paris?"}],
        "tools": CHAT_TOOLS,
        **({"stream": True} if answer.endswith(".sse") else {}),
    }
    _, got = _captured(tmp_path, answer, req)
    (line,) = got["lines"]
    turn = line["messages"][-1]
    assert turn["tool_calls"][0].pop("id").startswith("chatcmpl-tool-")
    assert turn == PARIS  # streamed or whole: the same turn, content null
    assert line["tools"] == CHAT_TOOLS
    assert line["meta"]["finish_reason"] == "tool_calls"


@pytest.mark.parametrize(
    "answer",
    [
        "chat_stream_cut.sse",
        "chat_whole_cut.json",
        "chat_stream_tool_cut.sse",
        "messages_stream_cut.sse",
    ],
)
def test_an_answer_cut_at_the_token_limit_is_skipped_as_failed(tmp_path, answer):
    path = MESSAGES if answer.startswith("messages") else CHAT
    req = {
        "max_tokens": 3,
        "messages": [{"role": "user", "content": "Hi"}],
        **({"stream": True} if answer.endswith(".sse") else {}),
    }
    status, got = _captured(tmp_path, answer, req, path=path)
    assert (status["skipped_failed"], status["captured"], got["lines"]) == (1, 0, [])


@pytest.mark.parametrize("finish", ["repetition", "length", None])
def test_a_chat_answer_that_finished_otherwise_is_not_kept(finish):
    """vLLM passes a finish reason such as `repetition` through as it is."""
    body = json.dumps(
        {
            "choices": [
                {
                    "index": 0,
                    "finish_reason": finish,
                    "message": {"role": "assistant", "content": "Hi"},
                }
            ]
        }
    ).encode()
    record = Record(CHAT, {"messages": []}, "id", None, "m")
    check = AnswerCheck(CHAT, frozenset())
    record.whole(check, check.body(body), {})
    assert record.line is None


def test_failed_answers_are_skipped_and_the_request_still_answered(tmp_path):
    """A stream cut off on the way, a backend's error, the gateway's own 502 (no
    backend reached): each is counted once, as failed."""

    async def scenario(s, base, gw, replica):
        await _push(s, base)
        req = {"stream": True, "messages": [{"role": "user", "content": "Hi"}]}
        replica.cut = True
        assert (await _send(s, base, req))[0] == 200
        replica.cut, replica.status = False, 400
        assert (await _send(s, base, req))[0] == 400
        gw.retarget(["http://127.0.0.1:9"])  # refuses connections
        gw.healthy["http://127.0.0.1:9"] = True
        assert (await _send(s, base, req))[0] == 502
        await _until(lambda: _seen(gw) == 3)
        assert (gw.capture.skipped_failed, gw.capture.captured) == (3, 0)

    _run(tmp_path, scenario)
    assert _lines(tmp_path) == []


def _event(obj: dict) -> bytes:
    return b"data: " + json.dumps(obj, separators=(",", ":")).encode() + b"\n\n"


def _rebuilt(route: str, events: list[dict]) -> dict:
    """The line a stream of `events` makes, fed as the relay feeds them."""
    record = Record(
        route, {"messages": [{"role": "user", "content": "Hi"}]}, "id", None, "m"
    )
    check = AnswerCheck(route, frozenset())
    for event in events:
        check.event(_event(event))
        record.event(_event(event))
    record.streamed(check, {"prompt_tokens": 1, "completion_tokens": 2})
    return record.line


def _calls(*calls: tuple[str, str]) -> list[dict]:
    """(call id, city) pairs as get_weather calls."""
    return [
        {
            "id": i,
            "type": "function",
            "function": {"name": "get_weather", "arguments": {"city": city}},
        }
        for i, city in calls
    ]


def test_a_chat_stream_merges_reasoning_text_and_calls_by_index():
    def chunk(delta: dict, finish: str | None = None) -> dict:
        return {
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }

    def call(index: int, **kw) -> dict:
        return chunk({"tool_calls": [{"index": index, **kw}]})

    line = _rebuilt(
        CHAT,
        [
            chunk({"role": "assistant", "content": ""}),
            chunk({"reasoning": "Two "}),
            chunk({"reasoning": "cities."}),
            chunk({"content": "Checking."}),
            call(
                0,
                id="c0",
                type="function",
                function={"name": "get_weather", "arguments": ""},
            ),
            call(1, id="c1", type="function", function={"name": "get_weather"}),
            call(0, function={"arguments": '{"city": '}),
            call(1, function={"arguments": '{"city": "Rome"}'}),
            call(0, function={"arguments": '"Paris"}'}),
            chunk({}, "tool_calls"),
        ],
    )
    assert line["messages"][-1] == {
        "role": "assistant",
        "content": "Checking.",
        "reasoning_content": "Two cities.",
        "tool_calls": _calls(("c0", "Paris"), ("c1", "Rome")),
    }
    assert line["meta"]["finish_reason"] == "tool_calls"


def test_a_messages_stream_merges_thinking_text_and_a_tool_call():
    def delta(index: int, **kw) -> dict:
        return {"type": "content_block_delta", "index": index, "delta": kw}

    def start(index: int, **block) -> dict:
        return {"type": "content_block_start", "index": index, "content_block": block}

    line = _rebuilt(
        MESSAGES,
        [
            {"type": "message_start", "message": {"stop_reason": None, "usage": {}}},
            start(0, type="thinking", thinking=""),
            delta(0, type="thinking_delta", thinking="Use "),
            delta(0, type="thinking_delta", thinking="the tool."),
            delta(0, type="signature_delta", signature="abc"),
            start(1, type="text", text=""),
            delta(1, type="text_delta", text="Checking."),
            start(2, type="tool_use", id="t1", name="get_weather", input={}),
            delta(2, type="input_json_delta", partial_json='{"city":'),
            delta(2, type="input_json_delta", partial_json=' "Paris"}'),
            {
                "type": "message_delta",
                "delta": {"stop_reason": "tool_use"},
                "usage": {},
            },
        ],
    )
    assert line["messages"][-1] == {
        "role": "assistant",
        "content": "Checking.",
        "reasoning_content": "Use the tool.",
        "tool_calls": _calls(("t1", "Paris")),
    }
    assert line["meta"]["finish_reason"] == "tool_use"


def test_a_whole_chat_answers_reasoning_is_kept():
    body = json.dumps(
        {
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "Hi",
                        "reasoning": "Greet.",
                    },
                }
            ]
        }
    ).encode()
    record = Record(CHAT, {"messages": []}, "id", None, "m")
    check = AnswerCheck(CHAT, frozenset())
    record.whole(check, check.body(body), {})
    assert record.line["messages"] == [
        {"role": "assistant", "content": "Hi", "reasoning_content": "Greet."}
    ]


def _arguments_written(line: dict) -> list:
    return [
        call["function"]["arguments"]
        for turn in line["messages"]
        for call in turn.get("tool_calls", ())
    ]


def test_tool_call_arguments_are_the_object_vllm_renders():
    """vLLM parses an assistant tool call's arguments before its chat template writes
    them out again with tojson: kept as a string, '{"city":"Paris"}' would not give
    the prompt the model saw. In the history, not JSON or not an object: {}."""
    given = ['{"city":"Paris"}', {"city": "Paris"}, '{"city": ', "[1]", "", None]
    req = {
        "messages": [
            {"role": "user", "content": "Hi"},
            *(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "c",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": args},
                        }
                    ],
                }
                for args in given
            ),
        ]
    }
    body = json.dumps(
        {
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "d",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": '{"city":"Rome"}',
                                },
                            }
                        ],
                    },
                }
            ]
        }
    ).encode()
    record = Record(CHAT, req, "id", None, "m")
    check = AnswerCheck(CHAT, frozenset())
    record.whole(check, check.body(body), {})
    paris, rome = {"city": "Paris"}, {"city": "Rome"}
    assert _arguments_written(record.line) == [paris, paris, {}, {}, {}, {}, rome]
    assert req["messages"][1]["tool_calls"][0]["function"]["arguments"] == given[0]


def test_a_messages_tool_input_is_kept_as_given_and_written_unescaped():
    zurich = {"city": "Z\u00fcrich"}
    req = {
        "messages": [
            {"role": "user", "content": "Weather in Zurich?"},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "t1",
                        "name": "get_weather",
                        "input": zurich,
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": "Sunny"}
                ],
            },
        ]
    }
    body = json.dumps(
        {
            "type": "message",
            "stop_reason": "tool_use",
            "content": [
                {"type": "tool_use", "id": "t2", "name": "get_weather", "input": zurich}
            ],
        }
    ).encode()  # the answer as JSON escapes
    record = Record(MESSAGES, req, "id", None, "m")
    check = AnswerCheck(MESSAGES, frozenset())
    record.whole(check, check.body(body), {})
    assert _arguments_written(record.line) == [zurich, zurich]
    assert "Z\u00fcrich".encode() in capture_module._encode(record.line)


def _whole_line(route: str, answer: dict) -> dict | None:
    """The line a whole answer makes."""
    record = Record(
        route, {"messages": [{"role": "user", "content": "Hi"}]}, "id", None, "m"
    )
    check = AnswerCheck(route, frozenset())
    record.whole(check, check.body(json.dumps(answer).encode()), {})
    return record.line


def _chat_call(arguments: str) -> dict:
    return {
        "id": "c",
        "type": "function",
        "function": {"name": "f", "arguments": arguments},
    }


@pytest.mark.parametrize(
    "line",
    [
        lambda: _rebuilt(
            CHAT,
            [
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [{"index": 0, **_chat_call('{"city": ')}]
                            },
                        }
                    ]
                },
                {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
            ],
        ),
        lambda: _whole_line(
            CHAT,
            {
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "tool_calls": [_chat_call("[1]")],
                        },
                    }
                ]
            },
        ),
        lambda: _rebuilt(
            MESSAGES,
            [
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {
                        "type": "tool_use",
                        "id": "t",
                        "name": "f",
                        "input": {},
                    },
                },
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "input_json_delta", "partial_json": '{"city": '},
                },
                {"type": "message_delta", "delta": {"stop_reason": "tool_use"}},
            ],
        ),
        lambda: _whole_line(
            MESSAGES,
            {
                "stop_reason": "tool_use",
                "content": [{"type": "tool_use", "id": "t", "name": "f", "input": [1]}],
            },
        ),
    ],
    ids=["chat-stream", "chat-whole", "messages-stream", "messages-whole"],
)
def test_an_answer_with_a_malformed_tool_call_is_not_kept(line):
    """The answer is a training target: a call whose arguments are not a JSON object is
    the model's mistake, never written ({} or otherwise); it counts as failed."""
    assert line() is None


def test_a_stream_past_max_line_is_held_no_further_and_dropped(tmp_path, monkeypatch):
    monkeypatch.setattr(capture_module, "MAX_LINE", 8)
    record = Record(CHAT, {"messages": []}, "id", None, "m")
    check = AnswerCheck(CHAT, frozenset())
    for text in ("12345", "67890", "more"):
        event = _event({"choices": [{"index": 0, "delta": {"content": text}}]})
        check.event(event)
        record.event(event)
    assert record.too_big and record._content == ["12345", "67890"]
    record.streamed(check, {})
    assert record.line is None

    async def main():
        c = Capture(str(tmp_path))
        await c.push(True, 1 << 20, "h1")
        c.settle(record)
        assert (c.dropped, c.skipped_failed) == (1, 0)
        await c.close()

    asyncio.run(main())


# -------------------------------------------------------------- messages -- #


@pytest.mark.parametrize(
    "answer", ["messages_stream_tool.sse", "messages_whole_tool.json"]
)
def test_a_messages_tool_call_is_written_in_the_chat_shape(tmp_path, answer):
    stream = answer.endswith(".sse")
    req = {**MESSAGES_REQ, **({"stream": True} if stream else {})}
    _, got = _captured(tmp_path, answer, req, path=MESSAGES)
    (line,) = got["lines"]
    turn = line["messages"][-1]
    assert turn["tool_calls"][0].pop("id").startswith("chatcmpl-tool-")
    assert line["messages"] == [
        {"role": "system", "content": "Answer briefly."},
        {"role": "user", "content": "Weather in Paris?"},
        PARIS,
    ]
    assert line["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "The weather.",
                "parameters": SCHEMA,
            },
        }
    ]
    meta = line["meta"]
    assert (meta["route"], meta["stream"], meta["finish_reason"]) == (
        MESSAGES,
        stream,
        "tool_use",
    )
    assert meta["request"] == {
        "model": "m",
        "max_tokens": 64,
        "tool_choice": {"type": "auto"},
        **({"stream": True} if stream else {}),
    }
    assert meta["usage"]["output_tokens"] == 20


def test_a_messages_request_converts_as_vllm_serves_it():
    req = {
        "system": [
            {"type": "text", "text": "x-anthropic-billing-header: abc"},
            {"type": "text", "text": "Be "},
            {"type": "text", "text": "brief."},
        ],
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Look:"},
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": "AAAA",
                        },
                    },
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Use the tool.", "signature": "s"},
                    {"type": "text", "text": "Checking."},
                    {
                        "type": "tool_use",
                        "id": "t1",
                        "name": "get_weather",
                        "input": {"city": "Paris"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "t1",
                        "content": [
                            {"type": "text", "text": "Sunny"},
                            {"type": "text", "text": "20C"},
                            {
                                "type": "image",
                                "source": {
                                    "type": "url",
                                    "url": "https://example.com/a.png",
                                },
                            },
                        ],
                    }
                ],
            },
            {"role": "system", "content": "x-anthropic-billing-header: abc"},
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": "Mind "},
                    {"type": "text", "text": "units."},
                ],
            },
            {"role": "user", "content": [{"type": "text", "text": "Thanks"}]},
        ],
    }
    assert chat_messages(req) == [
        {"role": "system", "content": "Be brief."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Look:"},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,AAAA"},
                },
            ],
        },
        {
            "role": "assistant",
            "reasoning_content": "Use the tool.",
            "content": "Checking.",
            "tool_calls": [
                {
                    "id": "t1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": {"city": "Paris"},
                    },
                }
            ],
        },
        # the user turn of only a tool result is dropped, its result a tool message
        {"role": "tool", "tool_call_id": "t1", "content": "Sunny\n20C"},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
            ],
        },
        # an inline system message in place, a billing header's dropped
        {"role": "system", "content": "Mind units."},
        {"role": "user", "content": "Thanks"},
    ]
    # the top-level system string is kept whole, as vLLM keeps it
    billed = {"system": "x-anthropic-billing-header: abc", "messages": []}
    assert chat_messages(billed) == [{"role": "system", "content": billed["system"]}]
    assert chat_tools([{"name": "f", "input_schema": SCHEMA, "strict": True}]) == [
        {
            "type": "function",
            "function": {"name": "f", "parameters": SCHEMA, "strict": True},
        }
    ]


@pytest.mark.parametrize("edit", ["tool_addition", "tool_removal"])
def test_a_conversation_that_edits_its_tool_list_is_not_converted(edit):
    message = {"role": "user", "content": [{"type": edit, "tool": {"name": "f"}}]}
    with pytest.raises(ValueError):
        chat_messages({"messages": [{"role": "user", "content": "Hi"}, message]})


# ------------------------------------------------------- what is skipped -- #


def test_skips_are_counted_and_other_routes_are_not(tmp_path):
    async def scenario(s, base, gw, replica):
        await _push(s, base)
        chat = {"stream": True, "messages": [{"role": "user", "content": "Hi"}]}
        for name in ("X-PanoFabric-Capture", "x-panofabric-capture"):
            await _send(s, base, chat, headers={name: " OFF "})
        await _send(s, base, chat, headers={"X-PanoFabric-Capture": "on, off"})
        twice = CIMultiDict(KEY)
        twice.extend([("X-PanoFabric-Capture", "on"), ("X-PanoFabric-Capture", "off")])
        async with s.post(f"{base}{CHAT}", json=chat, headers=twice) as r:
            assert r.status == 200
        for n in (2, 2.0, "2"):
            await _send(s, base, {**chat, "n": n})
        await _send(s, base, {**chat, "n": 1})  # one answer: captured
        replica.answer = "completions_stream_cut.sse"
        await _send(s, base, {"prompt": "Hi", "stream": True}, path="/v1/completions")
        replica.answer = "responses_whole_cut.json"
        await _send(s, base, {"input": "Hi"}, path="/v1/responses")
        replica.answer = "chat_whole_text.json"
        await _send(s, base, {"input": "Hi"}, path="/v1/embeddings")
        async with s.post(
            f"{base}/gateway/probe",
            headers=ADMIN,
            json={"messages": [{"role": "user", "content": "Hi"}]},
        ) as r:
            assert r.status == 200 and len(replica.bodies) == 12
        # the playground (the admin token's chats) is captured, under its own key id
        async with s.post(
            f"{base}{CHAT}",
            headers=ADMIN,
            json={"messages": [{"role": "user", "content": "Hi"}]},
        ) as r:
            assert r.status == 200
        await _until(lambda: gw.capture.captured == 2)
        status = gw.capture.status()
        assert {k: status[k] for k in STATUS_KEYS[7:13]} == {
            "captured": 2,
            "skipped_opt_out": 4,
            "skipped_route": 2,
            "skipped_failed": 0,
            "skipped_multi": 3,
            "dropped": 0,
        }

    _run(tmp_path, scenario)
    one, playground = _lines(tmp_path)
    assert (one["meta"]["key_id"], one["meta"]["request"]["n"]) == ("legacy", 1)
    assert playground["meta"]["key_id"] == "_playground"


def test_nothing_is_counted_or_written_while_capture_is_off(tmp_path):
    directory = tmp_path / "traces"

    async def scenario(s, base, gw, replica):
        assert gw.capture.status() == {
            "available": True,
            "enabled": False,
            "state": "off",
            "reason": None,
            "path": str(directory / "traces.jsonl"),
            "bytes": 0,
            "cap_bytes": 0,
            "captured": 0,
            "skipped_opt_out": 0,
            "skipped_route": 0,
            "skipped_failed": 0,
            "skipped_multi": 0,
            "dropped": 0,
            "set_hash": None,
        }
        await _send(
            s, base, {"stream": True, "messages": [{"role": "user", "content": "Hi"}]}
        )
        await _send(s, base, {"prompt": "Hi"}, path="/v1/completions")
        assert _seen(gw) == 0 and not directory.exists()
        await _push(s, base)
        await _push(s, base, enabled=False)
        await _send(
            s, base, {"stream": True, "messages": [{"role": "user", "content": "Hi"}]}
        )
        assert gw.capture.status()["state"] == "off" and _seen(gw) == 0

    _run(directory, scenario)
    assert _lines(directory) == []


# ------------------------------------------------------------- the admin -- #


def test_the_capture_setting_is_checked_and_its_hash_echoed(tmp_path):
    async def scenario(s, base, gw, replica):
        for bad in (
            [],
            {"cap_bytes": 1, "set_hash": "h"},
            {"enabled": "yes", "cap_bytes": 1, "set_hash": "h"},
            *(
                {"enabled": True, "cap_bytes": cap, "set_hash": "h"}
                for cap in (0, -1, True, 1.5, "10", None)
            ),
            {"enabled": True, "cap_bytes": 1},
            {"enabled": True, "cap_bytes": 1, "set_hash": 7},
        ):
            async with s.put(f"{base}/gateway/capture", json=bad, headers=ADMIN) as r:
                assert r.status == 400, bad
        async with s.put(f"{base}/gateway/capture", data=b"{", headers=ADMIN) as r:
            assert r.status == 400
        for method in (s.put, s.delete):
            async with method(
                f"{base}/gateway/capture",
                headers=KEY,
                json={"enabled": True, "cap_bytes": 1, "set_hash": "h"},
            ) as r:
                assert r.status == 401
        status, body = await _push(s, base, cap=1000, set_hash="abc")
        assert status == 200 and body["set_hash"] == "abc"
        assert (body["capture"]["state"], body["capture"]["cap_bytes"]) == (
            "capturing",
            1000,
        )
        assert body["capture"]["set_hash"] == "abc"

    _run(tmp_path, scenario)


def test_without_a_directory_capture_is_unavailable(tmp_path):
    async def scenario(s, base, gw, replica):
        assert await _push(s, base) == (
            409,
            {"error": "capture unavailable: no capture directory"},
        )
        status, body = await _push(s, base, enabled=False)
        assert status == 200
        assert {
            k: body["capture"][k] for k in ("available", "enabled", "state", "path")
        } == {
            "available": False,
            "enabled": False,
            "state": "unavailable",
            "path": None,
        }
        async with s.delete(f"{base}/gateway/capture", headers=ADMIN) as r:
            assert r.status == 200
        await _send(s, base, {"messages": [{"role": "user", "content": "Hi"}]})
        assert _seen(gw) == 0

    _run(None, scenario)


def test_usage_reports_the_capture_state_beside_the_counters(tmp_path):
    async def scenario(s, base, gw, replica):
        await _push(s, base, cap=5000, set_hash="h9")
        await _send(
            s, base, {"stream": True, "messages": [{"role": "user", "content": "Hi"}]}
        )
        await _until(lambda: gw.capture.captured == 1)
        async with s.get(f"{base}/gateway/usage", headers=ADMIN) as r:
            usage = await r.json()
        assert sorted(usage) == ["capture", "counters", "instance"]
        assert list(usage["capture"]) == STATUS_KEYS
        size = (tmp_path / "traces.jsonl").stat().st_size
        assert {
            k: usage["capture"][k] for k in ("state", "bytes", "captured", "set_hash")
        } == {"state": "capturing", "bytes": size, "captured": 1, "set_hash": "h9"}

    _run(tmp_path, scenario)


def test_delete_removes_the_trace_file_and_capture_goes_on(tmp_path):
    trace = tmp_path / "traces.jsonl"

    async def scenario(s, base, gw, replica):
        chat = {"stream": True, "messages": [{"role": "user", "content": "Hi"}]}
        await _push(s, base)
        await _send(s, base, chat)
        await _until(lambda: gw.capture.captured == 1)
        (tmp_path / "other.txt").write_text("kept")
        async with s.delete(f"{base}/gateway/capture", headers=ADMIN) as r:
            assert r.status == 200
            status = (await r.json())["capture"]
        assert (status["state"], status["bytes"], status["enabled"]) == (
            "capturing",
            0,
            True,
        )
        assert not trace.exists() and (tmp_path / "other.txt").exists()
        await _push(s, base)  # pushed again unchanged: the file stays deleted
        assert not trace.exists() and gw.capture.bytes == 0
        await _send(s, base, chat)
        await _until(lambda: gw.capture.captured == 2)
        assert len(_lines(tmp_path)) == 1
        for _ in range(2):  # the second one finds no file
            async with s.delete(f"{base}/gateway/capture", headers=ADMIN) as r:
                assert r.status == 200
        assert not trace.exists()

    _run(tmp_path, scenario)


# ------------------------------------------------------------- handover -- #

HI = {"stream": True, "messages": [{"role": "user", "content": "Hi"}]}


async def _take(s, base) -> tuple[int, str | None, bytes]:
    async with s.post(f"{base}/gateway/capture/take", headers=ADMIN) as r:
        return r.status, r.headers.get("X-PanoFabric-Batch"), await r.read()


async def _drop(s, base, batch: str) -> dict:
    async with s.delete(f"{base}/gateway/capture/take/{batch}", headers=ADMIN) as r:
        assert r.status == 200
        return (await r.json())["capture"]


def test_a_take_hands_over_the_file_until_it_is_dropped(tmp_path):
    trace = tmp_path / "traces.jsonl"

    async def scenario(s, base, gw, replica):
        assert (await _take(s, base))[0] == 204  # nothing captured yet
        await _push(s, base)
        await _send(s, base, HI)
        await _until(lambda: gw.capture.captured == 1)
        first = trace.read_bytes()
        status, batch, body = await _take(s, base)
        assert (status, body) == (200, first) and not trace.exists()
        await _send(s, base, HI)  # the next line starts a new file
        await _until(lambda: gw.capture.captured == 2)
        second = trace.read_bytes()
        assert gw.capture.status()["bytes"] == len(first) + len(second)
        assert await _take(s, base) == (200, batch, first)  # a lost reply loses nothing
        assert (await _drop(s, base, batch))["bytes"] == len(second)
        assert not (tmp_path / f"batch-{batch}.jsonl").exists()
        assert (await _drop(s, base, batch))["bytes"] == len(second)  # once only
        status, again, body = await _take(s, base)
        assert (status, body) == (200, second) and again != batch

    _run(tmp_path, scenario)


def test_a_batch_counts_toward_the_cap_until_it_is_dropped(tmp_path):
    async def scenario(s, base, gw, replica):
        await _push(s, base)
        await _send(s, base, HI)
        await _until(lambda: gw.capture.captured == 1)
        size = gw.capture.bytes
        await _push(s, base, cap=size + 10)
        _, batch, _ = await _take(s, base)
        await _send(s, base, HI)
        await _until(lambda: gw.capture.status()["state"] == "cap_reached")
        assert gw.capture.captured == 1
        assert (await _drop(s, base, batch))["state"] == "capturing"
        await _send(s, base, HI)
        await _until(lambda: gw.capture.captured == 2)

    _run(tmp_path, scenario)


def test_a_restart_finds_its_batch_and_a_delete_removes_it(tmp_path):
    batch = tmp_path / "batch-0123456789abcdef.jsonl"
    batch.write_text('{"messages": []}\n')
    (tmp_path / "traces.jsonl").write_text('{"messages": [1]}\n')

    async def scenario(s, base, gw, replica):
        assert gw.capture.status()["bytes"] == 35
        assert await _take(s, base) == (200, "0123456789abcdef", batch.read_bytes())
        async with s.delete(f"{base}/gateway/capture", headers=ADMIN) as r:
            assert (await r.json())["capture"]["bytes"] == 0
        assert list(tmp_path.iterdir()) == []
        assert (await _take(s, base))[0] == 204

    _run(tmp_path, scenario)


# ------------------------------------------------------------- the file -- #


def test_the_directory_and_file_are_only_their_owners(tmp_path):
    directory = tmp_path / "outputs" / "traces"

    async def scenario(s, base, gw, replica):
        assert not directory.exists()  # created when capture is first turned on
        await _push(s, base)
        await _send(
            s, base, {"stream": True, "messages": [{"role": "user", "content": "Hi"}]}
        )
        await _until(lambda: gw.capture.captured == 1)

    _run(directory, scenario)
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    assert stat.S_IMODE((directory / "traces.jsonl").stat().st_mode) == 0o600


def test_a_restart_counts_the_file_and_cuts_a_half_written_line(tmp_path):
    whole = json.dumps({"messages": [], "meta": {"id": "1"}}) + "\n"
    trace = tmp_path / "traces.jsonl"
    trace.write_text(whole + '{"messages": [{"ro')

    async def scenario(s, base, gw, replica):
        status = gw.capture.status()
        assert (status["state"], status["bytes"]) == ("off", trace.stat().st_size)
        assert (await _push(s, base))[1]["capture"]["bytes"] == len(whole)
        assert trace.read_text() == whole
        await _send(
            s, base, {"stream": True, "messages": [{"role": "user", "content": "Hi"}]}
        )
        await _until(lambda: gw.capture.captured == 1)

    _run(tmp_path, scenario)
    assert [line["meta"].get("route") for line in _lines(tmp_path)] == [None, CHAT]


def test_capture_stops_at_its_cap_until_the_cap_is_raised(tmp_path):
    async def scenario(s, base, gw, replica):
        chat = {"stream": True, "messages": [{"role": "user", "content": "Hi"}]}
        await _push(s, base, cap=10)
        await _send(s, base, chat)
        await _until(lambda: gw.capture.status()["state"] == "cap_reached")
        status = gw.capture.status()
        assert (status["captured"], status["bytes"]) == (0, 0)
        assert "10 bytes" in status["reason"]
        # at the cap a request is not recorded, nor counted
        chat_req = {"messages": []}
        args = {"size": 2, "request_id": "id", "key_id": "", "model": "m"}
        assert gw.capture.record(CHAT, chat_req, CIMultiDict(), **args) is None
        assert _seen(gw) == 0
        await _push(s, base, cap=10)  # pushed again unchanged: still at the cap
        assert gw.capture.status()["state"] == "cap_reached"
        await _push(s, base, cap=1 << 20)
        assert gw.capture.status()["state"] == "capturing"
        await _send(s, base, chat)
        await _until(lambda: gw.capture.captured == 1)
        size = gw.capture.bytes
        await _push(s, base, cap=size)  # a file at its cap is at the cap
        assert gw.capture.status()["state"] == "cap_reached"

    _run(tmp_path, scenario)
    assert len(_lines(tmp_path)) == 1


def test_a_request_too_big_to_write_is_dropped_before_it_is_read(tmp_path):
    async def main():
        c = Capture(str(tmp_path))
        await c.push(True, 1 << 20, "h1")
        args = {"request_id": "id", "key_id": "", "model": "m"}
        chat = {"messages": []}
        assert c.record(CHAT, chat, CIMultiDict(), size=2 * MAX_LINE, **args)
        assert (
            c.record(CHAT, chat, CIMultiDict(), size=2 * MAX_LINE + 1, **args) is None
        )
        assert c.dropped == 1
        await c.close()

    asyncio.run(main())


def test_a_full_queue_drops_lines_and_never_holds_up_answers(tmp_path):
    async def scenario(s, base, gw, replica):
        gw.capture = Capture(str(tmp_path), queue_lines=1)
        await _push(s, base)
        await gw.capture._lock.acquire()  # the writer waits behind it
        try:
            for _ in range(3):
                status, _, _ = await _send(
                    s,
                    base,
                    {"stream": True, "messages": [{"role": "user", "content": "Hi"}]},
                )
                assert status == 200
            await _until(lambda: gw.capture.dropped >= 1)
        finally:
            gw.capture._lock.release()
        await _until(lambda: _seen(gw) == 3)
        assert gw.capture.captured == 3 - gw.capture.dropped

    _run(tmp_path, scenario)


def _held(obj, name: str) -> tuple[threading.Event, threading.Event]:
    """Hold `obj.name` (run in a worker thread) until released: (entered, release)."""
    entered, release = threading.Event(), threading.Event()
    real = getattr(obj, name)

    def held(*args):
        entered.set()
        release.wait(5)
        return real(*args)

    setattr(obj, name, held)
    return entered, release


def test_capture_turned_off_while_the_file_opens_stays_off(tmp_path):
    async def main():
        c = Capture(str(tmp_path))
        entered, release = _held(c, "_open")
        on = asyncio.create_task(c.push(True, 1 << 20, "h1"))
        await _until(entered.is_set)
        off = asyncio.create_task(c.push(False, 1 << 20, "h2"))
        await asyncio.sleep(0)  # the later push has begun
        release.set()
        await asyncio.gather(on, off)
        assert (c.status()["state"], c._fd) == ("off", None)
        await c.close()

    asyncio.run(main())


def test_a_cap_raised_while_a_batch_is_written_is_not_lost(tmp_path):
    def keep(c: Capture) -> None:
        record = Record(CHAT, {}, "id", None, "m")
        record.line = {"messages": [{"role": "user", "content": "x" * 100}]}
        c.settle(record)

    async def main():
        c = Capture(str(tmp_path))
        await c.push(True, 200, "h1")  # room for one line
        entered, release = _held(c, "_append")
        for _ in range(3):
            keep(c)
        await _until(entered.is_set)
        raised = asyncio.create_task(c.push(True, 1 << 20, "h2"))
        await asyncio.sleep(0)  # the cap is raised; the push waits for the batch
        release.set()
        await raised
        await c._queue.join()
        assert (c.status()["state"], c.captured) == ("capturing", 1)
        keep(c)
        await c._queue.join()
        assert c.captured == 2
        await c.close()

    asyncio.run(main())


def test_a_disk_error_is_the_status_and_never_fails_the_request(tmp_path, monkeypatch):
    def half_then_full(fd, data):
        os.write(fd, data[: len(data) // 2])
        raise OSError(errno.ENOSPC, "No space left on device")

    async def scenario(s, base, gw, replica):
        chat = {"stream": True, "messages": [{"role": "user", "content": "Hi"}]}
        await _push(s, base)
        with monkeypatch.context() as m:
            m.setattr(capture_module, "_write_all", half_then_full)
            status, body, _ = await _send(s, base, chat)
            assert status == 200 and body.endswith(b"data: [DONE]\n\n")
            await _until(lambda: gw.capture.dropped == 1)
        # the half-written line was taken back out
        assert (tmp_path / "traces.jsonl").stat().st_size == gw.capture.bytes == 0
        status = gw.capture.status()
        assert (
            status["state"] == "error" and "No space left on device" in status["reason"]
        )
        await _send(s, base, chat)  # the disk has room again
        await _until(lambda: gw.capture.captured == 1)
        assert (gw.capture.status()["state"], gw.capture.status()["reason"]) == (
            "capturing",
            None,
        )

    _run(tmp_path, scenario)
    assert len(_lines(tmp_path)) == 1


def test_a_line_has_no_raw_line_break_and_is_valid_utf8(tmp_path):
    """U+2028 would split it for str.splitlines; a lone surrogate cannot be UTF-8."""

    async def scenario(s, base, gw, replica):
        await _push(s, base)
        for text in ("caf\u00e9\u2028next", "half \ud800 pair"):
            status, _, _ = await _send(
                s,
                base,
                {"stream": True, "messages": [{"role": "user", "content": text}]},
            )  # sent as JSON escapes
            assert status == 200
        await _until(lambda: gw.capture.captured == 2)

    _run(tmp_path, scenario)
    raw = (tmp_path / "traces.jsonl").read_bytes()
    assert "caf\u00e9".encode() in raw and "\u2028".encode() not in raw
    first, second = _lines(tmp_path)
    assert first["messages"][0]["content"] == "caf\u00e9\u2028next"
    assert second["messages"][0]["content"] == "half \ud800 pair"


def test_the_launch_resolves_the_capture_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    targets = ["--targets", "http://127.0.0.1:9"]
    launch = launch_from(targets, {"PANOFABRIC_GATEWAY_CAPTURE_DIR": "out/traces"})
    assert launch.gateway.capture.path == str(
        tmp_path / "out" / "traces" / "traces.jsonl"
    )
    assert "trace-capture" in launch.gateway.capabilities
    assert not launch_from(targets, {}).gateway.capture.available
