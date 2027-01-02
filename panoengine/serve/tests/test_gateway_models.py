# Copyright (c) Panocular AI.
#
# Model routing: one served name over a small and a large model's fake backends, over
# real sockets, and the rule on its own. Needs only aiohttp (no torch).
# Each fake records every body it gets in `seen["<name> bodies"]`.

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Awaitable, Callable

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from panoengine.serve.gateway import Gateway
from panoengine.serve.gateway.app import app_runner
from panoengine.serve.gateway.cli import launch_from
from panoengine.serve.gateway.model_routing import ModelRouting, calls_a_tool
from panoengine.serve.gateway.rewrite import Rewrites
from panoengine.serve.tests.test_gateway_probe import BODY as PROBE
from panoengine.serve.tests.test_gateway_tiers import FAST, KEY_SET, STANDARD

ADMIN = {"Authorization": "Bearer adm"}
USAGE = {"prompt_tokens": 7, "completion_tokens": 3}
TOOLS = [{"type": "function", "function": {"name": "read_file", "parameters": {}}}]
CALL = {"id": "c1", "type": "function",
        "function": {"name": "read_file", "arguments": '{"path": "a.py"}'}}


def _backend(name: str, seen: list[str], bodies: list[dict]) -> web.Application:
    """A fake vLLM that answers as `name` and records each request's last message.
    The small one answers what the message asks: `call` a tool call, `wrong-tool` a
    call to a tool not offered, `bad-args` arguments that are not an object, `fail` a
    400 (a prompt past its context); anything else in prose. The large one always
    calls the tool when offered one, else answers in prose."""

    async def health(request):
        return web.Response(status=200)

    async def chat(request):
        body = await request.json()
        bodies.append(body)
        ask = body["messages"][-1]["content"]
        seen.append(ask)
        if name == "small" and ask == "fail":
            return web.json_response({"error": "too long"}, status=400)
        call = dict(CALL)
        if name == "small" and ask == "wrong-tool":
            call["function"] = {"name": "rm_rf", "arguments": "{}"}
        if name == "small" and ask == "bad-args":
            call["function"] = {"name": "read_file", "arguments": '["a.py"]'}
        calls = (name == "large" and body.get("tools")) or ask in ("call", "wrong-tool",
                                                                    "bad-args")
        message = ({"content": None, "tool_calls": [call]} if calls
                   else {"content": f"from {name}"})
        if not body.get("stream"):
            return web.json_response({"model": "served", "choices": [{"message": message}],
                                      "usage": USAGE})
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        delta = {"choices": [{"delta": {"content": f"from {name}"}}]}
        await resp.write(f"data: {json.dumps(delta)}\n\ndata: [DONE]\n\n".encode())
        return resp

    app = web.Application()
    app.add_routes([web.get("/health", health), web.post("/v1/chat/completions", chat),
                    web.post("/v1/completions", chat)])
    return app


Scenario = Callable[[aiohttp.ClientSession, str, Gateway, dict[str, list[str]]],
                    Awaitable[None]]


def _run(scenario: Scenario, *, small_up: bool = True, **gateway_kw) -> None:
    async def main() -> None:
        seen: dict[str, list] = {"small": [], "large": [], "small bodies": [],
                                 "large bodies": []}
        servers = {n: TestServer(_backend(n, seen[n], seen[f"{n} bodies"]))
                   for n in ("small", "large")}
        for server in servers.values():
            await server.start_server()
        url = {n: f"http://127.0.0.1:{s.port}" for n, s in servers.items()}
        gw = Gateway([url["large"]], admin_token="adm", served_name="served",
                     small_targets=[url["small"]], small_max_bytes=400, **gateway_kw)
        gw.healthy[url["large"]] = True
        assert gw.small is not None
        gw.small.healthy[url["small"]] = small_up
        if not small_up:   # its health probes fail from now on
            await servers["small"].close()
        runner = app_runner(gw)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        try:
            async with aiohttp.ClientSession() as s:
                await scenario(s, f"http://127.0.0.1:{runner.addresses[0][1]}", gw, seen)
        finally:
            await runner.cleanup()
            for server in servers.values():
                await server.close()

    asyncio.run(main())


async def _chat(s: aiohttp.ClientSession, base: str, ask: str, *,
                headers: dict[str, str] | None = None, **body) -> tuple[str, str]:
    """(the X-Model-Route the answer carries, its text)."""
    payload = {"model": "served", "messages": [{"role": "user", "content": ask}], **body}
    async with s.post(f"{base}/v1/chat/completions", json=payload,
                      headers=headers or {}) as r:
        assert r.status == 200, await r.text()
        return r.headers.get("X-Model-Route", ""), await r.text()


def test_a_short_chat_goes_to_the_small_model_and_a_long_one_to_the_large():
    async def scenario(s, base, gw, seen):
        route, text = await _chat(s, base, "hi")
        assert (route, "from small" in text) == ("small", True)
        route, text = await _chat(s, base, "x" * 500)
        assert (route, "from large" in text) == ("large", True)
        assert (gw.routes.small, gw.routes.large, gw.routes.escalated) == (1, 1, 0)

    _run(scenario)


def test_a_tool_call_from_the_small_model_is_its_answer():
    async def scenario(s, base, gw, seen):
        route, text = await _chat(s, base, "call", tools=TOOLS)
        assert route == "small"
        assert json.loads(text)["choices"][0]["message"]["tool_calls"] == [CALL]
        assert (seen["small"], seen["large"]) == (["call"], [])

    _run(scenario)


@pytest.mark.parametrize("ask", ["prose", "wrong-tool", "bad-args", "fail"])
def test_no_valid_tool_call_from_the_small_model_escalates_to_the_large(ask):
    """Prose, a tool it was not offered, arguments that are no object, or an error:
    the large model answers, and only its answer reaches the client."""
    async def scenario(s, base, gw, seen):
        route, text = await _chat(s, base, ask, tools=TOOLS)
        assert route == "escalated"
        assert json.loads(text)["choices"][0]["message"]["tool_calls"] == [CALL]
        assert (seen["small"], seen["large"]) == ([ask], [ask])
        assert (gw.routes.small, gw.routes.escalated) == (0, 1)
        usage = gw.meter.snapshot()
        assert sum(c["requests"] for c in usage["counters"]) == 1

    _run(scenario)


def test_a_small_model_error_without_tools_goes_to_the_large_model():
    async def scenario(s, base, gw, seen):
        route, text = await _chat(s, base, "fail")
        assert (route, "from large" in text) == ("escalated", True)

    _run(scenario)


def test_a_streamed_request_offering_tools_goes_to_the_large_model():
    """Its bytes reach the client as they come: a small answer could not be taken back."""
    async def scenario(s, base, gw, seen):
        assert (await _chat(s, base, "call", tools=TOOLS, stream=True))[0] == "large"
        route, text = await _chat(s, base, "hi", stream=True)
        assert (route, "from small" in text) == ("small", True)

    _run(scenario)


@pytest.mark.parametrize(("asked", "ask", "route"),
                         [("large", "hi", "large"), ("small", "x" * 500, "small")])
def test_the_client_may_choose_the_model(asked, ask, route):
    async def scenario(s, base, gw, seen):
        got = await _chat(s, base, ask, headers={"X-Model-Route": asked})
        assert got[0] == route

    _run(scenario)


def test_without_a_healthy_small_replica_the_large_model_answers():
    async def scenario(s, base, gw, seen):
        assert (await _chat(s, base, "hi"))[0] == "large"
        assert seen["small"] == []

    _run(scenario, small_up=False)


def test_other_routes_are_not_routed():
    async def scenario(s, base, gw, seen):
        async with s.post(f"{base}/v1/completions", json={
                "model": "served", "messages": [{"role": "user", "content": "hi"}]}) as r:
            assert r.status == 200
            assert "X-Model-Route" not in r.headers
        assert (seen["large"], gw.routes.large) == (["hi"], 0)

    _run(scenario)


def test_health_and_metrics_report_which_model_answered():
    async def scenario(s, base, gw, seen):
        await _chat(s, base, "hi")
        await _chat(s, base, "prose", tools=TOOLS)
        async with s.get(f"{base}/gateway/health", headers=ADMIN) as r:
            report = (await r.json())["model_routing"]
        assert {k: report[k] for k in ("small", "large", "escalated", "max_bytes")} == {
            "small": 1, "large": 0, "escalated": 1, "max_bytes": 400}
        assert [t["healthy"] for t in report["small_targets"].values()] == [True]
        assert "model-routing" in gw.capabilities
        async with s.get(f"{base}/metrics", headers=ADMIN) as r:
            text = await r.text()
        assert 'panofabric_gateway_model_route_total{route="escalated"} 1' in text

    _run(scenario)


def test_each_models_answers_are_metered_under_a_row_of_its_own():
    """The small model's under small/<served name>; an escalated request once, under
    the large model's, with the answer the client got."""
    async def scenario(s, base, gw, seen):
        await _chat(s, base, "hi")
        await _chat(s, base, "x" * 500)
        await _chat(s, base, "prose", tools=TOOLS)
        rows = {c["model"]: (c["requests"], c["input_tokens"], c["output_tokens"])
                for c in gw.meter.snapshot()["counters"]}
        assert rows == {"small/served": (1, 7, 3), "served": (2, 14, 6)}

    _run(scenario)


def test_an_escalated_conversation_stays_with_the_large_model():
    async def scenario(s, base, gw, seen):
        turn = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "prose"}]
        assert (await _chat(s, base, "prose", tools=TOOLS))[0] == "escalated"
        later = [*turn, {"role": "assistant", "content": "ok"},
                 {"role": "user", "content": "hi"}]
        async with s.post(f"{base}/v1/chat/completions",
                          json={"model": "served", "messages": later[1:]}) as r:
            assert r.headers["X-Model-Route"] == "large"   # the same opening
        assert (await _chat(s, base, "hello"))[0] == "small"   # another conversation
        asked = {"X-Session-ID": "s1"}
        assert (await _chat(s, base, "prose", tools=TOOLS, headers=asked))[0] == "escalated"
        assert (await _chat(s, base, "new", headers=asked))[0] == "large"
        assert (await _chat(s, base, "new", headers={**asked, "X-Model-Route": "small"}))[0] \
            == "small"   # the client may still choose

    _run(scenario)


def test_a_session_both_models_answered_counts_once():
    """Under the served name's row: the control plane adds the rows up."""
    async def scenario(s, base, gw, seen):
        asked = {"X-Session-ID": "s1"}
        assert (await _chat(s, base, "hi", headers=asked))[0] == "small"
        assert (await _chat(s, base, "x" * 500, headers=asked))[0] == "large"
        rows = {c["model"]: (c["requests"], c["sessions"])
                for c in gw.meter.snapshot()["counters"]}
        assert rows == {"small/served": (1, 0), "served": (1, 1)}

    _run(scenario)


def test_one_keys_escalation_never_moves_another_keys_turns():
    async def scenario(s, base, gw, seen):
        asked = {"X-Session-ID": "s1"}
        assert (await _chat(s, base, "prose", tools=TOOLS, headers={**FAST, **asked}))[0] \
            == "escalated"
        assert (await _chat(s, base, "new", headers={**STANDARD, **asked}))[0] == "small"
        assert (await _chat(s, base, "new", headers={**FAST, **asked}))[0] == "large"
        # the same opening, with no session
        assert (await _chat(s, base, "prose", tools=TOOLS, headers=FAST))[0] == "escalated"
        assert (await _chat(s, base, "prose", headers=STANDARD))[0] == "small"
        assert (await _chat(s, base, "prose", headers=FAST))[0] == "large"

    _run(scenario, key_set=KEY_SET)


def test_the_size_rule_reads_the_clients_body_not_the_rewrites():
    """A body just under the limit stays small though the filled-in settings pass it."""
    maker = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0}

    async def scenario(s, base, gw, seen):
        ask = "x" * (400 - len(json.dumps(
            {"model": "served", "messages": [{"role": "user", "content": ""}]})))
        assert (await _chat(s, base, ask))[0] == "small"
        assert len(json.dumps(seen["small bodies"][0])) > 400

    _run(scenario, rewrites=Rewrites(sampling=maker))


def test_a_probe_reaches_both_models_and_keeps_the_small_ones_apart():
    async def scenario(s, base, gw, seen):
        async with s.post(f"{base}/gateway/probe", json=PROBE, headers=ADMIN) as r:
            got = await r.json()
        assert {k: [rep["status"] for rep in v.values()] for k, v in got.items()} == {
            "replies": [200], "small": [200]}
        (large,), (small,) = got["replies"].values(), got["small"].values()
        assert "from large" in json.dumps(large) and "from small" in json.dumps(small)
        assert gw.meter.snapshot()["counters"] == []

    _run(scenario)


def test_a_probe_skips_an_unhealthy_small_model():
    async def scenario(s, base, gw, seen):
        async with s.post(f"{base}/gateway/probe", json=PROBE, headers=ADMIN) as r:
            assert (await r.json())["small"] == {}

    _run(scenario, small_up=False)


def test_a_bare_request_reaches_both_models_with_the_same_settings():
    maker = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0}

    async def scenario(s, base, gw, seen):
        assert (await _chat(s, base, "hi"))[0] == "small"
        assert (await _chat(s, base, "x" * 500))[0] == "large"
        sent = [{k: b.get(k) for k in maker} for b in (*seen["small bodies"],
                                                       *seen["large bodies"])]
        assert sent == [maker, maker]

    _run(scenario, rewrites=Rewrites(sampling=maker))


def test_a_gateway_without_a_small_model_reports_no_routing():
    gw = Gateway(["http://127.0.0.1:1"], served_name="served")
    assert (gw.small, "model-routing" in gw.capabilities) == (None, False)


# ---------------------------------------------------------------- the rule -- #

_RULE = ModelRouting(max_bytes=100)


@pytest.mark.parametrize(
    ("req", "size", "headers", "route"),
    [
        ({"messages": []}, 100, {}, "small"),
        ({"messages": []}, 101, {}, "large"),
        ({"tools": TOOLS}, 50, {}, "checked"),
        ({"tools": TOOLS, "tool_choice": "none"}, 50, {}, "small"),
        ({"tools": TOOLS, "stream": True}, 50, {}, "large"),
        ({"tools": TOOLS, "stream": True}, 50, {"X-Model-Route": "small"}, "small"),
        ({"tools": TOOLS}, 500, {"X-Model-Route": "Small"}, "checked"),
        ({"messages": []}, 50, {"X-Model-Route": "large"}, "large"),
        ("not a dict", 50, {}, "large"),
    ],
)
def test_the_rule(req, size, headers, route):
    assert _RULE.route("/v1/chat/completions", req, headers, size) == route


def test_an_escalated_conversation_goes_to_the_large_model_whatever_its_size():
    rule = ModelRouting(max_bytes=100)
    rule.escalate("c1")
    assert rule.route("/v1/chat/completions", {}, {}, 10, "c1") == "large"
    assert rule.route("/v1/chat/completions", {}, {"X-Model-Route": "small"}, 10, "c1") \
        == "small"
    assert rule.route("/v1/chat/completions", {}, {}, 10, "c2") == "small"
    assert rule.route("/v1/chat/completions", {}, {}, 10) == "small"   # no conversation


def test_the_last_escalated_conversations_are_remembered():
    rule = ModelRouting(max_bytes=100, max_escalated=2)
    for conversation in ("c1", "c2"):
        rule.escalate(conversation)
    rule.route("/v1/chat/completions", {}, {}, 10, "c1")   # seen again: kept
    rule.escalate("c3")
    assert [rule.route("/v1/chat/completions", {}, {}, 10, c) for c in ("c1", "c2", "c3")] \
        == ["large", "small", "large"]


def test_only_chat_completions_are_routed():
    assert _RULE.route("/v1/messages", {"messages": []}, {}, 10) == "large"


@pytest.mark.parametrize(
    ("message", "valid"),
    [
        ({"tool_calls": [CALL]}, True),
        ({"tool_calls": [{"function": {"name": "read_file", "arguments": "{}"}}]}, True),
        ({"tool_calls": [{"function": {"name": "other", "arguments": "{}"}}]}, False),
        ({"tool_calls": [{"function": {"name": "read_file", "arguments": "{"}}]}, False),
        ({"tool_calls": [{"function": {"name": "read_file", "arguments": {}}}]}, False),
        ({"content": "I would read a.py"}, False),
        ({"tool_calls": "nope"}, False),
    ],
)
def test_a_valid_tool_call(message, valid):
    body = json.dumps({"choices": [{"message": message}]}).encode()
    assert calls_a_tool({"tools": TOOLS}, body) is valid


def test_an_answer_that_is_not_json_has_no_tool_call():
    assert not calls_a_tool({"tools": TOOLS}, b"<html>")


# ----------------------------------------------------------------- the CLI -- #


def test_the_cli_sets_up_model_routing():
    launch = launch_from(
        ["--targets", "http://127.0.0.1:8801", "--small-targets", "http://127.0.0.1:8802",
         "--small-backend", "-m vllm.entrypoints.openai.api_server --port 8802",
         "--", "python", "-m", "vllm"],
        {"PANOFABRIC_GATEWAY_SMALL_MAX_BYTES": "2048"})
    assert launch.gateway.small is not None
    assert launch.gateway.small.targets == ["http://127.0.0.1:8802"]
    assert launch.gateway.model_routing.max_bytes == 2048
    assert launch.small_backend == [sys.executable, "-m", "vllm.entrypoints.openai.api_server",
                                    "--port", "8802"]


@pytest.mark.parametrize(
    ("argv", "env"),
    [
        (["--small-backend", "-m x"], {}),   # no small targets
        (["--small-targets", "http://127.0.0.1:2"], {"PANOFABRIC_GATEWAY_SMALL_MAX_BYTES": "0"}),
        (["--small-targets", "http://127.0.0.1:2"], {"PANOFABRIC_GATEWAY_SMALL_MAX_BYTES": "lots"}),
    ],
)
def test_the_cli_refuses_a_bad_routing_setting(argv, env):
    with pytest.raises(SystemExit) as exited:
        launch_from(["--targets", "http://127.0.0.1:1", *argv, "--", "python"], env)
    assert exited.value.code == 2
