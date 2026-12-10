# Copyright (c) Panocular AI.
#
# Model routing: one served name over two fleets, a small model's and a large one's
# (the gateway's own targets). Only chat completions are routed; every other route
# goes to the large model.
#
# A chat completion goes to the small model when its body is at most `max_bytes` (a
# short prompt), else to the large one. A client may choose with the X-Model-Route
# header: `large`, or `small` whatever the body's size.
#
# Escalation: a non-streamed chat completion that offers tools is held at the gateway
# until the small model's answer is whole. When that answer is not a 2xx JSON answer,
# or none of its tool calls names an offered tool with arguments that are a JSON
# object, the request is sent again to the large model and the client gets the large
# model's answer. A prose answer to a request that offered tools escalates too. A
# streamed answer reaches the client as it comes and cannot be taken back, so a
# streamed request that offers tools goes to the large model; one without tools follows
# the size rule. A small fleet with no healthy replica, or no room, sends everything to
# the large model.
#
# ponytail: a body-size rule, not a classifier; a small classifier on the prompt is the
# upgrade once routed traffic shows where size misjudges.

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from panoengine.serve.metering import parse_json

ROUTE_HEADER = "X-Model-Route"
CHAT = "/v1/chat/completions"
# Where a request goes: the large model, the small one as it answers, or the small one
# with its answer checked first (see the module comment).
Route = Literal["large", "small", "checked"]


@dataclass(frozen=True)
class ModelRouting:
    """The rule: chat completions of at most `max_bytes` go to the small model."""

    max_bytes: int

    def route(self, path: str, req: object, headers: Mapping[str, str],
              size: int) -> Route:
        """Where a request for `path` (its body parsed: `req`, `size` bytes) goes."""
        if path != CHAT or not isinstance(req, dict):
            return "large"
        asked = headers.get(ROUTE_HEADER, "").strip().lower()
        if asked == "large" or (asked != "small" and size > self.max_bytes):
            return "large"
        if not offered_tools(req):
            return "small"
        if req.get("stream"):
            return "small" if asked == "small" else "large"
        return "checked"


@dataclass
class RouteCounts:
    """Chat completions answered by each model: `small`, `large` (sent there by the
    rule), and `escalated` (tried on the small model, answered by the large one)."""

    small: int = 0
    large: int = 0
    escalated: int = 0


def offered_tools(req: dict) -> frozenset[str]:
    """The function names a chat completion request offers the model: none when it
    offers none or says tool_choice none."""
    tools = req.get("tools")
    choice = req.get("tool_choice")
    if not isinstance(tools, list) or choice == "none":
        return frozenset()
    names = set()
    for tool in tools:
        fn = tool.get("function") if isinstance(tool, dict) else None
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            names.add(fn["name"])
    return frozenset(names)


def calls_a_tool(req: dict, body: bytes) -> bool:
    """Whether a chat completion answer (`body`) to `req` has a tool call naming one of
    the offered tools with arguments that are a JSON object."""
    offered = offered_tools(req)
    try:
        answer = parse_json(body)
    except ValueError:
        return False
    choices = answer.get("choices") if isinstance(answer, dict) else None
    for choice in choices if isinstance(choices, list) else []:
        message = choice.get("message") if isinstance(choice, dict) else None
        calls = message.get("tool_calls") if isinstance(message, dict) else None
        for call in calls if isinstance(calls, list) else []:
            fn = call.get("function") if isinstance(call, dict) else None
            if isinstance(fn, dict) and fn.get("name") in offered \
                    and _an_object(fn.get("arguments")):
                return True
    return False


def _an_object(arguments: object) -> bool:
    """Whether a tool call's arguments (a JSON string, as chat sends them) are an object."""
    if not isinstance(arguments, str):
        return False
    try:
        return isinstance(json.loads(arguments), dict)
    except (ValueError, RecursionError):
        return False
