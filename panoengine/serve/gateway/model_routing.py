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
# A conversation that was escalated stays with the large model: its later turns go there
# whatever their size (unless the client asks for `small`). A conversation is what names
# routing takes it to be (app.py): its session (sessions.py), else its opening
# (prefix.py), each within the inference key that sends it, so one key's escalation
# never moves another's turns nor tells it what another sent. The gateway remembers the
# last MAX_ESCALATED of them, each as a digest of its key (a session id is the client's
# to choose, of any length).
#
# The small model's answers are metered under SMALL_PREFIX + the served name, its own row,
# so each model's answer checks (answers.py) and tokens are counted apart. A session is
# counted under the served name's row whichever model answered it, as one session.
#
# ponytail: a body-size rule, not a classifier; a small classifier on the prompt is the
# upgrade once routed traffic shows where size misjudges.

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

from panoengine.serve.metering import parse_json

ROUTE_HEADER = "X-Model-Route"
CHAT = "/v1/chat/completions"
SMALL_PREFIX = "small/"
# Escalated conversations remembered (see the module comment): some 15 MB.
MAX_ESCALATED = 100_000
# Where a request goes: the large model, the small one as it answers, or the small one
# with its answer checked first (see the module comment).
Route = Literal["large", "small", "checked"]


@dataclass(frozen=True)
class ModelRouting:
    """The rule: chat completions of at most `max_bytes` go to the small model, unless
    their conversation was escalated (`escalated`: their digests, the last seen last)."""

    max_bytes: int
    max_escalated: int = MAX_ESCALATED
    escalated: OrderedDict[bytes, None] = field(default_factory=OrderedDict)

    def route(self, path: str, req: object, headers: Mapping[str, str],
              size: int, conversation: str | None = None) -> Route:
        """Where a request for `path` (its body parsed: `req`, `size` bytes) of
        `conversation` (None: it has no key) goes."""
        if path != CHAT or not isinstance(req, dict):
            return "large"
        asked = headers.get(ROUTE_HEADER, "").strip().lower()
        if asked == "large" or (asked != "small" and (size > self.max_bytes
                                                      or self._stays_large(conversation))):
            return "large"
        if not offered_tools(req):
            return "small"
        if req.get("stream"):
            return "small" if asked == "small" else "large"
        return "checked"

    def escalate(self, conversation: str | None) -> None:
        """Send `conversation`'s later turns to the large model."""
        if conversation is None:
            return
        seen = _digest(conversation)
        self.escalated[seen] = None
        self.escalated.move_to_end(seen)
        if len(self.escalated) > self.max_escalated:
            self.escalated.popitem(last=False)

    def _stays_large(self, conversation: str | None) -> bool:
        seen = None if conversation is None else _digest(conversation)
        if seen is None or seen not in self.escalated:
            return False
        self.escalated.move_to_end(seen)   # the last seen are kept
        return True


def _digest(conversation: str) -> bytes:
    # surrogatepass: a key may carry a lone surrogate from the body's JSON (prefix.py)
    return hashlib.blake2b(conversation.encode("utf-8", "surrogatepass"),
                           digest_size=16).digest()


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
