# Copyright (c) Panocular AI.
#
# What the gateway changes in a request before forwarding it, and which model it is
# metered under. Each is set at launch through the environment:
#
# Priority tiers (PANOFABRIC_GATEWAY_PRIORITY=on, for a backend that schedules by
# priority: vLLM's --scheduling-policy priority, which runs a lower value first). A
# key-set entry's `tier` sets the request's priority: fast -1, standard (no tier) 0,
# flex 1. vLLM reads it from the X-Vllm-Priority header, over the body's `priority`,
# on the generation routes (routes.py): the gateway sets that header on every request.
# The routes that read it from the body only (routes.BODY_PRIORITY_ROUTES) get the
# body's `priority` set too, re-serialised only when it changes. Whatever the client
# sent is overwritten (a client's own priority header never reaches a backend, see
# routes.py), so no client can move itself up the queue. Ordering only: every tier
# shares the in-flight cap.
#
# Effort levels (PANOFABRIC_GATEWAY_EFFORTS, a JSON list of the ones the model's chat
# template takes, such as ["low", "medium", "xhigh"]). Clients send levels of their own
# (coding agents ask for "high" unless told otherwise), and a template refuses one it
# does not know, so each request would fail. A level of EFFORT_SCALE the model lacks
# becomes the nearest one it has, the higher of two as near. "none" (do not think) is
# never changed, nor is a level the scale does not know: the model says what is wrong
# with it. Unset, efforts go as they came.
#
# Adapter metering (PANOFABRIC_GATEWAY_ADAPTERS, a JSON list of the adapters' served
# names). A request whose body the gateway reads (routes.SCHEDULED_ROUTES) is metered
# under that body's `model` when it is one of them, else under the base model's served
# name, so a client cannot make up rows.

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass

from panoengine.serve.gateway.routes import BODY_PRIORITY_ROUTES

PRIORITY_ENV = "PANOFABRIC_GATEWAY_PRIORITY"
ADAPTERS_ENV = "PANOFABRIC_GATEWAY_ADAPTERS"
EFFORTS_ENV = "PANOFABRIC_GATEWAY_EFFORTS"

PRIORITY_HEADER = "X-Vllm-Priority"
TIERS = ("fast", "flex")
_PRIORITY = {"fast": -1, None: 0, "flex": 1}
# Reasoning efforts, least first ("none", no reasoning at all, is not a level of it).
EFFORT_SCALE = ("minimal", "low", "medium", "high", "xhigh", "max")
# Where each API carries its effort: a field of the body, or one inside an object of it.
_EFFORT_FIELD = {"/v1/chat/completions": (None, "reasoning_effort"),
                 "/v1/responses": ("reasoning", "effort"),
                 "/v1/messages": ("output_config", "effort")}


@dataclass(frozen=True)
class Rewrites:
    """What the gateway changes in a request (see the module comment): whether it sets
    `priority`, the served names of the adapters it meters apart, and the efforts the
    model takes (empty: not known, so none is changed)."""

    priority: bool = False
    adapters: frozenset[str] = frozenset()
    efforts: tuple[str, ...] = ()

    def reads(self, path: str) -> bool:
        """Whether a POST to `path` has its body read for its priority (the generation
        routes' bodies are read anyway)."""
        return self.priority and path in BODY_PRIORITY_ROUTES

    def headers(self, tier: str | None) -> dict[str, str]:
        """The headers the gateway sets on a request from a key of `tier` (None:
        standard): its priority, when priority is on."""
        return {PRIORITY_HEADER: str(_PRIORITY[tier])} if self.priority else {}

    def rewritten(self, path: str, req: object, *, tier: str | None) -> dict | None:
        """`req`, a request to `path` from a key of `tier` (None: standard), as it is
        forwarded; None when it goes as it came."""
        if not isinstance(req, dict):
            return None
        edits = {**self._priority_edit(path, req, tier), **self._effort_edit(path, req)}
        return {**req, **edits} if edits else None

    def _priority_edit(self, path: str, req: dict, tier: str | None) -> dict:
        """The body's `priority` for a key of `tier`; nothing when it has it already (an
        integer, never a look-alike such as true or 1.0) or the route takes none."""
        want, sent = _PRIORITY[tier], req.get("priority")
        if not self.reads(path) or (type(sent) is int and sent == want):
            return {}
        return {"priority": want}

    def _effort_edit(self, path: str, req: dict) -> dict:
        """The body's field with an effort the model takes; nothing when it needs none."""
        if not self.efforts or path not in _EFFORT_FIELD:
            return {}
        holder, field = _EFFORT_FIELD[path]
        inside = req if holder is None else req.get(holder)
        sent = inside.get(field) if isinstance(inside, dict) else None
        want = nearest_effort(sent, self.efforts)
        if want == sent:
            return {}
        return {field: want} if holder is None else {holder: {**inside, field: want}}

    def metered_model(self, req: object, base: str) -> str:
        """The model a request whose parsed body is `req` is metered under: its `model`
        when that is a listed adapter, else `base`."""
        model = req.get("model") if isinstance(req, dict) else None
        return model if isinstance(model, str) and model in self.adapters else base


def nearest_effort(sent: object, efforts: tuple[str, ...]) -> object:
    """`sent`, or the nearest of `efforts` on EFFORT_SCALE when it is a level of that
    scale that is not one of them (the higher of two as near)."""
    if not isinstance(sent, str) or sent in efforts or sent not in EFFORT_SCALE:
        return sent
    at = EFFORT_SCALE.index(sent)
    return min(efforts, key=lambda e: (abs(EFFORT_SCALE.index(e) - at), -EFFORT_SCALE.index(e)))


def rewrites_from(env: Mapping[str, str]) -> Rewrites:
    """The rewrites the environment sets. Raises ValueError naming the setting that does
    not read: a gateway never serves with a setting it could not read."""
    priority = env.get(PRIORITY_ENV) or "off"
    if priority not in ("on", "off"):
        raise ValueError(f"{PRIORITY_ENV} must be on or off, not {priority!r}")
    return Rewrites(priority=priority == "on",
                    adapters=frozenset(_names(env, ADAPTERS_ENV, "served names",
                                              "support-bot")),
                    efforts=_efforts(env))


def _efforts(env: Mapping[str, str]) -> tuple[str, ...]:
    """EFFORTS_ENV's levels, each one of EFFORT_SCALE."""
    efforts = tuple(_names(env, EFFORTS_ENV, "effort levels", "medium"))
    if unknown := [e for e in efforts if e not in EFFORT_SCALE]:
        raise ValueError(f"{EFFORTS_ENV} takes {', '.join(EFFORT_SCALE)}, not {unknown[0]!r}")
    return efforts


def _names(env: Mapping[str, str], name: str, what: str, example: str) -> list[str]:
    """The setting `name`: a JSON list of non-empty strings, empty when it is unset."""
    raw = env.get(name) or "[]"
    try:
        names = json.loads(raw)
    except (ValueError, RecursionError):
        names = None
    if not isinstance(names, list) or not all(isinstance(n, str) and n for n in names):
        raise ValueError(f'{name} must be a JSON list of {what}, such as ["{example}"], '
                         f'not {raw!r}')
    return names
