# Copyright (c) Panocular AI.
#
# What the gateway changes in a request before forwarding it, and which model it is
# metered under. Each is set at launch through the environment:
#
# Priority tiers (PANOFABRIC_GATEWAY_PRIORITY=on, for a backend that schedules by
# priority: vLLM's --scheduling-policy priority, which runs a lower value first). A
# key-set entry's `tier` sets the request's priority: fast -1, standard (no tier) 0,
# flex 1. vLLM reads it from the X-Vllm-Priority header, over the body's `priority`,
# on chat, completions, responses and the APIs that run through chat (Messages,
# Cohere chat, /invocations): the gateway sets that header on every request. The
# routes that read it from the body only (BODY_PRIORITY_ROUTES) get the body's
# `priority` set too, re-serialised only when it changes. Whatever the client sent is
# overwritten, so no client can move itself up the queue. Ordering only: every tier
# shares the in-flight cap.
#
# Whether or not priority is on, the client's own copies of the headers the backend
# would read in place of the gateway's decisions are dropped (DROPPED_HEADERS): the
# priority header, and SageMaker's adapter headers, from which /invocations takes the
# model over the body's `model` (which metering reads). A client names its adapter in
# the body's `model`.
#
# Adapter metering (PANOFABRIC_GATEWAY_ADAPTERS, a JSON list of the adapters' served
# names). A request whose body the gateway reads is metered under that body's `model`
# when it is one of them, else under the base model's served name, so a client
# cannot make up rows.

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass

PRIORITY_ENV = "PANOFABRIC_GATEWAY_PRIORITY"
ADAPTERS_ENV = "PANOFABRIC_GATEWAY_ADAPTERS"

PRIORITY_HEADER = "X-Vllm-Priority"
# Lower-case, as matched against a client's headers in any casing.
DROPPED_HEADERS = frozenset({
    PRIORITY_HEADER.lower(), "x-amzn-sagemaker-adapter-identifier",
    "x-amzn-sagemaker-adapter-alias",
})
# The routes on which the image's vLLM reads a request's priority from its body only:
# the batched chat, generative scoring, and token-in/token-out generation (off unless
# the backend's environment turns it on).
BODY_PRIORITY_ROUTES = frozenset({
    "/v1/chat/completions/batch", "/generative_scoring", "/inference/v1/generate",
})
TIERS = ("fast", "flex")
_PRIORITY = {"fast": -1, None: 0, "flex": 1}


@dataclass(frozen=True)
class Rewrites:
    """What the gateway changes in a request (see the module comment): whether it sets
    `priority`, and the served names of the adapters it meters apart."""

    priority: bool = False
    adapters: frozenset[str] = frozenset()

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
        forwarded; None when it goes as it came (already at its tier's priority
        included: an integer, never a look-alike such as true or 1.0)."""
        if not self.reads(path) or not isinstance(req, dict):
            return None
        want, sent = _PRIORITY[tier], req.get("priority")
        if type(sent) is int and sent == want:
            return None
        return {**req, "priority": want}

    def metered_model(self, req: object, base: str) -> str:
        """The model a request whose parsed body is `req` is metered under: its `model`
        when that is a listed adapter, else `base`."""
        model = req.get("model") if isinstance(req, dict) else None
        return model if isinstance(model, str) and model in self.adapters else base


def rewrites_from(env: Mapping[str, str]) -> Rewrites:
    """The rewrites the environment sets. Raises ValueError naming the setting that does
    not read: a gateway never serves with a setting it could not read."""
    priority = env.get(PRIORITY_ENV) or "off"
    if priority not in ("on", "off"):
        raise ValueError(f"{PRIORITY_ENV} must be on or off, not {priority!r}")
    return Rewrites(priority=priority == "on",
                    adapters=_adapters(env.get(ADAPTERS_ENV) or "[]"))


def _adapters(raw: str) -> frozenset[str]:
    """ADAPTERS_ENV's served names: a JSON list of non-empty strings."""
    try:
        names = json.loads(raw)
    except (ValueError, RecursionError):
        names = None
    if not isinstance(names, list) or not all(isinstance(n, str) and n for n in names):
        raise ValueError(f'{ADAPTERS_ENV} must be a JSON list of served names, such as '
                         f'["support-bot"], not {raw!r}')
    return frozenset(names)
