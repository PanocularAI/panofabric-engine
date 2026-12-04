# Copyright (c) Panocular AI.
#
# What the gateway changes in a request before forwarding it, and which model it is
# metered under. Each is set at launch through the environment:
#
# Priority tiers (PANOFABRIC_GATEWAY_PRIORITY=on, for a backend that schedules by
# priority: vLLM's --scheduling-policy priority, which runs a lower value first). A
# key-set entry's `tier` sets the request's `priority`: fast -1, standard (no tier) 0,
# flex 1, on every route the backend takes one on (PRIORITY_ROUTES). Whatever the
# client sent is overwritten, so no client can move itself up the queue. A route that
# takes no priority (the Messages API) runs every tier at the standard 0. Ordering
# only: every tier shares the in-flight cap.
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

# The routes whose requests the image's vLLM reads a top-level `priority` from: the
# generation APIs, the batched chat, generative scoring and SageMaker's /invocations
# (which runs any of them), and two that are off unless the backend's environment
# turns them on (Cohere's chat, token-in/token-out generation).
PRIORITY_ROUTES = frozenset({
    "/v1/chat/completions", "/v1/completions", "/v1/responses",
    "/v1/chat/completions/batch", "/generative_scoring", "/invocations",
    "/cohere/v2/chat", "/inference/v1/generate",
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
        return self.priority and path in PRIORITY_ROUTES

    def rewritten(self, path: str, req: object, *, tier: str | None) -> dict | None:
        """`req`, a request to `path` from a key of `tier` (None: standard), as it is
        forwarded; None when it goes as it came."""
        if not self.reads(path) or not isinstance(req, dict):
            return None
        return {**req, "priority": _PRIORITY[tier]}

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
