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
#
# Sampling settings (PANOFABRIC_GATEWAY_MODEL, the model the endpoint serves: a Hub repo
# or a directory; PANOFABRIC_GATEWAY_MODEL_REVISION, its revision). A chat or text
# completion that leaves out a sampling setting gets the value the gateway holds, so
# every engine behind the name samples alike: vLLM fills in the model maker's values from
# its generation_config.json, llama.cpp's server and mlx-lm values of their own. The values
# are vLLM's own (temperature 1, top_p 1, top_k 0 = off, min_p 0) with the ones the
# maker's file sets over them, as vLLM reads that file (its temperature, top_p, top_k,
# min_p, the three penalties, and max_new_tokens as max_tokens), so a vLLM replica answers
# a filled-in request as it answered the bare one. Without the maker's max_new_tokens,
# max_tokens stays unset: vLLM's own is the rest of the context, which only the server can
# count; a text completion that leaves max_tokens out gets vLLM's 16 for that route
# (OpenAI's old default). A value the client sent is never changed; null counts as left
# out, as vLLM counts it, and a chat request's max_completion_tokens as its max_tokens.
# The file is read once at launch, as the server reads it: the Hub's cache and settings
# (HF_HOME, HF_TOKEN, HF_ENDPOINT, HF_HUB_OFFLINE) apply. A file that cannot be read
# leaves every request as it came (with a warning in the log); a model that has none gets
# vLLM's values. The small model in front (model_routing.py) gets the same values: one
# name, one set of settings. A companion model never does.
# shortcut: chat and text completions only; the Messages and Responses APIs name their
# settings apart, add them when an engine other than vLLM serves those routes.
# shortcut: a repo without generation_config.json gets vLLM's values, though vLLM reads
# the rare sampling setting of an old model's config.json; read that file too if one needs it.

from __future__ import annotations

import json
import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from panoengine.serve.gateway.routes import BODY_PRIORITY_ROUTES

logger = logging.getLogger(__name__)

PRIORITY_ENV = "PANOFABRIC_GATEWAY_PRIORITY"
ADAPTERS_ENV = "PANOFABRIC_GATEWAY_ADAPTERS"
EFFORTS_ENV = "PANOFABRIC_GATEWAY_EFFORTS"
MODEL_ENV = "PANOFABRIC_GATEWAY_MODEL"
REVISION_ENV = "PANOFABRIC_GATEWAY_MODEL_REVISION"

PRIORITY_HEADER = "X-Vllm-Priority"
TIERS = ("fast", "flex")
_PRIORITY = {"fast": -1, None: 0, "flex": 1}
# Reasoning efforts, least first ("none", no reasoning at all, is not a level of it).
EFFORT_SCALE = ("minimal", "low", "medium", "high", "xhigh", "max")
# Where each API carries its effort: a field of the body, or one inside an object of it.
_EFFORT_FIELD = {"/v1/chat/completions": (None, "reasoning_effort"),
                 "/v1/responses": ("reasoning", "effort"),
                 "/v1/messages": ("output_config", "effort")}
# Sampling settings (see the module comment): the routes that get them, vLLM's values for a
# request and a model that set none, and what vLLM takes from generation_config.json
# (its name there: the request's).
_COMPLETIONS = "/v1/completions"
_SAMPLING_ROUTES = frozenset({"/v1/chat/completions", _COMPLETIONS})
_COMPLETION_MAX_TOKENS = 16
VLLM_SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0}
_FROM_GENERATION_CONFIG = {
    **{name: name for name in ("temperature", "top_p", "top_k", "min_p", "repetition_penalty",
                               "presence_penalty", "frequency_penalty")},
    "max_new_tokens": "max_tokens",
}


@dataclass(frozen=True)
class Rewrites:
    """What the gateway changes in a request (see the module comment): whether it sets
    `priority`, the served names of the adapters it meters apart, the efforts the
    model takes (empty: not known, so none is changed) and its sampling settings."""

    priority: bool = False
    adapters: frozenset[str] = frozenset()
    efforts: tuple[str, ...] = ()
    # The sampling settings a request that leaves them out gets (empty: none).
    sampling: Mapping[str, float] = field(default_factory=dict)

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
        edits = {**self._priority_edit(path, req, tier), **self._effort_edit(path, req),
                 **self._sampling_edit(path, req)}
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

    def _sampling_edit(self, path: str, req: dict) -> dict:
        """The sampling settings `req` leaves out, with their values."""
        if path not in _SAMPLING_ROUTES or not self.sampling:
            return {}
        values = dict(self.sampling)
        if path == _COMPLETIONS and "max_tokens" not in req:
            values["max_tokens"] = _COMPLETION_MAX_TOKENS
        sent = {k for k, v in req.items() if v is not None}
        if "max_completion_tokens" in sent:   # what vLLM reads first
            sent.add("max_tokens")
        return {k: v for k, v in values.items() if k not in sent}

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


def read_sampling(env: Mapping[str, str]) -> dict[str, float]:
    """The sampling settings of the model MODEL_ENV names (see the module comment);
    empty when it names none, or its generation_config.json cannot be read."""
    model = env.get(MODEL_ENV)
    if not model:
        return {}
    try:
        config = _generation_config(model, env.get(REVISION_ENV) or None)
    except (OSError, ValueError, RecursionError, ImportError) as err:
        logger.warning("sampling settings: %s's generation_config.json cannot be read (%s); "
                       "requests go as they came", model, err)
        return {}
    return sampling_from(config)


def sampling_from(config: object) -> dict[str, float]:
    """The sampling settings from a generation_config.json's contents: vLLM's, with each
    number the file sets over them. Raises ValueError for a file that is not an object."""
    if not isinstance(config, dict):
        raise ValueError("generation_config.json is not a JSON object")
    given = {name: config[key] for key, name in _FROM_GENERATION_CONFIG.items()
             if _a_number(config.get(key))}
    return {**VLLM_SAMPLING, **given}


def _a_number(value: object) -> bool:
    return (isinstance(value, int | float) and not isinstance(value, bool)
            and math.isfinite(value))


def _generation_config(model: str, revision: str | None) -> object:
    """`model`'s generation_config.json, parsed: from its directory, else through the
    Hub's cache. {} when the model has none."""
    if Path(model).is_dir():
        path = Path(model) / "generation_config.json"
        return json.loads(path.read_text()) if path.is_file() else {}
    # imported here: only a model named by its Hub repo needs them
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import RemoteEntryNotFoundError
    try:
        path = Path(hf_hub_download(model, "generation_config.json", revision=revision))
    except RemoteEntryNotFoundError:   # the Hub says the repo has none
        return {}
    return json.loads(path.read_text())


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
