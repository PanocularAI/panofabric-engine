# Copyright (c) Panocular AI.
#
# An endpoint that may sleep (PANOFABRIC_GATEWAY_SLEEP=on): its gateway serves on with no
# replica behind it. The control plane takes the last one away when nobody asks
# (POST /gateway/targets with an empty list) and starts one again when somebody does.
#
# Asleep, or awake again with no replica that has answered its health check yet:
#   - a request for an answer gets 503 and Retry-After, in the error shape of the API it
#     came on, and is a wake-up call: /gateway/health reports `sleep.waiting` until a
#     replica is up. A push may carry a `note`, why none can start now (no free GPU, say),
#     which that answer then says instead of asking to wait;
#   - GET /v1/models is answered here, so a client can list what the endpoint serves
#     without waking it.
# `sleep.idle_s` in /gateway/health is how long nobody asked: from the last request for an
# answer, or from the end of the last one in progress.
#
# A replica that answered once and fails later is not asleep: its requests go the usual
# way (fleet.py), so one missed health check never turns an endpoint away.
#
# UNAVAILABLE_HEADER goes on every answer that says "not now" for the endpoint's own
# reasons (`starting` here, `full` when every slot is taken, `away` when every replica
# stopped answering, fleet.py), never for the key's limits or the request's faults: what a
# caller with somewhere else to go may go by.

from __future__ import annotations

from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Literal

from aiohttp import web

SLEEP_ENV = "PANOFABRIC_GATEWAY_SLEEP"
UNAVAILABLE_HEADER = "X-PanoFabric-Unavailable"
Unavailable = Literal["starting", "full", "away"]
# When a client may ask again: a model takes one to several minutes to load, and clients
# that wait as told give up after a number of tries.
_RETRY_AFTER_S = 20
_STARTING = "This endpoint was asleep and is starting now. Try again in a few minutes."
_CANNOT_START = "This endpoint is asleep and can't start now: {note}"


class Sleep:
    """What a gateway that may sleep keeps: when somebody last asked for an answer, whether
    one was turned away since the endpoint was last awake, and why it can't wake."""

    def __init__(self, clock: Callable[[], float]) -> None:
        self._clock = clock
        self._asked_at = clock()
        self._waiting = False
        self.note = ""

    def asked(self) -> None:
        """Somebody asks for an answer now, or an answer ended."""
        self._asked_at = self._clock()

    def awake(self) -> None:
        """A replica serves: nobody waits any more."""
        self._waiting, self.note = False, ""

    def report(self) -> dict[str, object]:
        """`sleep` in /gateway/health."""
        return {"waiting": self._waiting, "idle_s": round(self._clock() - self._asked_at, 1)}

    def turn_away(self, path: str) -> web.Response:
        """The answer to a request to `path` while no replica is up, which wakes one."""
        self._waiting = True
        message = _CANNOT_START.format(note=self.note) if self.note else _STARTING
        return not_now(path, message, "endpoint_starting", {UNAVAILABLE_HEADER: "starting"})


def not_now(path: str, message: str, kind: str,
            headers: Mapping[str, str] = MappingProxyType({})) -> web.Response:
    """A 503 that says when to ask again, in the error shape of the API `path` belongs to."""
    if path.startswith("/v1/messages"):
        body = {"type": "error", "error": {"type": "overloaded_error", "message": message}}
    else:
        body = {"error": {"message": message, "type": kind}}
    return web.json_response(body, status=503,
                             headers={"Retry-After": str(_RETRY_AFTER_S), **headers})


def models_answer(names: list[str]) -> web.Response:
    """GET /v1/models, answered by the gateway: the names it serves."""
    return web.json_response({"object": "list", "data": [model_entry(n) for n in names]})


def model_entry(name: str) -> dict[str, object]:
    """A model list's entry for a model no replica was asked about."""
    return {"id": name, "object": "model", "created": 0, "owned_by": "panofabric"}
