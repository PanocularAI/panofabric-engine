# Copyright (c) Panocular AI.
#
# Prefill/decode split (disaggregated serving): two kinds of vLLM server, both started
# with vLLM's NixlConnector (`--kv-transfer-config
# '{"kv_connector":"NixlConnector","kv_role":"kv_both"}'`). The gateway's own targets
# DECODE; `--prefill-targets` names the servers that PREFILL. A generation request
# (chat or completions) is first sent to a prefill server as a one-token,
# non-streamed request asking it to keep the prompt's KV cache for a remote decode
# (`kv_transfer_params.do_remote_decode`). Its answer carries the transfer
# parameters (which engine, which blocks, where to fetch them); the gateway adds
# them to the client's request and sends that to a decode server, which pulls the
# KV cache over NIXL instead of computing the prompt, and streams the answer back
# as usual. Long prompts are then computed on the prefill GPUs, and the decode GPUs
# only generate, so a long prompt arriving no longer stalls every answer being
# generated next to it. The protocol is vLLM's own (its NIXL integration tests'
# proxy).
#
# A prefill that fails (no healthy prefill server, an error, a timeout, an answer
# without transfer parameters) is not the client's failure: the decode server is
# kv_both, so it serves the request whole, prompt included. Every other route goes
# to the decode servers unchanged.

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping

import aiohttp

from panoengine.serve.gateway.bodies import Body
from panoengine.serve.gateway.fleet import DRAIN_S, Fleet

logger = logging.getLogger(__name__)

SPLIT_PATHS = frozenset({"/v1/chat/completions", "/v1/completions"})
TRANSFER = "kv_transfer_params"

# What a prefill request asks of the prefill server (vLLM's NixlConnector fields).
_HANDOFF = {"do_remote_decode": True, "do_remote_prefill": False,
            "remote_engine_id": None, "remote_block_ids": None,
            "remote_host": None, "remote_port": None}
# Sampling settings a one-token prefill refuses or must not see; the decode
# request keeps them.
_DECODE_ONLY = ("stream_options", "min_tokens", "min_completion_tokens")


def prefill_request(req: dict) -> dict:
    """The prefill server's copy of `req`: one token, whole (not streamed), with the
    hand-off asked for."""
    out = {k: v for k, v in req.items() if k not in _DECODE_ONLY}
    out[TRANSFER] = dict(_HANDOFF)
    out["stream"] = False
    out["max_tokens"] = 1
    if "max_completion_tokens" in out:
        out["max_completion_tokens"] = 1
    return out


def split_devices(visible: str | None, prefill: int, decode: int) -> tuple[str, str]:
    """CUDA_VISIBLE_DEVICES for the prefill and the decode server of one machine: the
    first `prefill` GPUs this process sees, then the next `decode`. With nothing set,
    the process sees GPUs 0..n-1."""
    if prefill < 1 or decode < 1:
        raise ValueError("prefill and decode need at least one GPU each")
    ids = ([d.strip() for d in visible.split(",") if d.strip()] if visible
           else [str(i) for i in range(prefill + decode)])
    if len(ids) < prefill + decode:
        raise ValueError(f"{prefill} prefill + {decode} decode GPUs asked for, but "
                         f"CUDA_VISIBLE_DEVICES lists {len(ids)}: {visible}")
    return ",".join(ids[:prefill]), ",".join(ids[prefill:prefill + decode])


class Prefill:
    """The prefill servers: a fleet of their own (health, least-loaded), and how many
    requests were handed off to a decode server and how many were served whole."""

    def __init__(self, targets: list[str], *, health_interval_s: float,
                 clock: Callable[[], float],
                 probe_http: Callable[[], aiohttp.ClientSession]) -> None:
        self.fleet = Fleet(targets, drain_s=DRAIN_S, health_interval_s=health_interval_s,
                           clock=clock, probe_http=probe_http)
        self.handed_off = 0
        self.whole = 0   # served without a hand-off: the prefill failed

    async def handoff(self, http: aiohttp.ClientSession, path: str,
                      headers: Mapping[str, str], body: Body,
                      read_timeout_s: float) -> dict | None:
        """The KV transfer parameters a prefill server answers `body` (a prefill_request)
        with, or None when the request must be served whole (see the module comment)."""
        target = self.fleet.pick()
        if target is None:
            self.whole += 1
            return None
        more, data = body.outgoing()
        flight = self.fleet.begin(target, body.size)
        try:
            async with http.post(
                f"{target}{path}",
                headers={**headers, "Content-Type": "application/json", **more},
                data=data, timeout=aiohttp.ClientTimeout(total=None, connect=10,
                                                         sock_read=read_timeout_s),
            ) as resp:
                answer = await resp.read()
                if resp.status != 200:
                    raise ValueError(f"answered {resp.status}: {answer[:200]!r}")
                params = json.loads(answer).get(TRANSFER)
                if not isinstance(params, dict):
                    raise ValueError("answered without kv_transfer_params")
        except (aiohttp.ClientError, TimeoutError, ValueError) as exc:
            # A request the prefill server refused (a bad body) the decode server
            # refuses as well, with the client's error.
            logger.warning("prefill on %s failed, serving whole: %s", target, exc)
            if isinstance(exc, (aiohttp.ClientError, TimeoutError)) \
                    and target in self.fleet.healthy:
                self.fleet.healthy[target] = False   # re-probed by its health loop
            self.whole += 1
            return None
        finally:
            self.fleet.end(target, flight)
        self.handed_off += 1
        return params

    def report(self) -> dict:
        """For /gateway/health."""
        f = self.fleet
        return {"targets": {t: {"healthy": f.healthy[t], "inflight": f.inflight[t]}
                            for t in f.targets},
                "handed_off": self.handed_off, "whole": self.whole}
