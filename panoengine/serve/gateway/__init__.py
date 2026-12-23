# Copyright (c) Panocular AI.
#
# The inference gateway: an OpenAI-compatible reverse proxy in front of a set of
# vLLM replica islands, with key auth, per-key rate limits, usage metering, fleet
# routing and fleet metrics. Run it with `python -m panoengine.serve.gateway`
# (see cli.py). Modules, by concern:
#   app.py            the aiohttp app: request handling, forwarding, admin routes
#   keys.py           who may call: key set by digest, pseudo-keys, rate limits
#   connections.py    client connections: how many are open, how long without a request
#   bodies.py         request bodies: how slowly one may arrive, how many are in memory
#   fleet.py          where requests go: targets, health, draining, picking
#   fleet_metrics.py  the fleet's merged Prometheus metrics
#   latency.py        how long each replica takes to answer, streamed and whole apart
#   prefix.py         prefix routing's key: the head of a prompt, digested
#   sessions.py       which requests are one session: X-Session-ID, coding agents' headers
#   cost.py           per-token prices, and the cost each answer reports
#   probe.py          the control plane's own request to every replica
#   rewrite.py        a request's priority by its key's tier, and the adapter it is
#                     metered under
#   colocated.py      co-located mode: the backend runs as the gateway's child
#   model_routing.py  one served name over a small and a large model, with escalation
#   capture.py        trace capture: chat answers saved as fine-tuning lines, off by default
#   cli.py            the command line
# This package re-exports the names callers import from `panoengine.serve.gateway`.

from panoengine.serve.gateway.app import (
    GATEWAY_VERSION,
    REQUEST_ID_HEADER,
    Gateway,
    request_ids,
)
from panoengine.serve.gateway.cli import main
from panoengine.serve.gateway.colocated import split_backend_argv
from panoengine.serve.gateway.fleet_metrics import merge_metrics, monotonic_only
from panoengine.serve.gateway.keys import (
    ADMIN_KEY_ID,
    OPEN_KEY_ID,
    PLAYGROUND_KEY_ID,
    KeyEntry,
    KeyRateLimiter,
    key_digest,
    parse_key_set,
    upstream_key_middleware,
)
from panoengine.serve.gateway.sessions import SESSION_HEADER

__all__ = [
    "ADMIN_KEY_ID",
    "GATEWAY_VERSION",
    "OPEN_KEY_ID",
    "PLAYGROUND_KEY_ID",
    "REQUEST_ID_HEADER",
    "SESSION_HEADER",
    "Gateway",
    "KeyEntry",
    "KeyRateLimiter",
    "key_digest",
    "main",
    "merge_metrics",
    "monotonic_only",
    "parse_key_set",
    "request_ids",
    "split_backend_argv",
    "upstream_key_middleware",
]
