# Copyright (c) Panocular AI.
#
# Distributed-inference gateway: an OpenAI-compatible reverse proxy in
# front of a set of vLLM replica islands. One public port; requests
# are routed to the healthy target with the fewest in-flight requests
# (least-loaded — decode time varies wildly with sequence length, so
# round-robin skews badly). Streaming responses pass through chunk-by-chunk.
# This module is the aiohttp app: a request is authenticated (keys.py), rate
# limited, admitted, routed (fleet.py) and forwarded, with retries; plus the
# admin routes and the fleet's /metrics (fleet_metrics.py).
#
# With `--upstream-key` the backends are dialed with THAT bearer instead of the
# client's (the control plane starts them with VLLM_API_KEY set to it), so a
# replica whose port is publicly reachable — as it is on any cloud launch —
# cannot be used to skip the key check. A request whose backend sends nothing at
# all for --read-timeout-s (env PANOFABRIC_GATEWAY_READ_TIMEOUT_S, default 1800 s:
# a non-streaming answer comes only once the whole generation is done) gets a
# 504. GET /health is the public liveness probe (healthy-target count only);
# GET /gateway/health has the per-target detail, including backend addresses, so
# it takes the admin token.
#
# Upstream key switch: given the earlier gateways' keys too (env
# PANOFABRIC_GATEWAY_UPSTREAM_KEYS_PREVIOUS), a gateway that replaces another first
# switches each replica's guard to its own key, which retires the old one's key there,
# and routes to a replica only once it switched (fleet.py, serve/upstream_guard.py).
# /gateway/health says which targets are `keyed` and which `switchable`. A request a
# replica refuses for that key is retried on another, else answered 503 (retry), never
# with the replica's 401. Only the --targets are keyed (the launch refuses earlier keys
# with small-model or prefill servers, which would keep taking those keys).
#
# TLS (tls.py): launched with a key and a chain, the gateway serves HTTPS from its first
# bind and takes a newer chain for the same key on PUT /gateway/tls/chain (admin token);
# launched with a CA, it reaches https:// backends only if that CA signed them. Launched
# with tether targets, it reaches the replicas under their suffix through the tether.
#
# Usage: every forwarded request is metered per (key, served model) — see
# metering.py, and answers.py for what each finished answer looked like — and the
# control plane pulls the counters from GET /gateway/usage.
# The admin token (the control plane's own credential) may also call /v1/*: its
# GETs (the dashboard's model/metrics panels) are not metered, and anything else
# it sends is the dashboard / CLI playground, metered under `_playground`.
#
# Paths: the gateway forwards only the model API's routes (routes.py) and decides what
# to rewrite, meter and time on the path it forwards; it forwards only a canonical one
# (see _canonical): any other spelling of a route gets 404, and a backend's redirect is
# relayed, never followed. Of a client's headers, only those routes.py lists go on.
#
# A client that hangs up ends its request: the runner cancels its handler (app_runner),
# which closes the backend connection (vLLM then stops generating that answer) and
# frees its in-flight slot. Its usage counts it `incomplete` (see metering.py).
#
# Request ids: every /v1/* answer carries `X-Request-Id`, the client's own when it
# sent a usable one (<= 128 visible ASCII characters), else a fresh one. The backend
# gets that id (a client's with a random suffix, as vLLM uses it as its engine
# request id), so a support report leads to the backend's logs.
#
# Retries and admission: a connect error, or a 502/503 before any byte reached the
# client, is retried on another target, at most twice. A chat stream whose replica fails
# after that is cut, or, with PANOFABRIC_GATEWAY_CONTINUE_ANSWERS=on, goes on once at
# another replica in the same stream (continuation.py). With
# `--max-inflight-per-target N` (or env PANOFABRIC_GATEWAY_MAX_INFLIGHT) a request
# that finds every replica at N in-flight gets 429 + Retry-After instead of
# queueing without bound (admin READS are exempt, so the dashboard still sees a
# saturated fleet; playground chats are not).
#
# Fair shares: with an in-flight cap, the keys that asked for an answer in the last
# SHARING_S share the fleet's slots (see _over_share). While the others ask for little, a
# key may use all but the last eighth; those go to the keys that hold less than their even
# share, and so do the slots that free up then, so a busy key shrinks to its share as
# others ask. A key past its share gets 429 + Retry-After. A key that is alone in asking
# has every slot, and so have an open endpoint's callers together, who can't be told
# apart (nor can plaintext keys). This orders who gets IN: a replica then runs what it has
# in its own order.
#
# Latency: each successful answer is timed per replica, streamed and non-streamed
# apart (latency.py), for /gateway/health and /metrics. Goodput: each timed answer
# that reports its tokens is judged against a first-token and a per-token target
# (`--goodput-first-token-ms`, `--goodput-token-ms`; latency.py), for the same two.
#
# Prefix routing (on unless `--prefix-routing off`): a request without a session
# goes to the replica that holds its prompt prefix while that replica's load allows
# (prefix.py for the key, fleet.py for the rule), so the backend's prefix cache hits.
# Sessions: X-Session-ID, and with agent sessions on the headers coding agents send
# (sessions.py). Load is requests in flight, or their bodies' bytes with load by size
# (fleet.py).
#
# Cost: with prices (cost.py), a metered answer's usage record says what it cost, at
# the prices its key's tier pays. A non-streaming JSON answer is then read whole before
# it is relayed, so its cost header can go out first.
#
# Rewrites (rewrite.py): the priority a key's tier sets, which adapter a request is
# metered under, and the sampling settings a request leaves out.
#
# Model routing (model_routing.py; on with small targets): one served name over a small
# model's fleet and the large one's, with a request escalated to the large model when the
# small one's answer offered tools and called none. The small model's answers are metered
# under a row of their own; an escalated conversation stays with the large model.
#
# Stored responses: the replicas keep none (vLLM stores Responses only when started
# with VLLM_ENABLE_RESPONSES_API_STORE=1, which the engine never sets, and then in one
# server's memory), so a Responses request naming `previous_response_id` gets a 400
# saying so from the gateway, not a 404 from whichever replica it reached.
#
# Prefill/decode split (disagg.py): with prefill targets, a generation request is
# prefilled on one of them first and its KV cache handed to the decode target it is
# routed to as usual; its in-flight slot there is held from the start.
#
# Inline images (images.py): a forwarded request with a base64 image that is not a PNG,
# JPEG, WebP or GIF gets a 400 from the gateway, on every route it forwards; on a pooling
# route, so does one with any video or audio.
#
# Trace capture (capture.py; launched with PANOFABRIC_GATEWAY_CAPTURE_DIR, off until the
# control plane turns it on with PUT /gateway/capture): each chat or Messages answer that
# finished on its own is written as a fine-tuning line, from the client's own request and
# the answer as relayed. DELETE /gateway/capture deletes the file; GET /gateway/usage
# reports its state as `capture`.
#
# Open connections and request bodies are bounded (connections.py, bodies.py): how many
# connections are open, how long a request's headers and body may take to arrive, and how
# many bytes of bodies are held in memory at once. Nothing there ends a request that is
# being answered.
#
# Sleeping (sleep.py; PANOFABRIC_GATEWAY_SLEEP=on): the control plane may take the last
# replica away; a request for an answer then gets 503 "starting", and one is started.
#
# Companions (on with --companion): other models on the endpoint's GPUs, such as one for
# embeddings and one for reranking, each a server of its own that a request reaches by its
# `model`. Keys held to models, limits, metering (under the companion's name, without a
# price) and the in-flight cap hold for them as for the endpoint's own model. Its settings
# do not: no capture, effort, prefix routing or goodput. The fleet's figures leave them out.
# Names (names.py; pushed with PUT /gateway/names): a `model` that is a name leads to one
# of several endpoints, this one or another's gateway, by weight, and past them to an
# outside provider when none can answer and both the name and the key allow it.
#
# Model lists (keys.py): a key held to models may use those of them this endpoint serves
# (its served name and its adapters, rewrite.py). On every POST it forwards, a request
# naming another model is refused with 403; a missing or null `model` names the served
# name, as vLLM reads it. A model not served gets the same answer as one the key may not
# use, which names neither. On chat (batched too) and Messages, vLLM runs an adapter whose
# name is the type of one of the request's content parts when the request names the base
# model, so such a request is refused too when that adapter is not the key's (see
# _part_types). A body naming `model` twice gets 400: the gateway forwards the client's
# bytes, and a backend's parser may read a different one of the two. Refused requests
# are counted (rejected_total, reason "model") but never metered. The key's GET
# /v1/models answer lists only its models, and its GET /metrics (which names the served
# model and its running adapters) gets the same 403.

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import math
import re
import resource
import secrets
import ssl
import time
from collections import Counter, OrderedDict
from collections.abc import AsyncIterator, Callable, Collection, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, replace
from functools import partial

import aiohttp
from aiohttp import web
from aiohttp.abc import AbstractAccessLogger
from yarl import URL

from panoengine.serve.gateway.answers import AnswerCheck, offered_tools, tally
from panoengine.serve.gateway.bodies import (
    BODY_MEMORY,
    MAX_BODY,
    READ_BUFFER,
    Body,
    BodyMemory,
    BodyRefused,
)
from panoengine.serve.gateway.capture import OPT_OUT_HEADER, Capture, Record, capture_push
from panoengine.serve.gateway.connections import Connections, Runner
from panoengine.serve.gateway.continuation import Events, Sent
from panoengine.serve.gateway.cost import COST_HEADER, Prices, cost_text, priced_body
from panoengine.serve.gateway.disagg import SPLIT_PATHS, TRANSFER, Prefill, prefill_request
from panoengine.serve.gateway.fleet import DRAIN_S, Fleet, InFlight, LoadBy, counted
from panoengine.serve.gateway.fleet_metrics import merge_metrics, monotonic_only
from panoengine.serve.gateway.images import refused_part
from panoengine.serve.gateway.judge import Opening
from panoengine.serve.gateway.keys import (
    ADMIN_KEY_ID,
    OPEN_KEY_ID,
    PASS_HEADER,
    PLAYGROUND_KEY_ID,
    KeyEntry,
    KeyRateLimiter,
    KeyRing,
    KeyTokenLimiter,
    answer_text,
    client_key,
    from_networks,
    names_pass,
    prompt_text,
)
from panoengine.serve.gateway.latency import Kind, Slo, answer_kind
from panoengine.serve.gateway.model_routing import (
    CHAT,
    ROUTE_HEADER,
    SMALL_PREFIX,
    ModelRouting,
    Route,
    RouteCounts,
    calls_a_tool,
)
from panoengine.serve.gateway.names import (
    ENDPOINT_HEADER,
    KEY_REFUSED,
    ROUTED_HEADER,
    SERVED_BY_HEADER,
    Names,
    Outside,
    Target,
    elsewhere,
    outside_headers,
    outside_request,
)
from panoengine.serve.gateway.prefix import PREFIX_CHARS, prefix_key
from panoengine.serve.gateway.probe import probe_body, probe_targets
from panoengine.serve.gateway.recent import (
    HUNG_UP,
    ROWS,
    SAMPLE_S,
    Recent,
    Row,
    engine_gauges,
    speeds,
)
from panoengine.serve.gateway.rewrite import Rewrites
from panoengine.serve.gateway.routes import (
    CLIENT_HEADERS,
    DECISION_ROUTES,
    FORWARDED,
    GENERATION_ROUTES,
    POOLING_ROUTES,
    forwarded,
    scheduled,
)
from panoengine.serve.gateway.rules import read_body
from panoengine.serve.gateway.sessions import AGENT_HEADERS, SESSION_HEADER, session_of
from panoengine.serve.gateway.sleep import (
    UNAVAILABLE_HEADER,
    Sleep,
    model_entry,
    models_answer,
    not_now,
)
from panoengine.serve.gateway.tls import (
    MAX_CHAIN_BYTES,
    TetherResolver,
    TetherTargets,
    ServedCert,
)
from panoengine.serve.metering import (
    ENDS,
    Counts,
    SseUsageFilter,
    Strip,
    UsageMeter,
    ask_for_stream_usage,
    compact_json,
    parse_json,
    queue_time,
    usage_from_ends,
    usage_from_json,
    usage_tokens,
)

logger = logging.getLogger(__name__)

# A backend's headers the client never gets: hop-by-hop ones, its body is relayed
# decoded, and the cost header is the gateway's alone to send.
# Where a request for a name keeps its parsed body, for the next target.
ASKED = "asked"
# Where a request keeps its row (recent.py).
ROW = "row"
_KEY_NOT_THERE = ("The endpoint behind {name} doesn't take this key. A new key, or a changed name, "
                  "takes up to half a minute to get there; a key made for one endpoint only can't "
                  "use a name that leads to another.")
_DROPPED_HEADERS = {"content-length", "transfer-encoding", "connection", "keep-alive",
                    "te", "upgrade", "content-encoding", COST_HEADER.lower()}

# A backend may be silent for as long as a generation takes (vLLM, and the splice's
# stage 0, send a non-streaming answer only once the whole generation is done), so
# the read timeout (between two bytes from the backend) is generous. A backend
# that is wedged fails its health probes sooner (see fleet.py).
READ_TIMEOUT_S = 1800.0

# Bumped when the control plane can rely on a new admin route. 2 = digest keys
# (PUT /gateway/keys), usage counters (GET /gateway/usage), admin-only health.
# 3 = draining targets, fleet /metrics, retries, sticky sessions, admission.
# 4 = per-key rpm_limit, X-Request-Id on every /v1/* answer, `_playground` metering.
# 5 = `capabilities` in /gateway/health, keys blocked for budget (402).
# 6 = per-token prices, cost on each answer (`cost`); the Messages API's cached prompt
#     tokens metered as prompt tokens (`cached-usage`); then priorities and prices by
#     key tier (`priority-tiers`), usage per adapter (`adapter-metering`).
# 7 = only listed client headers reach a backend; a client that hangs up ends its
#     backend request and frees its in-flight slot.
GATEWAY_VERSION = 7
# What this gateway does, by name, in /gateway/health: the control plane requires
# the ones a run uses before it announces the endpoint. Features are announced here;
# the version moves only with a new contract. `prefix-routing` and `continue-answers`
# are added when on.
CAPABILITIES = ("keys-digest", "usage", "draining", "rate-limit", "request-id",
                "upstream-guard", "budget-block", "latency", "cost", "cached-usage",
                "priority-tiers", "adapter-metering", "tls",
                # a spliced pipeline's stage 0 (behind this gateway, from the same
                # engine) answers chat with tool calls (serve/stage_chat.py)
                "splice-tools",
                # the engine ships chat templates, which vLLM is served with by
                # name (serve/vllm_server.py)
                "chat-templates",
                # usage counters say what finished answers looked like (answers.py)
                "answer-checks",
                # POST /gateway/probe: one chat request to every replica (probe.py)
                "probe",
                # replicas that report a GPU fault are held (fleet.py), shown in
                # /gateway/health as draining with a `drain_reason`
                "gpu-health",
                # each timed answer judged against first-token and per-token
                # targets (latency.py)
                "goodput",
                # a targets push may weigh its targets (fleet.py)
                "target-weights",
                # a pooling model's routes are forwarded and metered (routes.py)
                "pooling",
                # usage counters count each key's sessions per model (metering.py)
                "session-count",
                # PUT/DELETE /gateway/capture: chat answers saved as fine-tuning lines,
                # their state in /gateway/usage (capture.py)
                "trace-capture",
                # GET /gateway/samples and POST /gateway/requests: each replica's last
                # minute with its GPUs' load, and the last requests (recent.py)
                "samples", "request-list",
                # a key may be held to the networks its clients connect from, also
                # through a name that leads to another endpoint (keys.py)
                "key-networks",
                # vLLM's structured-decisions route is forwarded and metered (routes.py)
                "decisions",
                # a pushed key may be held to models (keys.py, _model_refusal)
                "key-models",
                # replicas whose guard can switch keys are `switchable`, and with
                # earlier gateways' keys are keyed before they are routed to (fleet.py)
                "upstream-key-switch",
                # a pushed key may have an `inflight_limit` and a `tpm_limit` (keys.py)
                "key-limits",
                # told to at launch, it serves on with no replica: /gateway/health says who
                # waits and for how long nobody asked, as `sleep` (sleep.py)
                "sleep",
                # PUT /gateway/names: names that lead to other endpoints, and a key's
                # `outside` (names.py)
                "names",
                # a name's `rules`: requests with pictures, a long prompt or a certain
                # header go to an endpoint of their own (rules.py); those a `judge` finds to
                # be of a kind, too (judge.py)
                "name-rules", "name-judge")

# The encoding_format values whose pooling answer is JSON with a usage record (see
# routes.py); any other is refused. A tuple: a client's value may be unhashable.
_JSON_ENCODINGS = ("float", "base64")
# The members of a decisions body that attach media: each is refused unless null or
# empty, vLLM's own test for attaching it, data URLs included (see routes.py).
_MEDIA = ("images", "audio", "videos")
# The largest decisions body forwarded (a larger one gets 413). The answer echoes the
# body's strings (question ids, option and level names) at most about three times, and
# vLLM takes at most 64 questions, so it stays inside the window the gateway reads whole
# for its usage (_TEE_LIMIT): every decisions answer is metered. That holds only because
# every echoed value is a string written back as it came (_plain_questions, and a body
# that is valid UTF-8; see _decision_refusal). A decisions state needs far less, as media
# are refused.
_DECISION_BODY_LIMIT = 2 * 1024 * 1024


# The answer for a request from a key held to models that asks for another one (see
# _model_refusal), as its exact bytes.
_MODEL_REFUSED = (b'{"error":{"message":"This key can\'t use that model.",'
                  b'"type":"permission_error"}}')
_MODELS = "/v1/models"
# The routes where vLLM picks an adapter by a content part's type (its
# _get_active_default_mm_loras): chat, batched chat, and Messages (served as chat).
_BATCH_CHAT = "/v1/chat/completions/batch"
_ANTHROPIC = "/v1/messages"
_PART_TYPED = frozenset({"/v1/chat/completions", _BATCH_CHAT, _ANTHROPIC})


def _part_types(messages: object) -> set[str]:
    """The types vLLM matches its adapters' names against (its _get_message_types): of
    each message whose content is a list, each part's `type`, without its `input_` prefix,
    else up to its first `_`. vLLM reads a part's type even where it renders the part by
    other keys, so any type counts."""
    types: set[str] = set()
    for message in messages if isinstance(messages, list) else ():
        content = message.get("content") if isinstance(message, dict) else None
        for part in content if isinstance(content, list) else ():
            kind = part.get("type") if isinstance(part, dict) else None
            if isinstance(kind, str):
                types.add(kind.removeprefix("input_") if kind.startswith("input_")
                          else kind.split("_")[0])
    return types


def _parse_naming_model(body: bytes) -> tuple[object, bool]:
    """`body` parsed (parse_json), and whether its top-level object names `model` more
    than once (a member name is compared as it reads, escapes decoded). Slower than a
    plain parse on a body of many objects, so only for a key held to models."""
    repeated = False

    def pairs(items: list[tuple[str, object]]) -> dict:
        nonlocal repeated
        obj = dict(items)
        # Objects are built inside out: the top-level one is the last to set this.
        repeated = len(obj) < len(items) and sum(k == "model" for k, _ in items) > 1
        return obj

    parsed = parse_json(body, object_pairs_hook=pairs)
    return parsed, repeated and isinstance(parsed, dict)


def _plain_questions(questions: object) -> bool:
    """Whether decisions `questions` are an object of question objects whose criteria
    are null, a list of strings, or an object whose values are strings or null. vLLM
    writes any other criterion through Python's str(), which can make the option or level
    names its answer echoes several times longer than they came. None (no questions)
    passes: vLLM refuses that body itself, before any read."""
    if questions is None:
        return True
    if not isinstance(questions, dict):
        return False
    for question in questions.values():
        if not isinstance(question, dict):
            return False
        criteria = question.get("criteria")
        if isinstance(criteria, list):
            plain = all(isinstance(c, str) for c in criteria)
        elif isinstance(criteria, dict):
            plain = all(c is None or isinstance(c, str) for c in criteria.values())
        else:
            plain = criteria is None
        if not plain:
            return False
    return True


# Retries and admission (see the module comment).
_MAX_RETRIES = 2
_RETRY_STATUSES = frozenset({502, 503})
# Only these failures provably never reached a backend's model: retrying a read
# timeout or a dropped connection could run a completion twice.
_CONNECT_ERRORS = (aiohttp.ClientConnectorError, aiohttp.ConnectionTimeoutError)
_RETRY_AFTER_S = 1
# The part of the fleet's slots kept for keys below their share, and how long after its
# last request a key counts among those that share them (see _over_share).
_KEPT_SLOTS = 8
SHARING_S = 600.0
_SCRAPE_TIMEOUT_S = 2.0
# The cap on open connections when none is set: room for every request admission lets in
# flight, plus some for connections between requests, and at least MIN_CONNECTIONS.
MIN_CONNECTIONS = 4096
_SPARE_CONNECTIONS = 2048
# How much of a failed answer (a 502/503 body) is kept for the client, and how
# long reading it may take.
_FAILED_BODY_LIMIT = 64 * 1024
_FAILED_BODY_S = 2.0

REQUEST_ID_HEADER = "X-Request-Id"
_MAX_REQUEST_ID = 128

# How much of a non-streaming response is kept to read its usage record: a
# completion's JSON is far smaller. A bigger body (a big embeddings batch: about 650
# inputs at 1024 dimensions) is passed through rather than held in memory, and its
# usage read from its two ends (metering.usage_from_ends); it carries no cost, as its
# headers went out before its usage was seen.
_TEE_LIMIT = 8 * 1024 * 1024

# A request body past this is checked for inline images in a worker thread: a 64 MiB
# body takes seconds, which would hold up every other request on the event loop. Its
# parse stays on the loop (about a sixth of that): the parser holds the GIL anyway, and
# on a thread's smaller stack a deeply nested body can overflow it before Python's
# recursion limit stops it. A big body from a key held to models is parsed in that thread
# too (_parse_naming_model builds each object in Python, which can add seconds, and lets
# the loop run between objects); a thread gets the main thread's stack size on Linux
# (glibc), so the parser's recursion limit still stops a deep body first. Smaller bodies
# are checked inline.
_THREAD_BODY = 1024 * 1024
# The one thread big bodies are checked in, one after another: not asyncio's default
# pool, which DNS lookups (aiohttp's resolver) use too, and several checks at once would
# only fight over the GIL and stall the loop longer. Its thread starts on first use. A
# check that started runs to its end even if its client hangs up. Big bodies are parsed
# one at a time too (Gateway._one_big), so that one parsed copy is held at a time.
_CHECKS = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gateway-image-check")


# The routes a 404 names.
_SERVED = ", ".join(f"{m} {p}" for m, p in sorted(FORWARDED, key=lambda r: r[1]))

# One path segment of a canonical path: characters no backend decodes or normalises.
_SEGMENT = re.compile(r"[A-Za-z0-9._~!$&'()*+,;=:@-]+")


def _full(response: web.Response) -> web.Response:
    """`response`, for a request the endpoint has no slot for (UNAVAILABLE_HEADER)."""
    response.headers[UNAVAILABLE_HEADER] = "full"
    return response


def _canonical(path: str) -> bool:
    """Whether `path` (decoded) is the only spelling of itself: no trailing slash, no
    empty, "." or ".." segment, nothing left to decode. A backend that normalises paths
    would route any other spelling of a route to that route, past what the gateway
    decided on the spelling it saw."""
    if path == "/":
        return True
    head, *segments = path.split("/")
    return head == "" and all(
        _SEGMENT.fullmatch(s) and s not in (".", "..") for s in segments)


def request_ids(request: web.Request) -> tuple[str, str]:
    """(the id the answer carries, the id the backend gets). The client's own
    X-Request-Id when it is usable, else a fresh one. vLLM takes the header as its
    engine request id, so a client's id reaches the backend with a random suffix:
    two clients sending the same id at once must not collide there."""
    given = request.headers.get(REQUEST_ID_HEADER, "")
    if 0 < len(given) <= _MAX_REQUEST_ID and given.isascii() and given.isprintable() \
            and " " not in given:
        return given, f"{given}-{secrets.token_hex(4)}"
    fresh = secrets.token_hex(16)
    return fresh, fresh


def _uncapped_session(upstream_tls: ssl.SSLContext | None,
                      tether: TetherTargets | None = None) -> aiohttp.ClientSession:
    """A session to the backends; https:// ones are checked with `upstream_tls`, and
    tethered ones dialed through the tether (tls.py)."""
    return aiohttp.ClientSession(connector=aiohttp.TCPConnector(
        limit=0, ssl=upstream_tls or True, resolver=TetherResolver(tether) if tether else None))


async def _read_up_to(content: aiohttp.StreamReader, limit: int,
                      timeout_s: float) -> bytes:
    """Up to `limit` bytes of a body: whatever arrived within `timeout_s`."""
    kept = bytearray()
    try:
        async with asyncio.timeout(timeout_s):
            while len(kept) < limit and (chunk := await content.read(limit - len(kept))):
                kept += chunk
    except TimeoutError:
        pass
    return bytes(kept)


async def _forget_asked(request: web.Request, _response: web.StreamResponse) -> None:
    """An answer begins, so no other target gets the request: its parsed body, which can be
    many times the bytes the body memory counts, is not kept until the answer ends."""
    request.pop(ASKED, None)


def conversation_of(request: web.Request, req: object) -> str | None:
    """The conversation a request whose parsed body is `req` belongs to, as names and
    model routing take it: its session (sessions.py, every agent header read), else its
    opening (prefix.py); None when it has neither."""
    return (session_of(request.headers, AGENT_HEADERS)
            or prefix_key(request.path, req, chars=PREFIX_CHARS))


def _url(request: web.Request, target: str) -> URL:
    """Where `request` goes at `target`: the (canonical) path the gateway decided on, and
    the query as the client sent it."""
    query = request.rel_url.raw_query_string
    return URL(f"{target}{request.path}{'?' if query else ''}{query}", encoded=True)


@dataclass(frozen=True)
class _Upstream:
    """What one client request sends to whichever target serves it."""

    headers: dict[str, str]
    body: Body
    counts: Counts | None   # None when the request is not metered
    strip: Strip   # the stream usage asked for on the client's behalf
    path: str   # the route: whether its answer is timed (see latency.py)
    prices: Prices | None   # set when the answer reports its cost (metered only)
    tools: frozenset[str]   # the tools the request offered (answers.py)
    # Model routing: sent to the small model, whose answer that is not a 2xx goes on to
    # the large model, as does a whole answer that fails `check` (see _held).
    to_small: bool = False
    check: Callable[[bytes], bool] | None = None
    # Whether it is prefilled elsewhere first (disagg.py); its body is a JSON object as
    # compact_json writes it, then.
    split: bool = False
    # Told the bytes of text sent when the answer ends without the usage it would have
    # reported: for a key held to tokens a minute (keys.py).
    unreported: Callable[[int], None] | None = None
    # Its trace capture, when its answer may be captured (capture.py).
    record: Record | None = None
    # What a model list answer lists, on GET /v1/models from a key held to models or with
    # names pushed: those of the key's models this endpoint serves, and its names.
    models: list[str] | None = None
    # What the control plane is told of the request (recent.py): filled in on the way.
    row: Row | None = None
    # A companion answers it: not judged as an answer of the endpoint's own model.
    aside: bool = False


@dataclass(frozen=True)
class _Failed:
    """A target's answer before any byte reached the client, kept in case no other
    target can take the request."""

    status: int
    headers: dict[str, str]
    body: bytes

    def response(self) -> web.Response:
        return web.Response(status=self.status, headers=self.headers, body=self.body)


async def _relay_stream(chunks: AsyncIterator[bytes], resp: web.StreamResponse,
                        counts: Counts, *, strip: Strip, prices: Prices | None,
                        check: AnswerCheck | None,
                        record: Record | None = None,
                        unreported: Callable[[int], None] | None = None,
                        row: Row | None = None) -> dict | None:
    """An event stream to the client, its usage record picked up on the way (and
    priced, with `prices`), and its events shown to `check` (and `record`, which needs
    `check`): that record, once the stream ended. `unreported`: see _Upstream."""
    def watch(event: bytes) -> None:
        check.event(event)
        record.event(event)

    sse = SseUsageFilter(strip=strip, price=prices.cost if prices else None,
                         watch=watch if record else check.event if check else None)
    ended, sent = False, 0
    try:
        async for chunk in chunks:
            if out := sse.feed(chunk):
                await resp.write(out)
            if unreported is not None:
                sent += answer_text(chunk)
        if rest := sse.flush():
            await resp.write(rest)
        ended = True
        return sse.usage
    finally:
        if row is not None and (told := sse.usage or sse.running) is not None:
            row.used(told, sse.queue_ms)
        if ended and sse.usage is not None:
            counts.add_usage(sse.usage)
            if check is not None:
                tally(counts, check, sse.usage)
            if record is not None:
                record.streamed(check, sse.usage)
        else:
            # Cut off before its final usage: the tokens its chunks' running usage
            # counted until then (none without it; a usage such as Anthropic's
            # message_start says too little of a cut-off stream to count it).
            counts.incomplete += 1
            if (seen := sse.running) is not None:
                counts.add_usage(seen)
            elif unreported is not None:
                unreported(sent)


async def _relay_body(chunks: AsyncIterator[bytes], resp: web.StreamResponse,
                      counts: Counts, *, content_type: str, usage: dict | None,
                      check: AnswerCheck | None,
                      record: Record | None = None,
                      unreported: Callable[[int], None] | None = None,
                      row: Row | None = None) -> dict | None:
    """A whole body to the client, its usage record read from it at the end (`usage`
    when the gateway read it already, pricing the answer), and shown to `check` (and
    `record`, which needs `check`): that record, if any. `unreported`: see _Upstream."""
    ended, sent = False, 0
    try:
        # Only a JSON body can hold a usage record; a body over the limit is
        # dropped from the tee for good, but for its two ends (usage_from_ends).
        tee = content_type == "application/json" and (usage is None or check is not None)
        kept = bytearray() if tee else None
        head = tail = None
        async for chunk in chunks:
            await resp.write(chunk)
            sent += len(chunk)
            if tail is not None:
                tail = (tail + chunk)[-ENDS:]
            elif kept is not None:
                kept += chunk
                if len(kept) > _TEE_LIMIT:
                    head, tail, kept = bytes(kept[:ENDS]), bytes(kept[-ENDS:]), None
        if usage is None and kept:
            usage = usage_from_json(bytes(kept))
        elif usage is None and head is not None and tail is not None:
            usage = usage_from_ends(head, tail)
        if usage:
            counts.add_usage(usage)
            if row is not None:
                row.used(usage, queue_time(bytes(kept or tail or b"")))
            if check is not None and kept:
                whole = check.body(bytes(kept))
                tally(counts, check, usage)
                if record is not None:
                    record.whole(check, whole, usage)
        if record is not None:
            record.too_big = head is not None
        ended = True
        return usage
    finally:
        if not ended:   # cut off: its usage record never got through
            counts.incomplete += 1
            if unreported is not None:   # `check`: only a generated answer is text
                unreported(sent if check is not None else 0)


async def _none() -> None:
    return None


async def _read_whole(chunks: AsyncIterator[bytes]) -> tuple[bytes, bool]:
    """(the body, whether it is whole): read until it ends, or until it is past the
    tee's limit, when what was read so far is returned and the rest is not read."""
    parts: list[bytes] = []
    size = 0
    async for chunk in chunks:
        parts.append(chunk)
        size += len(chunk)
        if size > _TEE_LIMIT:
            return b"".join(parts), False
    return b"".join(parts), True


async def _held(upstream: aiohttp.ClientResponse, chunks: AsyncIterator[bytes],
                check: Callable[[bytes], bool]) -> bytes | None:
    """A JSON answer's body read whole when `check` passes it; None (the request goes
    on to the large model) for any other answer, one past the tee's limit included."""
    if upstream.content_type != "application/json":
        return None
    body, whole = await _read_whole(chunks)
    return body if whole and check(body) else None


async def _then(head: bytes, rest: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
    """`head`, then the rest of the body."""
    yield head
    async for chunk in rest:
        yield chunk


async def _listed(chunks: AsyncIterator[bytes], models: list[str],
                  names: Collection[str]) -> AsyncIterator[bytes]:
    """A model list answer (GET /v1/models) read whole, with only `models` in its
    `data`, those of `names` (names.py, and the companions') added, which no replica of
    the endpoint's own model knows. Each entry's `root` (an adapter's may be where it was
    loaded from) becomes its own id, and its `parent` null unless that is one of `models`.
    One that does not read as a list, or is past the tee's limit, lists none: the rest of it
    is never relayed."""
    body, whole = await _read_whole(chunks)
    try:
        listed = parse_json(body) if whole else None
    except ValueError:
        listed = None
    data = listed.get("data") if isinstance(listed, dict) else None
    kept = ([{**m, "root": m["id"], "parent": m.get("parent") if m.get("parent") in models
              else None}
             for m in data if isinstance(m, dict) and m.get("id") in models]
            if isinstance(data, list) else [])
    there = {m["id"] for m in kept}
    kept += [model_entry(m) for m in models if m in names and m not in there]
    yield compact_json({"object": "list", "data": kept})


async def _priced(chunks: AsyncIterator[bytes], headers: dict[str, str],
                  prices: Prices) -> tuple[AsyncIterator[bytes], dict | None]:
    """A JSON answer read whole, with its cost added to its usage record and to
    `headers` (the answer's, not sent yet): its body, and that usage record (None
    without one). One past the tee's limit goes on as it came, without a cost (see
    _TEE_LIMIT)."""
    body, whole = await _read_whole(chunks)
    usage = None
    if whole:
        body, usage = priced_body(body, prices)
        if usage is not None:
            headers[COST_HEADER] = cost_text(usage["cost"])
    return _then(body, chunks), usage


class Gateway:
    """One deployment's gateway: its keys (self.auth), its fleet (self.fleet), its
    usage meter and counters, and the HTTP handlers that use them. Counters are
    mutated only from the single aiohttp event loop (no awaits between read and
    write), so no locks."""

    def __init__(self, targets: list[str], *, api_keys: list[str] | None = None,
                 key_set: dict | None = None, auth_required: bool = False,
                 admin_token: str = "", upstream_key: str = "",
                 previous_upstream_keys: tuple[str, ...] = (),
                 served_name: str = "", health_interval_s: float = 5.0,
                 max_inflight: int = 0, drain_s: float = DRAIN_S,
                 read_timeout_s: float = READ_TIMEOUT_S, prefix_chars: int = PREFIX_CHARS,
                 prices: Prices | None = None, rewrites: Rewrites = Rewrites(),
                 tls: ServedCert | None = None, upstream_tls: ssl.SSLContext | None = None,
                 agent_headers: tuple[tuple[str, str | None], ...] = (),
                 load_by: LoadBy = "requests", slo: Slo = Slo(),
                 tether_targets: TetherTargets | None = None,
                 small_targets: list[str] | None = None, small_max_bytes: int = 0,
                 companions: Mapping[str, str] | None = None,
                 prefill_targets: list[str] | None = None,
                 capture_dir: str | None = None,
                 max_connections: int = 0, body_memory: int = BODY_MEMORY,
                 may_sleep: bool = False, continue_answers: bool = False,
                 clock: Callable[[], float] = time.monotonic):
        if may_sleep and (small_targets or prefill_targets or companions):
            raise ValueError("an endpoint with a small model, a companion or a prefill server "
                             "can't sleep")
        if read_timeout_s <= 0:
            raise ValueError("read timeout must be positive")
        self.auth = KeyRing(api_keys=api_keys or [], key_set=key_set,
                            auth_required=auth_required, admin_token=admin_token)
        # Keys replica labels: see replica_label.
        self._label_key = admin_token.encode() or secrets.token_bytes(32)
        self.upstream_key = upstream_key
        self.served_name = served_name or "default"
        self.meter = UsageMeter()
        self.rate = KeyRateLimiter(clock)
        self.tokens = KeyTokenLimiter(clock)
        # Per key id: requests in progress, from their headers to their answer's end, and
        # those of them that hold one of the fleet's slots.
        self.key_inflight: Counter[str] = Counter()
        self.key_slots: Counter[str] = Counter()
        # When each key last asked for an answer, the longest ago first.
        self.key_asked: OrderedDict[str, float] = OrderedDict()
        self.num_requests = 0
        self.num_rejected = 0
        self.num_retries = 0
        self.num_overloaded = 0
        self.num_rate_limited = 0
        self.num_blocked = 0
        self.num_bad_request = 0
        self.num_model_refused = 0
        self.num_key_inflight = 0
        self.num_key_tokens = 0
        self.num_over_share = 0
        self.num_wrong_network = 0   # refused for where they came from
        # Admission: requests in flight per target before the gateway answers
        # 429 instead of forwarding (0 = no cap).
        self.max_inflight = max(0, max_inflight)
        self.read_timeout_s = read_timeout_s
        # Prefix routing: characters of each leading message its key covers (0 = off).
        self.prefix_chars = max(0, prefix_chars)
        self.capabilities = ((*CAPABILITIES, "prefix-routing") if self.prefix_chars
                             else CAPABILITIES)
        if tether_targets:  # replicas reached through the tether (tls.py)
            self.capabilities = (*self.capabilities, "tether-targets")
        # Cut answers continued on another replica (continuation.py).
        self.continue_answers = continue_answers
        if continue_answers:
            self.capabilities = (*self.capabilities, "continue-answers")
        self.prices = prices   # None: answers carry no cost
        self.rewrites = rewrites
        # The coding agents' session headers read (sessions.py; empty: X-Session-ID only).
        self.agent_headers = agent_headers
        # Without an upstream key the client's bearer is the backend's own credential.
        self._client_headers = (CLIENT_HEADERS if upstream_key
                                else CLIENT_HEADERS | {"authorization"})
        self._clock = clock   # monotonic seconds: last bytes
        self.recent = Recent(clock)
        # The TLS it serves (None: plain HTTP) and checks its backends with (tls.py).
        self.tls = tls
        self._upstream_tls = upstream_tls
        self._tether_targets = tether_targets
        # Proxying, and probes + scrapes: separate pools (see _http).
        self._session: aiohttp.ClientSession | None = None
        self._probe_session: aiohttp.ClientSession | None = None
        self.sleep = Sleep(clock) if may_sleep else None   # None: never without a replica
        self.names = Names(_DROPPED_HEADERS, read_timeout_s)
        # Each replica's last good /metrics text (see handle_metrics).
        self._last_metrics: dict[str, str] = {}
        self.fleet = Fleet(targets, drain_s=drain_s, health_interval_s=health_interval_s,
                           clock=clock, probe_http=self.probe_http, load_by=load_by,
                           slo=slo, probe_headers=self._upstream_auth(), check_keys=True,
                           key_with=((upstream_key, *previous_upstream_keys)
                                     if previous_upstream_keys else ()),
                           may_empty=may_sleep)
        # Model routing (model_routing.py): the small model's fleet, or None.
        self.small = (Fleet(small_targets, drain_s=drain_s,
                            health_interval_s=health_interval_s, clock=clock,
                            probe_http=self.probe_http, load_by=load_by, slo=slo,
                            probe_headers=self._upstream_auth())
                      if small_targets else None)
        self.model_routing = ModelRouting(small_max_bytes)
        self.routes = RouteCounts()
        if self.small is not None:
            self.capabilities = (*self.capabilities, "model-routing")
        # The companions, by the name a request asks for: a fleet of one server each.
        self.companions = {
            name: Fleet([target], drain_s=drain_s, health_interval_s=health_interval_s,
                        clock=clock, probe_http=self.probe_http, load_by=load_by, slo=slo,
                        probe_headers=self._upstream_auth())
            for name, target in (companions or {}).items()}
        self.aside_slots: dict[str, Counter[str]] = {n: Counter() for n in self.companions}
        if self.companions:
            self.capabilities = (*self.capabilities, "companions")
        # The prefill servers of a prefill/decode split (disagg.py); None: no split.
        self.prefill = (Prefill(prefill_targets, health_interval_s=health_interval_s,
                                clock=clock, probe_http=self.probe_http)
                        if prefill_targets else None)
        if self.prefill is not None:
            self.capabilities = (*self.capabilities, "pd-split")
        # Trace capture (capture.py): unavailable without a directory, off until pushed.
        self.capture = Capture(capture_dir)
        # What clients may hold open (connections.py) and in memory (bodies.py).
        self.max_connections = max(0, max_connections)   # 0: see connection_cap
        self.connections = Connections(self.connection_cap)
        self.bodies = BodyMemory(body_memory)
        self._one_big = asyncio.Lock()   # see _CHECKS

    # The fleet's state and routing, as callers of the gateway reach them.

    @property
    def targets(self) -> list[str]:
        return self.fleet.targets

    @property
    def inflight(self) -> dict[str, int]:
        return self.fleet.inflight

    @property
    def healthy(self) -> dict[str, bool]:
        return self.fleet.healthy

    @property
    def draining(self) -> dict[str, float]:
        return self.fleet.draining

    def retarget(self, targets: list[str],
                 draining: tuple[str, ...] | list[str] = ()) -> None:
        self.fleet.retarget(targets, draining)

    def pick(self, session: str | None = None, *, exclude: frozenset[str] = frozenset(),
             cap: int = 0) -> str | None:
        return self.fleet.pick(session, exclude=exclude, cap=cap)

    async def probe_once(self) -> None:
        await self.fleet.probe_once()

    def replica_label(self, target: str) -> str:
        """A target's `replica` label in the fleet's metrics and in client-facing
        errors: its own (a scale-down that shifts the target list must not hand
        one replica's series to another), and keyed with this gateway's secret, so
        it gives a key holder nothing to recover the backend address from."""
        return hmac.new(self._label_key, target.encode(), hashlib.sha256).hexdigest()[:8]

    def connection_cap(self) -> int:
        """How many client connections may be open now: `max_connections`, else enough
        for what admission lets in flight (see MIN_CONNECTIONS); never more than the
        open-file limit has room for, as each request takes two (its client's and its
        replica's)."""
        targets = (len(self.fleet.targets) + (len(self.small.targets) if self.small else 0)
                   + len(self.companions))
        cap = self.max_connections or max(
            MIN_CONNECTIONS, self.max_inflight * targets + _SPARE_CONNECTIONS)
        files = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
        return cap if files == resource.RLIM_INFINITY else min(cap, max(1, files // 2 - 32))

    def _http(self) -> aiohttp.ClientSession:
        """The proxy's long-lived session (keep-alive to the backends; a
        per-request session costs a TCP handshake per request). No cap on its
        connections: admission (max_inflight) is the cap, and a pool limit would
        queue requests behind each other, and anything sharing it behind them."""
        if self._session is None or self._session.closed:
            self._session = _uncapped_session(self._upstream_tls, self._tether_targets)
        return self._session

    def probe_http(self) -> aiohttp.ClientSession:
        """Health probes' and metrics scrapes' own session, so a busy fleet's
        requests never hold them up."""
        if self._probe_session is None or self._probe_session.closed:
            self._probe_session = _uncapped_session(self._upstream_tls, self._tether_targets)
        return self._probe_session

    async def close(self) -> None:
        await self.capture.close()
        await self.names.close()
        for s in (self._session, self._probe_session):
            if s is not None and not s.closed:
                await s.close()

    # ----------------------- budget and rate limits ----------------------- #

    def _refusal(self, entry: KeyEntry,
                 *limits: Callable[[KeyEntry], web.Response | None]) -> web.Response | None:
        """The answer for a key that may not send a request now, else None: blocked, over
        one of `limits`, or over its rate limit (checked last, so a request refused for
        another reason spends none of it). Compared with None, never by truth value:
        where aiohttp's StreamResponse has no __bool__, a fresh response is falsy."""
        for check in (self._blocked, *limits, self._rate_limited):
            if (refused := check(entry)) is not None:
                return refused
        return None

    def _wrong_network(self, request: web.Request, entry: KeyEntry) -> web.Response | None:
        """A 403 when `entry`'s key is held to networks and the request comes from none of
        them, nor from a gateway that checked its client (keys.py); else None."""
        if entry.networks is None or from_networks(entry.networks, request.remote):
            return None
        shown = request.headers.get(PASS_HEADER, "")
        if self.auth.admin_token and hmac.compare_digest(
                shown.encode(), names_pass(self.auth.admin_token).encode()):
            return None
        self.num_wrong_network += 1
        return web.json_response({"error": {
            "message": "This key can't be used from this network address. A workspace owner "
                       "sees where it can be used in Settings.",
            "type": "permission_error"}}, status=403)

    def _blocked(self, entry: KeyEntry) -> web.Response | None:
        """A 402 when `entry`'s key is blocked; else None."""
        if entry.blocked is None:
            return None
        self.num_blocked += 1
        if entry.blocked == "budget":
            error = {"message": "This key's workspace is over its budget; it is accepted "
                                "again once the budget is raised or renewed.",
                     "type": "budget_exceeded"}
        elif entry.blocked == "member-limit":
            error = {"message": "The person who made this key reached their monthly limit; the "
                                "key is accepted again once a workspace owner raises it, or "
                                "next month.",
                     "type": "budget_exceeded"}
        else:   # a reason this gateway does not know: the key stays blocked
            error = {"message": "This key is blocked for its workspace; a workspace "
                                "owner can see why.",
                     "type": "key_blocked"}
        return web.json_response({"error": error}, status=402)

    def _rate_limited(self, entry: KeyEntry) -> web.Response | None:
        """A 429 when `entry`'s key is over its requests/min here; else None, and
        one of its requests is taken."""
        if entry.rpm_limit is None:
            return None
        wait = self.rate.wait(entry.key_id, entry.rpm_limit)
        if not wait:
            return None
        self.num_rate_limited += 1
        return web.json_response(
            {"error": f"rate limit: this key may make {entry.rpm_limit} requests "
                      "a minute here; retry shortly"},
            status=429, headers={"Retry-After": str(max(1, math.ceil(wait)))})

    def _inflight_limited(self, entry: KeyEntry) -> web.Response | None:
        """A 429 when `entry`'s key has as many requests in progress here as it may."""
        limit = entry.inflight_limit
        if limit is None or self.key_inflight[entry.key_id] < limit:
            return None
        self.num_key_inflight += 1
        return self._limited(f"This key may have at most {limit} of its requests in "
                             "progress here at once; retry when one is answered.")

    def _tokens_limited(self, entry: KeyEntry) -> web.Response | None:
        """A 429 when `entry`'s key has used up its tokens/min here."""
        wait = self.tokens.wait(entry.key_id, entry.tpm_limit,
                                self.meter.tokens(entry.key_id))
        if not wait:
            return None
        self.num_key_tokens += 1
        wait = math.ceil(wait)
        return self._limited(f"This key may use {entry.tpm_limit} tokens a minute here and "
                             f"has none left; retry in {wait} s.", retry_after_s=wait)

    def _limited(self, message: str, *, retry_after_s: int = _RETRY_AFTER_S) -> web.Response:
        return web.json_response(
            {"error": {"message": message, "type": "rate_limit_error"}}, status=429,
            headers={"Retry-After": str(retry_after_s)})

    def _asks(self, key_id: str) -> None:
        """`key_id` asked for an answer now: it shares the slots for SHARING_S."""
        now = self._clock()
        self.key_asked[key_id] = now
        self.key_asked.move_to_end(key_id)
        while next(iter(self.key_asked.values())) < now - SHARING_S:
            self.key_asked.popitem(last=False)

    def _over_share(self, key_id: str, cap: int, companion: str | None = None) -> bool:
        """Whether a request of `key_id` must leave the last free slots of the fleet (or of
        a companion), at `cap` per target, to other keys: when no more than an eighth are free
        and the key holds its even share of them all. They are shared between the keys that
        hold some and one more, at most as many as asked lately (see the module comment)."""
        if not cap or len(self.key_asked) < 2:
            return False
        fleet, held = ((self.fleet, self.key_slots) if companion is None
                       else (self.companions[companion], self.aside_slots[companion]))
        free, slots = fleet.slots(cap)
        if free > max(1, slots // _KEPT_SLOTS):
            return False
        mine = held[key_id]
        keys = min(len(held) + (not mine) + 1, len(self.key_asked))
        return mine >= max(1, slots // keys)

    # ---------------------------- proxying ---------------------------- #

    async def handle(self, request: web.Request) -> web.StreamResponse:
        """The answer to any request that is no admin route's. One from a known key for a
        route that runs the model leaves a row (recent.py), however it ends."""
        status = HUNG_UP
        try:
            answer = await self._answer(request)
            status = answer.status
            return answer
        finally:
            if (row := request.get(ROW)) is not None:
                row.status = status
                self.recent.ended(row)

    async def _answer(self, request: web.Request) -> web.StreamResponse:
        # Stamped on the answer (see app()); the backend gets its own unique one.
        request["request_id"], backend_id = request_ids(request)
        if not _canonical(request.path):
            return web.json_response(
                {"error": {"message": "Not found. Send the path without a trailing slash "
                                      "or empty, '.' or '..' segments.",
                           "type": "not_found_error"}}, status=404)
        if not forwarded(request.method, request.path):
            return web.json_response(
                {"error": {"message": f"Not found. This endpoint serves {_SERVED}.",
                           "type": "not_found_error"}}, status=404)
        entry = self.auth.entry_for(request)
        if entry is None:
            self.num_rejected += 1
            return web.json_response({"error": "invalid or missing API key"},
                                     status=401)
        if (refused := self._wrong_network(request, entry)) is not None:
            return self._refused(self._counts(request, entry, self.served_name), refused)
        # Counted like a capacity 429 in _serve: in requests_total and the meter (under
        # the base model: its body, which may name an adapter, is not read).
        limits = [self._inflight_limited]
        if runs := scheduled(request.method, request.path):
            limits.append(self._tokens_limited)
            request[ROW] = Row(self._clock(), request["request_id"],
                               self._meter_id(request, entry) or "", request.path,
                               self.served_name)
        if (refused := self._refusal(entry, *limits)) is not None:
            return self._refused(self._counts(request, entry, self.served_name), refused)
        if runs:
            self._asks(entry.key_id)
        # Shared by key, or by address where there are no keys.
        held = Body(self.bodies, entry.key_id or f"address {request.remote}")
        try:
            with counted(self.key_inflight, entry.key_id):
                await self.bodies.read(request, held)
                if (name := await self._named(request, entry, held)) is not None:
                    return await self._serve_name(request, entry, held, backend_id, name)
                return await self._serve_here(request, entry, held, backend_id)
        except BodyRefused as refusal:
            if entry.rpm_limit is not None and refusal.status == 503:
                self.rate.refund(entry.key_id)   # refused before any work: no request spent
            return self._refused(self._counts(request, entry, self.served_name),
                                 self._body_refused(refusal))
        finally:
            held.drop()

    async def _serve_here(self, request: web.Request, entry: KeyEntry, held: Body,
                          backend_id: str) -> web.StreamResponse:
        """_serve, which keeps an endpoint that may sleep awake while it answers. What another
        endpoint answers through a name does not: this one may sleep meanwhile."""
        asked = self.sleep.asked if self.sleep is not None \
            and scheduled(request.method, request.path) else lambda: None
        asked()
        try:
            return await self._serve(request, entry, held, backend_id)
        finally:
            asked()   # a long answer that just ended: nobody was idle

    async def _named(self, request: web.Request, entry: KeyEntry, held: Body) -> str | None:
        """The name `request` asks for as its `model`; its parsed body is then in
        request[ASKED] until an answer begins (_forget_asked). None when it asks for this
        endpoint's own model, came through a name already, is the control plane's or has a
        key that may not use the name (which _serve then refuses)."""
        if not self.names.names or request.method != "POST" \
                or entry.key_id in (ADMIN_KEY_ID, OPEN_KEY_ID) or ROUTED_HEADER in request.headers:
            return None
        big = held.size > _THREAD_BODY   # see _THREAD_BODY
        async with self._one_big if big else nullcontext():
            try:
                req = parse_json(held.data)
            except ValueError:
                return None   # _serve says what is wrong with it
        name = req.get("model") if isinstance(req, dict) else None
        if not isinstance(name, str) or name not in self.names.names \
                or (entry.models is not None and name not in entry.models):
            return None
        request[ASKED] = req
        return name

    async def _serve_name(self, request: web.Request, entry: KeyEntry, held: Body,
                          backend_id: str, name: str) -> web.StreamResponse:
        """The answer to a request for `name` (names.py): of the target its conversation
        belongs to, else of the next that can take it, else of the outside provider."""
        lead = self.names.names[name]
        pinned = request.headers.get(ENDPOINT_HEADER)
        if pinned is None:
            targets = await self._targets_of(request, name, backend_id, held.size)
        else:
            targets = lead.endpoint(pinned)
            if not targets:
                return web.json_response(
                    {"error": {"message": f"{name} does not lead to the endpoint "
                                          f"{ENDPOINT_HEADER} asks for.",
                               "type": "invalid_request_error"}}, status=400)
        failed: web.StreamResponse | None = None
        for target in targets:
            request.pop("served_by", None)
            held.set(compact_json({**request[ASKED], "model": target.model}))
            if not target.url:
                # the key may use the name, so what it leads to here too
                here = entry if entry.models is None else replace(
                    entry, models=(*entry.models, target.model))
                answer = await self._serve_here(request, here, held, backend_id)
            else:
                request["served_by"] = target.endpoint
                if (row := request.get(ROW)) is not None:
                    row.model = target.model
                answer = await self.names.send(
                    request, f"{target.url}{request.path}",
                    self._onward_headers(request, backend_id, target.passes), held)
                if answer is not None and answer.status in KEY_REFUSED and not answer.prepared:
                    answer = not_now(request.path, _KEY_NOT_THERE.format(name=name),
                                     "key_not_ready")
            if answer is not None and (answer.prepared
                                       or not elsewhere(answer.status, answer.headers)):
                self.names.answered[name, target.endpoint] += 1
                return answer
            failed = answer or failed
        if pinned is None and entry.outside and lead.outside is not None \
                and request.path in lead.outside.paths:
            answer = await self._ask_outside(request, entry, held, lead.outside)
            if answer is not None and answer.prepared:
                self.names.answered[name, f"outside/{lead.outside.name}"] += 1
                return answer
        request.pop("served_by", None)
        return failed or not_now(
            request.path, f"No endpoint behind {name} can answer now: each is starting, full "
                          "or down. Try again in a few minutes.", "endpoint_unavailable")

    async def _targets_of(self, request: web.Request, name: str, backend_id: str,
                          size: int) -> list[Target]:
        """Where a request for `name` goes, best first: its rule's endpoint, else the
        targets by their shares (names.py). A body of `size` past _THREAD_BODY is read
        for the rules in a thread."""
        lead, req = self.names.names[name], request[ASKED]
        conversation = conversation_of(request, req)
        if not lead.rules:
            return self.names.order(lead, conversation)
        read = partial(read_body, [r.when for r in lead.rules], req)
        asked = (await asyncio.get_running_loop().run_in_executor(_CHECKS, read)
                 if size > _THREAD_BODY else read())
        rule = await self.names.rule(
            name, lead, asked, request.headers,
            Opening(conversation, req, partial(self._onward_headers, request, backend_id)))
        if rule is None:
            return self.names.order(lead, conversation)
        return [] if rule.target is None else [rule.target]

    def _onward_headers(self, request: web.Request, backend_id: str,
                        passes: str) -> dict[str, str]:
        """What another endpoint's gateway gets with a request (names.py): the caller's own
        key, session and capture choice, that it came through a name, and that its client's
        address was checked here (`passes`: keys.py names_pass)."""
        sessions = {SESSION_HEADER, *(h for pair in AGENT_HEADERS for h in pair if h)}
        keep = CLIENT_HEADERS | {h.lower() for h in (*sessions, OPT_OUT_HEADER)}
        return {**{k: v for k, v in request.headers.items() if k.lower() in keep},
                "Authorization": f"Bearer {client_key(request)}",
                REQUEST_ID_HEADER: backend_id, ROUTED_HEADER: "1",
                **({PASS_HEADER: passes} if passes else {})}

    async def _ask_outside(self, request: web.Request, entry: KeyEntry, held: Body,
                           outside: Outside) -> web.StreamResponse | None:
        """The outside provider's answer (names.py), metered under its name; None, or an
        answer that was not sent, when it won't."""
        path, label = request.path, f"outside/{outside.name}"
        sent, asked = outside_request(path, request[ASKED], outside.model)
        held.set(compact_json(sent))
        tools = offered_tools(path, sent)
        del sent   # not kept for as long as the answer takes
        request["served_by"] = label
        counts = self.meter.counts(entry.key_id, label)
        if (row := request.get(ROW)) is not None:
            row.model = label
        up = _Upstream({}, held, counts, Strip.NONE if asked else Strip.FINAL, path, None,
                       tools, row=row)

        async def relay(upstream, resp, chunks) -> None:
            counts.requests += 1
            await self._relay(upstream, resp, up, chunks, None)

        return await self.names.send(
            request, f"{outside.url}{path.removeprefix('/v1')}",
            outside_headers(outside, request.headers), held, relay=relay)

    def _meter_id(self, request: web.Request, entry: KeyEntry) -> str | None:
        """The key id `request` is metered under. The control plane's own chats are the
        playground's: counted, but apart; its reads are not metered (None)."""
        if entry.key_id != ADMIN_KEY_ID:
            return entry.key_id
        return None if request.method == "GET" else PLAYGROUND_KEY_ID

    def _counts(self, request: web.Request, entry: KeyEntry, model: str) -> Counts | None:
        meter_id = self._meter_id(request, entry)
        return None if meter_id is None else self.meter.counts(meter_id, model)

    async def _serve(self, request: web.Request, entry: KeyEntry, held: Body,
                     backend_id: str) -> web.StreamResponse:
        """The answer to a request whose key may send it and whose body, `held`, is in.
        From the pick below until _forward counts the request in flight there must be no
        await, or a burst of requests would all pass the in-flight cap before any of them
        took its slot."""
        if request.path == _MODELS and self._asleep():
            return models_answer(self._names_for(entry))
        body = held.data
        meter_id, counts_for = self._meter_id(request, entry), partial(
            self._counts, request, entry)
        if request.path in DECISION_ROUTES and len(body) > _DECISION_BODY_LIMIT:
            return self._refused(counts_for(self.served_name), self._decision_too_large())
        # Every POST body must parse, for its inline images to be checked (images.py;
        # a pooling route takes no video or audio); only a scheduled route's parse
        # (`req`) is metered, rewritten and routed on. A big one is checked in a thread
        # (_THREAD_BODY): still before the pick.
        parsed, part = None, None
        if request.method == "POST":
            big = len(body) > _THREAD_BODY   # see _THREAD_BODY
            async with self._one_big if big else nullcontext():
                try:
                    if entry.models is None:
                        parsed, repeated = parse_json(body), False
                    elif big:
                        parsed, repeated = await asyncio.get_running_loop().run_in_executor(
                            _CHECKS, _parse_naming_model, body)
                    else:
                        parsed, repeated = _parse_naming_model(body)
                except ValueError:
                    return self._refused(counts_for(self.served_name), self._unreadable())
                # Never metered: no usage row for a model the key may not use.
                if entry.models is not None and (refused := self._model_refusal(
                        entry.models, request.path, parsed, repeated)) is not None:
                    return self._refused(None, refused)
                media = request.path not in POOLING_ROUTES
                check = partial(refused_part, parsed, media=media)
                part = (await asyncio.get_running_loop().run_in_executor(_CHECKS, check)
                        if big else check())
        req = parsed if scheduled(request.method, request.path) else None
        name = parsed.get("model") if isinstance(parsed, dict) else None
        aside = self.companions.get(name) if isinstance(name, str) else None
        model = (self.rewrites.metered_model(req, self.served_name) if aside is None
                 else str(name))
        if (row := request.get(ROW)) is not None:
            row.model = model
        counts = counts_for(model)
        if request.path == "/v1/responses" and isinstance(req, dict) \
                and req.get("previous_response_id") is not None:
            return self._refused(counts, self._keeps_no_responses())
        if request.path in POOLING_ROUTES and isinstance(req, dict) \
                and req.get("encoding_format", "float") not in _JSON_ENCODINGS:
            return self._refused(counts, self._unmetered_encoding())
        if request.path in DECISION_ROUTES and isinstance(req, dict) \
                and (refused := self._decision_refusal(req, body)) is not None:
            return self._refused(counts, refused)
        if part is not None:
            return self._refused(counts, self._refused_part(*part))
        # The client's own request, before the rewrites (which build new objects).
        size = len(body)
        record = None if aside is not None else self.capture.record(
            request.path, req, request.headers, size=size,
            request_id=backend_id, key_id=meter_id, model=model)
        # A companion is another model: not the endpoint's efforts nor its sampling settings.
        rewrites = (self.rewrites if aside is None
                    else replace(self.rewrites, efforts=(), sampling={}))
        if (edited := rewrites.rewritten(request.path, req, tier=entry.tier)) is not None:
            req = edited
        strip = Strip.NONE
        if counts is not None:
            # Serialises `req` (the rewrites included) exactly when it asks for usage.
            body, strip = ask_for_stream_usage(request.path, req, body)
        if edited is not None and strip == Strip.NONE:
            body = compact_json(req)
        session = session_of(request.headers, self.agent_headers)
        prefix = None if session else self._prefix_key(request.path, req)   # a session wins
        # The control plane's reads skip admission: the dashboard must still see
        # a saturated fleet answering. Its playground chats are real load: capped.
        cap = 0 if meter_id is None else self.max_inflight
        self.num_requests += 1
        prices = (self.prices.for_tier(entry.tier)
                  if self.prices is not None and counts is not None and aside is None else None)
        split = False
        if self.prefill is not None and aside is None and request.method == "POST" \
                and request.path in SPLIT_PATHS:
            sent = parse_json(body)   # what goes out, rewrites and usage asked for included
            if split := isinstance(sent, dict) and bool(sent):
                # The transfer parameters are the gateway's to set (see _forward).
                body = compact_json({k: v for k, v in sent.items() if k != TRANSFER})
        held.set(body)
        unreported = None
        if entry.tpm_limit is not None and req is not None:
            unreported = partial(self.tokens.estimate, entry.key_id, prompt_text(req))
        upstream = _Upstream(self._upstream_headers(request, backend_id, entry.tier), held,
                             counts, strip, request.path, prices,
                             offered_tools(request.path, req), split=split,
                             unreported=unreported, record=record, row=row,
                             models=self._names_for(entry) if request.path == _MODELS
                             and (entry.models is not None or self.names.names
                                  or self.companions) else None, aside=aside is not None)
        conversation = None if aside is not None else self._conversation(request, req,
                                                                          meter_id)
        # The size rule reads the client's body, not the bytes the rewrites add.
        route = None if aside is not None else self._model_route(request, req, size,
                                                                  conversation)
        if route is None:   # a routed request is counted under the model that answers it
            self._count_request(request, meter_id, model, model)
        # Freed before the next big body is parsed (see _CHECKS), as nothing awaited since
        # this one was. A "checked" answer still needs the tools the request offered.
        req = ({k: req.get(k) for k in ("tools", "tool_choice")} if route == "checked"
               else None)
        body = parsed = check = edited = sent = None
        try:
            if self.sleep is not None and self._asleep():
                return self._no_slot(entry, counts, self.sleep.turn_away(request.path))
            if route is not None:
                small = SMALL_PREFIX + model
                try:
                    answered = await self._on_small(request, upstream, route, req,
                                                    session=session, cap=cap,
                                                    conversation=conversation,
                                                    row=partial(counts_for, small))
                finally:   # under the model that answered, or was answering a client that left
                    self._count_request(request, meter_id, model, small if request.get(
                        "model_route") == "small" else model)
                if answered is not None:
                    return answered
            if self._over_share(entry.key_id, cap, None if aside is None else model):
                self.num_over_share += 1
                return self._no_slot(entry, counts, _full(self._limited(
                    "This endpoint is full, and this key has its share of it in use; "
                    "retry shortly.")))
            target = (aside or self.fleet).pick(session, prefix=prefix, cap=cap, size=held.size)
            if target is None:
                return self._overloaded(entry, counts)
            if aside is not None:
                with counted(self.aside_slots[model], entry.key_id):
                    answer = await self._forward(request, target, upstream, retries_left=0,
                                                 fleet=aside)
                return answer.response() if isinstance(answer, _Failed) else answer
            # Entered with no await since the pick.
            with counted(self.key_slots, entry.key_id), self.fleet.keyed(prefix):
                return await self._with_retries(request, target, upstream,
                                                session=session, cap=cap)
        finally:
            # Every way the request ends: answered whole, refused, failed, hung up.
            if record is not None:
                self.capture.settle(record, request.get("model_route"))

    def _asleep(self) -> bool:
        """Whether this endpoint sleeps, or is waking up (sleep.py)."""
        if self.sleep is None or not self.fleet.awake:
            return self.sleep is not None
        self.sleep.awake()
        return False

    def _names_for(self, entry: KeyEntry) -> list[str]:
        """The models `entry`'s key may name here."""
        if entry.models is not None:
            return list(self._served_of(entry.models))
        return [self.served_name, *self.companions,
                *sorted(self.rewrites.adapters | self.names.names.keys())]

    def _conversation(self, request: web.Request, req: object,
                      meter_id: str | None) -> str | None:
        """The conversation of a chat completion model routing may send to the small
        model (conversation_of), within the key `meter_id` it is metered under: one key's
        escalation never moves another key's turns. None for any other request."""
        if self.small is None or request.path != CHAT:
            return None
        key = conversation_of(request, req)
        return None if key is None else f"{meter_id}\0{key}"

    def _model_route(self, request: web.Request, req: object, size: int,
                     conversation: str | None) -> Route | None:
        """Where model routing sends a chat completion of `conversation`
        (model_routing.py): the large model while the small one has no healthy
        replica. None when the request is not routed: no small model, or another
        route."""
        small = self.small
        if small is None or request.path != CHAT:
            return None
        if not any(small.healthy.get(t) for t in small.targets):
            return "large"
        return self.model_routing.route(request.path, req, request.headers, size,
                                        conversation)

    async def _on_small(self, request: web.Request, up: _Upstream, route: Route,
                        req: object, *, session: str | None, cap: int,
                        conversation: str | None,
                        row: Callable[[], Counts | None]) -> web.StreamResponse | None:
        """The small model's answer, metered on `row` (the small model's usage row), or
        None for the large model to answer: the rule or no room on the small fleet sent
        it there, or the small model's answer was not a 2xx (a replica that failed, a
        prompt past its context) or (`route` "checked") called no offered tool, when it
        is escalated, and `conversation` with it. The answer says which in its
        X-Model-Route header."""
        small = self.small
        target = None if small is None or route == "large" else small.pick(
            session, cap=cap, size=up.body.size)
        if small is None or target is None:
            self.routes.large += 1
            request["model_route"] = "large"
            return None
        request["model_route"] = "small"
        up = replace(up, to_small=True, counts=row())
        if route == "checked" and isinstance(req, dict):
            up = replace(up, check=lambda body: calls_a_tool(req, body))
        up.body.keep = True   # the large model may need it after the small one had it
        answer = await self._forward(request, target, up, retries_left=1, fleet=small)
        up.body.keep = False
        if isinstance(answer, _Failed):
            self.routes.escalated += 1
            request["model_route"] = "escalated"
            self.model_routing.escalate(conversation)
            return None
        self.routes.small += 1
        return answer

    def _count_request(self, request: web.Request, meter_id: str | None, model: str,
                       row: str) -> None:
        """Count a metered request (`meter_id` None: it is not) under `row`, and the
        session it names under `model`, the endpoint's own: a session whose turns both
        models answered is one session."""
        if meter_id is None:
            return
        self.meter.counts(meter_id, row).requests += 1
        # Counted whatever routes (metering.py): all the agents' headers are read.
        if (seen := session_of(request.headers, AGENT_HEADERS)) is not None:
            self.meter.saw_session(meter_id, model, seen)

    def _prefix_key(self, path: str, req: object) -> str | None:
        """The prefix-routing key (prefix.py) of a request to `path` whose parsed body
        is `req`, when prefix routing is on and there is a replica to choose."""
        if not self.prefix_chars or len(self.fleet.targets) < 2:
            return None
        return prefix_key(path, req, chars=self.prefix_chars)

    def _refused(self, counts: Counts | None, response: web.Response) -> web.Response:
        """`response`, for a request refused before reaching a backend: counted in
        requests_total and, when metered, as a request and an error of its key."""
        self.num_requests += 1
        if counts is not None:
            counts.requests += 1
            counts.errors += 1
        return response

    def _served_of(self, models: tuple[str, ...]) -> tuple[str, ...]:
        """Those of a key's `models` this endpoint serves: its served name, adapters and
        companions.
        A name it does not serve would reach vLLM, whose 404 names the served ones."""
        return tuple(m for m in models if m == self.served_name
                     or m in self.rewrites.adapters or m in self.companions
                     or m in self.names.names)

    def _model_refusal(self, models: tuple[str, ...], path: str, req: object,
                       repeated: bool) -> web.Response | None:
        """The answer for a request to `path` from a key held to `models` whose body
        (parsed: `req`) asks for a model the key may not use here, else None (see the
        module comment). A missing or null `model` asks for the served name; any other
        value must be one of `models` this endpoint serves, as it is. `repeated`: the body
        names `model` more than once."""
        if repeated:
            self.num_model_refused += 1
            return web.json_response(
                {"error": {"message": "The request body names model more than once.",
                           "type": "invalid_request_error", "param": "model"}}, status=400)
        model = req.get("model") if isinstance(req, dict) else None
        asked = self.served_name if model is None else model
        allowed = self._served_of(models)
        if asked not in allowed or (asked == self.served_name
                                    and self._runs_an_adapter(path, req, allowed)):
            return self._model_refused()
        return None

    def _runs_an_adapter(self, path: str, req: object, allowed: tuple[str, ...]) -> bool:
        """Whether vLLM may run an adapter not in `allowed` for a request to `path` (its
        body parsed: `req`) that names the base model: one named like a content part's type
        (_part_types). Messages are turned into chat first, whose parts are text, images,
        and a tool result's tool references, text and images, so there a tool result
        counts as all three.

        This relies on the gateway's adapter list naming every adapter the replica loaded:
        an adapter loaded without being on it (a runtime load, a plugin) would slip past."""
        others = self.rewrites.adapters.difference(allowed)
        if path not in _PART_TYPED or not others or not isinstance(req, dict):
            return False
        messages = req.get("messages")
        conversations = (messages if path == _BATCH_CHAT and isinstance(messages, list)
                         else [messages])
        types = set().union(*map(_part_types, conversations))
        if path == _ANTHROPIC and "tool" in types:
            types |= {"text", "image"}
        return not others.isdisjoint(types)

    def _model_refused(self) -> web.Response:
        """The 403 for a key held to models asking for another (see the module comment)."""
        self.num_model_refused += 1
        return web.Response(status=403, body=_MODEL_REFUSED, content_type="application/json")

    def _unreadable(self) -> web.Response:
        """The 400 for a request whose body is not JSON the gateway can parse (nested too
        deep included): its inline images could not be checked (images.py), and no
        backend could do useful work with it."""
        self.num_bad_request += 1
        return web.json_response(
            {"error": {"message": "The request body is not valid JSON, or is nested "
                                  "too deeply to read.",
                       "type": "invalid_request_error"}}, status=400)

    def _body_refused(self, refusal: BodyRefused) -> web.Response:
        """The answer for a request whose body was not read whole (bodies.py)."""
        busy = refusal.status == 503
        return web.json_response(
            {"error": {"message": refusal.message,
                       "type": "server_error" if busy else "invalid_request_error"}},
            status=refusal.status,
            headers={"Retry-After": str(_RETRY_AFTER_S)} if busy else None)

    def _keeps_no_responses(self) -> web.Response:
        """The 400 for a Responses request naming an earlier response: the replicas keep
        none (see the module comment), so every one would answer that it does not exist."""
        self.num_bad_request += 1
        return web.json_response(
            {"error": {"message": "This endpoint keeps no responses, so previous_response_id "
                                  "cannot name one: send the whole conversation in input.",
                       "type": "invalid_request_error", "param": "previous_response_id"}},
            status=400)

    def _unmetered_encoding(self) -> web.Response:
        """The 400 for a pooling request asking for its answer as raw bytes: that answer
        carries its usage in a header or nowhere, so it could not be metered."""
        self.num_bad_request += 1
        return web.json_response(
            {"error": {"message": "This endpoint answers in JSON: encoding_format must be "
                                  "float or base64.",
                       "type": "invalid_request_error", "param": "encoding_format"}},
            status=400)

    def _refused_part(self, field: str, message: str) -> web.Response:
        """The 400 for a request with a part the gateway refuses (images.py): an inline
        image that is not a PNG, JPEG, WebP or GIF, or video or audio on a pooling route;
        `field` is where it was."""
        self.num_bad_request += 1
        return web.json_response(
            {"error": {"message": message, "type": "invalid_request_error", "param": field}},
            status=400)

    def _decision_refusal(self, req: dict, body: bytes) -> web.Response | None:
        """The 400 for a decisions body (`body`, parsed: `req`) that is not forwarded, else
        None: one naming media (vLLM fetches the URLs they name, so this route takes no
        media for now); one whose answer could echo it longer than it came (not
        _plain_questions, or not sent as UTF-8: JSON may come as UTF-16, whose text is up to
        1.5 times longer in vLLM's UTF-8 answer); and one that cannot be written as UTF-8
        (an unpaired surrogate: vLLM would run every read, then fail to write its answer,
        which would carry no usage)."""
        if (media := next((k for k in _MEDIA if req.get(k)), None)) is not None:
            message = ("This endpoint takes no media: images, audio and videos are not "
                       "accepted.")
            param = media
        elif not _plain_questions(req.get("questions")):
            message = ("questions must be an object of question objects, each with criteria "
                       "that are null, a list of strings, or an object of strings or nulls.")
            param = "questions"
        else:
            try:
                if json.detect_encoding(body).startswith("utf-8"):
                    json.dumps(req, ensure_ascii=False).encode()
                    return None
            except (UnicodeEncodeError, RecursionError):
                pass
            message = ("The request body must be UTF-8 text (no unpaired surrogates), "
                       "nested no deeper than the gateway can read.")
            param = None
        self.num_bad_request += 1
        return web.json_response(
            {"error": {"message": message, "type": "invalid_request_error", "param": param}},
            status=400)

    def _decision_too_large(self) -> web.Response:
        """The 413 for a decisions body past _DECISION_BODY_LIMIT: its answer could
        outgrow what the gateway reads whole for its usage, and go unmetered."""
        self.num_bad_request += 1
        return web.json_response(
            {"error": {"message": "A decisions request may be at most 2 MiB.",
                       "type": "invalid_request_error"}}, status=413)

    def _overloaded(self, entry: KeyEntry, counts: Counts | None) -> web.Response:
        """The 429 for a request every replica is too full to take."""
        self.num_overloaded += 1
        return self._no_slot(entry, counts, _full(web.json_response(
            {"error": "every replica is at capacity; retry shortly"},
            status=429, headers={"Retry-After": str(_RETRY_AFTER_S)})))

    def _no_slot(self, entry: KeyEntry, counts: Counts | None,
                 response: web.Response) -> web.Response:
        """`response`, for a request that got no slot (it is already counted as a
        request)."""
        if entry.rpm_limit is not None:
            self.rate.refund(entry.key_id)   # refused before any work: no request spent
        if counts is not None:
            counts.errors += 1
        return response

    def _upstream_headers(self, request: web.Request, backend_id: str,
                          tier: str | None) -> dict[str, str]:
        """The headers a backend gets for `request` from a key of `tier`: the client's
        that routes.py lists, then the ones the gateway decides."""
        # With an upstream key the client's own bearer stops HERE (it was just
        # checked) and the backend gets the internal one it was launched with: that
        # key is what makes a replica reachable only THROUGH this gateway, since on a
        # cloud launch its own port is public.
        keep = self._client_headers
        headers = {k: v for k, v in request.headers.items() if k.lower() in keep}
        headers[REQUEST_ID_HEADER] = backend_id
        headers.update(self.rewrites.headers(tier))
        if self.upstream_key:
            headers["Authorization"] = f"Bearer {self.upstream_key}"
        return headers

    async def _with_retries(self, request: web.Request, target: str, upstream: _Upstream,
                            *, session: str | None, cap: int) -> web.StreamResponse:
        """Forward to `target`, then to another one while a failed attempt may be
        retried (see the module comment)."""
        counts = upstream.counts
        tried: set[str] = set()
        while True:
            tried.add(target)
            resp = await self._forward(request, target, upstream,
                                       retries_left=_MAX_RETRIES + 1 - len(tried), cap=cap)
            if not isinstance(resp, _Failed):
                return resp
            # Picked only now: the fleet may have filled up while that attempt ran. A
            # body dropped meanwhile (bodies.py) can't be sent again.
            nxt = (None if upstream.body.dropped
                   else self.fleet.pick(session, exclude=frozenset(tried), cap=cap))
            if nxt is None:   # nothing left to try: relay that failure as it came
                if counts is not None:
                    counts.errors += 1
                return resp.response()
            self.num_retries += 1
            logger.warning("retrying on %s after %s failed", nxt, target)
            target = nxt

    async def _forward(self, request: web.Request, target: str, up: _Upstream, *,
                       retries_left: int, fleet: Fleet | None = None,
                       cap: int = 0) -> web.StreamResponse | _Failed:
        """Send the request to one target of `fleet` (the gateway's own by default) and
        relay its answer. A _Failed means the target failed before answering anything
        (a connect error, or a 502/503 status) with `retries_left` to try another one:
        it holds that answer, for the client if nothing else can take the request. With
        `up.check`, an answer that fails it is a _Failed too (see _held). `cap`: the
        in-flight cap of a replica a cut answer may go on at (see _continued)."""
        fleet = fleet or self.fleet
        url = _url(request, target)
        counts = up.counts
        flight = fleet.begin(target, up.body.size)
        if up.row is not None:
            up.row.replica = target
        up.body.hold()
        resp: web.StreamResponse | None = None
        try:
            async with flight.deadline:
                # Listed only while its deadline is live: Fleet._end_requests moves it.
                fleet.track(target, flight)
                end = b""
                # A split prefills on the large model's prefill servers: never the small's.
                if up.split and self.prefill is not None and fleet is self.fleet:
                    params = await self._prefilled(up, self.prefill)
                    if params is not None:   # one more member of the body's object
                        end = b"," + compact_json({TRANSFER: params})[1:]
                more, body = up.body.outgoing(end)
                async with self._http().request(
                    request.method, url, headers={**up.headers, **more}, data=body,
                    allow_redirects=False,
                    # sock_read: between two bytes, so only a backend that sends
                    # nothing at all for that long times out. connect: DNS and TCP
                    # (the pool has no cap, so nothing waits for a free connection).
                    timeout=aiohttp.ClientTimeout(total=None, connect=10,
                                                  sock_read=self.read_timeout_s),
                ) as upstream:
                    flight.last_byte = self._clock()
                    out_headers = {k: v for k, v in upstream.headers.items()
                                   if k.lower() not in _DROPPED_HEADERS}
                    # A replica refusing a keying gateway's key holds an older one:
                    # unkeyed (fleet.py), and the request may go to another. The client
                    # is not told its own key failed: a 503 it may retry.
                    if upstream.status == 401 and fleet.key_refused(target):
                        if counts is not None and not retries_left:
                            counts.errors += 1
                        failed = self._rekeying(target)
                        return failed if retries_left else failed.response()
                    if retries_left and upstream.status in _RETRY_STATUSES:
                        logger.warning("target %s answered %d", target, upstream.status)
                        kept = await _read_up_to(upstream.content, _FAILED_BODY_LIMIT,
                                                 _FAILED_BODY_S)
                        return _Failed(upstream.status, out_headers, kept)
                    if up.to_small and not 200 <= upstream.status < 300:
                        return _Failed(upstream.status, out_headers, b"")
                    kind = answer_kind(up.path, upstream.status, upstream.content_type)
                    chunks, usage = self._chunks(upstream, flight, kind, fleet), None
                    if (self.continue_answers and kind == "stream" and up.path == CHAT
                            and fleet is self.fleet and not up.split):
                        flight.close = upstream.close   # ended by the fleet: continued too
                        chunks = self._continued(request, up, flight, chunks, cap)
                    if up.check is not None:
                        if (held := await _held(upstream, chunks, up.check)) is None:
                            return _Failed(upstream.status, out_headers, b"")
                        chunks = _then(held, chunks)
                    if up.models is not None and 200 <= upstream.status < 300:
                        chunks = _listed(chunks, up.models,
                                         {*self.names.names, *self.companions})
                    if (up.prices is not None and upstream.status < 400
                            and upstream.content_type == "application/json"):
                        chunks, usage = await _priced(chunks, out_headers, up.prices)
                    resp = web.StreamResponse(status=upstream.status,
                                              headers=out_headers)
                    if up.row is not None:
                        up.row.cut = True   # until it is through
                        up.row.stream = kind == "stream"
                    await resp.prepare(request)
                    if counts is not None and upstream.status >= 400:
                        counts.errors += 1
                    usage = await self._relay(upstream, resp, up, chunks, usage)
                    await resp.write_eof()
                    if up.row is not None:
                        up.row.cut = False
                    # A continued answer's times are two replicas': judged for neither.
                    if (kind is not None and usage is not None and not up.aside
                            and flight.target == target):
                        self.fleet.judge(flight, kind, usage_tokens(usage)[1])
                    return resp
        except asyncio.CancelledError:
            # The client hung up (see the module comment) before its answer began:
            # one that began counts itself (_relay_stream, _relay_body).
            if counts is not None and resp is None:
                counts.incomplete += 1
                if up.unreported is not None:
                    up.unreported(0)
            raise
        except (aiohttp.ClientError, TimeoutError) as exc:
            if resp is not None and (request.transport is None
                                     or request.transport.is_closing()):
                # The CLIENT hung up mid-response (aiohttp raises a failed
                # write to it as a ClientError too): the backend is fine.
                return resp
            if target in fleet.healthy:   # never resurrect a dropped target
                fleet.healthy[target] = False   # re-probed by the health loop
            # Every timeout is a TimeoutError: which one fired decides the answer.
            ended = flight.deadline.expired()   # by Fleet._end_requests
            read_timeout = not ended and isinstance(exc, aiohttp.SocketTimeoutError)
            logger.warning("request %s: target %s failed: %s", request.get("request_id", "-"),
                           target, "ended" if ended else exc)
            if (resp is None and retries_left and not ended
                    and isinstance(exc, _CONNECT_ERRORS)):
                body = json.dumps({"error": self._unavailable(target)}).encode()
                return _Failed(502, {"Content-Type": "application/json"}, body)
            if counts is not None and (resp is None or resp.status < 400):
                counts.errors += 1   # a >= 400 status was counted already
            if resp is not None and up.row is not None:
                up.row.broken = True
            if resp is not None:
                # response already started (streaming): a 502 body can no
                # longer be sent — close the stream and let the client see a
                # truncated response rather than raising inside aiohttp.
                return resp
            if read_timeout:
                return web.json_response(
                    {"error": f"replica {self.replica_label(target)} sent nothing "
                              f"for {self.read_timeout_s:g} s"}, status=504)
            return web.json_response({"error": self._unavailable(target)}, status=502)
        finally:
            if (row := up.row) is not None and row.stream and flight.first_byte is not None:
                row.first_ms = round((flight.first_byte - row.started) * 1000.0, 1)
            fleet.end(flight.target, flight)   # where its answer came from last

    async def _prefilled(self, up: _Upstream, prefill: Prefill) -> dict | None:
        """The transfer parameters a prefill server answers `up`'s request with, None when
        it is to be served whole. The prefill server's copy of the body is counted too."""
        copy = Body(self.bodies, up.body.owner)
        copy.set(compact_json(prefill_request(parse_json(up.body.data))))
        try:
            return await prefill.handoff(self._http(), up.path, up.headers, copy,
                                         self.read_timeout_s)
        finally:
            copy.drop()

    def _unavailable(self, target: str) -> str:
        return f"replica {self.replica_label(target)} unavailable"

    def _rekeying(self, target: str) -> _Failed:
        """The answer for a request `target` refused for this gateway's upstream key."""
        body = json.dumps({"error": f"replica {self.replica_label(target)} is switching "
                                    "keys; retry shortly"}).encode()
        return _Failed(503, {"Content-Type": "application/json",
                             "Retry-After": str(_RETRY_AFTER_S)}, body)

    async def _chunks(self, upstream: aiohttp.ClientResponse, flight: InFlight,
                      kind: Kind | None, fleet: Fleet) -> AsyncIterator[bytes]:
        """The backend's body as it arrives, noting when (see Fleet._end_requests),
        and the answer's time when it is timed as `kind` (see latency.py): a
        streamed one's at its first byte, a whole one's once its last byte is
        relayed (not if the relay fails first)."""
        async for chunk in upstream.content.iter_any():
            flight.last_byte = self._clock()
            if flight.first_byte is None:
                flight.first_byte = flight.last_byte
            if kind == "stream":
                fleet.observe(flight, kind)
                kind = None   # timed at its first byte only
            yield chunk
        if kind == "whole":
            fleet.observe(flight, kind)

    async def _continued(self, request: web.Request, up: _Upstream, flight: InFlight,
                         chunks: AsyncIterator[bytes], cap: int) -> AsyncIterator[bytes]:
        """A chat stream (`chunks`) in whole events, continued once on another replica
        (under `cap` in flight) should its own fail after it began, or be ended by the
        fleet (`flight.close`, see Fleet._end_requests): continuation.py. When it can't
        be, the failure goes on as it came, and the stream is cut."""
        sent, events = Sent(), Events()
        try:
            async for chunk in chunks:
                whole = events.feed(chunk)
                for event in whole:
                    sent.see(event)
                if whole:
                    yield b"".join(whole)
            if rest := events.rest():
                yield rest
            return
        except aiohttp.ClientError as exc:
            cut = exc
        gone = request.transport is None or request.transport.is_closing()
        body = None if gone or up.body.dropped else sent.request(up.body.data)
        nxt = None if body is None else self.fleet.pick(exclude=frozenset({flight.target}),
                                                        cap=cap)
        if nxt is None or not self.fleet.healthy.get(nxt):
            raise cut
        logger.warning("request %s: continuing on %s after %s failed: %s",
                       request.get("request_id", "-"), nxt, flight.target, cut)
        if flight.target in self.fleet.healthy:   # never resurrect a dropped target
            self.fleet.healthy[flight.target] = False
        self.num_retries += 1
        flight.close = None   # the fleet ends the second replica's answer as any other
        self.fleet.move(flight, nxt)
        if up.row is not None:
            up.row.replica = nxt
        copy = Body(self.bodies, up.body.owner)
        copy.set(body)
        try:
            more, data = copy.outgoing()
            async with self._http().post(
                    _url(request, nxt), headers={**up.headers, **more}, data=data,
                    allow_redirects=False,
                    timeout=aiohttp.ClientTimeout(total=None, connect=10,
                                                  sock_read=self.read_timeout_s),
            ) as upstream:
                if upstream.status != 200 or upstream.content_type != "text/event-stream":
                    logger.warning("request %s: %s answered %d to the continuation",
                                   request.get("request_id", "-"), nxt, upstream.status)
                    raise cut
                events = Events()
                async for chunk in upstream.content.iter_any():
                    flight.last_byte = self._clock()
                    if whole := events.feed(chunk):
                        yield b"".join(map(sent.resumed, whole))
                if rest := events.rest():
                    yield rest
        finally:
            copy.drop()

    async def _relay(self, upstream: aiohttp.ClientResponse, resp: web.StreamResponse,
                     up: _Upstream, chunks: AsyncIterator[bytes],
                     usage: dict | None) -> dict | None:
        """Copy the backend's body (`chunks`) to the client, picking up its usage
        record (`usage` when it was read already): that record, for a metered request
        whose answer got through whole with one."""
        counts = up.counts
        if counts is None:
            async for chunk in chunks:
                await resp.write(chunk)
            return None
        check = (AnswerCheck(up.path, up.tools)
                 if 200 <= upstream.status < 300 and up.path in GENERATION_ROUTES else None)
        record = up.record if check is not None else None
        unreported = up.unreported if 200 <= upstream.status < 300 else None
        if upstream.content_type == "text/event-stream":
            return await _relay_stream(chunks, resp, counts, strip=up.strip,
                                       prices=up.prices, check=check, record=record,
                                       unreported=unreported, row=up.row)
        return await _relay_body(chunks, resp, counts, content_type=upstream.content_type,
                                 usage=usage, check=check, record=record,
                                 unreported=unreported, row=up.row)

    # ---------------------------- admin ------------------------------ #

    def _require_admin(self, request: web.Request) -> web.Response | None:
        if not self.auth.is_admin(request):
            return web.json_response({"error": "admin token required"},
                                     status=401)
        return None

    async def handle_health(self, request: web.Request) -> web.Response:
        """Per-target detail (backend addresses) — the control plane's view. A
        draining target is listed until it is dropped; one held for a GPU fault
        shows as draining, with the fault's code as `drain_reason`."""
        if (denied := self._require_admin(request)) is not None:
            return denied
        fleet = self.fleet
        fleet.finish_drains()
        return web.json_response({
            "version": GATEWAY_VERSION,
            "capabilities": list(self.capabilities),
            "instance": self.meter.instance,
            "key_set_hash": self.auth.set_hash,
            "targets": {t: {"healthy": fleet.healthy[t],
                            "inflight": fleet.inflight[t],
                            "draining": t in fleet.draining or t in fleet.held,
                            "drain_reason": held.fault if (held := fleet.held.get(t))
                            else None,
                            "weight": fleet.weights.get(t, 1.0),
                            "keyed": fleet.holds_key(t),
                            "switchable": fleet.can_switch(t),
                            "latency": fleet.latency.report(t),
                            "goodput": fleet.goodput.report(t)}
                        for t in [*fleet.targets, *fleet.draining]},
            "goodput_targets": fleet.goodput.targets_report(),
            "requests": self.num_requests,
            "rejected": self.num_rejected,
            "retries": self.num_retries,
            "overloaded": self.num_overloaded,
            "rate_limited": self.num_rate_limited,
            "key_inflight_limited": self.num_key_inflight,
            "key_tokens_limited": self.num_key_tokens,
            "over_share": self.num_over_share,
            "max_inflight_per_target": self.max_inflight,
            "connections": {"open": len(self.connections), "max": self.connection_cap(),
                            "closed": dict(self.connections.closed)},
            "bodies": {"held_bytes": self.bodies.held, "max_bytes": self.bodies.limit,
                       "refused": dict(self.bodies.refused)},
            "model_routing": self._routing_report(),
            "companions": {name: {"healthy": f.healthy[f.targets[0]],
                                  "inflight": f.inflight[f.targets[0]]}
                           for name, f in self.companions.items()},
            "sleep": self._sleep_report(),
            "names": self.names.report(),
            **({"prefill": self.prefill.report()} if self.prefill is not None else {}),
        })

    def _sleep_report(self) -> dict | None:
        """`sleep` in /gateway/health (sleep.py); None when this endpoint never sleeps."""
        if self.sleep is None:
            return None
        return {"asleep": self._asleep(), **self.sleep.report()}

    def _routing_report(self) -> dict | None:
        """Model routing in /gateway/health: the small model's replicas, the rule and
        the chat completions each model answered. None when it is off."""
        small = self.small
        if small is None:
            return None
        return {"small_targets": {t: {"healthy": small.healthy[t],
                                      "inflight": small.inflight[t]}
                                  for t in small.targets},
                "max_bytes": self.model_routing.max_bytes,
                "small": self.routes.small, "large": self.routes.large,
                "escalated": self.routes.escalated}

    async def handle_public_health(self, request: web.Request) -> web.Response:
        """Liveness for monitors and load balancers: no backend detail."""
        del request
        up = sum(self.fleet.healthy[t] and t not in self.fleet.held
                 and self.fleet.holds_key(t) for t in self.fleet.targets)
        asleep = self._asleep()   # as meant: nothing is wrong with the endpoint
        return web.json_response({"healthy_targets": up, **({"asleep": True} if asleep else {})},
                                 status=200 if up or asleep else 503)

    async def handle_metrics(self, request: web.Request) -> web.Response:
        """The fleet's Prometheus metrics: every replica's own (draining ones
        included), each sample labelled replica="<self.replica_label(target)>", then
        the gateway's routing counters. Only healthy replicas are scraped, with a
        short timeout, so one that stopped answering cannot hold up the whole
        reply past the dashboard proxy's own timeout; for one that was not
        scraped or did not answer, the counters of its last good scrape stand in,
        so fleet sums never dip. Same credentials as /v1/*: a blocked key is
        refused, and a key holder's reads take from its rate limit (each one
        scrapes every replica); never metered. A key held to models is refused: the
        metrics name the served model and the adapters running."""
        entry = self.auth.entry_for(request)
        if entry is None:
            self.num_rejected += 1
            return web.json_response({"error": "invalid or missing API key"},
                                     status=401)
        if (refused := self._wrong_network(request, entry)) is not None:
            return refused
        if entry.models is not None:   # the replicas' metrics name the models they serve
            return self._model_refused()
        if (refused := self._refusal(entry)) is not None:
            return refused
        known = [*self.fleet.targets, *self.fleet.draining]
        live = [t for t in known if self.fleet.healthy.get(t)]
        texts = await asyncio.gather(*(self._scrape(t) for t in live))
        fresh = {t: text for t, text in zip(live, texts) if text is not None}
        self._last_metrics = {t: self._last_metrics[t] for t in known
                              if t in self._last_metrics} | fresh
        parts = [(self.replica_label(t), fresh[t]) if t in fresh
                 else (self.replica_label(t), monotonic_only(self._last_metrics[t]))
                 for t in known if t in self._last_metrics]
        return web.Response(text=merge_metrics(parts) + self._router_metrics(known),
                            content_type="text/plain")

    def _upstream_auth(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.upstream_key}"} if self.upstream_key else {}

    async def _scrape(self, target: str) -> str | None:
        try:
            async with self.probe_http().get(
                f"{target}/metrics", headers=self._upstream_auth(),
                timeout=aiohttp.ClientTimeout(total=_SCRAPE_TIMEOUT_S),
            ) as resp:
                return await resp.text() if resp.status == 200 else None
        except (aiohttp.ClientError, asyncio.TimeoutError):
            return None

    def _router_metrics(self, targets: list[str]) -> str:
        """The gateway's own counters, per replica where they have one."""
        def per_replica(name: str, kind: str, help_: str, value) -> list[str]:
            return [f"# HELP {name} {help_}", f"# TYPE {name} {kind}",
                    *(f'{name}{{replica="{self.replica_label(t)}"}} {value(t)}'
                      for t in targets)]

        def single(name: str, kind: str, help_: str, *samples: str) -> list[str]:
            return [f"# HELP {name} {help_}", f"# TYPE {name} {kind}", *samples]

        lines = [
            *per_replica("panofabric_gateway_inflight", "gauge",
                         "Requests the gateway has in flight to each replica.",
                         lambda t: self.fleet.inflight.get(t, 0)),
            *per_replica("panofabric_gateway_replica_healthy", "gauge",
                         "1 when the replica's last health probe passed.",
                         lambda t: int(self.fleet.healthy.get(t, False))),
            *single("panofabric_gateway_requests_total", "counter",
                    "Requests to the model API past auth, those then refused for a "
                    "blocked key, a rate limit, a model the key may not use, capacity or "
                    "a body that could not be read included (see rejected_total).",
                    f"panofabric_gateway_requests_total {self.num_requests}"),
            *single("panofabric_gateway_retries_total", "counter",
                    "Requests retried on another replica.",
                    f"panofabric_gateway_retries_total {self.num_retries}"),
            *single("panofabric_gateway_rejected_total", "counter",
                    "Requests refused before reaching a replica.",
                    f'panofabric_gateway_rejected_total{{reason="auth"}} {self.num_rejected}',
                    f'panofabric_gateway_rejected_total{{reason="capacity"}} '
                    f"{self.num_overloaded}",
                    f'panofabric_gateway_rejected_total{{reason="rate_limit"}} '
                    f"{self.num_rate_limited}",
                    f'panofabric_gateway_rejected_total{{reason="blocked"}} '
                    f"{self.num_blocked}",
                    f'panofabric_gateway_rejected_total{{reason="bad_request"}} '
                    f"{self.num_bad_request}",
                    f'panofabric_gateway_rejected_total{{reason="model"}} '
                    f"{self.num_model_refused}",
                    f'panofabric_gateway_rejected_total{{reason="key_inflight"}} '
                    f"{self.num_key_inflight}",
                    f'panofabric_gateway_rejected_total{{reason="key_tokens"}} '
                    f"{self.num_key_tokens}",
                    f'panofabric_gateway_rejected_total{{reason="network"}} '
                    f"{self.num_wrong_network}",
                    f'panofabric_gateway_rejected_total{{reason="over_share"}} '
                    f"{self.num_over_share}",
                    *(f'panofabric_gateway_rejected_total{{reason="{r}"}} {n}'
                      for r, n in self.bodies.refused.items())),
            *single("panofabric_gateway_connections", "gauge", "Client connections open.",
                    f"panofabric_gateway_connections {len(self.connections)}"),
            *single("panofabric_gateway_connections_closed_total", "counter",
                    "Client connections the gateway refused or closed: full (at the cap, "
                    "each with a request in progress), idle (to make room at the cap), "
                    "header_timeout, header_size.",
                    *(f'panofabric_gateway_connections_closed_total{{reason="{r}"}} {n}'
                      for r, n in self.connections.closed.items())),
            *single("panofabric_gateway_body_bytes", "gauge",
                    "Bytes of request bodies counted against the gateway's memory for them.",
                    f"panofabric_gateway_body_bytes {self.bodies.held}"),
            *single("panofabric_gateway_draining", "gauge",
                    "Replicas taking no new requests while their last ones finish.",
                    "panofabric_gateway_draining "
                    f"{len(self.fleet.draining.keys() | self.fleet.held.keys())}"),
            *per_replica("panofabric_gateway_replica_draining", "gauge",
                         "1 while the replica takes no new requests: drained by the "
                         "control plane, or held for a GPU fault.",
                         lambda t: int(t in self.fleet.draining or t in self.fleet.held)),
            *single("panofabric_gateway_replica_gpu_fault", "gauge",
                    "1 for each replica held for the GPU fault it reported "
                    "(see serve/gpu_health.py).",
                    *(f'panofabric_gateway_replica_gpu_fault{{replica='
                      f'"{self.replica_label(t)}",fault="{h.fault}"}} 1'
                      for t, h in self.fleet.held.items() if t in targets)),
            *self.fleet.latency.exposition({t: self.replica_label(t) for t in targets}),
            *self.fleet.goodput.exposition({t: self.replica_label(t) for t in targets}),
        ]
        if self.small is not None:
            lines += single(
                "panofabric_gateway_model_route_total", "counter",
                "Chat completions by the model that answered: small, large (sent there "
                "by the routing rule), or escalated (tried on the small model, answered "
                "by the large one).",
                *(f'panofabric_gateway_model_route_total{{route="{r}"}} '
                  f"{getattr(self.routes, r)}" for r in ("small", "large", "escalated")))
        if self.prefix_chars:
            lines += single(
                "panofabric_gateway_prefix_routing_total", "counter",
                "Requests routed by prompt prefix: a hit went to the replica that holds "
                "the prefix, a miss to another one (that replica was too busy or full, "
                "or the key already had a request in flight).",
                f'panofabric_gateway_prefix_routing_total{{result="hit"}} '
                f"{self.fleet.prefix_hits}",
                f'panofabric_gateway_prefix_routing_total{{result="miss"}} '
                f"{self.fleet.prefix_misses}")
        return "\n".join(lines) + "\n"

    async def handle_retarget(self, request: web.Request) -> web.Response:
        """Control-plane push of the live backend set (requires the launch's
        admin token — the plan-time targets are placeholders on cloud
        launches, where island addresses exist only after provisioning), and
        of the targets to drain (see Fleet.retarget)."""
        if (denied := self._require_admin(request)) is not None:
            return denied
        try:
            body = await request.json()
            self.fleet.retarget(list(body["targets"]), list(body.get("draining") or []),
                                dict(body.get("weights") or {}))
            if self.sleep is not None:
                self.sleep.note = str(body.get("note") or "")
        except (KeyError, TypeError, ValueError, AttributeError, RecursionError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
        logger.info("retargeted -> %s (draining: %s)", ", ".join(self.fleet.targets),
                    ", ".join(self.fleet.draining) or "none")
        return web.json_response({"targets": self.fleet.targets,
                                  "draining": list(self.fleet.draining),
                                  "weights": self.fleet.weights})

    async def handle_keys(self, request: web.Request) -> web.Response:
        """Control-plane push of the whole key set, replacing the previous one."""
        if (denied := self._require_admin(request)) is not None:
            return denied
        before = self.auth.set_hash
        try:
            self.auth.replace(await request.json())
        except (ValueError, RecursionError) as exc:   # RecursionError: JSON nested too deep
            return web.json_response({"error": str(exc)}, status=400)
        if self.auth.set_hash != before:   # the same set is pushed every few seconds
            logger.info("key set %s: %d keys", self.auth.set_hash or "-", len(self.auth.keys))
        return web.json_response({"set_hash": self.auth.set_hash})

    async def handle_names(self, request: web.Request) -> web.Response:
        """Control-plane push of the names this gateway answers for, replacing the
        previous ones (names.py)."""
        if (denied := self._require_admin(request)) is not None:
            return denied
        before = self.names.set_hash
        try:
            self.names.replace(await request.json())
        except (ValueError, RecursionError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
        if self.names.set_hash != before:   # the same ones come again every few seconds
            logger.info("names %s: %s", self.names.set_hash or "-",
                        ", ".join(self.names.names) or "none")
        return web.json_response({"set_hash": self.names.set_hash})

    async def handle_usage(self, request: web.Request) -> web.Response:
        if (denied := self._require_admin(request)) is not None:
            return denied
        return web.json_response({**self.meter.snapshot(), "capture": self.capture.status()})

    async def handle_requests(self, request: web.Request) -> web.Response:
        """The newest requests (recent.py), of the keys asked for only when given: `keys`
        (key ids, or null for all) and `limit`. `replica` is a target, as in
        /gateway/health."""
        if (denied := self._require_admin(request)) is not None:
            return denied
        try:
            asked = await request.json()
            keys, limit = asked.get("keys"), asked.get("limit", 200)
        except (AttributeError, ValueError, RecursionError):
            return web.json_response({"error": "send a JSON object"}, status=400)
        if not (keys is None or isinstance(keys, list) and all(isinstance(k, str) for k in keys)) \
                or not isinstance(limit, int) or not 0 < limit <= ROWS:
            return web.json_response(
                {"error": f"`keys` is a list of key ids or null, `limit` 1 to {ROWS}"}, status=400)
        rows = self.recent.newest(keys=None if keys is None else frozenset(keys), limit=limit)
        return web.json_response({"instance": self.meter.instance, "requests": rows})

    async def handle_samples(self, request: web.Request) -> web.Response:
        """Each replica's last minute (recent.py): its answers' speed, its engine's queue
        and its GPUs' load; and the requests no replica was asked for (refused ones)."""
        if (denied := self._require_admin(request)) is not None:
            return denied
        fleet, rows = self.fleet, self.recent.since(SAMPLE_S)
        known = [*fleet.targets, *fleet.draining]
        texts = await asyncio.gather(*(self._scrape(t) if fleet.healthy.get(t) else _none()
                                       for t in known))
        return web.json_response({
            "instance": self.meter.instance,
            "seconds": SAMPLE_S,
            "targets": {t: {**speeds([r for r in rows if r.replica == t]),
                            **engine_gauges(text or ""),
                            # as of its last good probe: a dead replica's say nothing
                            "gpus": fleet.gpus.get(t, []) if fleet.healthy.get(t) else []}
                        for t, text in zip(known, texts, strict=True)},
            # Not what another endpoint answered for a name: that is its own traffic.
            "elsewhere": speeds([r for r in rows if r.replica is None and r.status >= 400]),
        })

    async def handle_capture(self, request: web.Request) -> web.Response:
        """The control plane's trace capture setting (capture.py), echoing its hash."""
        if (denied := self._require_admin(request)) is not None:
            return denied
        try:
            enabled, cap_bytes, set_hash = capture_push(await request.json())
        except (TypeError, ValueError, RecursionError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
        if enabled and not self.capture.available:
            return web.json_response(
                {"error": "capture unavailable: no capture directory"}, status=409)
        await self.capture.push(enabled, cap_bytes, set_hash)
        return web.json_response({"set_hash": set_hash, "capture": self.capture.status()})

    async def handle_capture_delete(self, request: web.Request) -> web.Response:
        """Delete the trace file (capture.py); capture stays on or off."""
        if (denied := self._require_admin(request)) is not None:
            return denied
        try:
            await self.capture.delete()
        except OSError as exc:
            return web.json_response(
                {"error": f"cannot delete {self.capture.path}: {exc.strerror or exc}",
                 "capture": self.capture.status()}, status=500)
        logger.info("trace capture: deleted %s", self.capture.path)
        return web.json_response({"capture": self.capture.status()})

    async def handle_probe(self, request: web.Request) -> web.Response:
        """One chat request to every healthy target that is not draining, the small
        model's too, for the control plane's own checks (probe.py): unmetered, outside
        admission."""
        if (denied := self._require_admin(request)) is not None:
            return denied
        try:
            body = await probe_body(request)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        headers = ({"Authorization": f"Bearer {self.upstream_key}"}
                   if self.upstream_key else {})
        fleets = {"replies": self.fleet, **({"small": self.small} if self.small else {})}
        live = {name: [t for t in f.targets if f.healthy.get(t) and f.holds_key(t)]
                for name, f in fleets.items()}
        replies = await asyncio.gather(*(probe_targets(self.probe_http(), targets, body,
                                                       headers) for targets in live.values()))
        return web.json_response(dict(zip(live, replies, strict=True)))

    async def handle_tls_chain(self, request: web.Request) -> web.Response:
        """The control plane's newer certificate chain for this gateway's key: served
        from the next handshake on (the same chain again changes nothing)."""
        if (denied := self._require_admin(request)) is not None:
            return denied
        if self.tls is None:
            return web.json_response({"error": "this gateway serves plain HTTP"}, status=404)
        body = await request.content.read(MAX_CHAIN_BYTES + 1)
        if len(body) > MAX_CHAIN_BYTES:
            return web.json_response({"error": "chain too large"}, status=413)
        try:
            self.tls.swap(body.decode())
        except (ssl.SSLError, UnicodeDecodeError):
            return web.json_response({"error": "not a certificate chain for this key"},
                                     status=422)
        logger.info("gateway: serving a new certificate chain")
        return web.json_response({"ok": True})

    def app(self) -> web.Application:
        app = web.Application(client_max_size=MAX_BODY,
                              middlewares=[self.connections.middleware])
        app.add_routes([
            web.get("/health", self.handle_public_health),
            web.get("/gateway/health", self.handle_health),
            web.post("/gateway/targets", self.handle_retarget),
            web.put("/gateway/keys", self.handle_keys),
            web.put("/gateway/names", self.handle_names),
            web.get("/gateway/usage", self.handle_usage),
            web.post("/gateway/requests", self.handle_requests),
            web.get("/gateway/samples", self.handle_samples),
            web.put("/gateway/capture", self.handle_capture),
            web.delete("/gateway/capture", self.handle_capture_delete),
            web.post("/gateway/probe", self.handle_probe),
            web.put("/gateway/tls/chain", self.handle_tls_chain),
            web.get("/metrics", self.handle_metrics),
            web.route("*", "/{path:.*}", self.handle),
        ])

        async def _start_prober(app_):
            app_["prober"] = asyncio.create_task(self.fleet.health_loop())
            if self.small is not None:
                app_["small_prober"] = asyncio.create_task(self.small.health_loop())
            app_["companion_probers"] = [asyncio.create_task(f.health_loop())
                                         for f in self.companions.values()]
            if self.prefill is not None:
                app_["prefill_prober"] = asyncio.create_task(
                    self.prefill.fleet.health_loop())

        async def _stop_prober(app_):
            app_["prober"].cancel()
            for name in ("small_prober", "prefill_prober"):
                if name in app_:
                    app_[name].cancel()
            for prober in app_["companion_probers"]:
                prober.cancel()
            await self.close()

        async def _drop_connections(_app) -> None:
            self.connections.close()

        async def _stamp_request_id(request: web.Request,
                                    response: web.StreamResponse) -> None:
            # Every /v1/* answer, proxied or refused, carries the id: set here, just
            # before its headers go out, it overrides whatever the backend sent.
            if "request_id" in request:
                response.headers[REQUEST_ID_HEADER] = request["request_id"]
            if "model_route" in request:   # which model answered (model_routing.py)
                response.headers[ROUTE_HEADER] = request["model_route"]
            if "served_by" in request:   # which endpoint did (names.py)
                response.headers[SERVED_BY_HEADER] = request["served_by"]

        app.on_startup.append(_start_prober)
        app.on_shutdown.append(_drop_connections)
        app.on_cleanup.append(_stop_prober)
        app.on_response_prepare.append(_stamp_request_id)
        app.on_response_prepare.append(_forget_asked)
        return app


class FailedRequestLog(AbstractAccessLogger):
    """Logs the requests that failed (a 5xx answer), each with the X-Request-Id its client
    was given. aiohttp's own access log is a line for every request, without that id: on a
    busy endpoint nearly all of its log, and no help in finding one request in it. How many
    there were is in /gateway/usage."""

    def log(self, request: web.BaseRequest, response: web.StreamResponse, time: float) -> None:
        if response.status >= 500:
            # raw_path: a decoded one can hold a line break. Without its query, the
            # client's own.
            path = request.raw_path.partition("?")[0]
            self.logger.warning("request %s: %s %s answered %d after %.1f s",
                                request.get("request_id", "-"), request.method, path,
                                response.status, time)


def app_runner(gw: Gateway) -> web.AppRunner:
    """`gw`'s app, served so that a client that hangs up cancels its handler: aiohttp
    leaves the handler running by default, and a non-streaming request would keep its
    backend generating (and its in-flight slot) for an answer no one reads."""
    return Runner(gw.app(), gw.connections, gw.tls.listening if gw.tls else None,
                  handler_cancellation=True, read_bufsize=READ_BUFFER,
                  access_log=logger, access_log_class=FailedRequestLog)


async def bind(host: str, port: int, gw: Gateway) -> web.AppRunner:
    runner = app_runner(gw)
    await runner.setup()
    await web.TCPSite(runner, host, port).start()
    print(f"GATEWAY_ADDR={'https' if gw.tls else 'http'}://{host}:{port}", flush=True)
    logger.info("gateway on %s:%d -> %s", host, port, ", ".join(gw.targets))
    return runner
