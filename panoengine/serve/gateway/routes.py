# Copyright (c) Panocular AI.
#
# What reaches a backend: the routes the gateway forwards, and the client headers that
# go with them. One list, so what is metered, what has its priority set and what is
# refused cannot drift apart. Any other method and path is answered 404 by the gateway
# itself and never reaches a backend.
#
# Every forwarded request from a key is metered (gateway/app.py). A POST's body must be
# JSON (else 400), and its inline images are checked (images.py). The routes that run
# the model (SCHEDULED_ROUTES) also have their body read: it names the model the
# request is metered under (rewrite.py), and with priority on, its priority is set
# (rewrite.py: by header on GENERATION_ROUTES, where the image's vLLM reads
# X-Vllm-Priority over the body's, and in the body on BODY_PRIORITY_ROUTES, where vLLM
# reads the body only).
#
#   GENERATION_ROUTES     chat and text completions, Anthropic-style messages and
#                         responses: the model APIs clients use. Their streams are
#                         asked for usage (metering.py), they are routed by prefix
#                         (prefix.py), and their answers are timed (latency.py).
#   BODY_PRIORITY_ROUTES  vLLM's batched chat and generative scoring: generation that
#                         answers whole, with its usage. And POOLING_ROUTES and
#                         DECISION_ROUTES.
#   POOLING_ROUTES        a pooling model's: embeddings, rerank, score and classify
#                         (the image's vLLM serves the ones its model's tasks allow,
#                         and answers 404 for the others). Each answers whole, with a
#                         `usage` of prompt tokens only. An embedding asked for as raw
#                         bytes is refused with 400 (app.py): that answer carries its
#                         usage in a header, or nowhere.
#   DECISION_ROUTES       vLLM's structured-decisions route: typed questions about a
#                         state, each answered with its probabilities (models without
#                         it answer 501). It answers whole, with a `usage` of input
#                         and output tokens. A body naming images, audio or videos is
#                         refused with 400 (app.py): vLLM fetches the URLs they name,
#                         so this route takes no media for now. A body over 2 MiB gets
#                         413 (app.py), so its answer is always small enough to be read
#                         whole for its usage.
#   _READ_ROUTES          the tokenizer and the model list: no generation.
#
# Only GENERATION_ROUTES are routed by prefix, timed, checked (answers.py), split
# between prefill and decode (disagg.py) or routed between models (model_routing.py);
# each of those names the paths it takes.
#
# Nothing else is part of the served API: any other route the model server has gets 404
# from the gateway. Of vLLM's pooling routes that includes /pooling (a model's raw
# pooler output) and /v2/embed (Cohere's embed API, whose usage is not in a `usage`
# record, so it would meter nothing). It also includes /v1/decisions, vLLM's other
# decisions route: its body has no priority and takes no unknown field, so the priority
# set in it would get every request refused.

from __future__ import annotations

GENERATION_ROUTES = frozenset({"/v1/chat/completions", "/v1/completions",
                               "/v1/messages", "/v1/responses"})
POOLING_ROUTES = frozenset({"/v1/embeddings", "/classify", "/score", "/v1/score",
                            "/rerank", "/v1/rerank", "/v2/rerank"})
DECISION_ROUTES = frozenset({"/v1/systemone"})
BODY_PRIORITY_ROUTES = frozenset({"/v1/chat/completions/batch", "/generative_scoring",
                                  *POOLING_ROUTES, *DECISION_ROUTES})
SCHEDULED_ROUTES = GENERATION_ROUTES | BODY_PRIORITY_ROUTES
_READ_ROUTES = frozenset({("POST", "/tokenize"), ("POST", "/detokenize"),
                          ("POST", "/v1/messages/count_tokens"),
                          ("GET", "/v1/models"), ("GET", "/version")})
FORWARDED = frozenset({*(("POST", p) for p in SCHEDULED_ROUTES), *_READ_ROUTES})

# The client headers a backend gets, lower-case; every other one is dropped. The gateway
# sets X-Request-Id and X-Vllm-Priority itself, and Authorization to its upstream key
# when it has one (without one, the client's bearer is the backend's own credential and
# goes through too).
#   content-type       the body's type: vLLM refuses a JSON route's body without
#                      application/json
#   accept             the answer types the client takes
#   anthropic-version  the Messages API version an Anthropic client speaks
CLIENT_HEADERS = frozenset({"content-type", "accept", "anthropic-version"})


def forwarded(method: str, path: str) -> bool:
    """Whether the gateway sends a `method` request to `path` on to a backend."""
    return (method, path) in FORWARDED


def scheduled(method: str, path: str) -> bool:
    """Whether a `method` request to `path` runs the model (its body is read, see the
    module comment)."""
    return method == "POST" and path in SCHEDULED_ROUTES
