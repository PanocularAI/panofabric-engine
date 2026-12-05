# Copyright (c) Panocular AI.
#
# What reaches a backend: the routes the gateway forwards, and the client headers that
# go with them. One list, so what is metered, what has its priority set and what is
# refused cannot drift apart. Any other method and path is answered 404 by the gateway
# itself and never reaches a backend.
#
# Every forwarded request from a key is metered (gateway/app.py). The routes that make
# the model generate (SCHEDULED_ROUTES) also have their body read: it must be JSON
# (else 400), it names the model the request is metered under (rewrite.py), and with
# priority on, its priority is set (rewrite.py: by header on GENERATION_ROUTES, where
# the image's vLLM reads X-Vllm-Priority over the body's, and in the body on
# BODY_PRIORITY_ROUTES, where vLLM reads the body only).
#
#   GENERATION_ROUTES     chat and text completions, Anthropic-style messages and
#                         responses: the model APIs clients use. Their streams are
#                         asked for usage (metering.py), chat and completions are
#                         routed by prefix (prefix.py), and their answers are timed
#                         (latency.py).
#   BODY_PRIORITY_ROUTES  vLLM's batched chat and generative scoring: generation that
#                         answers whole, with its usage.
#   _READ_ROUTES          the tokenizer and the model list: no generation.
#
# Not forwarded, though the image's vLLM serves some of them: SageMaker's /invocations
# and Cohere's chat (they stream without a usage record the gateway reads, and repeat
# the routes above), the stored-response routes (nothing is stored), vLLM's
# token-in/token-out generation (off unless its environment turns it on), and every
# route that manages the server instead of answering (scaling, profiling, cache resets,
# weight updates).

from __future__ import annotations

GENERATION_ROUTES = frozenset({"/v1/chat/completions", "/v1/completions",
                               "/v1/messages", "/v1/responses"})
BODY_PRIORITY_ROUTES = frozenset({"/v1/chat/completions/batch", "/generative_scoring"})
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
    """Whether a `method` request to `path` makes the model generate (its body is read,
    see the module comment)."""
    return method == "POST" and path in SCHEDULED_ROUTES
