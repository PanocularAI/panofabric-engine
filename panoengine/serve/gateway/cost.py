# Copyright (c) Panocular AI.
#
# Per-token prices: what an endpoint's owner charges for it, set at launch through
# PANOFABRIC_GATEWAY_PRICES as JSON, USD per million tokens:
#   {"input": 0.2, "output": 0.6, "cached_input": 0.05}
# `cached_input` defaults to `input`. `tiers` may give a fast or a flex key's tokens a
# multiple of the prices, `"tiers": {"fast": 2, "flex": 0.5}` (each 1 by default; see
# keys.py for tiers). With prices, every successful answer that
# carries a usage record reports its cost: a non-streaming JSON one in an
# X-PanoFabric-Cost header (USD, a decimal string) and as `usage.cost`; a stream as
# `cost` in the usage record of the event that ends its usage (metering.py
# SseUsageFilter: a chat/completions stream's final usage event, when the client asked
# for it; a Responses stream's `response.completed`; a Messages stream's
# `message_delta`). Without prices, answers pass through as they always did. The cost
# is that of the tokens the gateway meters (metering.py reads them), so a sum of
# answers' costs is the tokens counted times the prices (each key's tier's multiple),
# but for a JSON answer too big to read whole before relaying it (app.py _TEE_LIMIT):
# that one is metered, without a cost. A pooling answer (routes.POOLING_ROUTES: an
# embedding, a rerank, a score, a classification) has no completion tokens: it costs
# its prompt tokens.

from __future__ import annotations

import json
import math
from dataclasses import dataclass

from panoengine.serve.gateway.rewrite import TIERS
from panoengine.serve.metering import compact_json, parse_json, usage_tokens

PRICES_ENV = "PANOFABRIC_GATEWAY_PRICES"
COST_HEADER = "X-PanoFabric-Cost"
# Costs are rounded to this many decimal places of a dollar, so the header and
# `usage.cost` say the same number.
_PLACES = 10
# The most a price may be, USD per million tokens: far past any real one, and low
# enough that no count of tokens can make a cost overflow to infinity. A tier's
# multiplier has the same bound.
MAX_PRICE = 1_000_000
_FIELDS = ("input", "output", "cached_input", "tiers")


@dataclass(frozen=True)
class Prices:
    """USD per million tokens: prompt tokens not served from the prefix cache, the
    completion's tokens, and prompt tokens served from the cache."""

    input: float
    output: float
    cached_input: float
    fast: float = 1.0   # a fast key's tokens cost this many times the prices
    flex: float = 1.0   # and a flex key's

    def for_tier(self, tier: str | None) -> Prices:
        """The prices a key of `tier` (None: standard) pays: each one times its tier's
        multiplier."""
        times = {"fast": self.fast, "flex": self.flex}.get(tier or "", 1.0)
        return Prices(self.input * times, self.output * times, self.cached_input * times)

    def cost(self, usage: dict) -> float:
        """The USD cost of one answer's `usage` record, rounded to _PLACES."""
        prompt, completion, cached = usage_tokens(usage)
        cached = min(cached, prompt)
        usd = ((prompt - cached) * self.input + cached * self.cached_input
               + completion * self.output) / 1e6
        return round(usd, _PLACES)


def parse_prices(raw: str) -> Prices:
    """The prices `raw` (PRICES_ENV's JSON) sets. Raises ValueError saying what is
    wrong with it: a gateway never applies a price it could not read."""
    try:
        doc = json.loads(raw)
    except (ValueError, RecursionError) as err:
        raise ValueError(f"not JSON: {err}") from None
    if not isinstance(doc, dict):
        raise ValueError('must be a JSON object such as {"input": 0.2, "output": 0.6}')
    if unknown := sorted(set(doc) - set(_FIELDS)):
        raise ValueError(f"unknown fields {unknown}; it takes {', '.join(_FIELDS)}")
    if missing := [f for f in ("input", "output") if f not in doc]:
        raise ValueError(f"missing {', '.join(missing)}")
    values = {f: _price(f, doc[f]) for f in _FIELDS if f in doc and f != "tiers"}
    values.setdefault("cached_input", values["input"])
    return Prices(**values, **_tiers(doc.get("tiers", {})))


def _tiers(doc: object) -> dict[str, float]:
    """The tier multipliers `doc` (the prices' `tiers`) sets, bounded like a price."""
    if not isinstance(doc, dict):
        raise ValueError('tiers must be a JSON object such as {"fast": 2, "flex": 0.5}')
    if unknown := sorted(set(doc) - set(TIERS)):
        raise ValueError(f"unknown tiers {unknown}; there are {', '.join(TIERS)}")
    return {t: _price(f"tiers.{t}", doc[t]) for t in TIERS if t in doc}


def _price(name: str, value: object) -> float:
    """One price: a number from 0 to MAX_PRICE (never a bool)."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a number, not {value!r}")
    if not (math.isfinite(value) and 0 <= value <= MAX_PRICE):
        raise ValueError(f"{name} must be from 0 to {MAX_PRICE}, not {value!r}")
    return float(value)


def cost_text(usd: float) -> str:
    """`usd` as the header's decimal string: fixed-point, never an exponent."""
    text = f"{usd:.{_PLACES}f}".rstrip("0")
    return text + "0" if text.endswith(".") else text


def priced_body(body: bytes, prices: Prices) -> tuple[bytes, dict | None]:
    """A non-streaming JSON answer with `usage.cost` added, and that usage record (for
    the meter, which needs not parse the body again); `body` itself and None when it
    has no usage record."""
    try:
        obj = parse_json(body)
    except ValueError:
        return body, None
    usage = obj.get("usage") if isinstance(obj, dict) else None
    if not isinstance(usage, dict):
        return body, None
    priced = {**usage, "cost": prices.cost(usage)}
    return compact_json({**obj, "usage": priced}), priced
