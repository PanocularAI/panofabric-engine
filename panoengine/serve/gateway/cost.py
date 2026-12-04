# Copyright (c) Panocular AI.
#
# Per-token prices: what an endpoint's owner charges for it, set at launch through
# PANOFABRIC_GATEWAY_PRICES as JSON, USD per million tokens:
#   {"input": 0.2, "output": 0.6, "cached_input": 0.05}
# `cached_input` defaults to `input`. With prices, every successful answer that
# carries a usage record reports its cost: a non-streaming JSON one in an
# X-PanoFabric-Cost header (USD, a decimal string) and as `usage.cost`; a stream as
# `cost` in the usage record of the event that ends its usage (metering.py
# SseUsageFilter: a chat/completions stream's final usage event, when the client asked
# for it; a Responses stream's `response.completed`; a Messages stream's
# `message_delta`). Without prices, answers pass through as they always did. The cost
# is that of the tokens the gateway meters (metering.py reads them), so a sum of
# answers' costs is the tokens counted times the prices.

from __future__ import annotations

import json
import math
from dataclasses import dataclass

from panoengine.serve.metering import compact_json, parse_json, usage_tokens

PRICES_ENV = "PANOFABRIC_GATEWAY_PRICES"
COST_HEADER = "X-PanoFabric-Cost"
# Costs are rounded to this many decimal places of a dollar, so the header and
# `usage.cost` say the same number.
_PLACES = 10
# The most a price may be, USD per million tokens: far past any real one, and low
# enough that no count of tokens can make a cost overflow to infinity.
MAX_PRICE = 1_000_000
_FIELDS = ("input", "output", "cached_input")


@dataclass(frozen=True)
class Prices:
    """USD per million tokens: prompt tokens not served from the prefix cache, the
    completion's tokens, and prompt tokens served from the cache."""

    input: float
    output: float
    cached_input: float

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
    values = {f: _price(f, doc[f]) for f in _FIELDS if f in doc}
    values.setdefault("cached_input", values["input"])
    return Prices(**values)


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
