# Copyright (c) Panocular AI.
#
# Usage metering for the inference gateway.
#
# The gateway counts every request it forwards per (inference key, served model):
# requests, errors, prompt / completion / cached tokens. The counters are
# CUMULATIVE since the gateway booted and carry a per-boot `instance` id, so the
# control plane can pull them as often as it likes. It stores the last snapshot and
# adds `now - last`, which makes a repeated or retried pull add zero, and a new
# `instance` tells it the counters restarted from zero.
#
# Token counts come from the OpenAI `usage` record. A non-streaming response
# carries it in its JSON body. A streaming response carries it only when the
# client asked (`stream_options.include_usage`), so the gateway asks on the
# client's behalf and drops that extra final event before the client sees it.
# A stream that ends without a usage record (client disconnect, backend crash)
# is counted as `incomplete`, with its tokens unknown.

from __future__ import annotations

import json
import secrets
from dataclasses import asdict, dataclass


@dataclass
class Counts:
    """One (key, model) row of cumulative counters."""

    requests: int = 0
    errors: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    incomplete: int = 0

    def add_usage(self, usage: dict) -> None:
        self.input_tokens += int(usage.get("prompt_tokens") or 0)
        self.output_tokens += int(usage.get("completion_tokens") or 0)
        details = usage.get("prompt_tokens_details") or {}
        self.cached_tokens += int(details.get("cached_tokens") or 0)


class UsageMeter:
    """Cumulative counters since this gateway booted (see the module comment)."""

    def __init__(self) -> None:
        self.instance = secrets.token_hex(8)
        self._counts: dict[tuple[str, str], Counts] = {}

    def counts(self, key_id: str, model: str) -> Counts:
        return self._counts.setdefault((key_id, model), Counts())

    def snapshot(self) -> dict:
        return {
            "instance": self.instance,
            "counters": [
                {"key_id": key_id, "model": model, **asdict(c)}
                for (key_id, model), c in sorted(self._counts.items())
            ],
        }


def ask_for_stream_usage(body: bytes) -> tuple[bytes, bool]:
    """For a streaming JSON request, make the backend send its final usage event.

    Returns the body to forward and whether to strip that event: True exactly when
    the gateway asked on the client's behalf, since a client that never asked may not
    expect an event with an empty `choices` list. Anything that isn't a streaming
    JSON object passes through untouched."""
    try:
        req = json.loads(body)
    except ValueError:
        return body, False
    if not isinstance(req, dict) or not req.get("stream"):
        return body, False
    opts = req.get("stream_options")
    if not isinstance(opts, dict):
        opts = {}
    if opts.get("include_usage"):
        return body, False
    req["stream_options"] = {**opts, "include_usage": True}
    return json.dumps(req).encode(), True


def usage_from_json(body: bytes) -> dict | None:
    """The `usage` record of a non-streaming JSON response, if it has one."""
    try:
        obj = json.loads(body)
    except ValueError:
        return None
    usage = obj.get("usage") if isinstance(obj, dict) else None
    return usage if isinstance(usage, dict) else None


class SseUsageFilter:
    """Passes a server-sent-events stream through event by event, keeping the usage
    record and, with `strip`, dropping the usage-only event the client didn't ask
    for. Every other event is re-emitted byte for byte."""

    # ponytail: events are split on "\n\n" only, which is what vLLM and the splice
    # emit; a backend framing with "\r\n\r\n" would pass through unmetered.

    def __init__(self, *, strip: bool) -> None:
        self._strip = strip
        self._buf = b""
        self.usage: dict | None = None

    def feed(self, chunk: bytes) -> bytes:
        self._buf += chunk
        out: list[bytes] = []
        while (end := self._buf.find(b"\n\n")) >= 0:
            event, self._buf = self._buf[: end + 2], self._buf[end + 2 :]
            if self._is_usage_only(event) and self._strip:
                continue
            out.append(event)
        return b"".join(out)

    def flush(self) -> bytes:
        rest, self._buf = self._buf, b""
        return rest

    def _is_usage_only(self, event: bytes) -> bool:
        """Record the event's usage, if it has one; True when the event carries
        nothing else (no choices), so it is safe to drop."""
        if b'"usage"' not in event:
            return False
        for line in event.split(b"\n"):
            if not line.startswith(b"data:"):
                continue
            try:
                obj = json.loads(line[5:].strip())
            except ValueError:
                return False
            usage = obj.get("usage") if isinstance(obj, dict) else None
            if not isinstance(usage, dict):
                return False
            self.usage = usage
            return not obj.get("choices")
        return False
