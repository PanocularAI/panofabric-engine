# Copyright (c) Panocular AI.
#
# The fleet's Prometheus metrics: GET /metrics is the FLEET's, every replica's vLLM
# metrics, each sample labelled replica="<Gateway.replica_label(target)>", plus the
# gateway's own routing counters. A replica label is an HMAC of the target's address
# keyed with the admin token (a random per-process key without one): stable for the
# gateway's lifetime, and no address for key holders to read; errors a client sees
# name replicas by that label too. This module merges and filters the exposition text.

from __future__ import annotations

# Metric families whose value only grows: a stale copy is still right.
_MONOTONIC = frozenset({"counter", "histogram", "summary"})


def monotonic_only(text: str) -> str:
    """`text` (Prometheus exposition) with only its counter, histogram and summary
    families: what may stand in for a replica that did not answer this scrape, so
    fleet sums don't dip and spike; a gauge from then would be a lie. A family's
    HELP line comes before its TYPE, so the types are read first."""
    lines = [(line, line.split(None, 3)) for line in text.splitlines()]
    types = {bits[2]: bits[3].strip() for line, bits in lines
             if line.startswith("#") and len(bits) >= 4 and bits[1] == "TYPE"}
    keep, out = False, []
    for line, bits in lines:
        if line.startswith("#") and len(bits) >= 3 and bits[1] in ("HELP", "TYPE"):
            keep = types.get(bits[2]) in _MONOTONIC
        if keep:
            out.append(line)
    return "\n".join(out)


def merge_metrics(parts: list[tuple[str, str]]) -> str:
    """One Prometheus text exposition from several replicas' (label, text): each
    metric family's HELP/TYPE once, followed by every replica's samples with a
    replica="<label>" label added, so summing a metric over its label sets gives
    the fleet's total."""
    headers: dict[str, list[str]] = {}
    samples: dict[str, list[str]] = {}
    for label, text in parts:
        family = ""
        for line in text.splitlines():
            if not line.strip():
                continue
            if line.startswith("#"):
                bits = line.split(None, 3)
                if len(bits) >= 3 and bits[1] in ("HELP", "TYPE"):
                    family = bits[2]
                    seen = headers.setdefault(family, [])
                    samples.setdefault(family, [])
                    if not any(h.split(None, 2)[1] == bits[1] for h in seen):
                        seen.append(line)
                continue
            cut = min(i for i in (line.find("{"), line.find(" "), len(line)) if i >= 0)
            name = line[:cut]
            # a histogram's _bucket/_sum/_count belong to the family above them
            fam = family if family and name.startswith(family) else name
            headers.setdefault(fam, [])
            rest = line[cut:]
            if rest.startswith("{}"):
                rest = rest[2:]
            labelled = (f'{name}{{replica="{label}",{rest[1:]}' if rest.startswith("{")
                        else f'{name}{{replica="{label}"}}{rest}')
            samples.setdefault(fam, []).append(labelled)
    out = [line for fam in headers for line in (*headers[fam], *samples[fam])]
    return "\n".join(out) + "\n" if out else ""
