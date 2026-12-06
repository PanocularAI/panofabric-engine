# Copyright (c) Panocular AI.
#
# KV-pressure admission (cli.py `--kv-admission HIGH,LOW`, off by default): a NEW
# session waits while every replica's KV cache is under pressure, so it does not evict
# the cached prompts of the sessions already running there; a live session's next turn
# is never held. A session is a request's session id or, without one, its prompt-prefix
# key (sessions.py, prefix.py); it is new when no request of it was routed in the last
# SESSION_TTL_S. A request with neither is not a session and is never held.
#
# Pressure is the gateway's own estimate, not vLLM's `vllm:kv_cache_usage_perc`: that
# gauge counts the blocks running requests hold, and a prefix cached for a session
# between its turns is free (evictable) to vLLM, so it reads near 0 on a replica whose
# cache is full of other sessions' prompts. Instead each replica's live working set is
# the latest prompt size of every session routed there in the last SESSION_TTL_S (a
# body's bytes over BYTES_PER_TOKEN: the gateway does not tokenize), and its pressure
# is that over its KV capacity in tokens (vLLM's `vllm:cache_config_info`, read from
# its /metrics; a replica whose capacity is unknown is never under pressure). A replica
# comes under pressure at HIGH and leaves it at LOW (hysteresis), its sessions'
# requests counted as they are routed and dropped as they expire.
#
# A new session that finds every replica under pressure waits up to HOLD_S for one to
# leave it, then gets the gateway's 429 + Retry-After. Known limits: a session that
# ended still counts until it expires; a replica's host-memory cache tier is not part
# of its capacity.

from __future__ import annotations

import re
from collections import OrderedDict
from collections.abc import Callable, Iterable

# The gateway's stand-in for a prompt's tokens: its body's bytes over this.
BYTES_PER_TOKEN = 4
# How long after its last request a session still counts (an agent's turn may wait
# that long on its tools).
SESSION_TTL_S = 60.0
# How long a new session waits for a replica to leave pressure, and how often it looks.
HOLD_S = 10.0
POLL_S = 0.25

_INFO = re.compile(r"^vllm:cache_config_info\{([^}]*)\}", re.MULTILINE)
_LABEL = re.compile(r'(\w+)="([^"]*)"')


def kv_capacity(metrics: str) -> int | None:
    """A replica's KV cache capacity in tokens from its /metrics text (summed over its
    engines): `kv_cache_size_tokens`, else `num_gpu_blocks` x `block_size`; None when
    it says neither."""
    total = 0
    for labels in (dict(_LABEL.findall(m[1])) for m in _INFO.finditer(metrics)):
        tokens = labels.get("kv_cache_size_tokens", "")
        blocks, size = labels.get("num_gpu_blocks", ""), labels.get("block_size", "")
        if tokens.isdigit():
            total += int(tokens)
        elif blocks.isdigit() and size.isdigit():
            total += int(blocks) * int(size)
    return total or None


class KvAdmission:
    """The sessions routed in the last SESSION_TTL_S, the working set they make on each
    replica, and which replicas are under pressure (see the module comment)."""

    def __init__(self, high: float, low: float, *, clock: Callable[[], float],
                 ttl_s: float = SESSION_TTL_S, hold_s: float = HOLD_S) -> None:
        if not 0 < low < high:
            raise ValueError(f"KV admission needs 0 < low < high, not {low}, {high}")
        self.high, self.low, self.ttl_s, self.hold_s = high, low, ttl_s, hold_s
        self._clock = clock
        # session -> (target, tokens, last seen), least recently seen first
        self._sessions: OrderedDict[str, tuple[str, int, float]] = OrderedDict()
        self._tokens: dict[str, int] = {}   # per target: its live sessions' tokens
        self.capacity: dict[str, int] = {}   # per target, in tokens
        self._pressed: set[str] = set()

    def is_new(self, session: str) -> bool:
        self._expire()
        return session not in self._sessions

    def saw(self, session: str, target: str, size: int) -> None:
        """A request of `size` bytes of `session` was routed to `target`."""
        changed = {target}
        if (old := self._sessions.pop(session, None)) is not None:
            self._add(old[0], -old[1])
            changed.add(old[0])
        tokens = size // BYTES_PER_TOKEN
        self._sessions[session] = (target, tokens, self._clock())
        self._add(target, tokens)
        for t in changed:   # marked once the change is whole, never half-way through it
            self._mark(t)
        self._expire()

    def set_capacity(self, target: str, tokens: int) -> None:
        self.capacity[target] = tokens
        self._mark(target)

    def pressed(self, targets: Iterable[str]) -> bool:
        """Whether every one of `targets` (at least one) is under pressure."""
        self._expire()
        targets = list(targets)
        return bool(targets) and all(t in self._pressed for t in targets)

    def working_set(self, target: str) -> int:
        """The tokens of `target`'s live sessions."""
        self._expire()
        return self._tokens.get(target, 0)

    def _expire(self) -> None:
        oldest = self._clock() - self.ttl_s
        while self._sessions:
            session, (target, tokens, seen) = next(iter(self._sessions.items()))
            if seen > oldest:
                return
            del self._sessions[session]
            self._add(target, -tokens)
            self._mark(target)

    def _add(self, target: str, tokens: int) -> None:
        self._tokens[target] = self._tokens.get(target, 0) + tokens

    def _mark(self, target: str) -> None:
        """Hysteresis: under pressure from HIGH up, out of it from LOW down."""
        capacity = self.capacity.get(target)
        if not capacity:
            self._pressed.discard(target)
            return
        share = self._tokens.get(target, 0) / capacity
        if share >= self.high:
            self._pressed.add(target)
        elif share <= self.low:
            self._pressed.discard(target)
