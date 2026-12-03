# Copyright (c) Panocular AI.
#
# The splice stage link handshake. A stage's transport port is reachable by anyone
# who can reach its node (on a cloud launch it is open in the security group), and
# on a shared node something else may answer at a neighbour's address before the
# real stage binds. So each side proves it holds the run's link token WITHOUT
# sending it, before a single prompt or hidden state crosses the link:
#
#   dialer   -> listener   hello2:<role>:<dialer nonce>
#   listener -> dialer     challenge2:<ack>:<listener nonce>:<listener MAC>
#   dialer   -> listener   auth2:<dialer MAC>
#   listener -> dialer     ok2
#
# MACs are HMAC-SHA256 under the token over both nonces, the role (and the
# listener's ack), with a distinct label per side so neither can be replayed as
# the other. Every handshake frame is header-only. With PANOFABRIC_SPLICE_LINK_TOKEN
# unset on both sides the MAC key is empty: the handshake still runs but proves
# nothing (no auth). A token on one side only is a mismatch.
#
# An engine from before this handshake speaks `hello:<role>` / `hello-ack:<ack>`.
# Both directions fail fast and say so: a new dialer that gets `hello-ack` stops at
# once, and a new listener refuses `hello` (and logs it) without acking.

from __future__ import annotations

import asyncio
import hashlib
import hmac
import os
import secrets

# The env var the control plane puts the run's token in. controld pins this literal
# (spec/islands.py SPLICE_LINK_TOKEN_ENV): change both or neither.
LINK_TOKEN_ENV = "PANOFABRIC_SPLICE_LINK_TOKEN"
# How long either side waits for the other's next handshake frame.
HANDSHAKE_TIMEOUT_S = 10.0
ROLES = ("up", "ring")


class LinkAuthError(RuntimeError):
    """The dialer's handshake failed for a reason retrying will not fix."""


class LinkClosedEarly(ConnectionError):
    """The listener closed (or said nothing) before its challenge: it may be at its
    handshake cap or still starting, so the dialer may try again."""


class LinkRejected(ValueError):
    """The listener refused a dialer; the message says why, never the token."""


def link_token() -> str:
    return os.environ.get(LINK_TOKEN_ENV, "")


def _mac(token: str, *parts: str) -> str:
    return hmac.new(token.encode(), "|".join(parts).encode(), hashlib.sha256).hexdigest()


async def _recv_header(link, timeout: float) -> str:
    """One header-only handshake frame's tag (a frame carrying any tensor is not one)."""
    tag, tensors = await asyncio.wait_for(link.recv(max_tensor_bytes=0), timeout)
    if tensors or not isinstance(tag, str):
        raise LinkRejected("not a handshake frame")
    return tag


async def dial(link, role: str, token: str) -> str:
    """The dialer's half; returns the listener's ack ("last" | "mid")."""
    nonce = secrets.token_hex(16)
    await link.send(f"hello2:{role}:{nonce}")
    try:
        tag = await _recv_header(link, HANDSHAKE_TIMEOUT_S)
    except (asyncio.IncompleteReadError, ConnectionError, TimeoutError) as exc:
        raise LinkClosedEarly("downstream closed the link before its challenge") from exc
    kind, *rest = tag.split(":")
    if kind == "hello-ack":
        raise LinkAuthError(
            "the downstream stage runs an older engine (a link handshake without "
            "authentication): every stage of a run must run the same engine build")
    if kind != "challenge2" or len(rest) != 3:
        raise LinkAuthError("downstream answered with something that is not a stage handshake")
    ack, their_nonce, their_mac = rest
    if not hmac.compare_digest(their_mac, _mac(token, "L", nonce, their_nonce, role, ack)):
        raise LinkAuthError(
            "downstream could not prove the run's link token: token mismatch, or not a "
            "stage of this run")
    await link.send(f"auth2:{_mac(token, 'D', their_nonce, nonce, role)}")
    try:
        tag = await _recv_header(link, HANDSHAKE_TIMEOUT_S)
    except (asyncio.IncompleteReadError, ConnectionError, TimeoutError) as exc:
        raise LinkAuthError(
            "downstream refused this stage's link handshake: token mismatch or "
            "incompatible engine") from exc
    if tag != "ok2":
        raise LinkAuthError("downstream answered the handshake with something unexpected")
    return ack


async def accept(link, ack: str, token: str) -> str:
    """The listener's half; returns the dialer's role once it proved the token.
    Raises LinkRejected (or a transport error) for anything else."""
    tag = await _recv_header(link, HANDSHAKE_TIMEOUT_S)
    kind, *rest = tag.split(":")
    if kind == "hello":
        raise LinkRejected("an older engine (a link handshake without authentication)")
    if kind != "hello2" or len(rest) != 2 or rest[0] not in ROLES:
        raise LinkRejected("bad role/token")
    role, their_nonce = rest
    nonce = secrets.token_hex(16)
    await link.send(f"challenge2:{ack}:{nonce}:{_mac(token, 'L', their_nonce, nonce, role, ack)}")
    kind, _, their_mac = (await _recv_header(link, HANDSHAKE_TIMEOUT_S)).partition(":")
    if kind != "auth2" or not hmac.compare_digest(
            their_mac, _mac(token, "D", nonce, their_nonce, role)):
        raise LinkRejected("bad role/token")
    await link.send("ok2")
    return role
