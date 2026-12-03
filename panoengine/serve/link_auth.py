# Copyright (c) Panocular AI.
#
# The splice stage link handshake. A stage's transport port is reachable by anyone
# who can reach its node (on a cloud launch it is open in the security group), and
# on a shared node something else may answer at a neighbour's address before the
# real stage binds. So each side proves it holds the run's link token WITHOUT
# sending it, before a single prompt or hidden state crosses the link:
#
#   dialer   -> listener   hello2:<role>:<dialer stage>:<dialer nonce>
#   listener -> dialer     challenge2:<ack>:<listener stage>:<listener nonce>:<listener MAC>
#   dialer   -> listener   auth2:<dialer MAC>
#   listener -> dialer     ok2
#
# Both MACs are HMAC-SHA256 under the token over the link's identity (its role,
# both stage indices, the listener's ack) and both nonces, each field
# length-prefixed, with a distinct label per side so neither can be replayed as the
# other. A splice has two kinds of link: "up" from stage i to stage i+1, and "ring"
# from stage 0 to the last stage. Each side refuses a handshake for a link that does
# not end where it should, so a hello meant for one stage is refused by every other.
# Every handshake frame is header-only. With PANOFABRIC_SPLICE_LINK_TOKEN unset on
# both sides the MAC key is empty: the handshake still runs but proves nothing (no
# auth). A token on one side only is a mismatch.
#
# An engine from before this handshake speaks `hello:<role>` / `hello-ack:<ack>`.
# Both directions fail fast and say so: a new dialer that gets `hello-ack` stops at
# once, and a new listener refuses `hello` (and logs it) without acking.

from __future__ import annotations

import asyncio
import hashlib
import hmac
import os
import re
import secrets

# The env var the control plane puts the run's token in. The control plane uses the
# same literal: change both or neither.
LINK_TOKEN_ENV = "PANOFABRIC_SPLICE_LINK_TOKEN"
# How long a listener waits for a new connection's hello: a real dialer sends it at
# once, and a connection that says nothing holds a handshake slot until then. Assumes
# a one-way latency well under 2 s (the WAN simulator's --latency-ms must stay below).
FIRST_FRAME_TIMEOUT_S = 2.0
# How long a listener waits for the answer to its challenge: a real dialer sends it
# one round trip later.
CHALLENGE_TIMEOUT_S = 3.0
# How long a dialer waits for the listener's next handshake frame.
HANDSHAKE_TIMEOUT_S = 10.0
ROLES = ("up", "ring")
ACKS = ("last", "mid")
_STAGE = re.compile(r"0|[1-9][0-9]{0,3}")
_NONCE = re.compile(r"[0-9a-f]{32}")
_MAC_HEX = re.compile(r"[0-9a-f]{64}")


class LinkAuthError(RuntimeError):
    """The dialer's handshake failed for a reason retrying will not fix."""


class LinkClosedEarly(ConnectionError):
    """The listener closed (or said nothing) before its challenge: it may be at its
    handshake cap or still starting, so the dialer may try again."""


class LinkRejected(ValueError):
    """The listener refused a dialer; the message says why, never the token."""


def link_token() -> str:
    return os.environ.get(LINK_TOKEN_ENV, "")


def link_ends(role: str, dialer: int, listener: int, ack: str) -> bool:
    """Whether a `role` link from stage `dialer` belongs at stage `listener` (which
    acks `ack`): stage i's "up" link ends at stage i+1, and stage 0's "ring" link at
    the last stage of a splice of 3 or more (a 2-stage splice has no ring)."""
    if role == "up":
        return listener == dialer + 1
    return role == "ring" and dialer == 0 and ack == "last" and listener >= 2


def _mac(token: str, *fields: str) -> str:
    """HMAC-SHA256 under `token` over `fields`, each length-prefixed so no field can
    run into the next."""
    msg = b"".join(len(b).to_bytes(4, "big") + b for b in (f.encode() for f in fields))
    return hmac.new(token.encode(), msg, hashlib.sha256).hexdigest()


def _same_mac(theirs: str, ours: str) -> bool:
    return bool(_MAC_HEX.fullmatch(theirs)) and hmac.compare_digest(
        theirs.encode(), ours.encode())


async def _recv_header(link, timeout: float) -> str:
    """One header-only handshake frame's tag. A frame carrying any tensor, or one
    that does not parse, raises LinkRejected saying so."""
    try:
        tag, _ = await asyncio.wait_for(link.recv(max_tensor_bytes=0), timeout)
    except (ValueError, KeyError, TypeError, RecursionError) as exc:
        raise LinkRejected(f"not a stage handshake frame ({exc})") from exc
    if not isinstance(tag, str):
        raise LinkRejected("not a stage handshake frame (its tag is not text)")
    return tag


async def dial(link, role: str, token: str, stage: int) -> str:
    """Stage `stage`'s half of its `role` link; returns the listener's ack ("last" |
    "mid"). Raises LinkClosedEarly when the listener closed before its challenge,
    LinkAuthError for anything retrying will not fix."""
    nonce = secrets.token_hex(16)
    await link.send(f"hello2:{role}:{stage}:{nonce}")
    try:
        tag = await _recv_header(link, HANDSHAKE_TIMEOUT_S)
    except (asyncio.IncompleteReadError, ConnectionError, TimeoutError) as exc:
        raise LinkClosedEarly("downstream closed the link before its challenge") from exc
    except LinkRejected as exc:
        raise LinkAuthError(f"downstream answered with {exc}") from exc
    kind, *rest = tag.split(":")
    if kind == "hello-ack":
        raise LinkAuthError(
            "the downstream stage runs an older engine (a link handshake without "
            "authentication): every stage of a run must run the same engine build")
    if kind != "challenge2" or len(rest) != 4:
        raise LinkAuthError("downstream answered with something that is not a stage handshake")
    ack, their_stage, their_nonce, their_mac = rest
    if not (ack in ACKS and _STAGE.fullmatch(their_stage) and _NONCE.fullmatch(their_nonce)):
        raise LinkAuthError("downstream answered with a malformed stage handshake")
    fields = (role, str(stage), their_stage, ack)
    if not _same_mac(their_mac, _mac(token, "L", *fields, nonce, their_nonce)):
        raise LinkAuthError(
            "downstream could not prove the run's link token: token mismatch, or not a "
            "stage of this run")
    if not link_ends(role, stage, int(their_stage), ack):
        raise LinkAuthError(
            f"the stage that answered is stage {their_stage} ({ack}), not the end of "
            f"stage {stage}'s {role} link: each stage must dial its own neighbour")
    await link.send(f"auth2:{_mac(token, 'D', *fields, their_nonce, nonce)}")
    try:
        tag = await _recv_header(link, HANDSHAKE_TIMEOUT_S)
    except (asyncio.IncompleteReadError, ConnectionError, TimeoutError, LinkRejected) as exc:
        raise LinkAuthError(
            "downstream refused this stage's link handshake: token mismatch, an "
            "incompatible engine, or it has this link already") from exc
    if tag != "ok2":
        raise LinkAuthError("downstream answered the handshake with something unexpected")
    return ack


async def accept(link, token: str, *, stage: int, ack: str, open_roles: set[str]) -> str:
    """Stage `stage`'s half (it acks `ack`); returns the dialer's role once the dialer
    proved the token and its link ends here. `open_roles` are the links this stage
    still takes: the role leaves it before `ok2` goes out, so each is handed out
    once. Raises LinkRejected (or a transport error) for anything else."""
    tag = await _recv_header(link, FIRST_FRAME_TIMEOUT_S)
    kind, *rest = tag.split(":")
    if kind == "hello":
        raise LinkRejected("an older engine (a link handshake without authentication)")
    if kind != "hello2" or len(rest) != 3:
        raise LinkRejected("not a stage hello")
    role, their_stage, their_nonce = rest
    if not (role in ROLES and _STAGE.fullmatch(their_stage) and _NONCE.fullmatch(their_nonce)):
        raise LinkRejected("malformed stage hello")
    nonce = secrets.token_hex(16)
    fields = (role, their_stage, str(stage), ack)
    await link.send(
        f"challenge2:{ack}:{stage}:{nonce}:{_mac(token, 'L', *fields, their_nonce, nonce)}")
    kind, _, their_mac = (await _recv_header(link, CHALLENGE_TIMEOUT_S)).partition(":")
    if kind != "auth2" or not _same_mac(their_mac, _mac(token, "D", *fields, nonce, their_nonce)):
        raise LinkRejected("bad role/token")
    if not link_ends(role, int(their_stage), stage, ack):
        raise LinkRejected(f"a {role} link from stage {their_stage} does not end at stage {stage}")
    if role not in open_roles:
        raise LinkRejected(f"this stage has its {role} link already")
    open_roles.discard(role)
    await link.send("ok2")
    return role
