# Copyright (c) Panocular AI.
#
# Names: one address for several endpoints. A workspace points a name ("coder") at one or
# more of its endpoints, and clients keep the address of the gateway that answers for it
# while what is behind the name changes. The control plane pushes the names with
# PUT /gateway/names, replacing the previous ones; a restarted gateway has none until the
# next push.
#
# A request whose `model` is a name goes to one of the name's targets:
#   - this endpoint itself (a target without a url), or another endpoint's gateway, with
#     `model` set to what that endpoint serves. The caller's OWN key goes along, so that
#     endpoint checks it, limits it and counts its usage, as if it had been called there.
#     Its answer is relayed as it comes; nothing is metered here;
#   - picked by weight: a conversation (its session, else its opening, prefix.py) stays
#     with one target, and when weights change only as many conversations move as must
#     (weighted rendezvous hashing, fleet.py). A target of weight 0 takes no traffic but
#     the requests that name it in ENDPOINT_HEADER, to try it before it gets any;
#   - when that target can't take it, because it is down (no connection, 502, 503, 504),
#     starting or full (UNAVAILABLE_HEADER, sleep.py), to the next one, and so when it does
#     not take the key: each endpoint gets its keys by itself, and a new one's may be some
#     seconds behind. Any other answer is the client's: a request at fault, or a key over
#     its own limits, is so everywhere. When none can, the client gets the last one's
#     answer, which says why.
#
# A name may have rules (rules.py): a request that fits one goes to that rule's endpoint and
# to no other of ours, as no other may be able to answer it (pictures, a long prompt). A
# rule whose endpoint is not up has no target, and answers that it can't answer now.
#
# The outside provider: a name may have one, an API somewhere else that answers when none
# of the targets can. It means the request leaves the workspace's own machines, so it takes
# two yeses: the name's and the key's (`outside` in the key set). It never gets a request
# an endpoint answered, whatever the answer, and never the caller's key or a field that
# says who asks (_WHO). Its answers are
# metered here, as model `outside/<its name>`. If it fails too, the client gets the
# endpoint's own answer: that is what went wrong.
#
# ROUTED_HEADER marks a request that came through a name: the endpoint it reaches answers
# it itself, so two endpoints whose names point at each other can't pass one around.

from __future__ import annotations

import logging
import secrets
from collections import Counter
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import aiohttp
from aiohttp import web

from panoengine.serve.gateway.bodies import Body
from panoengine.serve.gateway.fleet import _rendezvous
from panoengine.serve.gateway.judge import Judge
from panoengine.serve.gateway.rules import MAX_RULES, When, fits, parse_when
from panoengine.serve.gateway.sleep import UNAVAILABLE_HEADER

logger = logging.getLogger(__name__)

ENDPOINT_HEADER = "X-PanoFabric-Endpoint"
ROUTED_HEADER = "X-PanoFabric-Routed"
# Says who answered: another endpoint's id, or `outside/<provider>`.
SERVED_BY_HEADER = "X-PanoFabric-Served-By"
_DOWN = frozenset({502, 503, 504})
# What an endpoint says to a key it does not have (yet), or not for this model.
KEY_REFUSED = frozenset({401, 403})
_CONNECT_S = 10
# The routes an outside provider may offer, by the name of the API (as pushed).
APIS = {"chat": "/v1/chat/completions", "completions": "/v1/completions",
        "messages": "/v1/messages", "responses": "/v1/responses"}
# The fields of a request that say who asks: an outside provider doesn't get them. Claude
# Code, for one, sends its user's, account's and session's ids in `metadata`.
_WHO = frozenset({"metadata", "user", "safety_identifier", "prompt_cache_key"})
# How much of an answer that is not passed on is read: it is an error's.
_MAX_REFUSAL = 64 * 1024
_MAX_NAMES = 64
_MAX_TARGETS = 8

# Copies an answer to the client; set for an outside answer, which is metered on the way.
Relay = Callable[[aiohttp.ClientResponse, web.StreamResponse, AsyncIterator[bytes]],
                 Awaitable[object]]


@dataclass(frozen=True)
class Target:
    """An endpoint a name leads to: its id, its gateway's address (empty: this endpoint),
    the model name it serves, its share of the name's conversations, and what it is shown
    for a key held to networks, which it can't check itself (keys.py names_pass)."""

    endpoint: str
    url: str
    model: str
    weight: float
    passes: str = field(default="", repr=False)


@dataclass(frozen=True)
class Outside:
    """An API somewhere else: its name, base URL (ending in /v1 or the like), the model to
    ask for there, its key, and the routes it offers."""

    name: str
    url: str
    model: str
    key: str
    paths: frozenset[str]


@dataclass(frozen=True)
class Rule:
    """Requests that fit `when` go to `target` (None: it can't be reached now)."""

    when: When
    target: Target | None


@dataclass(frozen=True)
class Name:
    """What one name leads to."""

    targets: tuple[Target, ...]
    outside: Outside | None = None
    rules: tuple[Rule, ...] = ()
    judge: Target | None = None   # who says which of its `judged` rules fits

    def endpoint(self, wanted: str) -> list[Target]:
        """The endpoint a request asks for by its id, if the name leads there at all."""
        ruled = (r.target for r in self.rules if r.target is not None)
        return [t for t in (*self.targets, *ruled) if t.endpoint == wanted][:1]


def elsewhere(status: int, headers: Mapping[str, str]) -> bool:
    """Whether an endpoint's answer means it can't take the request now, so another may."""
    return status in _DOWN or (status == 429 and UNAVAILABLE_HEADER in headers)


class Names:
    """The names a gateway answers for (see the module comment), and its connections to
    where they lead."""

    def __init__(self, dropped_headers: set[str], read_timeout_s: float) -> None:
        self.set_hash = ""
        self.names: dict[str, Name] = {}
        self.answered: Counter[tuple[str, str]] = Counter()   # (name, who answered)
        self._dropped = dropped_headers   # of an answer, never relayed
        self._timeout = aiohttp.ClientTimeout(total=None, connect=_CONNECT_S,
                                              sock_read=read_timeout_s)
        self._session: aiohttp.ClientSession | None = None
        self.judge = Judge()

    def replace(self, body: object) -> None:
        """The pushed names in place of the current ones; a malformed push raises
        ValueError and changes nothing."""
        before = self.set_hash
        self.set_hash, self.names = parse_names(body)
        if self.set_hash != before:
            self.judge.forget()
        for name, by in list(self.answered):
            if name not in self.names:
                del self.answered[name, by]

    def report(self) -> dict[str, object]:
        """`names` in /gateway/health: which push it holds, who answered how often, and how
        often a judge was asked and gave no answer."""
        answered: dict[str, dict[str, int]] = {n: {} for n in self.names}
        for (name, by), n in self.answered.items():
            answered.setdefault(name, {})[by] = n
        return {"set_hash": self.set_hash, "answered": answered,
                "judge": {"asked": self.judge.asked, "unanswered": self.judge.unanswered}}

    def order(self, name: Name, conversation: str | None) -> list[Target]:
        """The targets with a share, the one that takes `conversation` first (None: a
        request that belongs to none, spread at random)."""
        key = conversation or secrets.token_hex(8)
        return sorted((t for t in name.targets if t.weight > 0),
                      key=lambda t: _rendezvous(key, t.endpoint, t.weight), reverse=True)

    async def rule(self, name: str, req: Mapping[str, object], headers: Mapping[str, str],
                   conversation: str | None,
                   to_judge: Callable[[str], Mapping[str, str]]) -> Rule | None:
        """The first rule of `name` that fits a request (its body, parsed: `req`).
        `to_judge`: the headers its judge gets, from what it is shown for the caller's
        network (Target.passes)."""
        lead = self.names[name]
        judged = [r for r in lead.rules if r.when.judged is not None]
        chosen: Rule | None = None
        for rule in lead.rules:
            if rule.when.judged is None:
                if fits(rule.when, req, headers):
                    return rule
            elif lead.judge is None:
                continue
            elif judged:   # asked about all of them at once, when the first one is reached
                i = await self.judge.choose(
                    self._http(), lead.judge.url, lead.judge.model, to_judge(lead.judge.passes),
                    name=name, conversation=conversation,
                    kinds=[r.when.judged or "" for r in judged], req=req)
                chosen, judged = None if i is None else judged[i], []
            if rule is chosen:
                return rule
        return None

    async def send(self, request: web.Request, url: str, headers: Mapping[str, str],
                   body: Body, *, relay: Relay | None = None,
                   ) -> web.StreamResponse | None:
        """The answer of `url` to `body`, relayed to the client. One that somebody else may
        give instead is returned unsent: an endpoint's that can't take the request now
        (elsewhere) or not with this key, and with `relay` any but a success. None when
        there was no connection."""
        body.hold()
        more, data = body.outgoing()
        resp: web.StreamResponse | None = None
        try:
            async with self._http().post(url, headers={**headers, **more}, data=data,
                                         allow_redirects=False) as upstream:
                shown = {k: v for k, v in upstream.headers.items()
                         if k.lower() not in self._dropped}
                kept = (200 <= upstream.status < 300 if relay is not None
                        else upstream.status not in KEY_REFUSED
                        and not elsewhere(upstream.status, upstream.headers))
                if not kept:
                    logger.warning("%s answered %d", _host(url), upstream.status)
                    return web.Response(status=upstream.status, headers=shown,
                                        body=await upstream.content.read(_MAX_REFUSAL))
                resp = web.StreamResponse(status=upstream.status, headers=shown)
                await resp.prepare(request)
                chunks = upstream.content.iter_any()
                if relay is not None:
                    await relay(upstream, resp, chunks)
                else:
                    async for chunk in chunks:
                        await resp.write(chunk)
                await resp.write_eof()
                return resp
        except (aiohttp.ClientError, TimeoutError) as exc:
            if resp is None:
                logger.warning("%s did not answer: %s", _host(url), exc)
            # An answer that began can't be taken back: the client sees it end early.
            return resp

    def _http(self) -> aiohttp.ClientSession:
        """Its own session: these addresses have public certificates, or none."""
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=self._timeout, connector=aiohttp.TCPConnector(limit=0))
        return self._session

    async def close(self) -> None:
        if self._session is not None:
            await self._session.close()


def _host(url: str) -> str:
    return urlsplit(url).hostname or url


def outside_headers(outside: Outside, headers: Mapping[str, str]) -> dict[str, str]:
    """What an outside provider gets with a request: the body's type, the answer types the
    client takes, and the provider's own key as either API sends it."""
    keep = {k: v for k in ("Content-Type", "Accept", "anthropic-version")
            if (v := headers.get(k)) is not None}
    return {**keep, "Authorization": f"Bearer {outside.key}", "x-api-key": outside.key}


def outside_request(path: str, req: Mapping[str, object], model: str) -> tuple[dict, bool]:
    """`req` as an outside provider gets it, without what says who asks, and whether the
    client asked for a stream's final usage itself: it is asked for either way, to meter
    the answer."""
    out = {**{k: v for k, v in req.items() if k not in _WHO}, "model": model}
    if path not in (APIS["chat"], APIS["completions"]) or not req.get("stream"):
        return out, True
    options = req.get("stream_options")
    options = options if isinstance(options, dict) else {}
    out["stream_options"] = {**options, "include_usage": True}
    return out, options.get("include_usage") is True


def parse_names(body: object) -> tuple[str, dict[str, Name]]:
    """(set_hash, name -> what it leads to) from the control plane's document:
    {"set_hash": str, "names": {<name>: {
        "targets": [{"endpoint", "url"?, "model", "weight", "pass"?}],
        "outside"?: {"name", "url", "model", "key", "apis": [...]},
        "rules"?: [{"when": {<what>: <value>}, "target"?: <as in targets>}],
        "judge"?: <as in targets, with a url>}}}.
    Raises ValueError on anything else."""
    names = body.get("names") if isinstance(body, dict) else None
    if not isinstance(names, dict) or len(names) > _MAX_NAMES:
        raise ValueError('names must be {"set_hash": ..., "names": {...}}, with at most '
                         f"{_MAX_NAMES} names")
    return str(body.get("set_hash") or ""), {_text(n, "a name"): _name(n, d)
                                             for n, d in names.items()}


def _name(name: str, doc: object) -> Name:
    targets = doc.get("targets") if isinstance(doc, dict) else None
    # none: every endpoint it leads to is gone, and only an outside provider may answer
    if not isinstance(targets, list) or len(targets) > _MAX_TARGETS:
        raise ValueError(f"{name} needs a list of at most {_MAX_TARGETS} targets")
    parsed = tuple(_target(name, t) for t in targets)
    if len({t.endpoint for t in parsed}) < len(parsed):
        raise ValueError(f"{name} lists an endpoint twice")
    outside, rules = doc.get("outside"), doc.get("rules") or []
    if not isinstance(rules, list) or len(rules) > MAX_RULES:
        raise ValueError(f"{name} may have a list of at most {MAX_RULES} rules")
    judge = None if doc.get("judge") is None else _target(name, doc["judge"])
    if judge is not None and not judge.url:
        raise ValueError(f"the judge of {name} must be another endpoint")
    return Name(parsed, None if outside is None else _outside(name, outside),
                tuple(_rule(name, r) for r in rules), judge)


def _rule(name: str, doc: object) -> Rule:
    if not isinstance(doc, dict):
        raise ValueError(f"a rule of {name} must be an object")
    target = doc.get("target")
    return Rule(parse_when(name, doc.get("when")),
                None if target is None else _target(name, target))


def _target(name: str, doc: object) -> Target:
    if not isinstance(doc, dict):
        raise ValueError(f"a target of {name} must be an object")
    weight = doc.get("weight")
    if isinstance(weight, bool) or not isinstance(weight, int | float) \
            or not 0 <= weight <= 1000:
        raise ValueError(f"a weight of {name} must be a number from 0 to 1000")
    url = doc.get("url") or ""
    return Target(_text(doc.get("endpoint"), "a target's endpoint"),
                  _url(url) if url else "", _text(doc.get("model"), "a target's model"),
                  float(weight),
                  _text(doc["pass"], "a target's pass") if doc.get("pass") else "")


def _outside(name: str, doc: object) -> Outside:
    if not isinstance(doc, dict):
        raise ValueError(f"the outside provider of {name} must be an object")
    apis = doc.get("apis")
    if not isinstance(apis, list) or not apis \
            or not all(isinstance(a, str) and a in APIS for a in apis):
        raise ValueError(f"the outside provider of {name} needs apis among {', '.join(APIS)}")
    return Outside(_text(doc.get("name"), "a provider's name"),
                   _url(doc.get("url")), _text(doc.get("model"), "a provider's model"),
                   _text(doc.get("key"), "a provider's key"),
                   frozenset(APIS[a] for a in apis))


def _text(value: object, what: str) -> str:
    if not isinstance(value, str) or not value or len(value) > 4096 \
            or not value.isprintable():
        raise ValueError(f"{what} must be a non-empty string")
    return value


def _url(value: object) -> str:
    parts = urlsplit(_text(value, "a url"))
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.username \
            or parts.query or parts.fragment:
        raise ValueError("a url must be http(s)://host[:port][/path]")
    return str(value).rstrip("/")
