# Copyright (c) Panocular AI.
#
# A judge chooses inside a name. A name's rules (rules.py) may say in words what kind of
# request they are for ("a bug across several files", "a short factual question"), and the
# name then has a judge: another of the workspace's endpoints that answers vLLM's
# structured decisions (/v1/systemone, routes.py). It is asked one question, which of the
# descriptions fits, with "none of them" among the answers.
#
# It is asked once per conversation, about the message that opens it: a conversation that
# changed models would lose the prefix its model has cached, and every turn would wait for
# the judge. The answer is kept in memory; a restarted gateway asks again, about the same
# opening.
#
# The client waits for the judge, so it has a second (_WAIT_S), and one that does not
# answer is left alone for half a minute. Without an answer no such rule fits, and the
# name's shares decide, for the whole conversation. The caller's own key goes along: the
# judge's endpoint counts what it read as that key's usage.

from __future__ import annotations

import logging
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import aiohttp

logger = logging.getLogger(__name__)

JUDGE_PATH = "/v1/systemone"
_WAIT_S = 1.0
_LEAVE_ALONE_S = 30.0
_MAX_KNOWN = 20_000
# Characters from each end of the opening message the judge reads: an agent's starts with
# its project's instructions and ends with what the person asked.
_ENDS = 4_000
_OTHER = "other"


@dataclass(frozen=True)
class Opening:
    """How a conversation opened: which one it is (None: a request on its own), the parsed
    body of the request, and the headers its judge gets, from what the judge's gateway is
    shown for the caller's network (names.py Target.passes)."""

    conversation: str | None
    req: Mapping[str, object]
    headers: Callable[[str], Mapping[str, str]]


class Judge:
    """What the judges said of each conversation, and which of them do not answer."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._known: OrderedDict[tuple[str, str], int | None] = OrderedDict()
        self._until: dict[str, float] = {}   # judge's address -> when it is asked again
        self.asked = self.unanswered = 0

    def forget(self) -> None:
        """The names changed: what was said was about the descriptions they had. New dicts,
        so that a judge still thinking does not add to them."""
        self._known, self._until = OrderedDict(), {}

    async def choose(self, http: aiohttp.ClientSession, url: str, model: str, passes: str,
                     name: str, opening: Opening, kinds: Sequence[str]) -> int | None:
        """The index of the one of `kinds` that describes the conversation; None when none
        does, or the judge gave no answer. Either way it is not asked about it again: a
        conversation keeps its model."""
        known, key = self._known, (name, opening.conversation or "")
        if key in known:
            known.move_to_end(key)
            return known[key]
        text = first_words(opening.req)
        chosen = None
        if text and self._clock() >= self._until.get(url, 0.0):
            self.asked += 1
            try:
                chosen = await _ask(http, url, opening.headers(passes),
                                    question(model, text, kinds), len(kinds))
            except _NoChoice as exc:
                self.unanswered += 1
                logger.warning("the judge did not choose: %s", exc)
                if exc.down and self._known is known:
                    self._until[url] = self._clock() + _LEAVE_ALONE_S
        if opening.conversation is not None:
            known[key] = chosen
            if len(known) > _MAX_KNOWN:
                known.popitem(last=False)
        return chosen


class _NoChoice(Exception):
    """The judge gave no answer. `down`: nor will it to the next one, for a while."""

    def __init__(self, why: str, *, down: bool) -> None:
        super().__init__(why)
        self.down = down


async def _ask(http: aiohttp.ClientSession, url: str, headers: Mapping[str, str],
               body: Mapping[str, object], kinds: int) -> int | None:
    """The judge's answer. Raises _NoChoice."""
    try:
        async with http.post(url + JUDGE_PATH, headers=headers, allow_redirects=False,
                             json=body, timeout=aiohttp.ClientTimeout(total=_WAIT_S)) as r:
            if r.status != 200:   # below 500: about this caller's key, or this opening
                raise _NoChoice(f"it answered {r.status}", down=r.status >= 500)
            return _chosen(await r.json(), kinds)
    except (aiohttp.ClientError, TimeoutError, ValueError) as exc:
        raise _NoChoice(str(exc) or type(exc).__name__, down=True) from exc


def question(model: str, text: str, kinds: Sequence[str]) -> dict[str, object]:
    """The judge's request: which of `kinds` describes `text`."""
    criteria = {f"kind_{i}": kind for i, kind in enumerate(kinds)}
    return {"model": model, "state": {"request": text}, "questions": {"kind": {
        "type": "choice",
        "instructions": "Someone sent this request to an AI assistant. Which description "
                        "fits the request?",
        "criteria": {**criteria, _OTHER: "None of the other descriptions fits."}}}}


def _chosen(answer: object, kinds: int) -> int | None:
    """The kind the judge's `answer` names. Raises ValueError on an answer without one."""
    try:
        choice = answer["answers"]["kind"]["choice"]   # type: ignore[index]
    except (KeyError, TypeError) as exc:
        raise ValueError("its answer has no choice") from exc
    if choice == _OTHER:
        return None
    index = {f"kind_{i}": i for i in range(kinds)}.get(choice)
    if index is None:
        raise ValueError("it chose something it was not asked about")
    return index


def first_words(req: Mapping[str, object]) -> str:
    """The text of the first message a person sent in a request, long ones by their two
    ends; empty when there is none."""
    said = req.get("messages") or req.get("input") or req.get("prompt")
    if isinstance(said, list):
        first = next((m for m in said if isinstance(m, dict) and m.get("role") == "user"), {})
        said = first.get("content")
    if isinstance(said, list):
        said = "\n".join(p["text"] for p in said
                         if isinstance(p, dict) and isinstance(p.get("text"), str))
    if not isinstance(said, str):
        return ""
    if len(said) > 2 * _ENDS:
        said = f"{said[:_ENDS]}\n[...]\n{said[-_ENDS:]}"
    return said.encode(errors="replace").decode()   # a lone surrogate can't be sent on
