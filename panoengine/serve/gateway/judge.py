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
# name's shares decide. The caller's own key goes along: the judge's endpoint counts what
# it read as that key's usage.

from __future__ import annotations

import logging
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence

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


class Judge:
    """What the judges said of each conversation, and which of them do not answer."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._known: OrderedDict[tuple[str, str], int | None] = OrderedDict()
        self._until: dict[str, float] = {}   # judge's address -> when it is asked again
        self.asked = self.unanswered = 0

    def forget(self) -> None:
        """The names changed: what was said was about the descriptions they had."""
        self._known.clear()
        self._until.clear()

    async def choose(self, http: aiohttp.ClientSession, url: str, model: str,
                     headers: Mapping[str, str], *, name: str, conversation: str | None,
                     kinds: Sequence[str], req: Mapping[str, object]) -> int | None:
        """The index of the one of `kinds` that describes the conversation `req` (a parsed
        body) belongs to; None when none does, or the judge gave no answer."""
        key = (name, conversation or "")
        if key in self._known:
            self._known.move_to_end(key)
            return self._known[key]
        text = opening(req)
        if not text or self._clock() < self._until.get(url, 0.0):
            return None
        self.asked += 1
        try:
            async with http.post(url + JUDGE_PATH, headers=headers, allow_redirects=False,
                                 json=question(model, text, kinds),
                                 timeout=aiohttp.ClientTimeout(total=_WAIT_S)) as r:
                if r.status in (401, 403, 429):   # this caller's key, not the judge
                    return self._no_answer(url, f"it answered {r.status}", rest_s=0.0)
                if r.status != 200:
                    return self._no_answer(url, f"it answered {r.status}")
                chosen = _chosen(await r.json(), len(kinds))
        except (aiohttp.ClientError, TimeoutError, ValueError) as exc:
            return self._no_answer(url, str(exc) or type(exc).__name__)
        if conversation is not None:
            self._known[key] = chosen
            if len(self._known) > _MAX_KNOWN:
                self._known.popitem(last=False)
        return chosen

    def _no_answer(self, url: str, why: str, *, rest_s: float = _LEAVE_ALONE_S) -> None:
        self.unanswered += 1
        self._until[url] = self._clock() + rest_s
        logger.warning("the judge did not choose: %s", why)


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


def opening(req: Mapping[str, object]) -> str:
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
    said = said.encode(errors="replace").decode()   # a lone surrogate can't be sent on
    return said if len(said) <= 2 * _ENDS else f"{said[:_ENDS]}\n[...]\n{said[-_ENDS:]}"
