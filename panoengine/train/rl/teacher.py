# Copyright (c) Panocular AI.
#
# On-policy distillation: the student learns from a teacher model served behind an
# OpenAI-compatible API, on the student's own answers.
#
# The student samples answers as in RL. The teacher, a bigger model served somewhere
# else, then scores the student's own tokens: one /v1/completions call per turn
# (the prompt and the answer as token ids, echo on, max_tokens 0, logprobs 0, as
# vLLM's OpenAI server takes them) gives its log-probability of every sampled token.
# Each answer token t then trains with the advantage
#
#     A_t = (log p_teacher(x_t) - log p_student(x_t)) + reward_weight * A_reward
#
# The first term is the per-token reverse KL to the teacher, with no discount over
# later tokens, as in published on-policy distillation (Agarwal et al. 2024; Thinking
# Machines, "On-Policy Distillation", 2025). The second is the task's own group-relative
# reward advantage, off by default. The policy loss is the preset's own, unchanged.
#
#   Teacher               the run's settings (--teacher.url, --teacher.model, ...). The
#                         key comes from $PANOFABRIC_TEACHER_API_KEY, never a flag, so
#                         no command line or saved config shows it.
#   TeacherClient         the calls: bounded time, a few tries, then TeacherError
#   TeacherRubric         in the rollout workers: scores a group with the task's own
#                         rubric while the teacher scores each rollout's tokens, and
#                         checks on its first answer that it reads them as the student does
#   DistillSampleBuilder  in the training batch builder: puts the per-token term in
#   use_teacher           load_config's switch: puts both in place when a URL is set
#   check_teacher         ends the run when the teacher stays down, or reads other text
#   teacher_metrics       a step's teacher numbers, for the PFMETRICS line
#
# The teacher must take token-id prompts and use the student's tokenizer (one model
# family, e.g. Qwen3-1.7B teaching Qwen3-0.6B), and the student samples at temperature
# 1 over the full vocabulary, the distribution the teacher's log-probabilities are in.
# A teacher of another tokenizer takes the ids all the same and scores other tokens, so
# its first answer's echoed token texts are compared with the student's own.

from __future__ import annotations

import asyncio
import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx
import numpy as np
from torchtitan.components.tokenizer import HuggingFaceTokenizer
from torchtitan.rl.rollout.rubric import Rubric, RubricOutput
from torchtitan.rl.rollout.types import Rollout, RolloutGroup, RolloutStatus
from torchtitan.rl.trainer.training_sample_builder import (
    TrainingSample,
    TrainingSampleBuilder,
)

logger = logging.getLogger(__name__)

#: The environment variable that holds the teacher's key (none: no Authorization).
KEY_ENV = "PANOFABRIC_TEACHER_API_KEY"
#: Entries of ``Rollout.logs``: the teacher's log-probability of each answer token, one
#: list per turn; why the teacher did not score the rollout; its call's cost; and why
#: this teacher cannot teach this student at all, which ends the run at once.
TEACHER_LOGPROBS = "teacher_logprobs"
TEACHER_FAILURE = "teacher_failure"
TEACHER_CALL = "teacher_call"
TEACHER_REFUSED = "teacher_refused"

# One try may take this long in all, so a teacher that trickles bytes cannot hold a
# rollout. A busy teacher scoring a long answer still has room.
_TRY_S = 120.0
_TRIES = 3
_BACKOFF_S = 2.0
# Answers that retrying cannot change: a malformed request, an unknown model or route.
_REFUSED = frozenset({400, 404, 422})
# So many rollouts in a row, over so many seconds, without a teacher score end the run.
_MAX_UNSCORED = 10
_MAX_UNSCORED_S = 600.0
# A teacher of the student's tokenizer reads all its tokens as the same text, give or
# take a few the two servers spell differently; one of another reads far fewer.
_SAME_TEXT = 0.9


@dataclass(kw_only=True, slots=True)
class Teacher:
    """The model the student learns from (module comment)."""

    url: str = ""
    """Base URL of the teacher's OpenAI-compatible API, up to and including /v1.
    Empty: no teacher, plain RL."""
    model: str = ""
    """The model name the teacher serves."""
    reward_weight: float = 0.0
    """How much of the task's reward advantage each token gets on top of its reverse
    KL to the teacher. 0: distillation alone (the reward is still logged)."""


class TeacherError(RuntimeError):
    """The teacher did not score a turn; the message says why, in plain words."""


class TeacherMismatch(TeacherError):
    """The teacher reads the student's tokens as other text: it has another tokenizer."""


class TeacherClient:
    """Asks the teacher for its log-probability of each answer token.

    Each try is bounded in time; a try that fails for a reason a retry can change
    (no answer, a timeout, a 5xx, a refused key that may not have reached the
    endpoint yet) is retried after a pause, and after the last one TeacherError says
    what happened. ``decode`` is how the student reads one token id: until an answer
    reads the student's tokens as the same text, each is checked (TeacherMismatch).
    ``transport`` and ``sleep`` are for tests."""

    def __init__(
        self,
        teacher: Teacher,
        *,
        key: str | None = None,
        decode: Callable[[int], str] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep=asyncio.sleep,
    ) -> None:
        self._url = teacher.url.rstrip("/")
        self._model = teacher.model
        self._key = os.environ.get(KEY_ENV) if key is None else key
        self._decode = decode
        self._checked = decode is None
        self._transport = transport
        self._sleep = sleep
        self._client: httpx.AsyncClient | None = None

    def _http(self) -> httpx.AsyncClient:
        # Made on first use, on the event loop that uses it.
        if self._client is None:
            headers = {"Authorization": f"Bearer {self._key}"} if self._key else {}
            self._client = httpx.AsyncClient(
                base_url=self._url,
                headers=headers,
                timeout=httpx.Timeout(_TRY_S, connect=10.0),
                transport=self._transport,
            )
        return self._client

    async def logprobs(self, prompt: list[int], answer: list[int]) -> tuple[np.ndarray, int]:
        """The teacher's log-probability of each token of ``answer`` after ``prompt``,
        and the tokens it read. Raises TeacherError."""
        body = {
            "model": self._model,
            "prompt": [*prompt, *answer],
            "max_tokens": 0,
            "echo": True,
            "logprobs": 0,
        }
        problem = ""
        for attempt in range(_TRIES):
            if attempt:
                await self._sleep(_BACKOFF_S * 2 ** (attempt - 1))
            try:
                async with asyncio.timeout(_TRY_S):
                    response = await self._http().post("/completions", json=body)
            except (httpx.HTTPError, TimeoutError) as e:
                problem = f"no answer ({type(e).__name__}: {e})" if str(e) else type(e).__name__
                continue
            if response.status_code == 200:
                scores, read, texts = _answer_logprobs(response, len(prompt), len(answer))
                self._check_texts(body["prompt"], texts)
                return scores, read
            problem = f"HTTP {response.status_code}: {response.text[:300]}"
            if response.status_code in _REFUSED:
                raise TeacherError(f"the teacher at {self._url} refused the request, {problem}")
        raise TeacherError(f"the teacher at {self._url} did not answer in {_TRIES} tries: {problem}")

    def _check_texts(self, ids: list[int], texts: list[str] | None) -> None:
        """Raise TeacherMismatch unless the teacher reads the token ``ids`` as the student
        does (``texts``, the echoed tokens): too few the same means another tokenizer.
        A token the student decodes to part of a character is left out, as servers spell
        those differently; an answer without texts says nothing."""
        if self._checked or not texts:
            return
        pairs = [(t, s) for t, s in zip(texts, map(self._decode, ids)) if "\ufffd" not in s]
        same = sum(t == s for t, s in pairs)
        if same < _SAME_TEXT * len(pairs):
            raise TeacherMismatch(
                f"the teacher at {self._url} reads the student's tokens as other text "
                f"({same} of {len(pairs)} the same): it has another tokenizer. Name a teacher "
                "of the student's model family, e.g. a bigger Qwen3 for a Qwen3 student"
            )
        self._checked = True


def _answer_logprobs(
    response: httpx.Response, prompt: int, answer: int
) -> tuple[np.ndarray, int, list[str] | None]:
    try:
        data = response.json()
        logprobs = data["choices"][0]["logprobs"]
        echoed, texts = logprobs["token_logprobs"], logprobs.get("tokens")
        read = int((data.get("usage") or {}).get("prompt_tokens", prompt + answer))
    except (ValueError, KeyError, IndexError, TypeError) as e:
        raise TeacherError(
            f"the teacher's answer has no token log-probabilities ({e!r}): it must be an "
            "OpenAI-compatible completions API that echoes the prompt with logprobs"
        ) from None
    scores = echoed[prompt : prompt + answer]
    if len(echoed) < prompt + answer or any(s is None for s in scores):
        raise TeacherError(
            f"the teacher gave {len(echoed)} log-probabilities for {prompt + answer} tokens: "
            "it must take token-id prompts and use the student's tokenizer"
        )
    return np.asarray(scores, dtype=np.float32), read, texts


def turn_tokens(rollout: Rollout) -> list[tuple[list[int], list[int]]]:
    """Each turn's whole prompt and its answer, as token ids (a turn stores its prompt
    as a change to the previous turn's prompt and answer)."""
    turns, before = [], np.empty(0, dtype=np.int64)
    for turn in rollout.turns:
        if turn.prompt_delta_images:
            raise TeacherError("distillation takes text prompts only, and this one has images")
        prompt = np.concatenate([before[: turn.prompt_prefix_len], turn.prompt_delta_token_ids])
        turns.append((prompt.tolist(), turn.completion_token_ids.tolist()))
        before = np.concatenate([prompt, turn.completion_token_ids])
    return turns


class TeacherRubric(Rubric):
    """The task's rubric, with the teacher scoring every token of each training
    rollout at the same time. Validation rollouts get the task's reward alone.

    The scores go in ``rollout.logs`` (TEACHER_LOGPROBS, and TEACHER_CALL for the
    call's time and tokens), for DistillSampleBuilder. A rollout the teacher did not
    score gets TEACHER_FAILURE, keeps its reward for the logs, and is not trained: the
    teacher's failure says nothing of the answer. One the teacher reads as other text
    also gets TEACHER_REFUSED."""

    @dataclass(kw_only=True, slots=True)
    class Config(Rubric.Config):
        rubric: Rubric.Config
        """The task's own rubric."""
        teacher: Teacher = field(default_factory=Teacher)
        tokenizer_path: str = ""
        """The student's tokenizer (its hf_assets_path), to check that the teacher reads
        its tokens as the same text. Empty: not checked."""

    def __init__(self, config: Config) -> None:
        # Not super().__init__, which builds reward functions: the task's rubric has them.
        self._rubric = config.rubric.build()
        self._client = TeacherClient(config.teacher, decode=_decoder(config.tokenizer_path))

    async def score_group(self, rollouts: list[Rollout], env_input: object) -> list[RubricOutput]:
        if not rollouts or rollouts[0].group_id < 0:  # validation groups have negative ids
            return await self._rubric.score_group(rollouts, env_input)
        outputs, _ = await asyncio.gather(
            self._rubric.score_group(rollouts, env_input),
            asyncio.gather(*(self._teacher_scores(rollout) for rollout in rollouts)),
        )
        return outputs

    async def _teacher_scores(self, rollout: Rollout) -> None:
        start, tokens, scores = time.monotonic(), 0, []
        try:
            for prompt, answer in turn_tokens(rollout):
                turn_scores, read = await self._client.logprobs(prompt, answer)
                scores.append(turn_scores.tolist())  # lists: the rollout recorder writes JSON
                tokens += read
        except TeacherError as e:
            rollout.logs[TEACHER_FAILURE] = str(e)
            if isinstance(e, TeacherMismatch):
                rollout.logs[TEACHER_REFUSED] = str(e)
            rollout.status = RolloutStatus.ERROR_INFRA  # not trained, not the policy's fault
            logger.warning(
                "no teacher score for rollout group=%d/rollout=%d: %s",
                rollout.group_id, rollout.rollout_id, e,
            )
            return
        rollout.logs[TEACHER_LOGPROBS] = scores
        rollout.logs[TEACHER_CALL] = {"seconds": time.monotonic() - start, "tokens": tokens}


def _decoder(tokenizer_path: str) -> Callable[[int], str] | None:
    """How the student reads one token id, as vLLM spells an echoed token; None without
    a tokenizer."""
    if not tokenizer_path:
        return None
    tokenizer = HuggingFaceTokenizer(tokenizer_path=tokenizer_path)
    return lambda token: tokenizer.decode([token], skip_special_tokens=False)


class DistillSampleBuilder(TrainingSampleBuilder):
    """Training samples whose answer tokens carry the reverse KL to the teacher
    (module comment): ``reward_weight`` times the reward advantage, plus the teacher's
    log-probability of the token minus the student's. A group whose rewards all match
    still trains, on the teacher's signal."""

    @dataclass(kw_only=True, slots=True)
    class Config(TrainingSampleBuilder.Config):
        drop_zero_std_reward_groups: bool = False
        reward_weight: float = 0.0

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self._reward_weight = config.reward_weight

    def rollout_to_training_samples(self, rollout: Rollout) -> list[TrainingSample]:
        scores = rollout.logs.get(TEACHER_LOGPROBS)
        if scores is None:
            return []  # unscored: TeacherRubric marks such rollouts untrainable
        samples = super().rollout_to_training_samples(rollout)
        for sample in samples:
            sample.advantage *= self._reward_weight
        # Each turn's answer is in one sample, in turn order: the samples' answer
        # tokens, in order, are the turns' answers one after another.
        teacher = np.concatenate([np.asarray(s, dtype=np.float32) for s in scores])
        start = 0
        for sample in samples:
            mask = sample.loss_mask
            student = sample.logprobs[mask]
            end = start + len(student)
            # A token without a finite generator logprob is dropped by the loss: no term.
            kl = np.where(np.isfinite(student), teacher[start:end] - student, 0.0)
            sample.advantage[mask] += kl.astype(np.float32)
            start = end
        if start != len(teacher):
            raise ValueError(
                f"rollout {rollout.group_id}/rollout={rollout.rollout_id} has {len(teacher)} "
                f"teacher scores for {start} answer tokens"
            )
        return samples


def use_teacher(config: Any) -> None:
    """Distill from ``config.teacher`` when it names a URL: score training rollouts with
    it where this process scores rollouts, and put the per-token term into the training
    batches where it trains. Call it after contain_rewards, so the task's own rewards
    keep their reward process. Raises ValueError for settings that cannot distill."""
    teacher: Teacher | None = getattr(config, "teacher", None)
    if teacher is None or not teacher.url:
        return
    if not teacher.model:
        raise ValueError("--teacher.url needs --teacher.model, the model the teacher serves")
    sampling = config.generator.sampling
    if sampling.temperature != 1.0 or sampling.filters_vocab:
        raise ValueError(
            "the teacher's log-probabilities are over the whole vocabulary at temperature "
            "1, so the student must sample the same way: set "
            "--generator.sampling.temperature=1.0 and --generator.sampling.top_p=1.0, "
            "without top_k"
        )
    if getattr(config, "num_generators", 1) > 0 and config.rollouter is not None:
        worker = config.rollouter.worker
        worker.rubric = TeacherRubric.Config(
            rubric=worker.rubric, teacher=teacher, tokenizer_path=config.hf_assets_path
        )
    loop = getattr(config, "async_loop", None)
    if loop is not None:  # a trainer: it packs the training batches
        loop.training_batch_builder.training_sample_builder = DistillSampleBuilder.Config(
            reward_weight=teacher.reward_weight
        )


def check_teacher(
    group: RolloutGroup, unscored: tuple[int, int, float], now: float
) -> tuple[int, int, float]:
    """Count the training rollouts in a row that the teacher did not score, as
    (rollouts, groups, since when), and end the run (TeacherError) when it scored none
    of the last ones for minutes: a teacher that stays down trains nothing. Two groups
    at least, so one prompt the teacher refuses (too long for it) is not enough. A
    teacher that reads the student's tokens as other text ends it at once."""
    refused = [r.logs[TEACHER_REFUSED] for r in group.rollouts if TEACHER_REFUSED in r.logs]
    if refused:
        raise TeacherError(refused[0])
    tried = [r for r in group.rollouts if TEACHER_LOGPROBS in r.logs or TEACHER_FAILURE in r.logs]
    failures = [r.logs[TEACHER_FAILURE] for r in tried if TEACHER_FAILURE in r.logs]
    if not tried:
        return unscored  # validation, a failed generation, or no teacher
    if len(failures) < len(tried):
        return (0, 0, 0.0)
    rollouts, groups, since = unscored
    rollouts, groups, since = rollouts + len(failures), groups + 1, since or now
    if groups > 1 and rollouts >= _MAX_UNSCORED and now - since >= _MAX_UNSCORED_S:
        raise TeacherError(
            f"the teacher scored none of the last {rollouts} rollouts, over "
            f"{(now - since) / 60:.0f} minutes. The last error: {failures[-1]}. Check that "
            "the teacher is serving and that the run may call it"
        )
    return rollouts, groups, since


def teacher_metrics(groups: list[RolloutGroup]) -> dict[str, float]:
    """One step's teacher numbers, for the PFMETRICS line (none without a teacher):

    teacher_kl         the student's mean reverse KL to the teacher per answer token
                       (its log-probability minus the teacher's); falls as it learns
    teacher_s          mean seconds the teacher took per rollout
    teacher_tokens     tokens the teacher read (prompts and answers)
    teacher_unscored   rollouts the teacher did not score
    """
    calls, gaps, unscored = [], [], 0
    for rollout in (r for g in groups for r in g.rollouts):
        unscored += TEACHER_FAILURE in rollout.logs
        scores = rollout.logs.get(TEACHER_LOGPROBS)
        if scores is None:
            continue
        calls.append(rollout.logs[TEACHER_CALL])
        for turn, teacher in zip(rollout.turns, scores, strict=True):
            gap = turn.completion_logprobs - np.asarray(teacher, dtype=np.float32)
            gaps.append(gap[np.isfinite(gap)])
    if not calls and not unscored:
        return {}
    out = {"teacher_unscored": float(unscored)}
    if calls:
        out["teacher_kl"] = float(np.concatenate(gaps).mean()) if gaps else float("nan")
        out["teacher_s"] = sum(c["seconds"] for c in calls) / len(calls)
        out["teacher_tokens"] = float(sum(c["tokens"] for c in calls))
    return out
