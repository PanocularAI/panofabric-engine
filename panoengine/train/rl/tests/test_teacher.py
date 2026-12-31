"""On-policy distillation: the teacher's per-token signal, its client's bounded calls,
and the run's switch and stop."""

import asyncio
import json
from dataclasses import dataclass

import httpx
import numpy as np
import pytest
from torchtitan.rl.rollout.rubric import RewardFn, Rubric
from torchtitan.rl.rollout.types import (
    Rollout,
    RolloutGroup,
    RolloutStatus,
    RolloutTurn,
    RolloutTurnID,
)

from panoengine.train.rl import teacher as teacher_mod
from panoengine.train.rl.config_registry import (
    rl_async_inference_distill_math_qwen3_0_6b,
    rl_async_inference_worker_distill_math_qwen3_0_6b,
    rl_solo_distill_math_qwen3_0_6b,
    rl_solo_qwen3_0_6b,
)
from panoengine.train.rl.teacher import (
    TEACHER_CALL,
    TEACHER_FAILURE,
    TEACHER_LOGPROBS,
    TEACHER_REFUSED,
    DistillSampleBuilder,
    Teacher,
    TeacherClient,
    TeacherError,
    TeacherMismatch,
    TeacherRubric,
    check_teacher,
    teacher_metrics,
    turn_tokens,
    use_teacher,
)

TEACHER = Teacher(url="http://teacher.test/v1", model="big")


def _turn(turn_id, prefix, delta, answer, logprobs):
    return RolloutTurn(
        rollout_id=RolloutTurnID(1, 0, turn_id),
        prompt_prefix_len=prefix,
        prompt_delta_token_ids=np.asarray(delta, dtype=np.int32),
        completion_token_ids=np.asarray(answer, dtype=np.int32),
        completion_logprobs=np.asarray(logprobs, dtype=np.float32),
        min_policy_version=0,
        max_policy_version=0,
    )


def _two_turns(group_id=1) -> Rollout:
    """prompt [1, 2] -> answer [3, 4]; then the env adds [5] -> answer [6]."""
    return Rollout(
        group_id=group_id,
        rollout_id=0,
        status=RolloutStatus.COMPLETED,
        advantage=0.5,
        reward=1.0,
        turns=[
            _turn(0, 0, [1, 2], [3, 4], [-1.0, -2.0]),
            _turn(1, 4, [5], [6], [-0.5]),
        ],
    )


def test_turn_tokens_rebuild_each_whole_prompt():
    assert turn_tokens(_two_turns()) == [([1, 2], [3, 4]), ([1, 2, 3, 4, 5], [6])]


@pytest.mark.parametrize("reward_weight", [0.0, 1.0])
def test_answer_tokens_get_the_reverse_kl_to_the_teacher(reward_weight):
    rollout = _two_turns()
    rollout.logs[TEACHER_LOGPROBS] = [[-0.5, -1.0], [-0.25]]
    builder = DistillSampleBuilder.Config(reward_weight=reward_weight).build()

    (sample,) = builder.rollout_to_training_samples(rollout)

    # token_ids   1    2    3              4              5    6
    # teacher - student on the answer tokens: 0.5, 1.0, 0.25
    kl = np.array([0, 0, 0.5, 1.0, 0, 0.25], dtype=np.float32)
    reward = 0.5 * reward_weight * sample.loss_mask
    np.testing.assert_allclose(sample.advantage, kl + reward)


def test_a_token_without_a_student_logprob_gets_no_term():
    rollout = _two_turns()
    rollout.turns[0].completion_logprobs[0] = np.nan  # the loss drops such tokens
    rollout.logs[TEACHER_LOGPROBS] = [[-0.5, -1.0], [-0.25]]

    (sample,) = DistillSampleBuilder.Config().build().rollout_to_training_samples(rollout)

    assert np.isfinite(sample.advantage).all()
    np.testing.assert_allclose(sample.advantage[sample.loss_mask], [0.0, 1.0, 0.25])


def test_a_rollout_the_teacher_did_not_score_gives_no_sample():
    rollout = _two_turns()
    rollout.logs[TEACHER_FAILURE] = "down"

    builder = DistillSampleBuilder.Config(reward_weight=2.0).build()

    assert builder.rollout_to_training_samples(rollout) == []


def test_a_group_whose_rewards_match_still_trains_on_the_teacher():
    rollouts = [_two_turns(), _two_turns()]
    for r in rollouts:
        r.advantage = 0.0
        r.logs[TEACHER_LOGPROBS] = [[-0.5, -1.0], [-0.25]]

    built = DistillSampleBuilder.Config().build().build_from_group(
        rollout_group=RolloutGroup(group_id=1, rollouts=rollouts)
    )

    assert len(built.training_samples) == 2


def test_scores_that_do_not_fit_the_answer_are_refused():
    rollout = _two_turns()
    rollout.logs[TEACHER_LOGPROBS] = [[-0.5, -1.0], [-0.25, -0.1]]

    with pytest.raises(ValueError, match="4 teacher scores for 3 answer tokens"):
        DistillSampleBuilder.Config().build().rollout_to_training_samples(rollout)


# --------------------------------------------------------------------------- client


def _answer(n_prompt, n_answer, shift=0, texts=None, usage=True):
    scores = [None] + [-0.1 * i for i in range(1, n_prompt + n_answer + shift)]
    logprobs = {"token_logprobs": scores} if texts is None else {
        "token_logprobs": scores, "tokens": texts,
    }
    return httpx.Response(
        200,
        json={
            "choices": [{"logprobs": logprobs}],
            "usage": {"prompt_tokens": n_prompt + n_answer} if usage else None,
        },
    )


class Server:
    """A teacher that answers each request with the next of `replies` (a response, or
    an exception to raise, or "hang")."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests: list[httpx.Request] = []

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        reply = self.replies.pop(0)
        if reply == "hang":
            await asyncio.sleep(3600)
        if isinstance(reply, Exception):
            raise reply
        return reply


async def _no_sleep(_s):
    return None


def _client(server, key="sk-test", decode=None):
    return TeacherClient(
        TEACHER, key=key, decode=decode, transport=httpx.MockTransport(server), sleep=_no_sleep
    )


def test_the_client_asks_for_the_echoed_log_probabilities_of_token_ids():
    server = Server(_answer(2, 2))

    scores, read = asyncio.run(_client(server).logprobs([1, 2], [3, 4]))

    np.testing.assert_allclose(scores, [-0.2, -0.3])
    assert read == 4
    (request,) = server.requests
    assert request.url == "http://teacher.test/v1/completions"
    assert request.headers["authorization"] == "Bearer sk-test"
    assert json.loads(request.content) == {
        "model": "big", "prompt": [1, 2, 3, 4], "max_tokens": 0, "echo": True, "logprobs": 0,
    }


def test_the_client_sends_no_key_when_it_has_none():
    server = Server(_answer(1, 1))
    asyncio.run(_client(server, key="").logprobs([1], [2]))
    assert "authorization" not in server.requests[0].headers


@pytest.mark.parametrize(
    "first",
    [httpx.Response(503, text="busy"), httpx.Response(401), httpx.ConnectError("refused")],
)
def test_the_client_tries_again_after_a_failure_a_retry_can_change(first):
    server = Server(first, _answer(1, 1))
    scores, _ = asyncio.run(_client(server).logprobs([1], [2]))
    assert len(server.requests) == 2 and len(scores) == 1


def test_the_client_gives_up_after_its_last_try():
    server = Server(*[httpx.Response(503, text="busy")] * 3)
    with pytest.raises(TeacherError, match="did not answer in 3 tries: HTTP 503: busy"):
        asyncio.run(_client(server).logprobs([1], [2]))
    assert len(server.requests) == 3


def test_the_client_does_not_retry_a_request_the_teacher_refuses():
    server = Server(httpx.Response(400, text="prompt too long"))
    with pytest.raises(TeacherError, match="refused the request, HTTP 400: prompt too long"):
        asyncio.run(_client(server).logprobs([1], [2]))
    assert len(server.requests) == 1


def test_a_teacher_that_never_answers_costs_a_bounded_time(monkeypatch):
    monkeypatch.setattr(teacher_mod, "_TRY_S", 0.05)
    server = Server("hang", "hang", "hang")
    with pytest.raises(TeacherError, match="did not answer in 3 tries"):
        asyncio.run(asyncio.wait_for(_client(server).logprobs([1], [2]), timeout=5))


def test_a_teacher_with_another_tokenization_is_refused():
    server = Server(_answer(1, 1, shift=-1))
    with pytest.raises(TeacherError, match="use the student's tokenizer"):
        asyncio.run(_client(server).logprobs([1], [2]))


def test_an_answer_without_usage_counts_the_tokens_sent():
    server = Server(_answer(1, 1, usage=False))
    _, read = asyncio.run(_client(server).logprobs([1], [2]))
    assert read == 2


def _student_text(token: int) -> str:
    return f" t{token}"


def test_a_teacher_that_reads_the_students_tokens_as_other_text_is_refused():
    # A Qwen3.5 teacher reading Qwen3 ids echoes the right count; only 33 of 84 match.
    ids = list(range(84))
    texts = [_student_text(t) if t < 33 else f" other{t}" for t in ids]
    server = Server(_answer(60, 24, texts=texts))
    with pytest.raises(TeacherMismatch, match=r"as other text \(33 of 84 the same\)"):
        asyncio.run(_client(server, decode=_student_text).logprobs(ids[:60], ids[60:]))


def test_a_teacher_of_the_students_tokenizer_is_checked_on_its_first_answer_only():
    ids = list(range(84))
    same = [_student_text(t) for t in ids]
    other = [" x"] * 84
    server = Server(_answer(60, 24, texts=same), _answer(60, 24, texts=other))
    client = _client(server, decode=_student_text)

    for _ in range(2):
        scores, _ = asyncio.run(client.logprobs(ids[:60], ids[60:]))
        assert len(scores) == 24


def test_tokens_that_are_part_of_a_character_are_not_compared():
    # A character split over two tokens: servers spell each half their own way.
    def decode(token):
        return "\ufffd" if token in (1, 2) else _student_text(token)

    texts = [_student_text(0), "", "é", _student_text(3)]
    server = Server(_answer(2, 2, texts=texts))
    scores, _ = asyncio.run(_client(server, decode=decode).logprobs([0, 1], [2, 3]))
    assert len(scores) == 2


# --------------------------------------------------------------------------- rubric


class Fixed(RewardFn):
    @dataclass(kw_only=True, slots=True)
    class Config(RewardFn.Config):
        pass

    async def __call__(self, rollout, env_input) -> float:
        return 1.0


def _rubric(server):
    rubric = TeacherRubric.Config(
        rubric=Rubric.Config(reward_fns=[Fixed.Config()]), teacher=TEACHER
    ).build()
    rubric._client = _client(server)
    return rubric


def test_the_rubric_has_the_teacher_score_training_rollouts():
    server = Server(_answer(2, 2), _answer(5, 1))
    rollout = _two_turns()

    (output,) = asyncio.run(_rubric(server).score_group([rollout], None))

    assert output.reward == 1.0
    np.testing.assert_allclose(rollout.logs[TEACHER_LOGPROBS][0], [-0.2, -0.3])
    np.testing.assert_allclose(rollout.logs[TEACHER_LOGPROBS][1], [-0.5])
    assert rollout.logs[TEACHER_CALL]["tokens"] == 10
    json.dumps(rollout.logs)  # the rollout recorder writes logs as JSON


def test_the_rubric_leaves_validation_rollouts_to_the_task():
    server = Server()
    rollout = _two_turns(group_id=-1)

    (output,) = asyncio.run(_rubric(server).score_group([rollout], None))

    assert output.reward == 1.0 and not server.requests and not rollout.logs


def test_the_rubric_notes_a_rollout_the_teacher_did_not_score():
    server = Server(httpx.Response(400, text="no"))
    rollout = _two_turns()

    (output,) = asyncio.run(_rubric(server).score_group([rollout], None))

    assert output.reward == 1.0
    assert "refused the request" in rollout.logs[TEACHER_FAILURE]
    assert TEACHER_LOGPROBS not in rollout.logs
    assert TEACHER_REFUSED not in rollout.logs


def test_a_rollout_the_teacher_did_not_score_is_not_trained():
    unscored, scored = _two_turns(), _two_turns()
    asyncio.run(_rubric(Server(httpx.Response(400))).score_group([unscored], None))
    scored.logs[TEACHER_LOGPROBS] = [[-0.5, -1.0], [-0.25]]

    built = DistillSampleBuilder.Config().build().build_from_group(
        rollout_group=RolloutGroup(group_id=1, rollouts=[unscored, scored])
    )

    assert unscored.status == RolloutStatus.ERROR_INFRA
    assert len(built.training_samples) == 1


def test_the_rubric_notes_a_teacher_that_reads_other_text():
    rollout = _two_turns()
    rubric = _rubric(Server())
    rubric._client = _client(Server(_answer(2, 2, texts=[" a"] * 4)), decode=_student_text)

    asyncio.run(rubric.score_group([rollout], None))

    assert "reads the student's tokens as other text" in rollout.logs[TEACHER_REFUSED]


# --------------------------------------------------------------------------- the run


def _group(*logs, group_id=1):
    rollouts = []
    for entry in logs:
        rollout = _two_turns(group_id)
        rollout.logs.update(entry)
        rollouts.append(rollout)
    return RolloutGroup(group_id=group_id, rollouts=rollouts)


SCORED = {TEACHER_LOGPROBS: [[-1.0, -2.0], [-0.5]], TEACHER_CALL: {"seconds": 2.0, "tokens": 10}}
FAILED = {TEACHER_FAILURE: "the teacher at x did not answer"}


def test_a_teacher_that_stays_down_ends_the_run():
    state = (0, 0, 0.0)
    for minute in range(10):
        state = check_teacher(_group(*[FAILED] * 2), state, now=60.0 * (minute + 1))
    with pytest.raises(TeacherError, match="scored none of the last 22 rollouts, over 10 min"):
        check_teacher(_group(*[FAILED] * 2), state, now=660.0)


def test_a_teacher_that_reads_other_text_ends_the_run_at_once():
    refused = {**FAILED, TEACHER_REFUSED: "the teacher reads the student's tokens as other text"}
    with pytest.raises(TeacherError, match="as other text"):
        check_teacher(_group(refused), (0, 0, 0.0), now=1.0)


def test_one_scored_rollout_starts_the_count_again():
    state = check_teacher(_group(*[FAILED] * 20), (0, 0, 0.0), now=1.0)
    assert check_teacher(_group(FAILED, SCORED), state, now=2000.0) == (0, 0, 0.0)


def test_groups_without_a_teacher_say_nothing():
    state = (4, 2, 1.0)
    assert check_teacher(_group({}, {}), state, now=5000.0) == state


def test_the_step_reports_the_teachers_kl_time_and_tokens():
    metrics = teacher_metrics([_group(SCORED, SCORED, FAILED)])
    # student - teacher on the answer tokens: 0, 0, 0
    assert metrics == {
        "teacher_unscored": 1.0, "teacher_kl": 0.0, "teacher_s": 2.0, "teacher_tokens": 20.0,
    }
    assert teacher_metrics([_group({}, {})]) == {}


def test_a_run_without_a_teacher_is_left_as_it_is():
    cfg = rl_solo_distill_math_qwen3_0_6b(hf_assets_path="/tmp")
    rubric = cfg.rollouter.worker.rubric
    use_teacher(cfg)
    assert cfg.rollouter.worker.rubric is rubric
    assert type(cfg.async_loop.training_batch_builder.training_sample_builder) is not (
        DistillSampleBuilder.Config
    )


def test_a_teacher_scores_and_trains_a_colocated_run():
    cfg = rl_solo_distill_math_qwen3_0_6b(hf_assets_path="/tmp")
    cfg.teacher = Teacher(url=TEACHER.url, model="big", reward_weight=0.5)
    task = cfg.rollouter.worker.rubric

    use_teacher(cfg)

    rubric = cfg.rollouter.worker.rubric
    assert isinstance(rubric, TeacherRubric.Config) and rubric.rubric is task
    assert rubric.tokenizer_path == "/tmp"  # the student's, to check the teacher reads it
    builder = cfg.async_loop.training_batch_builder.training_sample_builder
    assert builder == DistillSampleBuilder.Config(reward_weight=0.5)


def test_decoupled_workers_score_and_their_trainer_trains():
    worker = rl_async_inference_worker_distill_math_qwen3_0_6b(hf_assets_path="/tmp")
    trainer = rl_async_inference_distill_math_qwen3_0_6b(hf_assets_path="/tmp")
    for cfg in (worker, trainer):
        cfg.teacher = TEACHER
        use_teacher(cfg)
    assert isinstance(worker.rollouter.worker.rubric, TeacherRubric.Config)
    assert not isinstance(trainer.rollouter.worker.rubric, TeacherRubric.Config)
    assert isinstance(
        trainer.async_loop.training_batch_builder.training_sample_builder,
        DistillSampleBuilder.Config,
    )


def test_a_student_sampling_otherwise_than_the_teacher_scores_is_refused():
    cfg = rl_solo_qwen3_0_6b(hf_assets_path="/tmp")  # samples at temperature 0.8
    cfg.teacher = TEACHER
    with pytest.raises(ValueError, match="temperature=1.0"):
        use_teacher(cfg)


def test_a_teacher_needs_its_model():
    cfg = rl_solo_distill_math_qwen3_0_6b(hf_assets_path="/tmp")
    cfg.teacher = Teacher(url=TEACHER.url)
    with pytest.raises(ValueError, match="--teacher.model"):
        use_teacher(cfg)
