"""The rollout batch between a worker and a trainer: what goes in comes out, and
nothing but the named types can come out."""

import dataclasses
import json
import math
from enum import Enum

import numpy as np
import pytest
from renderers import PlaceholderRange
from torchtitan.rl.observability import metrics as m
from torchtitan.rl.rollout.types import (
    PromptImage,
    Rollout,
    RolloutGroup,
    RolloutStatus,
    RolloutTurn,
    RolloutTurnID,
)

from panoengine.decentralized.rollout_queue import ROLLOUT_FORMAT
from panoengine.train.rl import rollout_format
from panoengine.train.rl.rollout_format import decode, encode


def _group() -> RolloutGroup:
    """A group with every kind of field the RL stack fills."""
    image = PromptImage(
        hash_value="9f2c", source_path="a.png", grid_thw=(1, 4, 4), data=b"\x89PNG\x00\n"
    )
    turn = RolloutTurn(
        rollout_id=RolloutTurnID(5, 0, 0),
        prompt_prefix_len=0,
        prompt_delta_token_ids=np.arange(4, dtype=np.int32),
        prompt_delta_images=(image,),
        prompt_delta_image_placeholders=(PlaceholderRange(offset=1, length=2),),
        completion_token_ids=np.array([7, 8], np.int32),
        completion_logprobs=np.array([-0.25, -1e-7], np.float32),
        completion_topk_token_ids=np.array([[7, 1], [8, 0]], np.int32),
        completion_topk_logprobs=np.array([[-0.1, -2.5], [-0.3, -np.inf]], np.float32),
        min_policy_version=3,
        max_policy_version=4,
        prompt_messages=[{"role": "user", "content": [{"type": "text", "text": "é\ud800"}]}],
        # "array" as a key: a message's own dict is never taken for a reference.
        completion_message={"role": "assistant", "content": "x",
                            "tool_calls": [{"function": {"name": "f", "arguments": {"array": 0}}}]},
        env_messages=[{"role": "tool", "content": ""}],
        env_rewards={"solved": 1.0},
        metrics=[
            m.Metric("a", m.Mean.from_list([1.0, 3.0])),
            m.Metric("b", m.Max(2.0)),
            m.Metric("c", m.Min(2.0)),
            m.Metric("d", m.Sum(0.1)),
            m.Metric("e", m.Std.from_list([1.0, 2.0])),
            m.Metric("f", m.SummaryStats.from_list([])),
            m.Metric("g", m.NoReduce(math.nan)),
        ],
    )
    text_turn = RolloutTurn(
        rollout_id=RolloutTurnID(5, 0, 1),
        prompt_prefix_len=6,
        prompt_delta_token_ids=np.array([], np.int32),
        completion_token_ids=np.arange(20, dtype=np.int32)[::2],
        completion_logprobs=np.zeros(10, np.float32),
    )
    return RolloutGroup(
        group_id=5_000_000_001,
        rollouts=[
            Rollout(group_id=5, rollout_id=0, turns=[turn, text_turn], reward=0.5,
                    status=RolloutStatus.COMPLETED, reward_breakdown={"solved": 0.5},
                    advantage=-math.inf, logs={"task": None, "spans": [(0, 1)], 3: True}),
            Rollout(group_id=5, rollout_id=1, status=RolloutStatus.ERROR_INFRA,
                    logs={"errors": [{"type": "E", "message": "m", "traceback": "a\nb"}]}),
        ],
        metrics=[m.Metric("g", m.Mean(1, count=4))],
    )


def _plain(value):
    """``value`` as nested tuples that compare by type, dtype, shape and content."""
    if isinstance(value, np.ndarray):
        return ("array", value.dtype.str, value.shape, value.tobytes())
    if dataclasses.is_dataclass(value):
        return (type(value), *((f.name, _plain(getattr(value, f.name)))
                               for f in dataclasses.fields(value)))
    if type(value).__name__ in rollout_format._METRIC_VALUES:
        return (type(value), _plain(vars(value)))
    if isinstance(value, dict):
        return ("dict", *((k, _plain(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return (type(value), *map(_plain, value))
    return (type(value), repr(value))


def test_a_group_arrives_as_it_was_sent():
    group = _group()
    # Metric values are numbers; whichever of int and float they were, they arrive as float.
    for rollout in group.rollouts:
        for turn in rollout.turns:
            for metric in turn.metrics:
                vars(metric.value).update({k: float(v) for k, v in vars(metric.value).items()})
    [received] = decode(encode([group]))
    assert _plain(received) == _plain(group)
    received.rollouts[0].turns[0].completion_token_ids[0] = 1  # writable, as it was sent


def test_every_field_of_the_rollout_types_is_covered():
    """A torchtitan update that adds a field shows up here: fill it in _group(), and
    see that the format carries it."""
    group = _group()
    turn = group.rollouts[0].turns[0]
    unset = [
        f"{type(obj).__name__}.{f.name}"
        for obj in (group, group.rollouts[0], turn, turn.prompt_delta_images[0])
        for f in dataclasses.fields(obj)
        if getattr(obj, f.name) is None
    ]
    assert unset == []


def test_objects_in_messages_travel_as_the_recorder_writes_them():
    class Colour(Enum):
        RED = "red"

    @dataclasses.dataclass
    class ToolResult:
        score: float
        colour: Colour

    message = {"role": "tool", "result": ToolResult(1.5, Colour.RED), "n": np.int64(3)}
    assert decode(encode([message])) == [
        {"role": "tool", "result": {"score": 1.5, "colour": "red"}, "n": 3}
    ]


@pytest.mark.parametrize("value", [object(), {1, 2}, np.array([object()]), RolloutGroup])
def test_a_value_the_format_cannot_carry_is_named_by_the_sender(value):
    with pytest.raises(TypeError, match="a rollout cannot carry"):
        encode([{"logs": value}])


def test_a_conversation_is_written_once_however_many_turns_repeat_it():
    """Each turn holds the whole conversation so far, as the same message objects."""
    group = _group()
    [first, last] = group.rollouts[0].turns
    first.prompt_messages = []

    def size(turns: int) -> int:
        messages = [{"role": "user", "content": f"{i} " + "word " * 400} for i in range(turns)]
        group.rollouts[0].turns = [
            dataclasses.replace(last, prompt_messages=messages[: i + 1]) for i in range(turns)
        ]
        payload = encode([group])
        [received] = decode(payload)
        turns_received = received.rollouts[0].turns
        assert [t.prompt_messages for t in turns_received] == [
            messages[: i + 1] for i in range(turns)
        ]
        assert turns_received[0].prompt_messages[0] is turns_received[-1].prompt_messages[0]
        return len(payload)

    assert size(100) < 20 * size(10)  # it was a hundred times


def test_converted_messages_are_not_mistaken_for_each_other():
    """A message that is no dict is converted on the way; what that makes is short-lived."""
    @dataclasses.dataclass
    class Result:
        n: int

    results = [Result(i) for i in range(50)]
    assert decode(encode([results, results])) == [[{"n": i} for i in range(50)]] * 2


def test_messages_that_nest_too_deep_are_named():
    deep = {}
    for _ in range(5000):
        deep = {"in": deep}
    with pytest.raises(TypeError, match="nest deeper than .* levels"):
        encode([deep])


def _payload(arrays, tree, body=b"", messages=()) -> bytes:
    head = {"format": ROLLOUT_FORMAT, "arrays": arrays}
    return "".join(f"{json.dumps(x)}\n" for x in (head, messages, tree)).encode() + body


@pytest.mark.parametrize(
    "payload",
    [
        _payload([["<i4", [2]]], [], b"\0" * 7),  # fewer bytes than the header says
        _payload([["<i4", [2]]], [], b"\0" * 9),  # more
        _payload([["<i4", [10**15]]], [], b"\0" * 8),  # too large to allocate
        _payload([["<i4", [-1]]], [], b"\0" * 8),
        _payload([["|O", [1]]], [], b"\0" * 8),
        _payload([], [{"array": 0}]),  # an array that is not there
        _payload([["|u1", [2]]], [{"array": -1}], b"ab"),
        # One array named twice: a small payload must not ask for much memory.
        _payload([["|u1", [2]]], [{"bytes": 0}, {"bytes": 0}], b"ab"),
        _payload([["|u1", [2]]], [{"array": 0}, {"array": 0}], b"ab"),
        _payload([], [{"message": 0}]),  # a message that is not there
        _payload([], [], messages=[{"dict": []}, {"message": 0}]),  # one inside another
        _payload([], [{"Popen": [["args", "true"]]}]),  # a class that is not listed
        _payload([], [{"RolloutTurnID": [["group", 1]]}]),  # a field it does not have
        _payload([], [{"Mean": [["reduce", 1.0]]}]),
        _payload([], [{"Mean": [["value", "x"], ["count", 1.0]]}]),
        _payload([], {"dict": []}),  # not a list of groups
        _payload([], [])[:-1],  # no end of the last line
    ],
)
def test_a_payload_that_does_not_match_its_header_is_refused(payload):
    with pytest.raises((ValueError, TypeError, KeyError, IndexError)):
        decode(payload)
