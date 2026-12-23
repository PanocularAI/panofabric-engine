# Copyright (c) Panocular AI.
#
# The body of a rollout batch between a generator worker and a trainer: data only.
#
#   line 1   {"format": "panoengine-rollouts/1", "arrays": [[dtype, shape], ...]}
#   line 2   the messages (every dict of the batch), as a JSON list
#   line 3   the batch as JSON
#   rest     the arrays' raw bytes, little-endian, one after another
#
# In lines 2 and 3 a JSON object always has one key, the type it stands for: a dict, a
# tuple, an entry of `arrays` or of the messages, or one of the classes named below.
# Everything else is plain JSON. Reading a batch can only build those types.
#
# Each turn of a rollout holds the whole conversation up to it, so a message is written
# once and named wherever it occurs (told by its identity: an environment that copies its
# messages for every turn has each copy written). An array is named once: a batch takes no
# more memory than its bytes account for.

import json
import math
import sys
from dataclasses import asdict, fields, is_dataclass
from enum import Enum

import numpy as np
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
from panoengine.decentralized.wire_format import check_format

_RECORDS = {
    cls.__name__: cls
    for cls in (
        RolloutGroup,
        Rollout,
        RolloutTurn,
        RolloutTurnID,
        PromptImage,
        PlaceholderRange,
        m.Metric,
    )
}
_METRIC_VALUES = {
    cls.__name__: cls
    for cls in (m.Mean, m.Max, m.Min, m.Sum, m.Std, m.SummaryStats, m.NoReduce)
}
_DTYPES = frozenset(("|b1", "|u1", "<i2", "<i4", "<i8", "<f2", "<f4", "<f8"))


def encode(groups: list) -> bytes:
    """The payload for ``groups``. Raises TypeError for a value it cannot carry."""
    writer = _Writer()
    try:
        tree = writer.node(groups)
        lines = [json.dumps(x, separators=(",", ":")) for x in (writer.messages, tree)]
    except RecursionError:
        raise TypeError(
            "a rollout's messages or logs nest deeper than Python's limit of "
            f"{sys.getrecursionlimit()} levels allows"
        ) from None
    arrays = writer.arrays
    head = {"format": ROLLOUT_FORMAT, "arrays": [[a.dtype.str, a.shape] for a in arrays]}
    text = "".join(f"{line}\n" for line in (json.dumps(head), *lines))
    return b"".join([text.encode(), *(a.data for a in arrays)])


class _Writer:
    """Turns values into JSON nodes, collecting the arrays and messages they name."""

    def __init__(self) -> None:
        self.arrays: list[np.ndarray] = []
        self.messages: list[dict] = []
        # id -> (index in messages, the message: kept, so that its id stays its own).
        self._written: dict[int, tuple[int, object]] = {}
        self._in_message = False

    def node(self, value):
        cls = type(value)
        if value is None or cls in (str, int, float, bool):
            return value
        if cls is list:
            return [self.node(v) for v in value]
        if isinstance(value, np.ndarray):
            if value.dtype.str not in _DTYPES:
                raise TypeError(f"a rollout cannot carry an array of {value.dtype}")
            self.arrays.append(np.asarray(value, order="C"))
            return {"array": len(self.arrays) - 1}
        if isinstance(value, bytes):
            self.arrays.append(np.frombuffer(value, np.uint8))
            return {"bytes": len(self.arrays) - 1}
        if isinstance(value, tuple):
            return {"tuple": [self.node(v) for v in value]}
        if isinstance(value, dict):
            return self._message(value)
        if cls is RolloutStatus:
            return {"RolloutStatus": value.value}
        if _RECORDS.get(cls.__name__) is cls:
            return {cls.__name__: [[f.name, self.node(getattr(value, f.name))]
                                   for f in fields(value)]}
        if _METRIC_VALUES.get(cls.__name__) is cls:
            return {cls.__name__: [[k, float(v)] for k, v in vars(value).items()]}
        # A message or a log can hold any other enum or dataclass (a tool's result): it
        # travels as the plain values the trainer's rollout recorder writes for it.
        if isinstance(value, Enum):
            return self.node(value.value)
        if is_dataclass(value) and not isinstance(value, (type, *_RECORDS.values())):
            return self.node(asdict(value))
        if isinstance(value, np.generic):
            return self.node(value.item())
        raise TypeError(
            f"a rollout cannot carry a {cls.__module__}.{cls.__qualname__}; keep its "
            "messages and logs to text, numbers, lists and dicts"
        )

    def _message(self, value: dict) -> dict:
        """The name of an outermost dict, written on its first use; a dict inside one is
        written in place."""
        if self._in_message:
            return {"dict": [[self.node(k), self.node(v)] for k, v in value.items()]}
        if id(value) not in self._written:
            self._in_message = True
            node = {"dict": [[self.node(k), self.node(v)] for k, v in value.items()]}
            self._in_message = False
            self._written[id(value)] = len(self.messages), value
            self.messages.append(node)
        return {"message": self._written[id(value)][0]}


def decode(payload: bytes) -> list:
    """The groups in ``payload``. Raises WireFormatError when it names another
    format, and ValueError, TypeError, KeyError or IndexError when its content is not
    valid."""
    check_format(payload, ROLLOUT_FORMAT)
    head_end = payload.index(b"\n")
    messages_end = payload.index(b"\n", head_end + 1)
    tree_end = payload.index(b"\n", messages_end + 1)
    arrays: dict[int, np.ndarray] = dict(
        enumerate(
            _arrays(json.loads(payload[:head_end])["arrays"], memoryview(payload)[tree_end + 1:])
        )
    )
    messages: list = []  # filled before the batch is read: a message names no other

    def build(node: dict):
        ((name, body),) = node.items()
        if name == "array":
            return arrays.pop(body)
        if name == "bytes":
            return arrays.pop(body).tobytes()
        if name == "message":
            return messages[body]
        if name == "tuple":
            return tuple(body)
        if name == "dict":
            return dict(body)
        if name == "RolloutStatus":
            return RolloutStatus(body)
        if name in _RECORDS:
            return _RECORDS[name](**dict(body))
        value = _METRIC_VALUES[name](0.0)
        state = {k: float(v) for k, v in body}
        if state.keys() != vars(value).keys():
            raise ValueError(f"{name} with fields {sorted(state)}")
        vars(value).update(state)
        return value

    messages = json.loads(payload[head_end + 1 : messages_end], object_hook=build)
    groups = json.loads(payload[messages_end + 1 : tree_end], object_hook=build)
    if not isinstance(groups, list):
        raise ValueError("a rollout batch is a list of groups")
    return groups


def _arrays(specs: list, body: memoryview) -> list[np.ndarray]:
    """The arrays ``specs`` lists, copied out of ``body`` (writable, and the payload can
    go), each checked against the bytes that are there before it is allocated."""
    arrays = []
    offset = 0
    for dtype, shape in specs:
        if dtype not in _DTYPES or not all(type(n) is int and n >= 0 for n in shape):
            raise ValueError(f"not an array a rollout can carry: {dtype!r} {shape}")
        nbytes = np.dtype(dtype).itemsize * math.prod(shape)
        if nbytes > len(body) - offset:
            raise ValueError(f"an array of {nbytes} bytes, {len(body) - offset} left")
        raw = np.frombuffer(body[offset : offset + nbytes], dtype)
        arrays.append(raw.reshape(shape).copy())
        offset += nbytes
    if offset != len(body):
        raise ValueError(f"{len(body) - offset} bytes after the last array")
    return arrays
