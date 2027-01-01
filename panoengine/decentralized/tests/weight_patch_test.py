# Copyright (c) Panocular AI.
#
# weight_patch: a patch turns one version of a state dict into the next bit for
# bit, in whichever position encoding is smaller, and the digest catches a
# single flipped bit.

import pytest
import torch

from panoengine.decentralized import weight_patch


def _clone(state):
    return {name: t.clone() for name, t in state.items()}


def _bitwise_equal(a, b):
    return a.keys() == b.keys() and all(
        a[n].dtype == b[n].dtype and a[n].shape == b[n].shape
        and torch.equal(weight_patch._bits(a[n]), weight_patch._bits(b[n]))
        for n in a
    )


def _rl_step(master, lr=2e-7):
    """A small Adam-like step on fp32 master weights."""
    for t in master.values():
        t.add_(torch.randn_like(t).sign() * lr)


def test_patches_carry_sparse_bf16_steps_bit_exact():
    """Most of an RL step's update rounds away in the bf16 cast: the patch holds
    the rest as int32 indices, is a small part of the weights, and applying it
    gives the new cast exactly."""
    torch.manual_seed(0)
    master = {"w": torch.randn(256, 512) * 0.02, "norm": torch.ones(512)}
    base = {n: t.to(torch.bfloat16) for n, t in master.items()}
    for _ in range(3):
        _rl_step(master)
        new = {n: t.to(torch.bfloat16) for n, t in master.items()}
        patch = weight_patch.diff(base, new)
        assert patch["w"][0].dtype == torch.int32
        assert "norm" not in patch  # 1.0 +- 6e-7 is still 1.0 in bf16
        assert weight_patch.nbytes(patch) < sum(t.nbytes for t in new.values()) / 4
        weight_patch.apply(base, patch)
        assert _bitwise_equal(base, new)
        assert weight_patch.digest(base) == weight_patch.digest(new)


def test_dense_changes_go_as_a_bitmap_and_odd_bits_survive():
    """Above one change in 32 values a bitmap is smaller than indices. NaN
    payloads, -0.0 against 0.0, fp32, ints, bools and 0-dim tensors all patch
    bit for bit."""
    torch.manual_seed(1)
    base = {
        "dense": torch.randn(1000).to(torch.bfloat16),
        "fp32": torch.randn(37),
        "zeros": torch.zeros(4),
        "nan": torch.full((3,), float("nan")),
        "ints": torch.arange(10, dtype=torch.int8),
        "mask": torch.zeros(9, dtype=torch.bool),
        "scalar": torch.tensor(1.5),
    }
    new = _clone(base)
    new["dense"][::4] += 1
    new["fp32"] *= 1.0001
    new["zeros"][1] = -0.0
    new["nan"].view(torch.int32)[0] += 1  # another NaN payload
    new["ints"][3] = -7
    new["mask"][8] = True
    new["scalar"].fill_(2.5)

    patch = weight_patch.diff(base, new)
    assert patch["dense"][0].dtype == torch.uint8 and patch["dense"][0].numel() == 125
    assert "zeros" in patch and "nan" in patch  # -0.0 and a new NaN payload are changes
    weight_patch.apply(base, patch)
    assert _bitwise_equal(base, new)


def test_a_bitmap_ignores_its_padding_bits():
    """A bitmap is padded to whole bytes: bits past the tensor's end change nothing."""
    state = {"a": torch.zeros(4)}
    weight_patch.apply(state, {"a": (torch.tensor([0b1000_1111], dtype=torch.uint8),
                                     torch.ones(1))})
    assert state["a"].tolist() == [1.0, 0.0, 0.0, 0.0]


def test_diff_needs_the_same_tensors():
    base = {"a": torch.zeros(4), "b": torch.zeros(2)}
    assert weight_patch.diff(base, {"a": torch.zeros(4)}) is None
    assert weight_patch.diff(base, {"a": torch.zeros(5), "b": torch.zeros(2)}) is None
    assert weight_patch.diff(base, {"a": torch.zeros(4, dtype=torch.bfloat16),
                                    "b": torch.zeros(2)}) is None
    assert weight_patch.diff(base, _clone(base)) == {}


@pytest.mark.parametrize("bad", [
    {"missing": (torch.tensor([0], dtype=torch.int32), torch.zeros(1))},
    {"a": (torch.tensor([0], dtype=torch.int32), torch.zeros(1, dtype=torch.bfloat16))},
    {"a": (torch.tensor([0, 1], dtype=torch.int32), torch.zeros(1))},
    {"a": (torch.zeros(2, dtype=torch.uint8), torch.zeros(1))},
    {"a": (torch.zeros(1, dtype=torch.float32), torch.zeros(1))},
])
def test_a_patch_that_does_not_fit_is_refused(bad):
    with pytest.raises(ValueError):
        weight_patch.apply({"a": torch.zeros(4)}, bad)


def test_a_position_past_the_end_is_refused():
    with pytest.raises(IndexError):
        weight_patch.apply({"a": torch.zeros(4)},
                           {"a": (torch.tensor([4], dtype=torch.int32), torch.zeros(1))})


def test_digest_sees_one_flipped_bit_and_not_dict_order():
    state = {"a": torch.randn(100).to(torch.bfloat16), "b": torch.randn(3)}
    same = {"b": state["b"].clone(), "a": state["a"].clone()}
    assert weight_patch.digest(state) == weight_patch.digest(same)
    same["a"].view(torch.int16)[50] ^= 1
    assert weight_patch.digest(state) != weight_patch.digest(same)
    renamed = {"a2": state["a"], "b": state["b"]}
    assert weight_patch.digest(state) != weight_patch.digest(renamed)
