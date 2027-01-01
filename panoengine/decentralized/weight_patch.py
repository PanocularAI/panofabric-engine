# Copyright (c) Panocular AI.
#
# Lossless patches between two versions of a state dict, for the relay
# (relay.py): the positions whose bits changed, and their new values. After the
# cast to bf16 most of an RL step's updates round away, so a patch is a small
# part of a full copy.
#
# Per tensor, the positions are kept whichever way is smaller:
#   - flat indices, int32 (int64 for a tensor of 2**31 values or more):
#     4 bytes per changed value;
#   - a bitmap, one bit per value (numpy packbits): numel / 8 bytes.
# Indices are smaller while fewer than 1 value in 32 changes, the usual case;
# the bitmap above that. Values are copied as raw bits, so NaN payloads and -0.0
# survive and the patched copy is bit-exact.

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

#: weight name -> (the positions that changed, their new values). Tensors that did
#: not change are left out.
Patch = dict[str, tuple[torch.Tensor, torch.Tensor]]

_INT_OF_SIZE = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def _bits(t: torch.Tensor) -> torch.Tensor:
    """``t`` flat, as integers of its own width, to compare and copy bit for bit."""
    return t.view(-1).view(_INT_OF_SIZE[t.element_size()])


def diff(base: dict[str, torch.Tensor], new: dict[str, torch.Tensor]) -> Patch | None:
    """What turns ``base`` into ``new``; None unless both hold the same names, shapes
    and dtypes."""
    if base.keys() != new.keys() or any(
        (base[n].shape, base[n].dtype) != (t.shape, t.dtype) for n, t in new.items()
    ):
        return None
    patch: Patch = {}
    for name, t in new.items():
        changed = _bits(t) != _bits(base[name])
        count = int(changed.sum())
        if not count:
            continue
        index_dtype = torch.int32 if t.numel() < 2**31 else torch.int64
        if count * index_dtype.itemsize <= (t.numel() + 7) // 8:
            where = changed.nonzero().squeeze(1).to(index_dtype)
        else:
            where = torch.from_numpy(np.packbits(changed.numpy()))
        patch[name] = (where, t.view(-1)[changed])
    return patch


def apply(state: dict[str, torch.Tensor], patch: Patch) -> None:
    """Write ``patch`` into ``state`` in place. Raises ValueError for a patch that does
    not fit ``state``; check the result with ``digest``."""
    for name, (where, values) in patch.items():
        t = state.get(name)
        if t is None or values.dtype != t.dtype or values.dim() != 1:
            raise ValueError(f"the patch for {name!r} does not fit the weights it patches")
        # numpy, on one thread: torch's many short parallel ops took 2.0 s on a
        # busy 48-core host for a Qwen3-0.6B patch, against 0.2 s this way.
        flat = _bits(t).numpy()
        if where.dtype == torch.uint8:
            if where.numel() != (flat.size + 7) // 8:
                raise ValueError(f"the patch's bitmap for {name!r} has the wrong length")
            # A mask, one byte per value, not 8-byte positions per change; count=
            # drops the padding bits of the last byte.
            index = np.unpackbits(where.numpy(), count=flat.size).view(bool)
            count = np.count_nonzero(index)
        elif where.dtype in (torch.int32, torch.int64) and where.dim() == 1:
            index = where.numpy()
            count = index.size
        else:
            raise ValueError(f"the patch's positions for {name!r} are {where.dtype}")
        if count != values.numel():
            raise ValueError(f"the patch for {name!r} has {count} positions "
                             f"and {values.numel()} values")
        flat[index] = _bits(values).numpy()


def nbytes(patch: Patch) -> int:
    return sum(where.nbytes + values.nbytes for where, values in patch.values())


def num_changed(patch: Patch) -> int:
    return sum(values.numel() for _, values in patch.values())


def digest(state: dict[str, torch.Tensor]) -> str:
    """sha256 over every tensor's name, dtype, shape and bytes: what a patched copy is
    checked against. Tensors are hashed on several threads (hashlib lets go of the
    interpreter lock), then their hashes in name order."""

    def one(name: str) -> str:
        t = state[name]
        h = hashlib.sha256(f"{name} {t.dtype} {list(t.shape)}\n".encode())
        h.update(t.contiguous().view(-1).view(torch.uint8).numpy())
        return h.hexdigest()

    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        return hashlib.sha256(" ".join(pool.map(one, sorted(state))).encode()).hexdigest()
