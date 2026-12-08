"""Backport vLLM's fix #66274 ("Broadcast scalar block scales in Triton fused MoE",
vllm-project/vllm 6713d05d6) into an installed vLLM 0.34.0:

    python scripts/pf_patch_vllm.py        # with the venv's python

With block-FP8 MoE weights whose scale block spans the kernel's N tile (Qwen3-Coder FP8:
128 x 128 blocks), fused_moe_kernel loads the weight scale as a scalar and indexes it like
a vector. The Triton that ships with the torch nightlies (3.9) refuses that at compile
time ("too many indices for tensor of rank 0"), so such a model fails while vLLM starts.
vLLM 0.35.0 carries the fix: on a vLLM that already has it this does nothing, and on one
where the code moved it fails, so the build says when this file can go. Used by the
Makefile (install-rl), scripts/nix_dev_setup.sh and docker/engine.Dockerfile.
"""

import os
import sys
from importlib.metadata import distribution

FILE = "vllm/model_executor/layers/fused_moe/fused_moe.py"
LOAD = "                b_scale = tl.load(b_scale_ptrs + offs_ks * stride_bsk)\n"
OLD = LOAD + (
    "                if SWAP_AB:\n"
    "                    accumulator += tl.dot(b, a) * b_scale[:, None] * a_scale[None, :]\n"
    "                else:\n"
    "                    accumulator += tl.dot(a, b) * a_scale[:, None] * b_scale[None, :]\n"
)
NEW = LOAD + (
    "                if group_n >= BLOCK_SIZE_N and group_n % BLOCK_SIZE_N == 0:\n"
    "                    if SWAP_AB:\n"
    "                        accumulator += tl.dot(b, a) * b_scale * a_scale[None, :]\n"
    "                    else:\n"
    "                        accumulator += tl.dot(a, b) * a_scale[:, None] * b_scale\n"
    "                elif SWAP_AB:\n"
    "                    accumulator += tl.dot(b, a) * b_scale[:, None] * a_scale[None, :]\n"
    "                else:\n"
    "                    accumulator += tl.dot(a, b) * a_scale[:, None] * b_scale[None, :]\n"
)
FIXED = (
    "                        accumulator += tl.dot(a, b) * a_scale[:, None] * b_scale\n"
)


def main() -> int:
    dist = distribution("vllm")
    path = dist.locate_file(FILE)
    src = path.read_text() if path.is_file() else ""
    if FIXED in src:
        print(f"[pf_patch_vllm] vllm {dist.version} already has fix #66274")
        return 0
    if src.count(OLD) != 1:
        print(
            f"[pf_patch_vllm] vllm {dist.version}: {FILE} has neither the fix #66274 nor "
            "exactly one copy of the code it replaces; drop scripts/pf_patch_vllm.py if "
            "this vLLM is fixed",
            file=sys.stderr,
        )
        return 1
    # A new file, not a write into the old one: uv hardlinks installed files to its cache,
    # so writing in place would patch the cache and every venv installed from it.
    tmp = path.with_name(path.name + ".pf_patch")
    tmp.write_text(src.replace(OLD, NEW))
    os.replace(tmp, path)
    print(f"[pf_patch_vllm] vllm {dist.version}: applied fix #66274 to {FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
