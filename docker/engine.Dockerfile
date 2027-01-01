# syntax=docker/dockerfile:1.7
#
# panofabric-engine image — bakes the training engine (torch nightly + torchtitan +
# torchft + the recipe registry) into a container so a fresh node skips `make all`:
# no apt, no rustup, no torchft compile, no 2.5 GB torch download. The control
# plane just references it via `--engine-image`; this repo OWNS and publishes it.
#
# It mirrors `make all`, but ONCE at build time, and — crucially — builds torchtitan and
# torchft from the SIBLING CLONES, so the image matches the exact fork SHAs you have
# checked out. The forks arrive as NAMED BUILD CONTEXTS (they are no longer submodules,
# so they are not inside this repo's build context); docker/build-engine-image.sh wires
# them up. To refresh: check the forks out where you want them and rebuild.

# The nvidia/cuda BASE stays on 13.0 while torch is built for CUDA_TAG (cu132): torch's
# wheels bring their own CUDA 13.2 runtime, and the base image's NVIDIA_REQUIRE_CUDA is
# what the container runtime checks against the host driver -- a 13.2 base would refuse
# r580 hosts, which run the 13.2 wheels fine (CUDA minor-version compatibility).
ARG CUDA_VERSION=13.0.3
ARG UBUNTU_VERSION=24.04
ARG PYTHON_VERSION=3.12

# uv, pinned. A floating tag is looked up again on every cache miss or fresh machine, and a
# new uv release then rebuilds every layer above it (the multi-GB vllm/RL layers) with none
# of our code changed.
FROM ghcr.io/astral-sh/uv:0.13.9 AS uv

# ---------------------------------------------------------------------------
# builder — toolchain (rust + protoc + python headers) to compile torchft; dropped
# from the runtime stage.
# ---------------------------------------------------------------------------
FROM nvidia/cuda:${CUDA_VERSION}-cudnn-devel-ubuntu${UBUNTU_VERSION} AS builder

ARG PYTHON_VERSION
ARG PROTOC_VERSION=32.0
ARG CUDA_TAG=cu132
ARG PYTORCH_BASE_URL=https://download.pytorch.org/whl/nightly

ENV DEBIAN_FRONTEND=noninteractive
ENV PATH=/root/.local/bin:/root/.cargo/bin:$PATH
ENV VIRTUAL_ENV=/opt/panoengine/.venv

# Build deps mirror Makefile `setup-env` (minus tailscale, a host concern): build-essential
# + pkg-config + libssl-dev for torchft's maturin build, python headers, git, unzip.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential pkg-config libssl-dev ca-certificates curl wget git unzip \
        python${PYTHON_VERSION} python${PYTHON_VERSION}-dev python${PYTHON_VERSION}-venv \
    && rm -rf /var/lib/apt/lists/*

# protoc (pinned, mirrors Makefile) — compiles torchft's protobufs.
RUN curl -fsSL -o /tmp/protoc.zip \
        "https://github.com/protocolbuffers/protobuf/releases/download/v${PROTOC_VERSION}/protoc-${PROTOC_VERSION}-linux-x86_64.zip" \
    && unzip -o /tmp/protoc.zip -d /usr/local \
    && rm /tmp/protoc.zip

# Rust toolchain (torchft maturin build) + uv.
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y \
    && curl -LsSf https://astral.sh/uv/install.sh | sh

# Venv built against the DISTRO python so it stays valid when copied into the runtime
# stage (same ubuntu base => identical /usr/bin/pythonX.Y at the symlink target).
RUN uv venv --python /usr/bin/python${PYTHON_VERSION} ${VIRTUAL_ENV}

# install-torchtt-ft (Makefile): torchtitan deps, then torchtitan + torchft from the
# sibling clones, bind-mounted from their named build contexts. `rw` because setuptools
# and maturin write build metadata into the source dir (it lands in a scratch overlay,
# never in the checkout). This is where torchft compiles from source — paid once.
# `transformers` is torchtitan's undeclared transformers_modeling_backend dep, which
# panoengine.train.pretrain.hf_transformers imports (see the Makefile for the long version).
# Qwen3.5's GatedDeltaNet kernels come from attn-gym[linear], a declared torchtitan dep.
# pyarrow>=26.0.1 lifts torchtitan's cap (kept for its CI's NumPy 1.x runs; we run NumPy 2):
# 26.0.1 fixes a critical vulnerability (CVE-2026-111497). The Makefile does the same.
# The opentelemetry-sdk cap keeps torchft importable (the Makefile says why).
# mlflow-skinny: torchtitan's MLflow logger, for a run that sends its metrics there.
#
# THIS repo's code is deliberately NOT in this venv: the venv becomes one ~6.6 GB layer,
# and anything in it that changes forces a rebuild and re-upload of all of it. panoengine
# is installed on top in each final stage instead (a <1 MB layer).
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,from=torchtitan,target=/src/torchtitan,rw \
    --mount=type=bind,from=torchft,target=/src/torchft,rw \
    uv pip install -r /src/torchtitan/requirements.txt \
    && uv pip install "pyarrow>=26.0.1" \
    && uv pip install /src/torchtitan \
    && uv pip install /src/torchft "opentelemetry-sdk<1.46" \
    && uv pip install transformers \
    && uv pip install mlflow-skinny "opentelemetry-sdk<1.46"

# install-torch LAST + --force-reinstall so the backend-matched torch NIGHTLY wins over
# whatever stable torch the engine install pulled in (cf. Makefile `install-torch`).
# TORCH_VERSION (e.g. 2.14.0.dev20260804) pins the exact nightly for reproducible
# rebuilds — and for derived images that must layer wheels matched to this exact
# torch build on top without reinstalling it. It has no default: the pin lives in the
# Makefile, and docker/build-engine-image.sh passes it. Installed by its wheel URL: the
# index stops listing a build a few weeks after publishing it, though the file stays
# (scripts/pf_nightly_wheel.sh).
ARG TORCH_VERSION
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=scripts/pf_nightly_wheel.sh,target=/tmp/pf_nightly_wheel.sh \
    set -eu; : "${TORCH_VERSION:?no TORCH_VERSION: build with docker/build-engine-image.sh, which passes the pin}"; \
    index="${PYTORCH_BASE_URL}/${CUDA_TAG}"; \
    torch_spec="torch @ $(sh /tmp/pf_nightly_wheel.sh "$index" torch "${TORCH_VERSION}" \
      "${VIRTUAL_ENV}/bin/python")"; \
    uv pip install --pre "$torch_spec" --index-url "$index" --force-reinstall

# ---------------------------------------------------------------------------
# runtime — slim: CUDA runtime libs + the baked dependencies, no toolchain. Shared base of
# `train` and `full`; it holds nothing from this repo, so engine edits leave it cached.
# ---------------------------------------------------------------------------
FROM nvidia/cuda:${CUDA_VERSION}-cudnn-runtime-ubuntu${UBUNTU_VERSION} AS runtime

ARG PYTHON_VERSION
ENV DEBIAN_FRONTEND=noninteractive
ENV VIRTUAL_ENV=/opt/panoengine/.venv
# venv first on PATH so python/torchrun/torchft_lighthouse resolve straight from it.
ENV PATH=/opt/panoengine/.venv/bin:$PATH

# Runtime deps. python${PYTHON_VERSION} must match the builder so the venv's interpreter
# symlink (-> /usr/bin/pythonX.Y) is valid; libgomp1/libssl3 satisfy torch; iproute2
# provides `ip` for the launcher's NCCL/Gloo socket-interface detection.
#
# build-essential + python-dev are NOT optional here: torchtitan uses FlexAttention /
# torch.compile, so Triton + Inductor JIT-compile C/CUDA helpers ON THE NODE at runtime
# (gcc + libc headers + <Python.h>). Because the venv targets the DISTRO python, the
# headers must come from python${PYTHON_VERSION}-dev (uv's standalone python would bundle
# its own — the distro python does not). libcuda.so.1 comes from the host driver at run.
#
# openssh-server + rsync are SkyPilot's k8s requirement: it runs every task over SSH into
# the pod and rsyncs the workdir. Its pod-init `apt install openssh-server rsync` depends
# on reaching apt mirrors on every launch (flaky); pre-baking them makes that a no-op and
# guarantees /etc/ssh/sshd_config exists (its absence kills the pod at "apt-ssh-setup").
#
# Installing openssh-server also writes the machine's SSH host keys. They are removed again: every
# container would otherwise have the same ones, readable by whoever can pull the image.
# `ssh-keygen -A` makes new ones before sshd starts.
#
# libibverbs1 + ibverbs-providers + librdmacm1t64 are what NCCL needs to use InfiniBand.
# torch's bundled NCCL dlopen()s libibverbs.so.1 at runtime and, when it is missing,
# falls back to TCP sockets WITHOUT an error -- so a multi-node island placed on an
# InfiniBand fabric (network_tier=best, /dev/infiniband passed into the
# container) still synced over Ethernet. ibverbs-providers carries libmlx5, the driver
# for the Mellanox NICs those fabrics use. The cudnn-runtime base ships none of them.
#
# numactl: torch's NUMA binding runs the CLI, and without it torch logs "numactl CLI
# is required for NUMA binding" and runs every rank unbound.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python${PYTHON_VERSION} python${PYTHON_VERSION}-dev build-essential \
        openssh-server rsync \
        libgomp1 libssl3 ca-certificates iproute2 numactl \
        libibverbs1 ibverbs-providers librdmacm1t64 \
    && rm -rf /var/lib/apt/lists/* /etc/ssh/ssh_host_*

# The dependency venv (torch + torchtitan + torchft); panoengine goes on top per stage.
COPY --from=builder /opt/panoengine /opt/panoengine
WORKDIR /opt/panoengine

# Fail the build early if the baked engine can't even import (catches a broken nightly /
# ABI mismatch before the image ships). `import torch` does not need a GPU.
RUN python -c "import torch, torchtitan, torchft; print('baked torch', torch.__version__)"

# And fail it if NCCL could not open InfiniBand: the fallback is silent at runtime, so
# the build is the only place a missing verbs library is loud.
RUN ldconfig -p | grep -q 'libibverbs.so.1' \
    && ls /usr/lib/*/libibverbs/libmlx5-rdmav*.so >/dev/null \
    && echo 'InfiniBand verbs + mlx5 provider present'

# rclone uploads and fetches training saves (checkpoint storage). Pinned and checked
# against the release's SHA256SUMS; unzipped with python, so the image needs no unzip.
# Keep in step with the Makefile's PF_RCLONE_VERSION / PF_RCLONE_SHA256. PF_-prefixed: an
# ARG is in RUN's environment, and rclone reads RCLONE_* variables as flags.
ARG PF_RCLONE_VERSION=1.76.1
ARG PF_RCLONE_SHA256=76e009a1d5d9325eeec3f9e0f6140c48f7b06a8cc66cec4d8ce8f1024ffa6c31
ADD --checksum=sha256:${PF_RCLONE_SHA256} \
    https://github.com/rclone/rclone/releases/download/v${PF_RCLONE_VERSION}/rclone-v${PF_RCLONE_VERSION}-linux-amd64.zip \
    /tmp/rclone.zip
RUN python -c "import shutil, sys, zipfile; shutil.copyfileobj(zipfile.ZipFile(sys.argv[1]).open(sys.argv[2]), open(sys.argv[3], 'wb'))" \
        /tmp/rclone.zip rclone-v${PF_RCLONE_VERSION}-linux-amd64/rclone /usr/local/bin/rclone \
    && chmod 0755 /usr/local/bin/rclone && rm /tmp/rclone.zip && rclone version

# ---------------------------------------------------------------------------
# train — runtime + this repo's code, the only thing that changes on an engine-only edit.
# uv is bind-mounted, not installed: the training image ships no installer.
# ---------------------------------------------------------------------------
FROM runtime AS train
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,from=uv,source=/uv,target=/usr/local/bin/uv \
    --mount=type=bind,source=.,target=/src,rw \
    uv pip install --python ${VIRTUAL_ENV}/bin/python --no-deps /src
COPY --chmod=755 run_train.sh /opt/panoengine/run_train.sh

# OCI labels: source -> THIS repo (so GHCR shows the engine's README, not the control
# plane's); the build script passes the resolved source SHAs. Keep these ARGs LAST in each
# final stage: a RUN after them would rebuild on every commit, since the SHA value changes.
ARG ENGINE_SHA=unknown
ARG TORCHTITAN_SHA=unknown
ARG TORCHFT_SHA=unknown
ARG CUDA_TAG=cu132
LABEL org.opencontainers.image.title="panofabric-engine (train)" \
      org.opencontainers.image.source="https://github.com/PanocularAI/panofabric-engine" \
      org.opencontainers.image.description="Training-only stage: torch nightly + torchtitan + torchft + panoengine. No vllm, no RL runtime, no serving plane — published as :<tag>-train." \
      ai.panocular.cuda="${CUDA_TAG}" \
      ai.panocular.ref.engine="${ENGINE_SHA}" \
      ai.panocular.ref.torchtitan="${TORCHTITAN_SHA}" \
      ai.panocular.ref.torchft="${TORCHFT_SHA}"


# =============================================================================
# STAGE 3 — the full node runtime: training + inference + the serving plane.
#
# Stop at `--target train` for the training-only image (no vLLM, ~6 GB smaller);
# a serving or RL island cannot run on that one.
# =============================================================================
FROM runtime AS full

ARG CUDA_TAG=cu132
ARG PYTORCH_BASE_URL=https://download.pytorch.org/whl/nightly

# The runtime stage ships no installer (uv lived only in the builder).
COPY --from=uv /uv /usr/local/bin/uv

# vLLM FIRST (the slow, rarely-changing, ~3 GB layer), the way the Makefile's install-rl
# does it (bump the pins THERE; the build script passes them in). torch and torchvision
# are the nightlies by wheel URL (scripts/pf_nightly_wheel.sh): the index stops listing a
# nightly a few weeks after publishing it, though the file stays. vLLM is the PyPI
# RELEASE torchtitan's RL generator targets; it pins an older torch but its kernels use
# only torch's stable ABI, so the override keeps our nightlies over its pins (and drops
# torchaudio/torchcodec, audio/video inputs only). unsafe-best-match lets uv consult the
# nightly index for torch's own deps while vllm's resolve from PyPI.
#
# NO --force-reinstall, and TORCH_VERSION must equal the train stage's own pin: torch is
# then already satisfied and this layer holds ONLY vllm+torchvision+deps. If they drift
# apart the override still forces the pinned torch -- correct, but the layer silently
# re-fattens by ~5 GB of duplicated torch stack.
#
# The opentelemetry-sdk cap keeps torchft importable (the Makefile says why); vLLM needs
# >=1.45.1, so it is a constraint here and on the RL layer, not an override. vLLM also
# brings tilelang, removed as torchtitan's RL CI does (attn-gym provides the
# linear-attention kernels).
ARG TORCH_VERSION
ARG TORCHVISION_VERSION
ARG VLLM_VERSION
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=scripts/pf_nightly_wheel.sh,target=/tmp/pf_nightly_wheel.sh \
    --mount=type=bind,source=scripts/pf_patch_vllm.py,target=/tmp/pf_patch_vllm.py \
    set -eu; : "${TORCH_VERSION:?no TORCH_VERSION: build with docker/build-engine-image.sh, which passes the pin}"; \
    py="${VIRTUAL_ENV}/bin/python"; index="${PYTORCH_BASE_URL}/${CUDA_TAG}"; \
    torch_spec="torch @ $(sh /tmp/pf_nightly_wheel.sh "$index" torch "${TORCH_VERSION}" "$py")"; \
    torchvision_spec="torchvision @ $(sh /tmp/pf_nightly_wheel.sh "$index" torchvision "${TORCHVISION_VERSION}" "$py" py3-none)"; \
    printf '%s\n' "$torch_spec" "$torchvision_spec" \
      'torchaudio; sys_platform == "never"' 'torchcodec; sys_platform == "never"' \
      > /tmp/rl-overrides.txt; \
    printf 'opentelemetry-sdk<1.46\n' > /tmp/rl-constraints.txt; \
    uv pip install --python "$py" "$torch_spec" "$torchvision_spec" "vllm==${VLLM_VERSION}" \
      --override /tmp/rl-overrides.txt --constraint /tmp/rl-constraints.txt \
      --extra-index-url "$index" --index-strategy unsafe-best-match \
    && uv pip uninstall --python "$py" tilelang \
    && "$py" /tmp/pf_patch_vllm.py

# The RL runtime, pinned in the Makefile (which says why each is installed the way it is):
#   - torchmonarch (the actor mesh) and verifiers (bring-your-own agent harnesses) from PyPI.
#   - torchstore --no-deps from a pinned SOURCE TARBALL (its PyPI release pins an old torch
#     and monarch; a git+https URL needs a `git` binary this runtime stage does not ship),
#     with its real deps pygtrie/portpicker by hand.
#   - nixl, the default backend of torchtitan's trainer -> generator weight transport;
#     --no-deps because `nixl` also requires the CUDA 12 build.
#   - flash-attn-3 / flash-attn-4: torchtitan's varlen attention (the RL trainer) needs
#     FA3 on Hopper and FA4 on Blackwell. FA3 is one CUDA 13 wheel on the stable ABI,
#     served by the nightly index.
#   - math-verify: the dapo_math example's rubric dep (torchtitan's setuptools config does
#     not package model.requirements, so it is baked here).
# Bump these together with TORCH_VERSION in the Makefile, and re-run an RL smoke.
ARG TORCHMONARCH_VERSION
ARG TORCHSTORE_SHA
ARG NIXL_VERSION
ARG FLASH_ATTN_3_VERSION
ARG FLASH_ATTN_4_VERSION
ARG MATH_VERIFY_VERSION
ARG VERIFIERS_VERSION
RUN --mount=type=cache,target=/root/.cache/uv \
    set -eu; py="${VIRTUAL_ENV}/bin/python"; index="${PYTORCH_BASE_URL}/${CUDA_TAG}"; \
    printf 'opentelemetry-sdk<1.46\n' > /tmp/rl-constraints.txt; \
    uv pip install --python "$py" \
      "torchmonarch==${TORCHMONARCH_VERSION}" \
      "math-verify==${MATH_VERIFY_VERSION}" \
      "verifiers==${VERIFIERS_VERSION}" \
      pygtrie portpicker opentelemetry-sdk opentelemetry-exporter-otlp-proto-http \
      --constraint /tmp/rl-constraints.txt \
    && uv pip install --python "$py" --no-deps \
      "torchstore @ https://github.com/meta-pytorch/torchstore/archive/${TORCHSTORE_SHA}.tar.gz" \
      "nixl==${NIXL_VERSION}" "nixl-cu13==${NIXL_VERSION}" \
    && uv pip install --python "$py" "flash-attn-3==${FLASH_ATTN_3_VERSION}" \
      "flash-attn-4[cu13]==${FLASH_ATTN_4_VERSION}" \
      --extra-index-url "$index" --index-strategy unsafe-best-match

# panoengine itself, plus the serving plane's declared deps (aiohttp/safetensors/hf-hub/
# numpy/transformers). They come free with vllm where versions matter, but the extra makes
# that explicit rather than accidental. torch/vllm stay undeclared by [serve] on purpose.
# Last of the installs, so an engine-only edit rebuilds only this small layer.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=.,target=/src,rw \
    uv pip install --python ${VIRTUAL_ENV}/bin/python "/src[serve]"
COPY --chmod=755 run_train.sh /opt/panoengine/run_train.sh

# Fail the build if anything can't import (no GPU needed): catches a vllm/torch mismatch
# and a torchft break from the torch bump before the image ships. The RL line is separate
# because it is the one that catches a torchmonarch built against a DIFFERENT torch — its
# rust bindings only resolve libtorch symbols at import, so a mismatched pin sails through
# installation and dies on the node.
RUN python -c "import torch, torchtitan, torchft, vllm, panoengine.serve; print('torch', torch.__version__)" \
 && python -c "import torchstore, renderers, nixl, flash_attn_interface, flash_attn.cute, math_verify; \
from monarch.actor import ProcMesh; from monarch.spmd import setup_torch_elastic_env_async; \
import panoengine.train.rl.train, panoengine.train.rl.harness; print('rl stack ok')"

ARG ENGINE_SHA=unknown
ARG TORCHTITAN_SHA=unknown
ARG TORCHFT_SHA=unknown
LABEL org.opencontainers.image.title="panofabric-engine" \
      org.opencontainers.image.source="https://github.com/PanocularAI/panofabric-engine" \
      org.opencontainers.image.description="GPU-node runtime: baked training engine (torch nightly + torchtitan + torchft + panoengine) + vllm + the RL runtime + the serving plane." \
      ai.panocular.cuda="${CUDA_TAG}" \
      ai.panocular.ref.engine="${ENGINE_SHA}" \
      ai.panocular.ref.torchtitan="${TORCHTITAN_SHA}" \
      ai.panocular.ref.torchft="${TORCHFT_SHA}"
