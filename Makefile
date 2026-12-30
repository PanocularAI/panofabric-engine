# Makefile for installing the panofabric-engine project.
# Usage:
#   make all         # full bootstrap: toolchain, project, torch, the forks
#   make dev-forks   # engine hackers: sibling fork clones, installed editable


# ------------------------------------------------- the forks (no submodules)
# torchtitan/torchft live as SIBLINGS of this repo, cloned on demand. Submodules
# are gone from the public repo: `git clone --recursive` plus a Rust build is
# where a newcomer bounces. Keep these refs in sync with pyproject.toml's
# [train] extra — they are the same pins.
FORKS_DIR      ?= ..
TORCHTITAN_DIR ?= $(FORKS_DIR)/torchtitan
TORCHFT_DIR    ?= $(FORKS_DIR)/torchft
TORCHTITAN_URL ?= https://github.com/PanocularAI/torchtitan.git
TORCHFT_URL    ?= https://github.com/PanocularAI/torchft.git
TORCHTITAN_REF ?= b8927b0d2145714d529bcf418d9969bce570d218
TORCHFT_REF    ?= 716bff9584a9e0613dd07f1837a63a9f2e3583b4

# The torch nightly of every env, so that two nodes set up weeks apart run the same one.
# docker/build-engine-image.sh and scripts/nix_dev_setup.sh read it from here too. The RL
# pins below were resolved with it: bump them together. Installed by its wheel URL: the
# nightly index stops listing a build a few weeks after publishing it, though the file
# stays (scripts/pf_nightly_wheel.sh). `:=`, not `?=`: a TORCH_VERSION that happens to be set
# on one machine must not change it. `make <target> TORCH_VERSION=...` does.
TORCH_VERSION := 2.17.0.dev20261207
# The last nightly PyTorch published for ROCm 7.2.
ROCM_TORCH_VERSION := 2.15.0.dev20260827
PYTORCH_BASE_URL ?= https://download.pytorch.org/whl/nightly
# Shell, for a recipe that has $$backend (scripts/pf_backend.sh): its pin, as $$torch.
SET_TORCH = case "$$backend" in \
	cu132|cpu) torch="$(TORCH_VERSION)" ;; \
	rocm7.2) torch="$(ROCM_TORCH_VERSION)" ;; \
	*) echo "[make] unknown backend $$backend" >&2; exit 1 ;; esac
# Python, for the finished env: stops unless torch is still $$torch. A package installed after
# it that needs a release (torch>=2.17) makes uv replace the nightly, without an error.
CHECK_TORCH = import sys, torch; torch.__version__.split('+')[0] == '$$torch' or \
	sys.exit('torch ' + torch.__version__ + ' is installed, not the pinned $$torch: a package installed after it replaced it')

PROTOC_VERSION ?= 32.0
PROTOC_ZIP ?= protoc-$(PROTOC_VERSION)-linux-x86_64.zip
PROTOC_URL ?= https://github.com/protocolbuffers/protobuf/releases/download/v$(PROTOC_VERSION)/$(PROTOC_ZIP)
# rclone uploads and fetches training saves (checkpoint storage): a pinned static binary,
# checked against the release's SHA256SUMS, installed into the venv's bin/ so every node
# running this env has it on PATH. Keep in step with docker/engine.Dockerfile. PF_-prefixed:
# rclone reads any RCLONE_* environment variable as a flag (RCLONE_VERSION is --version).
PF_RCLONE_VERSION ?= 1.76.1
PF_RCLONE_SHA256 ?= 76e009a1d5d9325eeec3f9e0f6140c48f7b06a8cc66cec4d8ce8f1024ffa6c31
PF_RCLONE_URL ?= https://github.com/rclone/rclone/releases/download/v$(PF_RCLONE_VERSION)/rclone-v$(PF_RCLONE_VERSION)-linux-amd64.zip
LOCAL_BIN ?= $(HOME)/.local/bin
EXPORT_LINE ?= export PATH=$$PATH:$(LOCAL_BIN)

UV ?= $(LOCAL_BIN)/uv
UV_PIP_CMD ?= $(UV) pip install
# torchft's Rust extension builds via pyo3 (caps at CPython 3.13); pin the built venv so a
# newer default python can't break the maturin build. Matches panofabric's env cache.
PYTHON_VERSION ?= 3.13
# The venv the install targets build into. Default ./.venv (uv's default, so `make all` is
# unchanged); `build-into` overrides it with an out-of-tree staging venv for the env cache.
VENV ?= .venv

.PHONY: all setup-env sync-project install-torch install-torchtt-ft install-rclone forks dev-forks build-into ensure gc-env-cache show-backend clean-protoc-zip

all: setup-env sync-project install-torch install-torchtt-ft install-rclone
	@if [ "$${PF_RL:-0}" = "1" ]; then $(MAKE) install-rl; \
	else echo "[all] PF_RL!=1; skipping the RL runtime"; fi
	@backend=$$(sh scripts/pf_backend.sh); $(SET_TORCH); $(VENV)/bin/python -c "$(CHECK_TORCH)"

# $HOME/.cargo/bin is on PATH so the torchft maturin build finds cargo/rustc after a
# user-local rustup install (this was missing before — a latent no-root bug).
export PATH := $(HOME)/.local/bin:$(HOME)/.cargo/bin:$(PATH)

# No-root-friendly: `make all` is ONLY the native-node bootstrap (the container path is
# docker/engine.Dockerfile, which mirrors this at build time). So it must work on a
# no-root Slurm node too: apt + tailscale are gated on passwordless sudo (cloud VMs keep
# the old behavior), and protoc/rust/uv all install user-local under $HOME.
setup-env:
	@echo "Setting up environment..."
	@mkdir -p $(HOME)/.local/bin
	@if command -v sudo >/dev/null 2>&1 && sudo -n true >/dev/null 2>&1; then \
		echo "[setup-env] sudo available -> installing build deps via apt"; \
		sudo apt-get update -y; \
		sudo apt-get install -y unzip curl ca-certificates gnupg wget build-essential pkg-config libssl-dev; \
	else \
		echo "[setup-env] no passwordless sudo (HPC node) -> skipping apt; assuming a toolchain is present"; \
		command -v cc >/dev/null 2>&1 || echo "[setup-env] WARNING: no C compiler on PATH. On HPC run e.g. 'module load gcc' before 'make all'."; \
		command -v unzip >/dev/null 2>&1 || echo "[setup-env] WARNING: 'unzip' not found (needed for protoc). 'module load' it if the build fails."; \
	fi
	# protoc -> $HOME/.local (needed by the torchft build); no root.
	@if ! command -v protoc >/dev/null 2>&1; then \
		wget -q -O $(PROTOC_ZIP) "$(PROTOC_URL)" && unzip -o $(PROTOC_ZIP) -d $(HOME)/.local && rm -f $(PROTOC_ZIP); \
	fi
	@if ! grep -qx '$(EXPORT_LINE)' $(HOME)/.bashrc 2>/dev/null; then echo '$(EXPORT_LINE)' >> $(HOME)/.bashrc; fi
	# Tailscale is a host/overlay concern (docker/engine.Dockerfile drops it too): only
	# with sudo, and never fail the build on it.
	@if command -v sudo >/dev/null 2>&1 && sudo -n true >/dev/null 2>&1; then \
		( curl -fsSL https://pkgs.tailscale.com/stable/ubuntu/noble.noarmor.gpg | sudo tee /usr/share/keyrings/tailscale-archive-keyring.gpg >/dev/null && \
		  curl -fsSL https://pkgs.tailscale.com/stable/ubuntu/noble.tailscale-keyring.list | sudo tee /etc/apt/sources.list.d/tailscale.list >/dev/null && \
		  sudo apt-get update -y && sudo apt-get install -y tailscale ) || echo "[setup-env] tailscale install skipped (non-fatal)"; \
	fi
	# Rust (user-local rustup) for the torchft maturin build. Gate on `rustup`, not
	# `cargo`: a shared node often has a rustup/cargo SHIM on PATH with NO default
	# toolchain, so `command -v cargo` passes but the build fails with "no default is
	# configured". Install rustup if absent, then set a default toolchain explicitly
	# (idempotent — a no-op when one is already set).
	@command -v rustup >/dev/null 2>&1 || curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path --default-toolchain stable
	@rustup default stable
	# uv (user-local) for installs.
	@[ -x $(LOCAL_BIN)/uv ] || command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh

# Unzipped with the venv's own python, so HPC nodes without `unzip` work.
install-rclone:
	curl -fsSL -o $(VENV)/rclone.zip "$(PF_RCLONE_URL)"
	echo "$(PF_RCLONE_SHA256)  $(VENV)/rclone.zip" | sha256sum -c -
	$(VENV)/bin/python -c "import shutil, sys, zipfile; shutil.copyfileobj(zipfile.ZipFile(sys.argv[1]).open(sys.argv[2]), open(sys.argv[3], 'wb'))" \
	  $(VENV)/rclone.zip rclone-v$(PF_RCLONE_VERSION)-linux-amd64/rclone $(VENV)/bin/rclone
	chmod 0755 $(VENV)/bin/rclone
	rm -f $(VENV)/rclone.zip
	$(VENV)/bin/rclone version | head -1

# Resolve + install the project (panofabric-engine; its engine deps are the [train]
# extra's sha-pinned forks) into the in-tree .venv. Split out of setup-env so
# `build-into` (env cache) can reuse the toolchain from setup-env WITHOUT this
# project sync, building into an out-of-tree venv instead.
sync-project:
	$(UV) sync

# Backend detection extracted to scripts/pf_backend.sh — the SINGLE source of truth shared
# with the env-cache fingerprint (scripts/pf_env_fp.sh), so the cache KEY and the actual
# torch INSTALL can never drift. `export VIRTUAL_ENV` (target-scoped, propagated to sub-makes
# via the command-line VENV) targets `make all`'s ./.venv or build-into's staging venv.
install-torch: export VIRTUAL_ENV := $(abspath $(VENV))
install-torch:
	@backend=$$(sh scripts/pf_backend.sh); $(SET_TORCH); \
	index_url="$(PYTORCH_BASE_URL)/$$backend"; \
	wheel=$$(sh scripts/pf_nightly_wheel.sh "$$index_url" torch "$$torch" \
		"$$VIRTUAL_ENV/bin/python") || exit 1; \
	echo "[make install-torch] torch $$torch for $$backend: $$wheel"; \
	$(UV_PIP_CMD) --pre "torch @ $$wheel" --index-url "$$index_url" --force-reinstall || { rc=$$?; \
		[ $$rc -eq 127 ] || echo "[make install-torch] could not install torch $$torch for" \
			"$$backend, and no other version in its place. The error is above: HTTP 403 usually means" \
			"that PyTorch no longer serves this build, so update panofabric-engine." >&2; \
		exit $$rc; }
# A failed install must fail the recipe. Its last command used to be `set +x`, which MASKED a
# failed torch install and the build marched on. The next target then resolved
# torchdata's `torch` dep off PyPI and installed a STABLE CUDA torch over the backend-
# matched one — a silently wrong env, published under a valid-looking cache fingerprint.
# Seen live on an MI300X node whose home quota ran out mid-download (2026-08-31).

# Clone the forks as siblings if they are ABSENT (at the pinned ref). An existing
# clone (a .git dir, or a .git file in a worktree) is left exactly as it is — never
# checked out to the pin, because it is the engine hacker's working tree and a detached
# HEAD would strand their branch.
forks:
	@set -e; \
	for spec in "$(TORCHTITAN_DIR)|$(TORCHTITAN_URL)|$(TORCHTITAN_REF)" \
	            "$(TORCHFT_DIR)|$(TORCHFT_URL)|$(TORCHFT_REF)"; do \
	  dir=$${spec%%|*}; rest=$${spec#*|}; url=$${rest%%|*}; ref=$${rest##*|}; \
	  if [ -e "$$dir/.git" ]; then \
	    echo "[forks] $$dir exists at $$(git -C "$$dir" rev-parse --short HEAD) (left untouched)"; \
	  else \
	    echo "[forks] cloning $$url -> $$dir @ $$ref"; \
	    git clone --quiet "$$url" "$$dir"; \
	    git -C "$$dir" checkout --quiet "$$ref"; \
	  fi; \
	done

# Engine hackers: the forks installed EDITABLE, so a change in ../torchtitan is
# live without a reinstall. This is what replaced `git submodule update --init`.
dev-forks: forks
	$(UV_PIP_CMD) -e $(TORCHTITAN_DIR) -e $(TORCHFT_DIR) "opentelemetry-sdk<1.46"

install-torchtt-ft: export VIRTUAL_ENV := $(abspath $(VENV))
install-torchtt-ft: forks
	$(UV_PIP_CMD) -r $(TORCHTITAN_DIR)/requirements.txt
	# torchtitan's requirements cap pyarrow below 26, for its CI's NumPy 1.x runs; we run
	# NumPy 2, and 26.0.1 fixes a critical vulnerability (CVE-2026-111497).
	$(UV_PIP_CMD) "pyarrow>=26.0.1"
	$(UV_PIP_CMD) $(TORCHTITAN_DIR)
	# The cap: torchft.otel imports LoggingHandler from opentelemetry.sdk._logs, which
	# opentelemetry-sdk 1.46 removed, and torchft declares only >=1.39. Drop it once
	# the fork stops importing it.
	$(UV_PIP_CMD) $(TORCHFT_DIR) "opentelemetry-sdk<1.46"
	# transformers: required by panoengine.train.pretrain.hf_transformers (the
	# HF-architecture backend glue) — torchtitan's transformers_modeling_backend
	# imports it but declares it in neither its pyproject nor requirements.txt, so
	# that recipe fails to import on a node without this line. Unpinned deliberately
	# (the backend's own 4.57 pin predates the 5.x we run locally, matched to vLLM).
	# (Qwen3.5's GatedDeltaNet kernels now come from attn-gym, a declared torchtitan
	# dependency, so flash-linear-attention is no longer installed here.)
	$(UV_PIP_CMD) transformers
	# torchtitan's MLflow logger, for a run that sends its metrics to MLflow (the
	# engine turns it on from the env, panoengine/train/cli.py); torchtitan leaves
	# it optional. The cap again, so its opentelemetry-sdk need can't lift torchft's.
	$(UV_PIP_CMD) mlflow-skinny "opentelemetry-sdk<1.46"

# ------------------------------------------------- RL runtime (PF_RL=1)
# The decentralized-RL engine needs a stack the training-only env does NOT: vLLM (the
# generator), torchmonarch (the actor mesh), torchstore, nixl, and flash-attn-3.
# These were previously installed ONLY in the panofabric engine IMAGE, so an image-less
# bootstrap (a Slurm site without Pyxis/enroot) produced a venv that dies with
# "ModuleNotFoundError: No module named 'monarch'" the moment an RL island starts.
#
# Pins are the image's (docker/engine.Dockerfile reads them from here via
# docker/build-engine-image.sh) -- they move together. They mirror torchtitan's own
# scripts/install_rl_env.sh at the pinned ref:
#   - TORCH_VERSION / RL_TORCHVISION_VERSION: the torch and torchvision nightlies, by wheel
#     URL (scripts/pf_nightly_wheel.sh): the nightly index stops listing a build a few
#     weeks after publishing it, though the file stays.
#   - vLLM is the PyPI RELEASE torchtitan's RL generator targets. It pins an older torch,
#     but its kernels use only torch's stable ABI, so it loads on the nightly; the
#     override keeps our torch and torchvision over its pins and drops torchaudio and
#     torchcodec (audio/video inputs only). It also brings tilelang, removed again as
#     upstream's RL CI does (attn-gym provides the linear-attention kernels).
#   - torchstore's PyPI release pins an old torch and monarch, so it is installed
#     --no-deps from a pinned source tarball; its real deps (pygtrie, portpicker) by hand.
#   - nixl is the default backend of torchtitan's model-state-dict transport (trainer ->
#     generator weight pushes); --no-deps because `nixl` also requires the CUDA 12 build.
#   - torchtitan's varlen attention (the RL trainer) needs flash-attn-3 on Hopper (SM90)
#     and flash-attn-4 on Blackwell (SM100+), and raises without it; older GPUs use
#     torch's built-in kernels. FA3 is one CUDA 13 wheel on the stable ABI, served by the
#     nightly index; FA4 is a PyPI pre-release, as torchtitan's RL install takes it.
#   - math-verify is the dapo_math example rubric's dep; cheap and pure-python, so it
#     rides here rather than needing model.requirements (whose file is not packaged).
#   - verifiers runs bring-your-own agent harnesses (panoengine.train.rl.harness, on
#     torchtitan's verifiers bridge, which targets 0.4.1).
#   - opentelemetry-sdk stays below 1.46 for torchft (install-torchtt-ft says why); vLLM
#     needs >=1.45.1, so the cap is a constraint on every RL install, not an override.
# Resolved together with TORCH_VERSION (above) 2026-12-08 from the pytorch cu132 nightly index.
RL_TORCHVISION_VERSION ?= 0.30.0.dev20261207
RL_VLLM_VERSION ?= 0.34.0
RL_TORCHMONARCH_VERSION ?= 0.8.1
RL_TORCHSTORE_SHA ?= 2820319a08c481d094b055a0cbddd6e8f373af5d
RL_NIXL_VERSION ?= 1.5.0
RL_FLASH_ATTN_3_VERSION ?= 3.0.1
RL_FLASH_ATTN_4_VERSION ?= 4.0.0b42
RL_MATH_VERIFY_VERSION ?= 0.9.0
RL_VERIFIERS_VERSION ?= 0.4.1

install-rl: export VIRTUAL_ENV := $(abspath $(VENV))
install-rl:
	@set -e; \
	backend=$$(sh scripts/pf_backend.sh); \
	case "$$backend" in \
		cu132) : ;; \
		*) echo "[make install-rl] RL runtime is CUDA-only; backend=$$backend" >&2; exit 1;; \
	esac; \
	index_url="$(PYTORCH_BASE_URL)/$$backend"; \
	py="$$VIRTUAL_ENV/bin/python"; \
	torch_url=$$(sh scripts/pf_nightly_wheel.sh "$$index_url" torch $(TORCH_VERSION) "$$py"); \
	torchvision_url=$$(sh scripts/pf_nightly_wheel.sh "$$index_url" torchvision \
	  $(RL_TORCHVISION_VERSION) "$$py" py3-none); \
	printf '%s\n' "torch @ $$torch_url" "torchvision @ $$torchvision_url" \
	  'torchaudio; sys_platform == "never"' 'torchcodec; sys_platform == "never"' \
	  > "$$VIRTUAL_ENV/rl-overrides.txt"; \
	printf 'opentelemetry-sdk<1.46\n' > "$$VIRTUAL_ENV/rl-constraints.txt"; \
	echo "[make install-rl] vllm $(RL_VLLM_VERSION) over torch+torchvision from $$index_url"; \
	set -x; \
	$(UV_PIP_CMD) "torchvision @ $$torchvision_url" "vllm==$(RL_VLLM_VERSION)" \
	  --override "$$VIRTUAL_ENV/rl-overrides.txt" --constraint "$$VIRTUAL_ENV/rl-constraints.txt" \
	  --extra-index-url "$$index_url" --index-strategy unsafe-best-match; \
	"$$py" scripts/pf_patch_vllm.py; \
	$(UV_PIP_CMD) "torchmonarch==$(RL_TORCHMONARCH_VERSION)" pygtrie portpicker \
	  opentelemetry-sdk opentelemetry-exporter-otlp-proto-http \
	  "math-verify==$(RL_MATH_VERIFY_VERSION)" "verifiers==$(RL_VERIFIERS_VERSION)" \
	  --constraint "$$VIRTUAL_ENV/rl-constraints.txt"; \
	$(UV_PIP_CMD) --no-deps \
	  "torchstore @ https://github.com/meta-pytorch/torchstore/archive/$(RL_TORCHSTORE_SHA).tar.gz" \
	  "nixl==$(RL_NIXL_VERSION)" "nixl-cu13==$(RL_NIXL_VERSION)"; \
	$(UV_PIP_CMD) "flash-attn-3==$(RL_FLASH_ATTN_3_VERSION)" \
	  "flash-attn-4[cu13]==$(RL_FLASH_ATTN_4_VERSION)" \
	  --extra-index-url "$$index_url" --index-strategy unsafe-best-match; \
	$(UV) pip uninstall tilelang; \
	set +x; \
	echo "[make install-rl] done"

# ------------------------------------------------- persistent env (`make ensure`)

# build-into: `all` built into a relocatable, SELF-CONTAINED, out-of-tree $(VENV) so the
# cached venv survives the builder's teardown. Non-editable (an -e install records an
# absolute finder into the builder's workdir, rm -rf'd at teardown -> dangling in every
# consumer). `--no-deps .` skips the redundant git engine pull (panofabric-engine's only
# deps are torchtitan/torchft, installed locally from the sibling clones next).
build-into: export VIRTUAL_ENV := $(abspath $(VENV))
# Copy, not uv's default hardlinks from its cache: the cache is ONE shared dir
# (~/.cache/uv), so every cached env shared each file's inode with it and with every
# other env (link counts of 6-8 seen live). On BeeGFS, opening such files while
# concurrent builds added links to them failed with ENOENT on files that exist --
# killing generator islands at import (transformers, torch, sympy files). Copies cost
# ~7 GB of real disk per cached env, once per fingerprint.
build-into: export UV_LINK_MODE := copy
# The shared interpreter (ensure's UV_PYTHON_INSTALL_DIR) is installed ONCE, under a
# mkdir lock: uv's own lock is flock(), which BeeGFS keeps per node. On a fresh cache,
# gpu08 and gpu09 both installed CPython 3.13.16 at once and one swapped the files out
# from under the other's builds. The venv then may not download one of its own.
build-into: setup-env
	@if [ -n "$${UV_PYTHON_INSTALL_DIR:-}" ]; then \
	  lock="$$UV_PYTHON_INSTALL_DIR.lock"; \
	  until mkdir "$$lock" 2>/dev/null; do \
	    if [ -n "$$(find "$$lock" -maxdepth 0 -mmin +15 2>/dev/null)" ]; then \
	      echo "[build-into] clearing a stale Python-install lock"; rmdir "$$lock" 2>/dev/null; \
	    else sleep 5; fi; \
	  done; \
	  "$(UV)" python install $(PYTHON_VERSION); rc=$$?; rmdir "$$lock"; exit $$rc; \
	fi
	env $${UV_PYTHON_INSTALL_DIR:+UV_PYTHON_DOWNLOADS=never} \
	  $(UV) venv $(VENV) --relocatable --python $(PYTHON_VERSION)
	$(UV_PIP_CMD) --no-deps .
	$(MAKE) install-torch VENV=$(VENV)
	$(MAKE) install-torchtt-ft VENV=$(VENV)
	$(MAKE) install-rclone VENV=$(VENV)
	@# if/else, NOT `[ ... ] && install-rl || echo skipping`: that form ran the echo when
	@# install-rl FAILED, so a half-built env passed as "PF_RL!=1" and was PUBLISHED --
	@# and won the publish race over three complete builds (run 8911e6f16bb2).
	@if [ "$${PF_RL:-0}" = "1" ]; then $(MAKE) install-rl VENV=$(VENV); \
	else echo "[build-into] PF_RL!=1; skipping the RL runtime"; fi

ensure:
	@set -eu; \
	[ "$${PF_ENV_CACHE:-1}" != "0" ] || { echo "[ensure] PF_ENV_CACHE=0; per-run make all"; exec $(MAKE) all; }; \
	root="$${PF_ENV_CACHE_DIR:-}"; \
	if [ -z "$$root" ]; then case "$$HOME" in \
	  */.sky_clusters/*) root="$${HOME%/.sky_clusters/*}/.panofabric-cache";; \
	  *)                 root="$$HOME/.cache/panofabric-env";; esac; fi; \
	mkdir -p "$$root"; \
	fstype=$$(stat -f -c %T "$$root" 2>/dev/null || echo unknown); \
	case " $${PF_ENV_SHARED_FS:-nfs nfs4 lustre gpfs beegfs fhgfs panfs cephfs} " in *" $$fstype "*) : ;; \
	  *) case "$$HOME" in */.sky_clusters/*|/root*) \
	       echo "[ensure] $$root not shared ($$fstype); per-run make all"; exec $(MAKE) all;; \
	     esac;; esac; \
	export UV_PYTHON_INSTALL_DIR="$$root/uv-python"; \
	export UV_CACHE_DIR="$$root/uv-cache/$$(hostname)"; \
	backend=$$(sh scripts/pf_backend.sh); $(SET_TORCH); \
	verify='import torch,torchtitan,torchft'; \
	case "$${PF_RL:-0}" in 1) verify="$$verify,vllm,torchstore";; esac; \
	verify="$$verify; $(CHECK_TORCH)"; \
	src=$$(PF_FORK_PINS="torchtitan=$(TORCHTITAN_REF) torchft=$(TORCHFT_REF)" \
	  sh scripts/pf_env_fp.sh --source); \
	[ -n "$$src" ] || { echo "[ensure] no fingerprint; per-run make all"; exec $(MAKE) all; }; \
	fp=$$(printf '%s:%s:rl%s' "$$src" "$$backend" "$${PF_RL:-0}" | sha256sum | cut -c1-16); \
	env="$$root/env-torch$$torch-$$fp"; \
	restore() { rm -rf .venv; ln -s "$$env/.venv" .venv; \
	            mkdir -p "$(LOCAL_BIN)"; [ -x "$$env/uv" ] && ln -sf "$$env/uv" "$(LOCAL_BIN)/uv" || true; }; \
	if [ -f "$$env/.stamp" ] && "$$env/.venv/bin/python" -c "$$verify" 2>/dev/null; then \
	  echo "[ensure] HIT $$fp backend=$$backend torch=$$torch"; restore; exit 0; fi; \
	stale=""; [ -e "$$env" ] && { stale=1; echo "[ensure] existing $$fp is unusable; rebuilding"; }; \
	tmp="$$root/.build.$$fp.$$$$.$$(hostname)"; rm -rf "$$tmp"; mkdir -p "$$tmp"; \
	echo "[ensure] MISS $$fp backend=$$backend torch=$$torch; building"; \
	$(MAKE) build-into VENV="$$tmp/.venv"; \
	cp -f "$(UV)" "$$tmp/uv" 2>/dev/null || true; \
	"$(UV)" pip freeze --python "$$tmp/.venv/bin/python" > "$$tmp/freeze.txt" 2>/dev/null || true; \
	"$$tmp/.venv/bin/python" -c "$$verify"; \
	printf '%s\n%s\n%s\n' "$$fp" "$$backend" "$$(date -u +%FT%TZ)" > "$$tmp/.stamp"; \
	if [ -n "$$stale" ]; then mv -T "$$env" "$$env.stale.$$$$" 2>/dev/null || rm -rf "$$env"; fi; \
	rm -rf "$$env.stale.$$$$"; \
	if mv -T "$$tmp" "$$env" 2>/dev/null; then echo "[ensure] published $$fp"; \
	  $(MAKE) gc-env-cache PF_ENV_CACHE_ROOT="$$root" PF_ENV_CACHE_CURRENT="$$env" || true; \
	else echo "[ensure] lost publish race; using existing $$fp"; rm -rf "$$tmp"; fi; \
	restore

# Prune the per-fingerprint cache to the N most-recently PUBLISHED entries, run only by the
# build that just published (PF_ENV_CACHE_CURRENT, which it never prunes). Ranked by each
# entry's .stamp, written once at publish -- not the dir mtime, which an `rm -rf` in progress
# keeps refreshing: four concurrent prunes then ranked half-deleted old envs above the one
# just published and deleted it under all four generators (run 7a2d6145e4dd). Staging dirs
# are `.build.*` (dot-prefixed) so this `env-*` glob never touches an in-flight build.
#
# ALSO sweeps ABANDONED staging dirs. A build that is killed mid-flight (scancel, node
# failure, a run torn down before setup finishes) never reaches its `mv -T`, so it strands
# a multi-GB `.build.*` tree forever — observed live at 7.3GB from one interrupted build.
# Only dirs untouched for PF_ENV_BUILD_STALE_MIN minutes are removed, so a CONCURRENT
# builder on another node (actively writing, hence fresh mtime) is never disturbed.
PF_ENV_CACHE_KEEP ?= 3
PF_ENV_BUILD_STALE_MIN ?= 240
gc-env-cache:
	@root="$(PF_ENV_CACHE_ROOT)"; keep=$(PF_ENV_CACHE_KEEP); \
	[ -n "$$root" ] && [ -d "$$root" ] || exit 0; \
	ls -1t "$$root"/env-*/.stamp 2>/dev/null | tail -n +$$((keep + 1)) | while IFS= read -r s; do \
	  d="$${s%/.stamp}"; [ "$$d" = "$(PF_ENV_CACHE_CURRENT)" ] && continue; \
	  echo "[gc-env-cache] pruning $$d"; rm -rf "$$d"; done; \
	find "$$root" -maxdepth 1 -name 'env-*' -type d -mmin +$(PF_ENV_BUILD_STALE_MIN) \
	  ! -exec test -e {}/.stamp \; -print 2>/dev/null | while IFS= read -r d; do \
	  echo "[gc-env-cache] pruning half-deleted $$d"; rm -rf "$$d"; done; \
	find "$$root" -maxdepth 1 -name '.build.*' -type d \
	  -mmin +$(PF_ENV_BUILD_STALE_MIN) 2>/dev/null | while IFS= read -r d; do \
	  echo "[gc-env-cache] pruning abandoned build $$d"; rm -rf "$$d"; done; \
	find "$$root/uv-cache" -mindepth 1 -maxdepth 1 -type d -mtime +14 \
	  -exec rm -rf {} + 2>/dev/null; \
	exit 0

show-backend:
	@backend=$$(sh scripts/pf_backend.sh); $(SET_TORCH); echo "$$backend: torch $$torch"

clean-protoc-zip:
	rm -f $(PROTOC_ZIP)