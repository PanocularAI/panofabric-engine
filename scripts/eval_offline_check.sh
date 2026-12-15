#!/usr/bin/env bash
# End-to-end check of `python -m panoengine.eval` (tests/eval_offline/check.py) in the
# engine image: the runner, a stand-in OpenAI endpoint and a fake key in one throwaway
# `docker run --rm --network none` container. No GPU, no network, nothing written to
# the host: the checkout is mounted read-only and this checkout's panoengine/ is put
# ahead of the image's copy.
#
# Usage: scripts/eval_offline_check.sh IMAGE   (or set PF_ENGINE_IMAGE)
set -euo pipefail
image=${1:-${PF_ENGINE_IMAGE:?usage: $0 IMAGE (or set PF_ENGINE_IMAGE)}}
repo=$(cd "$(dirname "$0")/.." && pwd)
# Runs as the image's root: installing an overlay writes into the image venv's
# `models` package. Only panoengine/ goes on PYTHONPATH: the checkout's root there
# would make `models` resolve to the checkout instead.
exec docker run --rm --network none \
  -v "$repo:/repo:ro" -v "$repo/panoengine:/pp/panoengine:ro" \
  -e PYTHONPATH=/pp -e PYTHONUNBUFFERED=1 \
  --entrypoint python "$image" -P /repo/tests/eval_offline/check.py
