# Copyright (c) Panocular AI.
#
# The image formats vLLM opens, narrowed to PNG, JPEG, WebP and GIF in the process that
# decodes them. vLLM 0.34 opens image bytes with any of 37 Pillow formats
# (vllm.multimodal.image.ALLOWED_IMAGE_FORMATS), and ICNS among them skips its pixel
# limits (GHSA-g284-v48f-44r4). The gateway lets only the four through by their first
# bytes, but Pillow tries the readers in list order and some test no magic at all, so a
# valid PNG can still be opened by another reader (PhotoCD reads one with `PCD_` at byte
# 2048). With the list narrowed, those readers are never tried.
#
# vLLM decodes media in its API server process (and a stage's LLM in its own), reading
# the list on every open, so setting it in that process before the server starts covers
# chat, links, video frames and pooling. A process that starts the server with exec
# would lose it: vllm_server.run_api_server runs it in place instead.

from __future__ import annotations

import importlib
import sys

# vLLM's own spellings.
FORMATS = ("PNG", "JPEG", "WEBP", "GIF")


def narrow() -> None:
    """Narrow this process's vLLM image formats to FORMATS; a vLLM without the list
    gets a warning on stderr and is left as it is."""
    try:
        image = importlib.import_module("vllm.multimodal.image")
    except ImportError as err:
        print(f"warning: image formats not narrowed: cannot import vllm.multimodal.image "
              f"({err})", file=sys.stderr)
        return
    if not hasattr(image, "ALLOWED_IMAGE_FORMATS"):
        print("warning: image formats not narrowed: this vLLM has no "
              "vllm.multimodal.image.ALLOWED_IMAGE_FORMATS", file=sys.stderr)
        return
    image.ALLOWED_IMAGE_FORMATS = FORMATS
