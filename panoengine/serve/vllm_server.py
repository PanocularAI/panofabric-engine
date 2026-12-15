# Copyright (c) Panocular AI.
#
# vLLM's OpenAI server, where `--chat-template` may also name a chat template this
# engine ships (panoengine/serve/chat_templates/). Whoever launches a node knows the
# template it wants, not where the engine is installed there (a container image's
# site-packages, or a source tree synced to the node), so it passes the name and this
# resolves it to the installed file, then runs the server in this process, its image
# formats narrowed first (image_formats.py):
#
#   python -m panoengine.serve.vllm_server --model <repo> \
#       --chat-template tool_chat_template_llama3.1_json.jinja ...
#
# Any other --chat-template value (a path, an inline template) passes through as is.

from __future__ import annotations

import runpy
import sys
from pathlib import Path

from panoengine.serve.image_formats import narrow

TEMPLATES_DIR = Path(__file__).parent / "chat_templates"
_FLAG = "--chat-template"


def shipped_template(name: str) -> Path | None:
    """The template this engine ships under `name`, or None when it ships none (a
    name with a directory part names none)."""
    path = TEMPLATES_DIR / name
    return path if path.name == name and path.is_file() else None


def resolve_chat_template(argv: list[str]) -> list[str]:
    """`argv` (vLLM server arguments) with a `--chat-template <name>` that names a
    shipped template pointed at that template's file."""
    out = list(argv)
    for i, arg in enumerate(out[:-1]):
        if arg == _FLAG and (found := shipped_template(out[i + 1])) is not None:
            out[i + 1] = str(found)
    return out


def run_api_server(args: list[str]) -> None:
    """vLLM's OpenAI server with `args`, run in this process as `python -m` would run
    it, once its image formats are narrowed (image_formats.py): an exec would start a
    fresh interpreter without that."""
    narrow()
    sys.argv = [sys.argv[0], *args]   # argv[0] becomes the module's path
    runpy.run_module("vllm.entrypoints.openai.api_server", run_name="__main__",
                     alter_sys=True)


def main() -> None:
    """vLLM's OpenAI server with this process's arguments, resolved."""
    run_api_server(resolve_chat_template(sys.argv[1:]))


if __name__ == "__main__":
    main()
