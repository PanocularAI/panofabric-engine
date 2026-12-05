# Copyright (c) Panocular AI.
#
# The chat templates the engine ships, resolved by name for vLLM's server.

import pytest

from panoengine.serve.vllm_server import TEMPLATES_DIR, resolve_chat_template

LLAMA = "tool_chat_template_llama3.1_json.jinja"


def test_resolve_chat_template_points_a_shipped_name_at_its_file():
    argv = resolve_chat_template(["--model", "m", "--chat-template", LLAMA, "--port", "1"])
    assert argv[:2] == ["--model", "m"] and argv[4:] == ["--port", "1"]
    assert argv[3] == str(TEMPLATES_DIR / LLAMA)
    assert "{{- bos_token }}" in (TEMPLATES_DIR / LLAMA).read_text()


@pytest.mark.parametrize("value", [
    "/abs/template.jinja",               # a path of the caller's own
    f"../chat_templates/{LLAMA}",        # a directory part names no shipped template
    "{{ messages }}",                    # an inline template
])
def test_resolve_chat_template_passes_other_values_through(value):
    argv = ["--chat-template", value]
    assert resolve_chat_template(argv) == argv


def test_vendored_template_keeps_its_license_notice():
    head = (TEMPLATES_DIR / LLAMA).read_text().splitlines()[:6]
    assert "SPDX-License-Identifier: Apache-2.0" in head[0]
    assert any("vLLM project" in line for line in head)
