# Copyright (c) Panocular AI.
#
# The chat templates the engine ships, resolved by name for vLLM's server; the server
# run in this process with its image formats narrowed (image_formats.py).

import sys
from types import ModuleType

import pytest

from panoengine.serve import vllm_server, weights
from panoengine.serve.image_formats import FORMATS, narrow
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


def _image_module(monkeypatch) -> ModuleType:
    """A stand-in vllm.multimodal.image with vLLM's wide list (part of it)."""
    image = ModuleType("vllm.multimodal.image")
    image.ALLOWED_IMAGE_FORMATS = ("AVIF", "GIF", "ICNS", "JPEG", "PCD", "PNG", "SPIDER", "WEBP")
    monkeypatch.setitem(sys.modules, "vllm.multimodal.image", image)
    return image


def test_narrow_leaves_vllm_four_image_formats(monkeypatch):
    image = _image_module(monkeypatch)
    narrow()
    assert image.ALLOWED_IMAGE_FORMATS == FORMATS == ("PNG", "JPEG", "WEBP", "GIF")


@pytest.mark.parametrize("module", [ModuleType("vllm.multimodal.image"), None],
                         ids=["no-list", "no-module"])
def test_narrow_warns_and_goes_on_with_a_vllm_without_the_list(monkeypatch, capsys, module):
    monkeypatch.setitem(sys.modules, "vllm.multimodal.image", module)
    narrow()
    assert "warning: image formats not narrowed" in capsys.readouterr().err


def _runs(monkeypatch, image: ModuleType) -> list:
    """What runpy.run_module is asked to run, with argv and the image formats then."""
    runs: list = []
    monkeypatch.setattr(vllm_server.runpy, "run_module", lambda name, **kw: runs.append(
        (name, kw, list(sys.argv), image.ALLOWED_IMAGE_FORMATS)))
    return runs


SERVER = ("vllm.entrypoints.openai.api_server", {"run_name": "__main__", "alter_sys": True})


def test_the_server_runs_in_this_process_once_narrowed(monkeypatch):
    runs = _runs(monkeypatch, _image_module(monkeypatch))
    monkeypatch.setattr(sys, "argv", ["vllm_server", "--model", "m", "--chat-template", LLAMA])
    vllm_server.main()
    assert runs == [(*SERVER, ["vllm_server", "--model", "m", "--chat-template",
                               str(TEMPLATES_DIR / LLAMA)], FORMATS)]


def test_the_weights_wrapper_runs_the_server_on_the_fetched_dir(monkeypatch, tmp_path):
    runs = _runs(monkeypatch, _image_module(monkeypatch))
    monkeypatch.setattr(weights, "fetch_model_dir", lambda url, dest: dest / "model")
    monkeypatch.setattr(sys, "argv", ["weights", "--manifest-url", "http://relay/m",
                                      "--dest", str(tmp_path), "--", "--port", "8800"])
    weights.main()
    assert runs == [(*SERVER, ["weights", "--model", str(tmp_path / "model"),
                               "--port", "8800"], FORMATS)]
