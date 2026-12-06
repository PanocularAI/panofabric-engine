# Copyright (c) Panocular AI.
#
# A spliced pipeline's chat route: what stage 0's engine client hands the driver loop
# for a rendered chat request, and what it gives vLLM's chat serving back. Needs vLLM
# (the engine image); the HTTP path end to end is the live conformance check's.

import asyncio
from types import SimpleNamespace

import pytest

pytest.importorskip("vllm")

from vllm.outputs import RequestOutput  # noqa: E402
from vllm.sampling_params import (  # noqa: E402
    RequestOutputKind,
    SamplingParams,
    StructuredOutputsParams,
)

from panoengine.serve.engine_stage import _params_from  # noqa: E402
from panoengine.serve.stage_chat import SpliceEngineClient  # noqa: E402

_SCHEMA = {"type": "object", "properties": {"city": {"type": "string"}}}


class _Server:
    """A SpliceServer's stage-0 surface: submit() records the admit, and the request's
    results are the scripted items."""

    def __init__(self, items):
        self.eng = SimpleNamespace(vllm_config=None, model_config=None, renderer=None,
                                   input_processor=None)
        self.items, self.admits, self.checked = items, [], []

    def submit(self, admit):
        self.admits.append(admit)
        return "r0", None

    async def check_grammar(self, admit):
        self.checked.append(admit)

    async def stream_results(self, rid, out_q, client_gone=None):
        for item in self.items:
            yield item


def _generate(server, params, **flags) -> list[RequestOutput]:
    async def run():
        client = SpliceEngineClient(server)
        return [o async for o in client.generate(
            {"type": "token", "prompt_token_ids": [7, 8]}, params, "chatcmpl-1", **flags)]

    return asyncio.run(run())


_ITEMS = [("Hel", [1], None), ("lo", [2], None), ("", [3], "stop")]


def test_a_whole_answer_comes_back_once_with_its_finish_reason():
    params = SamplingParams(max_tokens=16, output_kind=RequestOutputKind.FINAL_ONLY)
    (out,) = _generate(_Server(_ITEMS), params)
    assert out.finished and out.prompt_token_ids == [7, 8]
    done = out.outputs[0]
    assert (done.text, list(done.token_ids), done.finish_reason) == ("Hello", [1, 2, 3], "stop")


def test_a_streamed_answer_comes_back_token_by_token():
    params = SamplingParams(max_tokens=16, output_kind=RequestOutputKind.DELTA)
    outs = _generate(_Server(_ITEMS), params)
    assert [(o.outputs[0].text, list(o.outputs[0].token_ids)) for o in outs] == [
        ("Hel", [1]), ("lo", [2]), ("", [3])]
    assert [o.finished for o in outs] == [False, False, True]


def test_every_stage_gets_the_grammar_and_reasoning_flags_the_serving_chose():
    """A forced tool call is a grammar (structured outputs) vLLM's serving sets on the
    request; it rides the stages' JSON control frames as plain fields, with what the
    prompt says about the model's reasoning."""
    params = SamplingParams(max_tokens=16, skip_special_tokens=False,
                            structured_outputs=StructuredOutputsParams(json=_SCHEMA))
    server = _Server(_ITEMS)
    kwargs = {"chat_template_kwargs": {"enable_thinking": False}}
    _generate(server, params, reasoning_ended=True, reasoning_parser_kwargs=kwargs)
    (admit,) = server.admits
    assert server.checked == [admit]   # its grammar compiled before any stage sees it
    assert admit["token_ids"] == [7, 8] and admit["max_tokens"] == 16
    assert admit["skip_special_tokens"] is False
    assert (admit["reasoning_ended"], admit["reasoning_parser_kwargs"]) == (True, kwargs)
    stage = _params_from({**admit, "rid": "r0"}, ignore_eos=True)
    assert stage.structured_outputs == StructuredOutputsParams(json=_SCHEMA)
    assert (stage.temperature, stage.skip_special_tokens, stage.ignore_eos) == (0.0, False, True)
    assert stage.output_kind == RequestOutputKind.DELTA   # each step's new tokens


def test_a_request_without_a_grammar_has_none_on_any_stage():
    server = _Server(_ITEMS)
    _generate(server, SamplingParams(max_tokens=4))
    assert server.admits[0]["structured_outputs"] is None
    assert _params_from({**server.admits[0], "rid": "r0"}).structured_outputs is None


@pytest.mark.parametrize("params", [SamplingParams(n=2), SamplingParams(logprobs=1)],
                         ids=["n", "logprobs"])
def test_what_a_splice_cannot_answer_is_refused_before_any_stage_sees_it(params):
    server = _Server(_ITEMS)
    with pytest.raises(ValueError, match="one choice and no logprobs"):
        _generate(server, params)
    assert server.admits == []


@pytest.mark.parametrize(("parser", "level"), [("hermes", "parameter"), ("", None)])
def test_a_splice_holds_every_tool_call_to_its_functions_schema(monkeypatch, parser, level):
    """vLLM 0.34 holds a forced call to its markup and name only: the splice's chat
    serving pins the arguments too, as the control plane's vLLM replicas do."""
    import vllm.entrypoints.openai.chat_completion.serving as chat_serving
    import vllm.entrypoints.openai.models.serving as models_serving
    import vllm.renderers.online_renderer as online_renderer

    from panoengine.serve.stage_chat import chat_handler

    built = {}

    def record(name):
        return lambda *a, **kw: built.setdefault(name, kw)

    monkeypatch.setattr(chat_serving, "OpenAIServingChat", record("serving"))
    monkeypatch.setattr(online_renderer, "OnlineRenderer", record("renderer"))
    monkeypatch.setattr(models_serving, "OpenAIServingModels", record("models"))
    server = _Server([])
    server.model_name, server.stage = "m", SimpleNamespace(stage_dir="/m")
    chat_handler(server, tool_parser=parser, reasoning_parser="")
    assert built["serving"]["tool_strict_level"] == level
    assert built["renderer"]["tool_strict_level"] == level
