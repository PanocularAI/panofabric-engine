# Copyright (c) Panocular AI.
#
# A spliced pipeline's chat route, on vLLM's own OpenAI chat serving. Stage 0 runs
# its own lockstep engine loop instead of vLLM's server (engine_stage.SpliceServer),
# so vLLM's chat serving runs here over a small engine client. The serving does what
# vLLM's server does with a chat request: validation, the chat template with tools,
# tool_choice auto / required / none / a named function (a grammar for the forced
# ones), the model family's tool-call and reasoning parsers, the whole and the
# streamed answer shapes, and usage. The client's generate() hands each rendered
# request to the splice's driver loop and turns its results back into vLLM's
# RequestOutputs. Serving needs vLLM, which is imported where it is used, so the
# module's plain HTTP parts import (and are tested) without it.

from __future__ import annotations

import contextvars
import dataclasses
import json
from collections.abc import AsyncGenerator, Callable
from typing import TYPE_CHECKING

from aiohttp import web

if TYPE_CHECKING:
    from vllm.entrypoints.serve.engine.protocol import ErrorResponse
    from vllm.outputs import RequestOutput
    from vllm.sampling_params import SamplingParams

# Whether the client of the request being answered has hung up. Set around a
# non-streaming answer only: a stream notices a hang-up when its next write fails.
_CLIENT_GONE: contextvars.ContextVar[Callable[[], bool] | None] = (
    contextvars.ContextVar("client_gone", default=None))


class SpliceEngineClient:
    """The engine client vLLM's chat serving drives, over a splice's stage 0
    (`server`, an engine_stage.SpliceServer): the engine's config, renderer and
    input processor, which the serving reads, and generate()."""

    errored = False
    dead_error = RuntimeError("the spliced pipeline stopped")

    def __init__(self, server) -> None:
        self._server = server
        eng = server.eng
        self.vllm_config = eng.vllm_config
        self.model_config = eng.model_config
        self.renderer = eng.renderer
        self.input_processor = eng.input_processor

    def check_admission(self, n: int, request_id: str | None = None) -> None:
        """Admits every request: the driver loop queues what the engines can't
        take yet."""

    async def generate(self, prompt: dict, sampling_params: SamplingParams,
                       request_id: str, *, reasoning_ended: bool | None = None,
                       reasoning_parser_kwargs: dict | None = None,
                       **_: object) -> AsyncGenerator[RequestOutput, None]:
        """One rendered chat request through the splice. Every stage gets the same
        request: greedy (the splice's rule), with the grammar, detokenization and
        reasoning flags vLLM's serving chose. Yields what vLLM's engine would: one
        output per new token when streaming, else the whole answer at the end."""
        from vllm.sampling_params import RequestOutputKind

        if sampling_params.n != 1 or sampling_params.logprobs is not None:
            raise ValueError("a spliced pipeline answers with one choice and no "
                             "logprobs (n: 1, no logprobs)")
        prompt_ids = list(prompt["prompt_token_ids"])
        admit = {
            "token_ids": prompt_ids,
            "max_tokens": sampling_params.max_tokens,
            "skip_special_tokens": sampling_params.skip_special_tokens,
            "structured_outputs": _grammar(sampling_params),
            "reasoning_ended": reasoning_ended,
            "reasoning_parser_kwargs": reasoning_parser_kwargs,
        }
        await self._server.check_grammar(admit)
        rid, out_q = self._server.submit(admit)
        streamed = sampling_params.output_kind == RequestOutputKind.DELTA
        text, ids = "", []
        async for piece, piece_ids, reason in self._server.stream_results(
                rid, out_q, _CLIENT_GONE.get()):
            text, ids = text + piece, ids + piece_ids
            if streamed:
                yield _output(request_id, prompt_ids, piece, piece_ids, reason)
            elif reason is not None:
                yield _output(request_id, prompt_ids, text, ids, reason)


def _grammar(params: SamplingParams) -> dict | None:
    """The request's structured-outputs constraint as plain fields (it rides the
    stages' JSON control frames), or None."""
    grammar = params.structured_outputs
    if grammar is None:
        return None
    return {f.name: getattr(grammar, f.name)
            for f in dataclasses.fields(grammar) if f.init}


def _output(request_id: str, prompt_ids: list[int], text: str, ids: list[int],
            reason: str | None) -> RequestOutput:
    from vllm.outputs import CompletionOutput, RequestOutput

    return RequestOutput(
        request_id, None, prompt_ids, None,
        [CompletionOutput(index=0, text=text, token_ids=ids,
                          cumulative_logprob=None, logprobs=None,
                          finish_reason=reason)],
        finished=reason is not None)


def chat_handler(server, *, tool_parser: str, reasoning_parser: str):
    """Stage 0's POST /v1/chat/completions for `server` (a SpliceServer), with the
    model family's vLLM parsers (empty: none)."""
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionRequest,
        ChatCompletionResponse,
    )
    from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
    from vllm.entrypoints.openai.models.protocol import BaseModelPath
    from vllm.entrypoints.openai.models.serving import OpenAIServingModels
    from vllm.entrypoints.serve.engine.protocol import ErrorResponse
    from vllm.exceptions import VLLMError
    from vllm.renderers.online_renderer import OnlineRenderer

    client = SpliceEngineClient(server)
    models = OpenAIServingModels(client, [BaseModelPath(
        name=server.model_name, model_path=str(server.stage.stage_dir))])
    options = {
        "chat_template": None,                 # the model's own
        "chat_template_content_format": "auto",
        "enable_auto_tools": bool(tool_parser),
        # tool_choice "none" leaves the tools out of the prompt, so the model
        # answers in prose (as the control plane runs every vLLM replica)
        "exclude_tools_when_tool_choice_none": True,
        "tool_parser": tool_parser or None,
        # every tool call held to its function's schema, as if each function
        # set `strict: true` (as the control plane runs every vLLM replica):
        # vLLM's default holds a forced call (required, named) to its markup
        # and name only, and puts no grammar on `auto`. With a parser that
        # has a structural tag (hermes does), this also puts one on every
        # `auto` request with tools (before 0.34, only on one with a
        # `strict: true` tool); a caller's `strict: false` does not loosen it,
        # and a tool schema xgrammar cannot compile is a 400 under any
        # tool_choice but `none`
        "tool_strict_level": "parameter" if tool_parser else None,
    }
    renderer = OnlineRenderer(client.model_config, client.renderer,
                              request_logger=None,
                              reasoning_parser=reasoning_parser or None,
                              **options)
    serving = OpenAIServingChat(client, models, "assistant",
                                online_renderer=renderer, request_logger=None,
                                reasoning_parser=reasoning_parser, **options)

    async def chat(request: web.Request) -> web.StreamResponse:
        try:
            body = ChatCompletionRequest.model_validate(await request.json())
        except ValueError as exc:     # not JSON, or not a chat request
            return _error(serving.create_error_response(str(exc)))
        gone = _CLIENT_GONE.set(
            lambda: request.transport is None or request.transport.is_closing())
        try:
            result = await serving.create_chat_completion(body)
        except (ValueError, VLLMError) as exc:   # refused before generating
            return _error(serving.create_error_response(exc))
        finally:
            _CLIENT_GONE.reset(gone)
        if isinstance(result, ErrorResponse):
            return _error(result)
        if isinstance(result, ChatCompletionResponse):
            return web.json_response(result.model_dump())
        return await relay_stream(request, result)

    return chat


async def relay_stream(request: web.Request, events) -> web.StreamResponse:
    """Relay `events`, vLLM's server-sent chat events, to the client. The first is
    awaited before the 200 goes out: a request refused before generating (its grammar,
    say) then gets its HTTP status and error body, as a whole answer does, instead of
    a 200 stream carrying an error event."""
    try:
        first = await anext(events, None)
        refused = _error_event(first)
        if refused is not None:
            return web.json_response(refused, status=refused["error"]["code"])
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        if first is not None:
            await resp.write(first.encode())
        async for chunk in events:
            await resp.write(chunk.encode())
        return resp
    finally:
        await events.aclose()     # a hang-up mid-stream aborts the request


def _error_event(event: str | None) -> dict | None:
    """The error an SSE event carries (`data: {"error": {..., "code": <status>}}`), or
    None for any other event."""
    if not event or not event.startswith("data: "):
        return None
    try:
        doc = json.loads(event.removeprefix("data: "))
    except json.JSONDecodeError:     # [DONE]
        return None
    error = doc.get("error") if isinstance(doc, dict) else None
    return doc if isinstance(error, dict) and isinstance(error.get("code"), int) else None


def _error(err: ErrorResponse) -> web.Response:
    return web.json_response(err.model_dump(), status=err.error.code)
