# Copyright (c) Panocular AI.
#
# Prefill/decode split (gateway/disagg.py): the prefill hand-off over real sockets,
# with fake prefill and decode servers, and its settings.

from __future__ import annotations

import asyncio
import json

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from panoengine.serve.gateway import Gateway
from panoengine.serve.gateway.app import app_runner
from panoengine.serve.gateway.cli import launch_from
from panoengine.serve.gateway.disagg import prefill_request, split_devices

PARAMS = {"do_remote_prefill": True, "do_remote_decode": False,
          "remote_engine_id": "e1", "remote_request_id": "r1", "remote_block_ids": [1, 2],
          "remote_host": "localhost", "remote_port": 5601, "tp_size": 1}


def _server(seen: list[dict], *, prefill_status: int = 200) -> web.Application:
    """A fake vLLM that records each chat body. As a prefill server it answers with
    transfer parameters (or `prefill_status`); as a decode server it streams."""

    async def health(request):
        return web.Response(status=200)

    async def chat(request):
        body = await request.json()
        seen.append(body)
        if (body.get("kv_transfer_params") or {}).get("do_remote_decode"):
            if prefill_status != 200:
                return web.json_response({"error": "boom"}, status=prefill_status)
            return web.json_response({"choices": [{"message": {"content": "x"}}],
                                      "kv_transfer_params": PARAMS})
        if not body.get("stream"):
            return web.json_response({"choices": [{"message": {"content": "hi"}}]})
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        await resp.write(b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n')
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp

    app = web.Application()
    app.add_routes([web.get("/health", health), web.post("/v1/chat/completions", chat)])
    return app


def _run(scenario, *, prefill_status: int = 200, prefill_up: bool = True) -> None:
    """`scenario(session, gateway url, gateway, prefill bodies, decode bodies)`."""
    async def main() -> None:
        pre_seen: list[dict] = []
        dec_seen: list[dict] = []
        pre = TestServer(_server(pre_seen, prefill_status=prefill_status))
        dec = TestServer(_server(dec_seen))
        await pre.start_server()
        await dec.start_server()
        pre_url = f"http://127.0.0.1:{pre.port}"
        if not prefill_up:
            await pre.close()
        dec_url = f"http://127.0.0.1:{dec.port}"
        gw = Gateway([dec_url], admin_token="adm", served_name="served",
                     prefill_targets=[pre_url])
        gw.healthy[dec_url] = True
        gw.prefill.fleet.healthy[pre_url] = True
        runner = app_runner(gw)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        try:
            async with aiohttp.ClientSession() as s:
                await scenario(s, f"http://127.0.0.1:{runner.addresses[0][1]}", gw,
                               pre_seen, dec_seen)
        finally:
            await runner.cleanup()
            await dec.close()
            if prefill_up:
                await pre.close()

    asyncio.run(main())


async def _chat(s: aiohttp.ClientSession, base: str, **body) -> tuple[int, str]:
    async with s.post(f"{base}/v1/chat/completions",
                      json={"model": "served", "messages": [{"role": "user",
                                                             "content": "hello"}],
                            **body}) as r:
        return r.status, await r.text()


def test_a_request_is_prefilled_then_decoded_with_the_handed_off_cache():
    async def scenario(s, base, gw, pre_seen, dec_seen):
        status, text = await _chat(s, base, stream=True, max_tokens=64, min_tokens=4)
        assert status == 200 and '"hi"' in text
        [p] = pre_seen
        assert p["max_tokens"] == 1 and p["stream"] is False
        assert p["kv_transfer_params"]["do_remote_decode"] is True
        assert "stream_options" not in p and "min_tokens" not in p
        [d] = dec_seen
        assert d["kv_transfer_params"] == PARAMS
        assert d["max_tokens"] == 64 and d["stream"] is True and d["min_tokens"] == 4
        assert gw.prefill.report()["handed_off"] == 1

    _run(scenario)


@pytest.mark.parametrize("kw", [{"prefill_status": 500}, {"prefill_up": False}])
def test_a_failed_prefill_is_served_whole_by_the_decode_server(kw):
    async def scenario(s, base, gw, pre_seen, dec_seen):
        status, text = await _chat(s, base, stream=True)
        assert status == 200 and '"hi"' in text
        [d] = dec_seen
        assert "kv_transfer_params" not in d
        assert gw.prefill.report()["whole"] == 1

    _run(scenario, **kw)


def test_health_reports_the_prefill_servers_and_the_capability():
    async def scenario(s, base, gw, pre_seen, dec_seen):
        await _chat(s, base)
        async with s.get(f"{base}/gateway/health",
                         headers={"Authorization": "Bearer adm"}) as r:
            health = await r.json()
        assert "pd-split" in health["capabilities"]
        assert health["prefill"]["handed_off"] == 1
        assert list(health["prefill"]["targets"].values()) == [
            {"healthy": True, "inflight": 0}]

    _run(scenario)


def test_prefill_request_asks_for_one_token_and_the_hand_off():
    req = {"model": "m", "stream": True, "stream_options": {"include_usage": True},
           "max_completion_tokens": 300, "min_completion_tokens": 3, "temperature": 0}
    out = prefill_request(req)
    assert out["max_tokens"] == 1 and out["max_completion_tokens"] == 1
    assert out["stream"] is False and out["temperature"] == 0
    assert "stream_options" not in out and "min_completion_tokens" not in out
    assert req["stream"] is True   # the client's request is left as it was


def test_split_devices():
    assert split_devices(None, 1, 1) == ("0", "1")
    assert split_devices("3,5,6", 1, 2) == ("3", "5,6")
    with pytest.raises(ValueError):
        split_devices("3", 1, 1)
    with pytest.raises(ValueError):
        split_devices(None, 0, 2)


def test_cli_prefill_settings():
    argv = ["--targets", "http://127.0.0.1:8801", "--prefill-targets",
            "http://127.0.0.1:8802", "--prefill-backend", "env A=1 python -m x --port 8802",
            "--gpu-split", "1,1", "--", "python", "-m", "x"]
    launch = launch_from(argv, {})
    assert launch.prefill == ["env", "A=1", "python", "-m", "x", "--port", "8802"]
    assert launch.gpu_split == (1, 1)
    assert launch.gateway.prefill is not None
    for bad in (["--targets", "http://a", "--prefill-backend", "x", "--", "y"],   # no targets
                ["--targets", "http://a", "--prefill-targets", "http://b",
                 "--prefill-backend", "x"],                                         # no `--`
                ["--targets", "http://a", "--gpu-split", "1,1"],                    # no backend
                ["--targets", "http://a", "--prefill-targets", "http://b",
                 "--prefill-backend", "x", "--gpu-split", "0,2", "--", "y"]):
        with pytest.raises(SystemExit):
            launch_from(bad, {})


def test_a_split_answer_is_a_normal_answer_to_json_clients():
    async def scenario(s, base, gw, pre_seen, dec_seen):
        status, text = await _chat(s, base)
        assert status == 200 and json.loads(text)["choices"][0]["message"]["content"] == "hi"

    _run(scenario)
