

import pytest


def test_ctl_frame_roundtrip():
    """Control frames (admits/step/reload) survive the tensor transport
    encoding — the follower sees exactly what stage 0 broadcast."""
    # The frames ride uint8 tensors (torch.distributed.broadcast is the wire),
    # so the encoding itself needs torch — absent from control-plane CI, same
    # skip convention as test_serve.py / the engine-glue tests in test_runspec.
    pytest.importorskip("torch")
    from panoengine.serve.engine_stage import _ctl_decode, _ctl_encode

    frame = {"admits": [{"rid": "r0-v3", "token_ids": [1, 2, 3],
                         "max_tokens": 1}],
             "step": True, "reload": "http://relay/staged"}
    assert _ctl_decode(_ctl_encode(frame)) == frame


def test_ctl_wire_tp_fanout():
    """The TP-peer ctl fan-out (length prefix + payload over an in-place
    tensor broadcast): a peer rank reconstructs exactly the frame rank 0
    sent — including the idle heartbeat shape (step False, no admits)."""
    pytest.importorskip("torch")   # frames are length-prefixed uint8 tensors
    from panoengine.serve.engine_stage import _ctl_wire

    for frame in (
        {"admits": [{"rid": "r7", "prompt": "hi", "max_tokens": 8}],
         "step": True, "reload": None},
        {"admits": [], "step": False, "reload": "http://relay/staged"},
    ):
        wire = []                     # what rank 0 put on the group, in order
        assert _ctl_wire(frame, True, wire.append) == frame

        replay = iter(wire)

        def fill(t):                  # dist.broadcast semantics: in-place
            t.copy_(next(replay))

        assert _ctl_wire(None, False, fill) == frame


def test_reload_stage_weights_uses_vllm_load_weights(tmp_path):
    """Hot-swap goes through vLLM's own load_weights (HF-name mapping),
    feeding it exactly the shard's tensors."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from safetensors.torch import save_file

    from panoengine.serve.engine_stage import reload_stage_weights

    tensors = {"model.layers.0.self_attn.q_proj.weight": torch.ones(4, 4),
               "model.embed_tokens.weight": torch.ones(8, 4)}
    save_file(tensors, str(tmp_path / "model.safetensors"),
              metadata={"format": "pt"})

    seen = []

    class _FakeModel:
        def load_weights(self, it):
            seen.extend(name for name, _ in it)
            return set(seen)

    class _FakeMR:
        model = _FakeModel()

    n = reload_stage_weights(_FakeMR(), tmp_path)
    assert n == 2 and sorted(seen) == sorted(tensors)


def test_gateway_retarget_during_inflight_request():
    """A retarget that drops a target while a request to it is in flight must
    not corrupt the counters. The scheduler re-points the fleet after every
    recovery — exactly when requests to the dead island are in flight — and
    the naive `finally: inflight[target] -= 1` raised KeyError there (or, if
    the target came back, drove the count negative and biased routing)."""
    from panoengine.serve.gateway import Gateway

    gw = Gateway(["http://a:1", "http://b:2"], health_interval_s=3600)
    target = "http://a:1"
    gw.inflight[target] += 1                       # request in flight

    gw.retarget(["http://b:2", "http://c:3"])      # 'a' dropped mid-request
    # the in-flight request's finally-block equivalent
    if target in gw.inflight:
        gw.inflight[target] = max(0, gw.inflight[target] - 1)
    assert target not in gw.inflight               # not resurrected
    assert gw.inflight == {"http://b:2": 0, "http://c:3": 0}

    # dropped-then-readded must not go negative (which would pin routing)
    gw2 = Gateway(["http://a:1"], health_interval_s=3600)
    gw2.inflight["http://a:1"] += 1
    gw2.retarget(["http://b:2"])
    gw2.retarget(["http://a:1"])                   # back, counter reset to 0
    gw2.inflight["http://a:1"] = max(0, gw2.inflight["http://a:1"] - 1)
    assert gw2.inflight["http://a:1"] == 0
    assert min(gw2.inflight.values()) >= 0


def test_claim_reload_is_atomic():
    """_claim_reload hands the pending url to the lockstep thread exactly
    once: the old read-then-clear dropped a reload posted in between, after
    the API had already answered 'scheduled'."""
    import threading

    from panoengine.serve.engine_stage import SpliceServer

    srv = SpliceServer.__new__(SpliceServer)
    srv._pending_reload = "http://relay/m"
    srv._reload_lock = threading.Lock()
    assert srv._claim_reload() == "http://relay/m"
    assert srv._claim_reload() is None          # claimed once


def _bare_server():
    """A SpliceServer with only the request bookkeeping (no engine, no stage)."""
    import queue
    import threading

    from panoengine.serve.engine_stage import SpliceServer

    srv = SpliceServer.__new__(SpliceServer)
    srv._aborts, srv.results, srv._reload_lock = [], {}, threading.Lock()
    srv.results["r1"] = queue.Queue()
    return srv


def _read(srv, q, client_gone=None, *, stop_after=None):
    """The items stage 0's reader gets for request r1 (all, or the first
    `stop_after`, then it closes the reader as a hung-up stream does)."""
    import asyncio

    async def read():
        got = []
        results = srv.stream_results("r1", q, client_gone)
        async for item in results:
            got.append(item)
            if len(got) == stop_after:
                await results.aclose()
                break
        return got

    return asyncio.run(read())


def test_a_non_streaming_request_whose_client_left_is_aborted():
    """Regression: only the streaming path aborted on disconnect, so a non-streaming
    request whose client (the gateway) gave up kept every stage decoding it to
    max_tokens."""
    srv = _bare_server()
    q = srv.results["r1"]
    q.put(("Hel", [1], None))
    q.put(("lo", [2], None))
    gone = iter([False, True])
    assert _read(srv, q, lambda: next(gone)) == [("Hel", [1], None), ("lo", [2], None)]
    assert srv._aborts == ["r1"]


def test_a_request_read_to_its_end_is_not_aborted():
    srv = _bare_server()
    q = srv.results["r1"]
    for item in (("Hel", [1], None), ("lo", [2], "stop")):
        q.put(item)
    assert _read(srv, q, lambda: False)[-1] == ("lo", [2], "stop")
    assert srv._aborts == []


def test_a_reader_that_stops_early_aborts_and_wakes_its_queue():
    """A stream whose client hung up closes its reader: the request is aborted on
    every stage, and its queue gets an item, so an executor thread blocked on it
    returns instead of waiting forever."""
    srv = _bare_server()
    q = srv.results["r1"]
    q.put(("Hel", [1], None))
    assert _read(srv, q, stop_after=1) == [("Hel", [1], None)]
    assert srv._aborts == ["r1"]
    assert q.get_nowait() == ("", [], "abort") and "r1" not in srv.results


def test_stage0_binds_the_host_serve_host_names():
    """--serve-host reaches stage 0's server, and its HTTP site binds that address
    (loopback behind a co-located gateway)."""
    import socket
    from types import SimpleNamespace

    from aiohttp import web

    from panoengine.serve import engine_stage as es

    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        port = sk.getsockname()[1]
    args = es.build_parser().parse_args(
        ["--stage-dir", "x", "--serve-port", str(port), "--serve-host", "127.0.0.1"])
    stage = SimpleNamespace(llm=SimpleNamespace(llm_engine=None))
    srv = es.splice_server(stage, args)
    assert (srv.http_host, srv.http_port) == ("127.0.0.1", port)
    runner = srv._serve_in_background(web.Application())
    assert runner.addresses == [("127.0.0.1", port)]
    assert es.build_parser().parse_args(["--stage-dir", "x"]).serve_host == "0.0.0.0"


def test_stage0_serve_failure_surfaces_its_cause_at_once():
    """Regression: only an OSError reached `bound.set()`; any other setup error
    killed the serving thread and stage 0 waited the full 60 s, then raised with
    no cause."""
    import time

    from aiohttp import web

    async def boom(_app):
        raise ValueError("startup broke")

    app = web.Application()
    app.on_startup.append(boom)
    srv = _bare_server()
    srv.http_host, srv.http_port = "127.0.0.1", 0
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="could not serve") as err:
        srv._serve_in_background(app)
    assert time.monotonic() - t0 < 10
    assert isinstance(err.value.__cause__, ValueError)
