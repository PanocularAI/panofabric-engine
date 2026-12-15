

import itertools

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


# ------------------------------------------- wave driver, on fake engines -- #
#
# run_first_waves (stage 0's wave-interleaved driver) against a fake engine, a fake
# ring and a byte-level fake tokenizer: no vLLM, no torch. The driver runs on its own
# thread; the test watches the result queues and waits for the driver to go idle
# (its heartbeat), which it only does once no wave has anything left to step.

class _Stop(Exception):
    """Ends the driver thread."""


class _Toks(list):
    """A ring token frame's tensor: what the driver reads off it."""

    def flatten(self):
        return self

    def tolist(self):
        return list(self)


STOP_ID = 99


class _ByteTokenizer:
    """Token ids 1000-1255 are single bytes, decoded as UTF-8 (a split character
    decodes as U+FFFD until its last byte arrives, as a real BPE tokenizer's does)."""

    @staticmethod
    def decode(ids, skip_special_tokens=True):
        return bytes(i - 1000 for i in ids if i >= 1000).decode("utf-8", errors="replace")


def _byte_ids(text):
    return [1000 + b for b in text.encode()]


class _WaveDriver:
    """A SpliceServer running run_first_waves over fakes. `script[rid]` is the
    token ids the last stage samples for `rid`, one per step of its wave (then
    the stop id); `errors` are rids the engines fail, reported (as a real engine's
    late outputs can be) by the next step of ANOTHER wave."""

    def __init__(self, monkeypatch, *, waves=2):
        import queue
        import sys
        import threading
        from types import ModuleType, SimpleNamespace

        from panoengine.serve import engine_stage as es

        fake_tf = ModuleType("transformers")
        fake_tf.AutoTokenizer = SimpleNamespace(
            from_pretrained=lambda *_a, **_k: _ByteTokenizer())
        monkeypatch.setitem(sys.modules, "transformers", fake_tf)
        monkeypatch.setattr(es, "_HEARTBEAT_S", 0.01)
        self.ring, self.script, self.errors = queue.Queue(), {}, set()
        self.engine = {}               # rid -> wave: what the fake engines hold
        self.aborted = []              # the engine's abort calls, as made
        self.idle, self.stopping = threading.Event(), threading.Event()
        stage = SimpleNamespace(
            ring=SimpleNamespace(recv_any=self.ring.get), down=None, last_rows=None,
            current_wave=None, stage_dir=".", ctl_broadcast=lambda f: None,
            llm=SimpleNamespace(llm_engine=SimpleNamespace(
                engine_core=SimpleNamespace(scheduler=None))),
            _mr=SimpleNamespace(req_states=SimpleNamespace(req_id_to_index={})))
        srv = es.SpliceServer.__new__(es.SpliceServer)
        srv.stage, srv.waves, srv.wave_of, srv._aborts_by_wave = stage, waves, {}, {}
        srv.inbox, srv.results, srv._aborts = queue.Queue(), {}, []
        srv._reload_lock, srv._pending_reload = threading.Lock(), None
        srv.eng = SimpleNamespace(abort_request=self._abort_request)
        srv._stop_token_ids = lambda: {STOP_ID}
        srv._emit = self._check_running
        srv._admit = lambda admits, ignore_eos=False: self.engine.update(
            {a["rid"]: srv.wave_of[a["rid"]] for a in admits})
        srv._step_wave = self._step_wave
        srv._heartbeat = self._heartbeat
        self.srv, self.stage = srv, stage

    def _abort_request(self, ids, internal=False):   # vLLM's: a LIST of ids
        self.aborted.append(ids)
        for rid in ids:
            self.engine.pop(rid, None)

    def _check_running(self, _frame):
        if self.stopping.is_set():
            raise _Stop

    def _heartbeat(self):
        self.idle.set()
        raise _Stop

    def _step_wave(self, w):
        from types import SimpleNamespace

        self._check_running(None)
        outs = []
        for rid in [r for r, wv in self.engine.items() if r in self.errors and wv != w]:
            self.engine.pop(rid)
            outs.append(SimpleNamespace(request_id=rid, finished=True, outputs=[
                SimpleNamespace(finish_reason="error")]))
        mine = [r for r, wv in self.engine.items() if wv == w and r not in self.errors]
        if mine:
            self.stage.last_rows = [f"{r}-0123abcd" for r in mine]
            toks = [next(self.script[r], STOP_ID) for r in mine]
            self.ring.put((f"tok:{w}", [_Toks(toks)]))
        return outs

    def submit(self, rid, tokens):
        import queue

        q = queue.Queue()
        self.script[rid] = iter(tokens)
        self.srv.results[rid] = q
        self.srv.inbox.put({"rid": rid, "token_ids": [1], "max_tokens": 1000})
        return q

    def __enter__(self):
        import contextlib
        import threading

        def run():
            with contextlib.suppress(_Stop):
                self.srv.run_first_waves()

        threading.Thread(target=run, daemon=True).start()
        return self

    def __exit__(self, *_):
        self.stopping.set()    # a driver still stepping stops at its next step


def _answer(q):
    """A request's result items up to its last one: (text, finish reason)."""
    text = ""
    while True:
        delta, _ids, reason = q.get(timeout=5)
        text += delta
        if reason is not None:
            return text, reason


def test_an_abort_hands_the_engine_its_ids_as_a_list():
    """vLLM's abort_request takes a list of ids: a string was taken character by
    character, and nothing was aborted."""
    from types import SimpleNamespace

    from panoengine.serve.engine_stage import SpliceServer

    calls = []
    srv = SpliceServer.__new__(SpliceServer)
    srv.eng = SimpleNamespace(abort_request=lambda ids, internal=False: calls.append(ids))
    srv._abort(["r1", "r2"])
    srv._abort([])
    assert calls == [["r1", "r2"]]


def test_a_wave_request_whose_client_hung_up_leaves_its_wave(monkeypatch):
    """Its engines drop it, and the driver goes idle instead of stepping an empty
    wave forever."""
    with _WaveDriver(monkeypatch) as d:
        q = d.submit("r0", itertools.repeat(1000 + ord("a")))
        assert q.get(timeout=5)[0] == "a"
        d.srv.abort("r0")
        assert d.idle.wait(5), "the driver kept stepping a wave with nothing in it"
    assert ["r0"] in d.aborted and "r0" not in d.engine


def test_a_wave_request_that_stops_on_eos_leaves_every_engine(monkeypatch):
    with _WaveDriver(monkeypatch) as d:
        q = d.submit("r0", _byte_ids("hi"))
        assert _answer(q) == ("hi", "stop")
        assert d.idle.wait(5)
    assert ["r0"] in d.aborted and d.engine == {}


def test_a_character_split_across_tokens_streams_whole(monkeypatch):
    """Each byte its own token: a character arrives only once all of its bytes have."""
    with _WaveDriver(monkeypatch) as d:
        assert _answer(d.submit("r0", _byte_ids("東京都渋谷区"))) == ("東京都渋谷区", "stop")


def test_a_request_the_engines_failed_leaves_its_own_wave(monkeypatch):
    """The engines report a failed request (a grammar that did not compile) in the
    outputs of whichever wave stepped next: it must leave the wave it was in."""
    with _WaveDriver(monkeypatch) as d:
        q0 = d.submit("r0", [1000 + ord("a")] * 50)
        assert q0.get(timeout=5)[0] == "a"
        q1 = d.submit("r1", itertools.repeat(1000 + ord("b")))
        assert q1.get(timeout=5)[0] == "b"
        assert d.srv.wave_of["r1"] != d.srv.wave_of["r0"]
        d.errors.add("r1")
        assert _answer(q1)[1] == "error"
        assert _answer(q0)[1] == "stop"
        assert d.idle.wait(5), "a failed request stayed in its wave"


class _Queue(list):
    """vLLM's request queue, as _step_wave uses it."""

    def pop_request(self):
        return self.pop(0)

    def add_request(self, r):
        self.append(r)


def test_a_wave_step_hides_other_waves_requests_in_every_waiting_queue():
    """A waiting request sits in waiting, kv_holding_waiting or async_kv_waiting: a
    wave's step must see no other wave's request in any of them."""
    from types import SimpleNamespace

    from panoengine.serve.engine_stage import SpliceServer

    reqs = {r: SimpleNamespace(external_req_id=r) for r in ("a", "b", "c", "d")}
    sched = SimpleNamespace(
        running=[],
        waiting=_Queue([reqs["b"], reqs["a"]]),
        kv_holding_waiting=_Queue([reqs["c"]]),
        async_kv_waiting=_Queue([reqs["d"]]),
    )
    queues = (sched.waiting, sched.kv_holding_waiting, sched.async_kv_waiting)
    seen = []
    srv = SpliceServer.__new__(SpliceServer)
    srv._sched, srv.wave_of = sched, {"a": 0, "b": 1, "c": 1, "d": 1}
    srv.stage = SimpleNamespace(current_wave=None)
    srv.eng = SimpleNamespace(step=lambda: seen.extend(r for q in queues for r in q) or [])
    srv._step_wave(0)
    assert seen == [reqs["a"]]
    assert sorted(r.external_req_id for q in queues for r in q) == ["a", "b", "c", "d"]


def test_a_vllm_without_the_waiting_queues_a_wave_step_masks_fails_wave_mode_at_boot():
    """A waiting queue a wave step does not mask would let it schedule other waves'
    requests: wave mode refuses to serve on such a scheduler rather than corrupt
    answers. Lockstep never masks a queue."""
    from types import SimpleNamespace

    from panoengine.serve.engine_stage import SpliceServer

    def stage(*queues):
        sched = SimpleNamespace(**{q: _Queue() for q in queues})
        return SimpleNamespace(llm=SimpleNamespace(llm_engine=SimpleNamespace(
            engine_core=SimpleNamespace(scheduler=sched))))

    SpliceServer(stage("waiting", "kv_holding_waiting", "async_kv_waiting"), None, waves=2)
    SpliceServer(stage("waiting"), None, waves=0)
    with pytest.raises(RuntimeError, match="no kv_holding_waiting, async_kv_waiting"):
        SpliceServer(stage("waiting"), None, waves=2)


def test_a_vllm_without_the_grammar_switch_fails_the_stage_at_boot():
    """Without synchronous grammar compiles the stages' schedulers diverge: refuse to
    serve rather than corrupt answers."""
    from types import SimpleNamespace

    from panoengine.serve.engine_stage import compile_grammars_on_step_thread

    def llm(manager):
        return SimpleNamespace(llm_engine=SimpleNamespace(engine_core=SimpleNamespace(
            scheduler=SimpleNamespace(structured_output_manager=manager))))

    manager = SimpleNamespace(_use_async_grammar_compilation=True)
    compile_grammars_on_step_thread(llm(manager))
    assert manager._use_async_grammar_compilation is False
    with pytest.raises(RuntimeError, match="grammar"):
        compile_grammars_on_step_thread(llm(SimpleNamespace()))


@pytest.mark.parametrize(("took_s", "refused"), [(0.02, False), (0.5, True)],
                         ids=["within budget", "over budget"])
def test_a_grammar_is_refused_when_it_compiles_too_slowly(took_s, refused):
    """Every stage compiles a request's grammar on its step thread, where every request
    in flight waits for it: stage 0 compiles it first, off that thread, and refuses
    one that took longer than the budget."""
    import asyncio
    from concurrent.futures import ThreadPoolExecutor

    from panoengine.serve import engine_stage as es

    srv = es.SpliceServer.__new__(es.SpliceServer)
    srv._grammar_pool, srv._slow_grammars = ThreadPoolExecutor(max_workers=1), es.OrderedDict()
    ticks = iter([0.0, took_s])
    srv._clock = lambda: next(ticks)
    compiled = []
    srv._compile_grammar = compiled.append
    admit = {"structured_outputs": {"json": {"type": "object"}}}
    try:
        if refused:
            with pytest.raises(ValueError, match="500 ms to compile"):
                asyncio.run(srv.check_grammar(admit))
        else:
            asyncio.run(srv.check_grammar(admit))
        asyncio.run(srv.check_grammar({"structured_outputs": None}))   # nothing to compile
    finally:
        srv._grammar_pool.shutdown()
    assert compiled == [admit]


def test_lockstep_streams_each_steps_new_text_and_tokens(monkeypatch):
    """The engines report each step's new text and tokens only (output deltas), so
    stage 0 keeps no per-request history to leak when a request is aborted."""
    import contextlib
    import queue
    import threading
    from types import SimpleNamespace

    from panoengine.serve import engine_stage as es

    monkeypatch.setattr(es, "_HEARTBEAT_S", 0.01)
    steps = iter([[("Hel", [1], None)], [("lo", [2], "stop")]])
    idle = threading.Event()

    def step():
        return [SimpleNamespace(request_id="r0", finished=reason is not None, outputs=[
            SimpleNamespace(text=text, token_ids=ids, finish_reason=reason)])
            for text, ids, reason in next(steps, [])]

    def heartbeat():
        idle.set()
        raise _Stop

    srv = es.SpliceServer.__new__(es.SpliceServer)
    srv.inbox, srv.results, srv._aborts = queue.Queue(), {}, []
    srv._reload_lock, srv._pending_reload = threading.Lock(), None
    srv.stage = SimpleNamespace(down=None, ctl_broadcast=lambda f: None)
    srv.eng = SimpleNamespace(step=step, abort_request=lambda ids: None,
                              has_unfinished_requests=lambda: "r0" in srv.results)
    srv._admit, srv._heartbeat = (lambda admits: None), heartbeat
    q = srv.results["r0"] = queue.Queue()
    srv.inbox.put({"rid": "r0", "token_ids": [1], "max_tokens": 8})

    def run():
        with contextlib.suppress(_Stop):
            srv.run_first()

    threading.Thread(target=run, daemon=True).start()
    assert [q.get(timeout=5), q.get(timeout=5)] == [("Hel", [1], None), ("lo", [2], "stop")]
    assert idle.wait(5)


def test_a_serving_stage_builds_its_grammar_backend_before_any_request():
    """Building it reads the whole vocabulary (a few hundred ms): left to the first
    request with a grammar, that time counted against its compile budget on stage 0
    (a trivial schema was refused) and stalled the requests in flight on every stage."""
    from panoengine.serve.engine_stage import SpliceServer

    srv = SpliceServer.__new__(SpliceServer)
    compiled = []
    srv._compile_grammar = compiled.append
    srv.warm_grammar_backend()
    (admit,) = compiled
    assert admit["structured_outputs"] == {"json": {"type": "object"}}


def test_a_grammar_refused_as_too_slow_is_refused_again_without_compiling():
    """The first compile leaves the grammar in stage 0's cache: compiled again, an
    identical request would take no time there and be let through, while every
    other stage compiles it cold on its step thread."""
    import asyncio
    from concurrent.futures import ThreadPoolExecutor

    from panoengine.serve import engine_stage as es

    srv = es.SpliceServer.__new__(es.SpliceServer)
    srv._grammar_pool, srv._slow_grammars = ThreadPoolExecutor(max_workers=1), es.OrderedDict()
    ticks = iter([0.0, 0.5, 0.0, 0.0])   # a cold compile, then a cache hit
    srv._clock = lambda: next(ticks)
    compiled = []
    srv._compile_grammar = compiled.append
    admit = {"structured_outputs": {"json": {"type": "object", "properties": {"a": {}}}}}
    try:
        for _ in range(2):
            with pytest.raises(ValueError, match="500 ms to compile"):
                asyncio.run(srv.check_grammar(dict(admit)))
    finally:
        srv._grammar_pool.shutdown()
    assert len(compiled) == 1


async def _relay(events):
    """What a client gets when stage 0 relays `events` (vLLM's SSE chunks) as a stream:
    (status, body)."""
    import aiohttp
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    from panoengine.serve.stage_chat import relay_stream

    async def gen():
        for e in events:
            yield e

    async def handler(request):
        return await relay_stream(request, gen())

    app = web.Application()
    app.router.add_post("/", handler)
    async with TestServer(app) as srv, aiohttp.ClientSession() as s:
        async with s.post(srv.make_url("/")) as r:
            return r.status, await r.text()


def test_a_stream_refused_before_its_first_token_gets_an_http_error():
    """A request refused before generating (a grammar too slow to compile, say) gets
    its status, as a whole answer does, not a 200 stream carrying an error event."""
    import asyncio
    import json

    error = {"error": {"message": "takes 500 ms to compile", "type": "BadRequestError",
                       "param": None, "code": 400}}
    status, body = asyncio.run(_relay([f"data: {json.dumps(error)}\n\n", "data: [DONE]\n\n"]))
    assert (status, json.loads(body)) == (400, error)


def test_a_stream_is_relayed_whole():
    import asyncio

    events = ['data: {"choices": [{"delta": {"content": "hi"}}]}\n\n', "data: [DONE]\n\n"]
    assert asyncio.run(_relay(events)) == (200, "".join(events))


def _stage_engine_kwargs(tmp_path, monkeypatch, **stage_kw) -> dict:
    """The kwargs a stage builds its vLLM engine with (a fake vllm.LLM), and under
    `formats` vLLM's image formats when it was built."""
    pytest.importorskip("torch")
    import json
    import sys
    from types import ModuleType

    from panoengine.serve import engine_stage

    built = []
    fake = ModuleType("vllm")
    image = ModuleType("vllm.multimodal.image")
    image.ALLOWED_IMAGE_FORMATS = ("ICNS", "PCD", "PNG")
    fake.LLM = lambda **kw: built.append({**kw, "formats": image.ALLOWED_IMAGE_FORMATS})
    monkeypatch.setitem(sys.modules, "vllm", fake)
    monkeypatch.setitem(sys.modules, "vllm.multimodal.image", image)
    monkeypatch.setattr(engine_stage, "compile_grammars_on_step_thread",
                        lambda llm: None)
    (tmp_path / "config.json").write_text(json.dumps({"panofabric_stage": {
        "engine_mode": True, "layer_start": 0, "layer_end": 2,
        "num_source_layers": 2}}))
    engine_stage.EngineStage(tmp_path, **stage_kw)
    return built[0]


def test_every_stage_engine_names_xgrammar_its_grammar_backend(tmp_path, monkeypatch):
    """Every stage's engine names xgrammar, the backend its grammar warm-up selects
    under `auto` anyway: a schema only another backend compiles is refused as
    unsupported when the request is validated."""
    kwargs = _stage_engine_kwargs(tmp_path, monkeypatch, reasoning_parser="qwen3")
    assert kwargs["structured_outputs_config"] == {"backend": "xgrammar"}
    assert kwargs["reasoning_parser"] == "qwen3"


def test_every_stage_engine_refuses_image_links_and_video(tmp_path, monkeypatch):
    """vLLM's defaults would fetch an image link from any host and take video."""
    kwargs = _stage_engine_kwargs(tmp_path, monkeypatch)
    assert kwargs["allowed_media_domains"] == ["links-disabled/use-data-urls"]
    assert kwargs["limit_mm_per_prompt"] == {"video": 0}


def test_every_stage_engine_is_built_with_four_image_formats(tmp_path, monkeypatch):
    """Narrowed before the engine is built (image_formats.py)."""
    assert _stage_engine_kwargs(tmp_path, monkeypatch)["formats"] == (
        "PNG", "JPEG", "WEBP", "GIF")
