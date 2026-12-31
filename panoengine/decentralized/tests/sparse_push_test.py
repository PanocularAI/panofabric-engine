# Copyright (c) Panocular AI.
#
# Sparse pushes with error feedback: a push sends only the values largest in
# magnitude of each tensor, as int8, and keeps what it leaves out for that
# fragment's next push. Checked on hand-made tensors, on the wire, against an
# older server, and through restarts against an oracle like rejoin_test's:
# window k moves the first half of every tensor by 127 * 3**k (a push at
# fraction 1/2 sends exactly those, and int8 holds them exactly) and the second
# half by 1 (never sent: it stays far below the first half). So the server's
# first halves must be exactly minus the sum of every window, their base-3
# digits say how often each landed, the second halves stay 0, and the workers'
# residuals hold exactly 1 for each window they trained.

import io
import json
import logging
import urllib.error
import urllib.request
from unittest.mock import patch

import pytest
import torch
from torch import nn

from panoengine.decentralized import async_diloco
from panoengine.decentralized.async_diloco import (
    _MAX_SPARSE_PUSH,
    _read_sparse_int8,
    _sparse_push,
    _sparsify_int8,
)
from panoengine.decentralized.heloco import HeLoCoOptimizer, HeLoCoServer
from panoengine.decentralized.tests.rejoin_test import (  # noqa: F401 (_no_backoff: autouse)
    _LOOPS,
    _client,
    _drained,
    _digits,
    _model,
    _no_backoff,
    _restart,
    _server,
    _unanswered_push,
    _unsent,
    _Windows,
)
from panoengine.decentralized.tests.ride_out_test import _leave, _worker


@pytest.fixture(autouse=True)
def _half_of_each_tensor(monkeypatch):
    """The oracle pushes half of every tensor, more than a worker may (it
    would save no bytes); that limit has a test of its own."""
    monkeypatch.setattr(async_diloco, "_MAX_SPARSE_PUSH", 1.0)


def test_a_fraction_that_saves_nothing_or_a_tensor_too_big_is_refused(monkeypatch):
    monkeypatch.setattr(async_diloco, "_MAX_SPARSE_PUSH", _MAX_SPARSE_PUSH)
    with pytest.raises(ValueError, match="saves nothing"):
        _sparse_push(_MAX_SPARSE_PUSH, [4])
    with pytest.raises(ValueError, match="32-bit"):
        _sparse_push(0.01, [4, 2**31 + 1])
    assert _sparse_push(0.01, [2**31]) == 0.01
    assert _sparse_push(0.0, [2**31 + 1]) == 0.0  # off: whole pushes only


# --------------------------------------------------------------------------- #
# What a push sends and what it keeps                                          #
# --------------------------------------------------------------------------- #


def test_a_push_sends_the_largest_values_of_each_tensor_and_keeps_the_rest():
    x = torch.tensor(
        [0.5, -127.0, 3.25, 0.0] + [2.0, -1.0, 127.0] + [127.0, 0.25, 0.125, 0.0]
    )
    sent, body = _sparsify_int8(x, [4, 3, 4], 0.5)
    # Two values of each tensor, int8 at scale 1: 3.25 goes as 3, and 0.25
    # rounds to 0, so the last tensor sends one value.
    assert sent.tolist() == [0, -127, 3, 0] + [2, 0, 127] + [127, 0, 0, 0]
    assert (x - sent).tolist() == [0.5, 0, 0.25, 0] + [0, -1, 0] + [0, 0.25, 0.125, 0]
    assert len(body) == 3 * 4 + 3 * 4 + 5 * (2 + 2 + 1)  # scales, counts, values


def test_what_pushes_send_and_keep_adds_up_to_every_window():
    """Many pushes of random windows: what they sent plus what the last one
    kept is the sum of the windows, and every value is sent at some point."""
    torch.manual_seed(0)
    numels = [300, 50, 7]
    residual = torch.zeros(sum(numels))
    total = torch.zeros(sum(numels), dtype=torch.float64)
    total_sent = torch.zeros_like(total)
    ever = torch.zeros(sum(numels), dtype=torch.bool)
    for _ in range(200):
        window = torch.randn(sum(numels))
        whole = window + residual
        sent, _ = _sparsify_int8(whole, numels, 0.05)
        residual = whole - sent
        total += window.double()
        total_sent += sent.double()
        ever |= sent != 0
    torch.testing.assert_close(total_sent + residual.double(), total, rtol=0, atol=1e-4)
    assert ever.all()


def test_a_big_tensor_sends_about_its_fraction_largest_first():
    """Past ``_PICK_SAMPLE`` values the threshold comes from a sample: about
    the fraction is sent, every value sent is larger than every one kept, and
    the server reads back exactly what the worker counts as sent."""
    torch.manual_seed(4)
    x = torch.randn(200_000)
    sent, body = _sparsify_int8(x, [x.numel()], 0.01)
    picked = sent != 0
    assert 1800 < picked.sum() < 2200
    assert x[picked].abs().min() >= x[~picked].abs().max()
    got = torch.empty_like(x)
    _read_sparse_int8(io.BytesIO(body), [x.numel()], [got])
    assert torch.equal(got, sent)


def test_a_sparse_body_reads_back_bit_for_bit():
    torch.manual_seed(1)
    numels = [1000, 3, 64, 5]
    x = torch.randn(sum(numels))
    x[-5:] = 0.0  # a tensor with nothing to send
    sent, body = _sparsify_int8(x, numels, 0.1)
    got = torch.full_like(x, float("nan"))
    _read_sparse_int8(io.BytesIO(body), numels, list(got.split(numels)))
    assert torch.equal(got, sent)
    assert [int((t != 0).sum()) for t in sent.split(numels)] == [100, 1, 7, 0]


@pytest.mark.parametrize(
    "count, position, error",
    [(5, 0, "5 values sent of a tensor of 4"), (1, 4, "outside"), (1, -1, "outside")],
)
def test_a_sparse_body_with_a_bad_position_is_refused(count, position, error):
    body = (
        torch.ones(1).numpy().tobytes()
        + torch.tensor([count], dtype=torch.int32).numpy().tobytes()
        + torch.full((count,), position, dtype=torch.int32).numpy().tobytes()
        + torch.ones(count, dtype=torch.int8).numpy().tobytes()
    )
    with pytest.raises(ValueError, match=error):
        _read_sparse_int8(io.BytesIO(body), [4], [torch.zeros(4)])


# --------------------------------------------------------------------------- #
# On the wire                                                                  #
# --------------------------------------------------------------------------- #


@pytest.fixture
def built(monkeypatch):
    """Every sparse push a worker builds: (sent, body)."""
    real, out = async_diloco._sparsify_int8, []

    def record(*args):
        out.append(real(*args))
        return out[-1]

    monkeypatch.setattr(async_diloco, "_sparsify_int8", record)
    return out


def _flat(server) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in server._model.parameters()])


@pytest.mark.parametrize("grace_period", [0.0, 0.2])
def test_the_server_applies_exactly_what_a_sparse_push_sent(grace_period, built):
    """The streaming read (no grace window) and the batched one: the server
    moves by what the push sent, bit for bit; the worker keeps the rest."""
    torch.manual_seed(2)
    server = _server(grace_period=grace_period)
    try:
        client = _client(server, sparse_push=0.25)
        client.pull()
        assert client._server_sparse
        local = {n: torch.randn_like(t) for n, t in client._global_params.items()}
        window = client._baseline_flat() - torch.cat(
            [local[n].reshape(-1) for n in client._param_names]
        )
        client.push(local)
        [(sent, _)] = built
        assert torch.equal(_flat(server), -sent)
        assert torch.equal(client._residual[0], window - sent)
    finally:
        server.shutdown()


def test_heloco_compares_a_sparse_push_with_its_momentum_where_it_sent():
    """A push that sends 1% of a tensor, along the momentum where it sends and
    twice its size: against the whole momentum it is nearly orthogonal
    (cosine about 0.1), and block correction would take about half of it away;
    where it sent, it is aligned and passes whole. The same tensor sent as int8
    is still corrected as before."""
    torch.manual_seed(3)
    model = nn.Linear(100, 100, bias=False)
    server = HeLoCoServer(model, HeLoCoOptimizer(model.parameters(), lr=1.0), port=0)
    try:
        m = torch.randn(100, 100)
        server._outer_optimizer.state[model.weight]["m"] = m
        push = {"weight": 20 * m * (torch.rand(100, 100) < 0.01)}
        with patch.object(server, "_commit_step_locked") as commit:
            server._apply_one(push, 0, None, "sparse_int8")
            server._apply_one(push, 0, None, "int8")
        (sparse, *_), _ = commit.call_args_list[0]
        (dense, *_), _ = commit.call_args_list[1]
        assert torch.equal(sparse["weight"], push["weight"])
        assert (dense["weight"] - push["weight"]).norm() > 0.4 * push["weight"].norm()
    finally:
        server.shutdown()


def _posted(real, posts, older=False):
    """urlopen that notes each POST as (its header line, all its bytes);
    ``older``: the replies of a server from before sparse pushes (they do not
    say "sparse")."""

    def urlopen(request, *args, **kwargs):
        if not isinstance(request, urllib.request.Request) or request.get_method() != "POST":
            return real(request, *args, **kwargs)
        data = bytes(request.data)
        posts.append((json.loads(data.partition(b"\n")[0]), data))
        if not older:
            return real(request, *args, **kwargs)
        with real(request, *args, **kwargs) as resp:
            line, _, rest = resp.read().partition(b"\n")
        head = json.loads(line)
        head.pop("sparse")
        return io.BytesIO((json.dumps(head) + "\n").encode() + rest)

    return urlopen


def test_a_sparse_push_counts_the_bytes_it_sent(built, caplog):
    server = _server()
    try:
        client = _client(server, sparse_push=0.5)
        client.pull()
        posts = []
        with caplog.at_level(logging.INFO, logger=async_diloco.__name__):
            with patch("urllib.request.urlopen", side_effect=_posted(urllib.request.urlopen, posts)):
                _SparseWindows().push(client)
        [(head, data)] = posts
        [(_, body)] = built
        assert head["dtype"] == "sparse_int8"
        assert data.partition(b"\n")[2] == body
        metrics = [r.getMessage() for r in caplog.records if r.getMessage().startswith("PFMETRICS")]
        assert [json.loads(m.split(" ", 1)[1])["comm/bytes_up"] for m in metrics] == [len(data)]
    finally:
        server.shutdown()


# --------------------------------------------------------------------------- #
# Against the oracle                                                           #
# --------------------------------------------------------------------------- #


def _pattern(t: torch.Tensor, big: float, small: float = 1.0) -> torch.Tensor:
    """``big`` on the first half of ``t``'s values, ``small`` on the rest."""
    d = torch.full((t.numel(),), small)
    d[: t.numel() // 2] = big
    return d.view(t.shape)


class _SparseWindows(_Windows):
    """Window k moves the first half of every tensor by 127 * 3**k and the
    second half by 1. ``total`` sums the first, ``small`` counts the windows."""

    def __init__(self) -> None:
        super().__init__()
        self.small = 0

    def push(self, client, fragment=None, *, count=True):
        big = 127.0 * 3.0 ** self.k
        self.k += 1
        self.total += big
        self.small += 1
        names = client._scope_names(fragment)
        held = getattr(client, "held", {})
        local = {
            n: held.get(n, client._global_params[n]) - _pattern(client._global_params[n], big)
            for n in names
        }
        try:
            got = client.push(local, fragment=fragment)
        except Exception:
            client.held = {**held, **local}
            raise
        client.held = {n: t for n, t in held.items() if n not in names}
        return got


def _halves(server, client=None, fragment=None):
    """The one value every first half, and every second half, holds on the
    server (of one fragment)."""
    params = dict(server._model.named_parameters())
    names = list(params) if fragment is None else client._scope_names(fragment)
    flat = [params[n].detach().reshape(-1) for n in names]
    first = torch.cat([t[: t.numel() // 2] for t in flat]).unique()
    second = torch.cat([t[t.numel() // 2 :] for t in flat]).unique()
    assert first.numel() == 1 and second.numel() == 1, (first, second)
    return float(first[0]), float(second[0])


def _kept(client, fragment=None) -> float:
    """What a worker's residual holds for a fragment: 0 on every first half and
    one value on every second half, returned."""
    residual = client._residual.get(fragment or 0)
    if residual is None:
        return 0.0
    names = client._scope_names(fragment)
    chunks = residual.split([client._global_params[n].numel() for n in names])
    assert all(not c[: c.numel() // 2].any() for c in chunks)
    kept = torch.cat([c[c.numel() // 2 :] for c in chunks]).unique()
    assert kept.numel() == 1, kept
    return float(kept[0])


def _assert_oracle(server, windows, clients, fragment=None) -> None:
    first, second = _halves(server, clients[0], fragment)
    assert first == -windows.total, (
        f"windows landed {_digits(first / 127)} times, "
        f"expected {_digits(-windows.total / 127)}"
    )
    assert second == 0.0
    assert sum(_kept(c, fragment) for c in clients) == windows.small


@pytest.mark.parametrize("landed", [True, False])
def test_a_sparse_push_whose_reply_never_came_is_sent_again_as_it_was(landed):
    """It landed and its reply was lost, or it never arrived: either way it is
    sent again at the next push, as the same bytes, and lands once."""
    server, w = _server(), _SparseWindows()
    try:
        client = _client(server, sparse_push=0.5)
        client.pull()
        if landed:
            _unanswered_push(client, w)
        else:
            gone = urllib.error.URLError(ConnectionRefusedError(111, "refused"))
            with patch("urllib.request.urlopen", side_effect=gone):
                with pytest.raises(urllib.error.URLError):
                    w.push(client)
        body = client._unacked.wire
        posts = []
        with patch("urllib.request.urlopen", side_effect=_posted(urllib.request.urlopen, posts)):
            w.push(client)
        (again, data), _ = posts
        assert again["resend"] == 1 and data.partition(b"\n")[2] == body
        _assert_oracle(server, w, [client])
    finally:
        server.shutdown()


def test_a_sparse_push_dropped_by_the_server_gives_back_what_it_kept():
    """Never arrived, then refused as malformed when sent again: dropped, and
    the next push (from the same baseline) carries its window; what the
    worker kept from before it is kept again, and not counted twice."""
    server, w = _server(), _SparseWindows()
    try:
        client = _client(server, sparse_push=0.5)
        client.pull()
        w.push(client)
        gone = urllib.error.URLError(ConnectionRefusedError(111, "refused"))
        with patch("urllib.request.urlopen", side_effect=gone):
            with pytest.raises(urllib.error.URLError):
                w.push(client)
        real, calls = urllib.request.urlopen, {"n": 0}

        def refuse_once(request, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise urllib.error.HTTPError(server.address(), 400, "malformed", {}, None)
            return real(request, *args, **kwargs)

        with patch("urllib.request.urlopen", side_effect=refuse_once):
            w.push(client)
        assert client._unacked is None
        _assert_oracle(server, w, [client])
    finally:
        server.shutdown()


@pytest.mark.parametrize("kind", ["sgd", "heloco"])
def test_sparse_windows_through_a_restart_land_once(kind, tmp_path):
    """rejoin_test's rolled-back window, sparse: A's window after the save
    (B adopted it too) is sent again by A alone, as it was sent; neither
    worker's residual is sent twice or lost."""
    path, w = str(tmp_path / "s.pt"), _SparseWindows()
    server = _server(path, kind)
    a, b = _client(server, sparse_push=0.5), _client(server, sparse_push=0.5)
    a.pull()
    w.push(a)
    server.save_checkpoint(path)
    b.pull(), a.pull()
    w.push(a), w.push(b)  # rolled back by the restore
    b.pull()
    server = _restart(server, path, kind, a, b)
    try:
        w.push(a), w.push(b)
        _assert_oracle(server, w, [a, b])
    finally:
        server.shutdown()


@pytest.mark.parametrize("kind", ["sgd", "heloco"])
def test_sparse_fragments_each_send_their_own_lost_pushes(kind, tmp_path):
    path = str(tmp_path / "s.pt")
    server = _server(path, kind, num_fragments=2)
    a = _client(server, num_fragments=2, sparse_push=0.5)
    b = _client(server, num_fragments=2, sparse_push=0.5)
    per = [_SparseWindows(), _SparseWindows()]  # one oracle per fragment
    a.pull(), b.pull()
    per[0].push(a, 0), per[1].push(a, 1), per[0].push(b, 0)
    server.save_checkpoint(path)
    per[1].push(b, 1), per[0].push(a, 0), per[1].push(a, 1)
    server = _restart(server, path, kind, a, b, num_fragments=2)
    try:
        per[0].push(a, 0)  # refused; fragment 0's lost push goes now
        per[1].push(b, 1)
        per[0].push(b, 0)
        per[1].push(a, 1)  # fragment 1's lost push rides on this one
        for f in (0, 1):
            _assert_oracle(server, per[f], [a, b], f)
    finally:
        server.shutdown()


def test_an_older_server_gets_whole_pushes_with_what_sparse_ones_kept():
    """The server is replaced by one from before sparse pushes: the worker
    sends it whole pushes, and the next one carries what its sparse pushes
    kept, so nothing is lost."""
    server, w = _server(), _SparseWindows()
    try:
        client = _client(server, sparse_push=0.5)
        client.pull()
        w.push(client), w.push(client)
        assert _kept(client) == 2.0
        posts = []
        with patch("urllib.request.urlopen", side_effect=_posted(urllib.request.urlopen, posts, older=True)):
            client.pull()
            w.push(client)
        assert [h.get("dtype") for h, _ in posts] == [None, "float32"]  # pull, push
        assert client._residual == {}
        assert _halves(server) == (-w.total, -3.0)
    finally:
        server.shutdown()


def _train_halves(worker, big: float) -> None:
    """One step (a window) moving each tensor by ``_pattern(big)``, which a
    push at weight w sends as ``w * big``, keeping ``w`` per window."""
    opt = worker._inner_optimizer
    opt.zero_grad()
    for p in worker._model.parameters():
        p.grad = _pattern(p, big)
    opt.step()


def test_sparse_pushes_are_weighted_once_by_their_tokens():
    """ride_out_test's weighting: A trains 3 tokens a step, B 1, so B's pushes
    weigh 0.5 once both counts are in. A push weighs the window it trained,
    then adds what earlier ones kept, already weighted: B keeps 1 + 0.5 + 0.5,
    not its residual halved again."""
    server = _server()
    a = _worker(server, tokens_per_step=3, sparse_push=0.5)
    b = _worker(server, tokens_per_step=1, sparse_push=0.5)
    try:
        for w, k in ((a, 0), (b, 1), (a, 2), (b, 3), (b, 4)):
            _train_halves(w, 127.0 * 3.0**k)
        weighted = 127.0 * (1 + 3 + 9) + 0.5 * 127.0 * (27 + 81)
        assert _halves(server) == (-weighted, 0.0)
        assert (_kept(a), _kept(b)) == (2.0, 2.0)
    finally:
        _leave(a, b)
        server.shutdown()


def _trainers(server, num_fragments, sync_every=2, **kwargs):
    """rejoin_test's training-loop workers, a window of two steps, sparse."""
    models = [_model() for _ in range(2)]
    return [
        async_diloco.AsyncDiLoCo(
            server.address(), m, torch.optim.SGD(m.parameters(), lr=1.0),
            sync_every=sync_every, wire_bf16=False, num_fragments=num_fragments,
            sparse_push=0.5, **kwargs,
        )
        for m in models
    ]


def _loop_step(trainer, v, big, small) -> None:
    """One inner step: ``_pattern(127 * v)`` on every fragment but the one in
    flight (its adopt overwrites what is trained on it meanwhile). ``big[f]``
    and ``small[f]`` sum what fragment f's halves moved: the oracle."""
    busy = trainer._inflight.fragment if trainer._inflight is not None else None
    frags = trainer._num_fragments
    trainer._inner_optimizer.zero_grad()
    for f in range(frags):
        on = f != busy
        for name in trainer._scope_names(f if frags > 1 else None):
            p = trainer._params_by_name[name]
            p.grad = _pattern(p, 127.0 * v * on, float(on))
        big[f] += 127.0 * v * on
        small[f] += on
    trainer._inner_optimizer.step()


def _assert_trained(server, trainers, big, small, drained=()) -> None:
    """First halves: every step exactly once. Second halves: on the server
    (sent whole at the end) or still kept, each step once. Less what was
    trained and never sent (rejoin_test's _sent), but on the fragments whose
    push each worker's exit ``drained``."""
    frags = trainers[0]._num_fragments
    for f in range(frags):
        frag = f if frags > 1 else None
        first, second = _halves(server, trainers[0], frag)
        unsent = [
            _unsent(t, frag) for t, d in zip(trainers, drained or [None] * len(trainers))
            if d != f
        ]
        big_unsent = sum(_one([c[: c.numel() // 2] for c in u]) for u in unsent)
        small_unsent = sum(_one([c[c.numel() // 2 :] for c in u]) for u in unsent)
        assert first == -(big[f] - big_unsent), f
        kept = sum(_kept(t, frag) for t in trainers)
        assert -second + kept == small[f] - small_unsent, f


def _one(chunks) -> float:
    vals = torch.cat(chunks).unique()
    assert vals.numel() == 1, vals
    return float(vals[0])


@pytest.mark.parametrize("num_fragments, sync_every, delay, rounds", _LOOPS)
def test_the_training_loop_worker_sends_sparse_through_a_restart(
    num_fragments, sync_every, delay, rounds, tmp_path
):
    """rejoin_test's training-loop worker (whole model and fragments) with
    sparse pushes: every step's first halves land exactly once across a
    restart, and the residuals hold every second half trained."""
    path = str(tmp_path / "s.pt")
    server = _server(path, num_fragments=num_fragments)
    trainers = _trainers(server, num_fragments, sync_every, fragment_sync_delay=delay)
    big, small, v = [0.0] * num_fragments, [0.0] * num_fragments, 0.0
    try:
        for t in trainers:
            t.__enter__()
        for round_ in range(rounds):
            if round_ == 3:
                server.save_checkpoint(path)
            if round_ == 6:
                server = _restart(server, path, "sgd", *trainers, num_fragments=num_fragments)
            for t in trainers:
                for _ in range(2):  # one window (of a fragment, with eight)
                    v += 1.0
                    _loop_step(t, v, big, small)
        drained = _drained(trainers)
    finally:
        for t in trainers:
            t.__exit__(None, None, None)
    try:
        _assert_trained(server, trainers, big, small, drained)
    finally:
        server.shutdown()


def test_what_a_sparse_worker_still_owes_is_sent_whole_at_its_end(tmp_path):
    """rejoin_test's worker that still owes a fragment's lost pushes when it
    stops: on a clean exit it sends them whole, with what that fragment's
    sparse pushes left out, since no later push would carry the rest."""
    path = str(tmp_path / "s.pt")
    server = _server(path, num_fragments=2)
    trainers = _trainers(server, 2)
    big, small, v = [0.0, 0.0], [0.0, 0.0], 0.0
    for t in trainers:
        t.__enter__()
    for step in range(8):
        if step == 3:
            server.save_checkpoint(path)
        for t in trainers:
            v += 1.0
            _loop_step(t, v, big, small)
    for t in trainers:
        t._inflight.thread.join()  # landed before the server died
    server = _restart(server, path, "sgd", *trainers, num_fragments=2)
    for t in trainers:
        v += 1.0
        _loop_step(t, v, big, small)  # refused: sends that fragment's own again
        t._inflight.thread.join()
        assert len(t._owed) == 1  # the other fragment's wait for its next push
    owed = [next(iter(t._owed)) for t in trainers]
    for t in trainers:
        t.__exit__(None, None, None)
    try:
        assert all(not t._owed and t._unacked is None for t in trainers)
        assert all(f not in t._residual for t, f in zip(trainers, owed))
        _assert_trained(server, trainers, big, small)
    finally:
        server.shutdown()
