# Copyright (c) Panocular AI.
#
# Surviving a parameter-server restart: exactly-once pushes (push ids, re-sent
# pushes) and a worker's own lost pushes sent again after a restore, checked
# against an oracle. Outer SGD lr=1 without momentum (or HeLoCo with momentum 0
# and rho 1, which is the same on these inputs), a model that starts at zero,
# and windows that move every parameter by 3**k: every sum is exact in fp32, so
# the server's final model must be exactly minus the sum of every window, and
# its base-3 digits say how often each window landed.

import io
import json
import random
import threading
import time
import urllib.error
import urllib.request
from unittest.mock import patch

import pytest
import torch
from torch import nn, optim

from panoengine.decentralized import async_diloco
from panoengine.decentralized.async_diloco import (
    _OwnPushes,
    AsyncDiLoCo,
    AsyncDiLoCoServer,
    ParameterServerSavesFailing,
)
from panoengine.decentralized.heloco import HeLoCoOptimizer, HeLoCoServer
from panoengine.decentralized.parameter_server import HeLoCoRLClient, param_metadata


@pytest.fixture(autouse=True)
def _no_backoff(monkeypatch):
    """The client's 1 s / 2 s waits before sending a push again."""
    monkeypatch.setattr(async_diloco.time, "sleep", lambda s: None)


def _model() -> nn.Module:
    """Eight parameter tensors, so up to eight fragments of one each."""
    model = nn.Sequential(nn.Linear(3, 4), nn.Linear(4, 2), nn.Linear(2, 2), nn.Linear(2, 2))
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
    return model


def _server(path=None, kind="sgd", **kwargs) -> AsyncDiLoCoServer:
    model = _model()
    kwargs.setdefault("checkpoint_every", 1000)  # saves only where a test makes one
    if kind == "heloco":
        return HeLoCoServer(
            model, HeLoCoOptimizer(model.parameters(), lr=1.0, momentum=0.0),
            rho=1.0, port=0, checkpoint_path=path, **kwargs,
        )
    return AsyncDiLoCoServer(
        model, optim.SGD(model.parameters(), lr=1.0), port=0,
        checkpoint_path=path, **kwargs,
    )


def _client(server, **kwargs) -> HeLoCoRLClient:
    names, shapes, dtypes = param_metadata(_model())
    return HeLoCoRLClient(server.address(), names, shapes, dtypes, **kwargs)


def _restart(server, path, kind, *clients, **kwargs) -> AsyncDiLoCoServer:
    """The hub process dies and a new one starts from the save on disk."""
    server.shutdown()
    new = _server(path, kind, **kwargs)
    for c in clients:
        c._server_address = new.address()
    return new


class _Windows:
    """Window k moves every parameter by 3**k; ``total`` is the oracle."""

    def __init__(self, first: int = 0) -> None:
        self.k, self.total = first, 0.0

    def push(self, client, fragment=None, *, count=True):
        """Train one window and push it. It starts from the client's baseline,
        or from the parameters a failed push left the trainer on."""
        v = 3.0 ** self.k
        self.k += 1
        if count:
            self.total += v
        names = client._scope_names(fragment)
        held = getattr(client, "held", {})
        local = {n: held.get(n, client._global_params[n]) - v for n in names}
        try:
            got = client.push(local, fragment=fragment)
        except Exception:
            client.held = {**held, **local}
            raise
        client.held = {n: t for n, t in held.items() if n not in names}
        return got


def _value(server, client=None, fragment=None) -> float:
    """The one value every parameter (of a fragment) holds on the server."""
    params = dict(server._model.named_parameters())
    names = list(params) if fragment is None else client._scope_names(fragment)
    vals = torch.cat([params[n].detach().reshape(-1) for n in names]).unique()
    assert vals.numel() == 1, vals
    return float(vals[0])


def _digits(total: float) -> list:
    """Base-3 digits of a sum of windows: how often each one landed."""
    n, out = int(-total), []
    while n:
        n, d = divmod(n, 3)
        out.append(d)
    return out


def _assert_oracle(got: float, windows: _Windows) -> None:
    assert got == -windows.total, (
        f"windows landed {_digits(got)} times, expected {_digits(-windows.total)}"
    )


# --------------------------------------------------------------------------- #
# The rule: which of its own pushes a worker sends again                      #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("seed", range(400))
def test_own_pushes_match_what_the_restore_lost(seed):
    """Random interleavings of commits by three workers, save claims (at the
    current revision, one at a time, as the server makes them), finishes,
    failures and replies; then a restore at the last finished save, or at the
    one still announcing itself whose file is already in place. Each worker
    must name exactly its replied pushes after the restore point."""
    rng = random.Random(seed)
    workers, n = 3, 60
    own = [_OwnPushes() for _ in range(workers)]
    replied = [[] for _ in range(workers)]  # (revision, k)
    inflight = [None] * workers
    revision, saved, saving, failed, k = 0, None, None, 0, 0
    stopped = set()
    for _ in range(rng.randint(1, 3 * n)):
        ev = rng.choice(["commit", "commit", "reply", "reply", "claim", "finish", "fail"])
        idle = [w for w in range(workers) if inflight[w] is None and w not in stopped]
        busy = [w for w in range(workers) if inflight[w] is not None]
        if ev == "commit" and idle and k < n:
            revision += 1
            inflight[rng.choice(idle)] = (revision, k)
            k += 1
        elif ev == "reply" and busy:
            w = rng.choice(busy)
            rev, kk = inflight[w]
            inflight[w] = None
            one_hot = torch.zeros(n)
            one_hot[kk] = 1.0
            try:
                own[w].note(rev, 0, one_hot, saved, saving)
            except ParameterServerSavesFailing:
                assert failed >= 2  # only failed saves pile groups up
                stopped.add(w)
                continue
            replied[w].append((rev, kk))
        elif ev == "claim" and saving is None:
            saving = revision
        elif ev == "finish" and saving is not None:
            saved, saving = saving, None
        elif ev == "fail" and saving is not None:
            saving, failed = None, failed + 1
    restored = saved or 0
    if saving is not None and rng.random() < 0.5:
        restored = saving  # the file is in place, the announcement was not made
    for w in set(range(workers)) - stopped:
        expected = torch.zeros(n)
        for rev, kk in replied[w]:
            if rev > restored:
                expected[kk] = 1.0
        got = own[w].lost_since(restored).get(0, torch.zeros(n))
        assert torch.equal(got, expected), (w, restored)


def test_more_failed_saves_than_allowed_stop_the_worker():
    own = _OwnPushes()
    g = torch.ones(2)
    own.note(1, 0, g, None, 1)  # claim 1
    own.note(2, 0, g, None, None)  # claim 1 failed
    own.note(3, 0, g, None, 3)  # claim 3
    own.note(4, 0, g, None, None)  # failed too
    own.note(5, 0, g, None, 5)  # claim 5: 3 groups, still allowed
    assert [grp.claim for grp in own.groups] == [1, 3, 5]
    with pytest.raises(ParameterServerSavesFailing, match="saves keep failing"):
        own.note(6, 0, g, None, None)


# --------------------------------------------------------------------------- #
# Exactly-once pushes                                                          #
# --------------------------------------------------------------------------- #


def test_a_push_whose_reply_was_lost_is_applied_once():
    """The server commits, the connection drops before the reply: the client
    sends the same push again and the server does not apply it twice."""
    server, w = _server(), _Windows()
    try:
        client = _client(server)
        client.pull()
        real, calls = urllib.request.urlopen, {"n": 0}

        def drop_after_commit(request, *args, **kwargs):
            calls["n"] += 1
            resp = real(request, *args, **kwargs)  # the server has committed
            if calls["n"] == 1:
                resp.close()
                raise ConnectionResetError("reply lost")
            return resp

        with patch("urllib.request.urlopen", side_effect=drop_after_commit):
            got = w.push(client)
        assert calls["n"] == 2
        assert server.status()["applied_pushes"] == 1
        _assert_oracle(_value(server), w)
        assert all(float(t.unique()) == -w.total for t in got.values())
    finally:
        server.shutdown()


def test_a_flaky_server_keeps_the_window():
    """Refused twice, then up: the push lands, no window is dropped."""
    server, w = _server(), _Windows()
    try:
        client = _client(server)
        client.pull()
        real, calls = urllib.request.urlopen, {"n": 0}

        def flaky(request, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] <= 2:
                raise urllib.error.URLError(ConnectionRefusedError(111, "refused"))
            return real(request, *args, **kwargs)

        with patch("urllib.request.urlopen", side_effect=flaky):
            w.push(client)
        assert calls["n"] == 3 and client._unacked is None
        _assert_oracle(_value(server), w)
    finally:
        server.shutdown()


def test_an_older_server_gets_no_push_twice():
    """A server that never said it dedups push ids: no second try."""
    server = _server()
    try:
        client = _client(server)
        client.pull()
        client._server_rejoin = False
        with patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.URLError(ConnectionRefusedError(111, "refused")),
        ) as opened:
            with pytest.raises(urllib.error.URLError):
                _Windows().push(client)
        assert opened.call_count == 1
    finally:
        server.shutdown()


def test_a_copy_sent_while_the_first_waits_in_a_grace_batch_is_applied_once():
    """The first copy waits in a grace batch when the re-sent one arrives: both
    join the batch, the commit skips the second."""
    model = _model()
    server = AsyncDiLoCoServer(
        model, optim.SGD(model.parameters(), lr=1.0), port=0, grace_period=0.3
    )
    try:
        # Another worker in the run, not yet heard pushing: the batch waits for it.
        urllib.request.urlopen(
            f"{server.heartbeat_address()}?worker_id=other", timeout=5
        ).read()
        flat = torch.ones(sum(p.numel() for p in model.parameters()))
        replies = []

        def push():
            replies.append(server._handle_sync(
                is_full_sync=True, worker_speed=1.0, baseline_revision=0,
                flat_grads=flat.clone(), worker_id="w", push_id=1,
            )[0])

        threads = [threading.Thread(target=push) for _ in range(2)]
        threads[0].start()
        time.sleep(0.05)
        threads[1].start()
        for t in threads:
            t.join()
        assert server.status()["revision"] == 1
        assert _value(server) == -1.0
        assert [r["committed"] for r in replies] == [1, 1]
    finally:
        server.shutdown()


# --------------------------------------------------------------------------- #
# Restores, against the oracle                                                 #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("kind", ["sgd", "heloco"])
def test_a_kept_window_is_not_applied_again(kind, tmp_path):
    """B's window is in the save, A's is not: after the restore A sends its
    own lost window again, B sends nothing old."""
    path, w = str(tmp_path / "s.pt"), _Windows()
    server = _server(path, kind)
    a, b = _client(server), _client(server)
    a.pull(), b.pull()
    w.push(b)
    server.save_checkpoint(path)
    w.push(a)
    server = _restart(server, path, kind, a, b)
    try:
        w.push(a), w.push(b)
        _assert_oracle(_value(server), w)
        assert server.status()["applied_pushes"] == 3  # 1 kept + 2 fresh pushes
    finally:
        server.shutdown()


@pytest.mark.parametrize("kind", ["sgd", "heloco"])
def test_a_rolled_back_window_both_workers_saw_lands_once(kind, tmp_path):
    """A's window after the save was adopted by B too; only A sends it again."""
    path, w = str(tmp_path / "s.pt"), _Windows()
    server = _server(path, kind)
    a, b = _client(server), _client(server)
    a.pull()
    w.push(a)
    server.save_checkpoint(path)
    b.pull(), a.pull()
    w.push(a)  # rolled back by the restore
    b.pull()  # B's baseline holds it
    server = _restart(server, path, kind, a, b)
    try:
        w.push(a), w.push(b)
        _assert_oracle(_value(server), w)
    finally:
        server.shutdown()


def test_a_delta_is_never_against_a_revision_a_restart_reused(tmp_path):
    """bf16 wire with delta downloads: after the restore the worker takes the
    whole model, so it holds exactly what the server holds."""
    path, w = str(tmp_path / "s.pt"), _Windows()
    server = _server(path)
    a, b = _client(server, wire_bf16=True), _client(server, wire_bf16=True)
    a.pull(), b.pull()
    w.push(a)
    server.save_checkpoint(path)
    b.pull(), a.pull()
    w.push(a)
    b.pull()
    server = _restart(server, path, "sgd", a, b)
    try:
        w.push(a)
        got = w.push(b)
        _assert_oracle(_value(server), w)
        assert all(float(t.unique()) == -w.total for t in got.values())
    finally:
        server.shutdown()


def test_a_lost_rejoin_reply_then_the_next_window_both_land_once(tmp_path):
    """The rejoin lands but its reply is lost and the server stays out of
    reach: the rejoin is sent again with the next window, each once."""
    path, w = str(tmp_path / "s.pt"), _Windows()
    server = _server(path)
    a = _client(server)
    a.pull()
    w.push(a)
    server.save_checkpoint(path)
    w.push(a), w.push(a)  # both rolled back
    server = _restart(server, path, "sgd", a)
    try:
        real, calls = urllib.request.urlopen, {"n": 0}

        def lose_rejoin_reply(request, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                return real(request, *args, **kwargs)  # the refused push
            if calls["n"] == 2:
                real(request, *args, **kwargs).close()  # the rejoin commits
                raise ConnectionResetError("reply lost")
            raise urllib.error.URLError(ConnectionRefusedError(111, "refused"))

        with patch("urllib.request.urlopen", side_effect=lose_rejoin_reply):
            with pytest.raises(urllib.error.URLError):
                w.push(a)
        assert a._unacked is not None
        w.push(a)  # sends the rejoin again first, then this window
        _assert_oracle(_value(server), w)
    finally:
        server.shutdown()


def test_a_save_finishing_between_two_pushes_of_one_worker(tmp_path):
    path, w = str(tmp_path / "s.pt"), _Windows()
    server = _server(path)
    a, b = _client(server), _client(server)
    a.pull(), b.pull()
    w.push(a), w.push(b), w.push(a)
    server.save_checkpoint(path)
    w.push(a)  # its reply says the save finished
    w.push(b)
    assert [g.claim for g in a._own.groups] == [None]
    server = _restart(server, path, "sgd", a, b)
    try:
        w.push(b), w.push(a)
        _assert_oracle(_value(server), w)
    finally:
        server.shutdown()


def _hold_saves(monkeypatch):
    """Saves block before (``held``) or after (``placed``) the file is in
    place, until released."""
    gate = {"stage": None, "go": threading.Event(), "at": threading.Event()}
    real_save, real_replace = torch.save, async_diloco.os.replace

    def save(obj, f, *args, **kwargs):
        if gate["stage"] == "held":
            gate["at"].set()
            gate["go"].wait()
        return real_save(obj, f, *args, **kwargs)

    def replace(src, dst):
        real_replace(src, dst)
        if gate["stage"] == "placed":
            gate["at"].set()
            gate["go"].wait()

    monkeypatch.setattr(async_diloco.torch, "save", save)
    monkeypatch.setattr(async_diloco.os, "replace", replace)
    return gate


@pytest.mark.parametrize("stage", ["held", "placed"])
def test_the_server_dies_while_a_save_is_writing(stage, tmp_path, monkeypatch):
    """Pushes land while a save is in progress (replies say "saving"); the
    server dies before the file is in place (``held``: the restore is the save
    before) or after it but before it said so (``placed``)."""
    path, w = str(tmp_path / "s.pt"), _Windows()
    server = _server(path)
    a, b = _client(server), _client(server)
    a.pull(), b.pull()
    w.push(a)
    server.save_checkpoint(path)
    w.push(b), w.push(a)
    gate = _hold_saves(monkeypatch)
    gate["stage"] = stage
    saver = threading.Thread(target=server.save_checkpoint, args=(path,), daemon=True)
    saver.start()
    assert gate["at"].wait(5)
    w.push(a), w.push(b)  # replies show the save in progress
    assert a._reply["saving"] == 3
    gate["stage"] = None
    server = _restart(server, path, "sgd", a, b)
    try:
        assert server.status()["revision"] == (1 if stage == "held" else 3)
        w.push(b), w.push(a)
        _assert_oracle(_value(server), w)
    finally:
        gate["go"].set()
        server.shutdown()


def test_a_save_that_fails(tmp_path, monkeypatch):
    path, w = str(tmp_path / "s.pt"), _Windows()
    server = _server(path)
    a, b = _client(server), _client(server)
    a.pull(), b.pull()
    w.push(a)
    server.save_checkpoint(path)
    w.push(a), w.push(b)
    real_save = torch.save

    def full_disk(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(async_diloco.torch, "save", full_disk)
    with pytest.raises(OSError):
        server.save_checkpoint(path)
    monkeypatch.setattr(async_diloco.torch, "save", real_save)
    w.push(a), w.push(b)  # the failed claim (3) never shows; nothing is dropped
    server = _restart(server, path, "sgd", a, b)
    try:
        w.push(b), w.push(a)
        _assert_oracle(_value(server), w)
    finally:
        server.shutdown()


def _unanswered_push(client, windows):
    """A push that lands but whose reply never comes (and no retry gets
    through): it stays unacked."""
    real, calls = urllib.request.urlopen, {"n": 0}

    def commit_then_gone(request, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            real(request, *args, **kwargs).close()
            raise ConnectionResetError("reply lost")
        raise urllib.error.URLError(ConnectionRefusedError(111, "refused"))

    with patch("urllib.request.urlopen", side_effect=commit_then_gone):
        with pytest.raises(urllib.error.URLError):
            windows.push(client)
    assert client._unacked is not None


@pytest.mark.parametrize("saved_after", [True, False])
def test_an_unanswered_push_before_or_after_the_save(saved_after, tmp_path):
    """The push landed, its reply never came; the save holds it (or not), the
    server restarts, and the worker sends it again with its next window."""
    path, w = str(tmp_path / "s.pt"), _Windows()
    server = _server(path)
    a, b = _client(server), _client(server)
    a.pull(), b.pull()
    w.push(b)
    if not saved_after:
        server.save_checkpoint(path)
    _unanswered_push(a, w)
    if saved_after:
        server.save_checkpoint(path)
    server = _restart(server, path, "sgd", a, b)
    try:
        w.push(a), w.push(b)
        _assert_oracle(_value(server), w)
    finally:
        server.shutdown()


def test_a_worker_that_joined_after_the_last_save(tmp_path):
    path, w = str(tmp_path / "s.pt"), _Windows()
    server = _server(path)
    a = _client(server)
    a.pull()
    w.push(a)
    server.save_checkpoint(path)
    c = _client(server)
    c.pull()
    w.push(c), w.push(c)
    server = _restart(server, path, "sgd", a, c)
    try:
        w.push(c), w.push(a)
        _assert_oracle(_value(server), w)
    finally:
        server.shutdown()


def test_a_server_that_died_before_its_first_save(tmp_path):
    """No save on disk: the new server starts from the starting model and each
    worker sends all of its windows again."""
    path, w = str(tmp_path / "s.pt"), _Windows()
    server = _server(path)
    a, b = _client(server), _client(server)
    a.pull(), b.pull()
    w.push(a), w.push(b), w.push(a)
    server = _restart(server, path, "sgd", a, b)
    try:
        w.push(b), w.push(a)
        _assert_oracle(_value(server), w)
    finally:
        server.shutdown()


@pytest.mark.parametrize("kind", ["sgd", "heloco"])
def test_two_fragments_each_send_their_own_lost_pushes(kind, tmp_path):
    path = str(tmp_path / "s.pt")
    server = _server(path, kind, num_fragments=2)
    a, b = _client(server, num_fragments=2), _client(server, num_fragments=2)
    per = [_Windows(), _Windows(first=8)]  # one oracle per fragment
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
            _assert_oracle(_value(server, a, f), per[f])
    finally:
        server.shutdown()


def test_a_second_restore_soon_after_the_first(tmp_path):
    """A slow worker misses the whole second server process: its pushes count
    from the lowest restore point since its own."""
    path, w = str(tmp_path / "s.pt"), _Windows()
    server = _server(path)
    slow, fast = _client(server), _client(server)
    slow.pull(), fast.pull()
    w.push(fast)
    server.save_checkpoint(path)  # revision 1
    w.push(slow), w.push(fast), w.push(fast)
    server = _restart(server, path, "sgd", slow, fast)
    w.push(fast), w.push(fast), w.push(fast)  # the second process
    server.save_checkpoint(path)
    w.push(fast)
    server = _restart(server, path, "sgd", slow, fast)
    try:
        w.push(slow), w.push(fast)
        _assert_oracle(_value(server), w)
    finally:
        server.shutdown()


_NEW_KEYS = ("worker_id", "push_id", "gen", "resend", "rejoin", "saved",
             "saving", "committed", "restored", "applied_id")


def _older_side(real):
    """The wire as it was before push ids: neither side sees the new keys."""

    def strip(line: bytes) -> bytes:
        head = json.loads(line)
        for k in _NEW_KEYS:
            head.pop(k, None)
        return (json.dumps(head) + "\n").encode()

    def urlopen(request, *args, **kwargs):
        if not isinstance(request, urllib.request.Request) or request.get_method() != "POST":
            return real(request, *args, **kwargs)
        line, _, rest = bytes(request.data).partition(b"\n")
        request.data = strip(line) + rest
        with real(request, *args, **kwargs) as resp:
            body = resp.read()
        line, _, rest = body.partition(b"\n")
        return io.BytesIO(strip(line) + rest)

    return urlopen


def test_a_worker_or_server_from_before_push_ids(tmp_path):
    """The wire without the new keys (an older worker on this server, or this
    worker on an older server): it behaves as before. Nothing lands twice; the
    older worker's windows after the save are lost, as they always were, and
    no delta is sent against a revision the restart reused."""
    path, w = str(tmp_path / "s.pt"), _Windows()
    server = _server(path)
    new, old = _client(server), _client(server, wire_bf16=True)
    real = urllib.request.urlopen

    def as_older(fn, *args, **kwargs):
        with patch("urllib.request.urlopen", side_effect=_older_side(real)):
            return fn(*args, **kwargs)

    as_older(old.pull)
    new.pull()
    as_older(w.push, old)
    server.save_checkpoint(path)
    as_older(w.push, old, count=False)  # rolled back, never sent again
    w.push(new)
    server = _restart(server, path, "sgd", new, old)
    try:
        w.push(new), w.push(new)  # the server passes the old worker's revision
        got = as_older(w.push, old)  # applied as before, onto the restored model
        _assert_oracle(_value(server), w)
        # The whole model in bf16, not a delta against another model's revision.
        want = float(torch.tensor(-w.total).bfloat16())
        assert all(float(t.unique()) == want for t in got.values())
        assert old._server_rejoin is False and old._gen is None
    finally:
        server.shutdown()


# --------------------------------------------------------------------------- #
# The training loop's own worker                                               #
# --------------------------------------------------------------------------- #


def _trainers(server, num_fragments, count=2, sync_every=2, **kwargs):
    """AsyncDiLoCo as the training loop drives it, a window of two steps."""
    models = [_model() for _ in range(count)]
    return [
        AsyncDiLoCo(
            server.address(), m, optim.SGD(m.parameters(), lr=1.0), sync_every=sync_every,
            wire_bf16=False, num_fragments=num_fragments, **kwargs,
        )
        for m in models
    ]


def _train_step(trainer, v, trained):
    """One inner step that moves every parameter by ``v``, except the
    fragment in flight: its adopt overwrites what is trained on it meanwhile
    (by design, with no blend). ``trained[f]`` sums what fragment f moved:
    the oracle."""
    busy = trainer._inflight.fragment if trainer._inflight is not None else None
    frags = trainer._num_fragments
    trainer._inner_optimizer.zero_grad()
    for f in range(frags):
        g = 0.0 if f == busy else v
        for name in trainer._scope_names(f if frags > 1 else None):
            p = trainer._params_by_name[name]
            p.grad = torch.full_like(p, g)
        trained[f] += g
    trainer._inner_optimizer.step()


def _unsent(trainer, fragment):
    """Per tensor of ``fragment``, flat: what ``trainer`` trained on it since
    its last push (its baseline minus its parameters). With three fragments or
    more a run ends before some fragments' next push, so that is never sent."""
    return [
        (trainer._global_params[n] - trainer._params_by_name[n].detach()).reshape(-1)
        for n in trainer._scope_names(fragment)
    ]


def _drained(trainers):
    """The fragment each worker's exit will drain: its push lands, but is
    never adopted, so its baseline stays behind with no step after it."""
    return [t._inflight.fragment if t._inflight is not None else None for t in trainers]


def _sent(trained, trainers, drained):
    """``trained`` less what the workers trained and never sent."""
    frags = len(trained)
    out = []
    for f in range(frags):
        unsent = 0.0
        for t, d in zip(trainers, drained):
            if d != f:
                vals = torch.cat(_unsent(t, f if frags > 1 else None)).unique()
                assert vals.numel() == 1, vals
                unsent += float(vals[0])
        out.append(trained[f] - unsent)
    return out


def _assert_trained(server, trainers, trained):
    """The server moved each fragment by exactly what the workers trained."""
    frags = trainers[0]._num_fragments
    for f in range(frags):
        got = _value(server, trainers[0], f) if frags > 1 else _value(server)
        assert got == -trained[f], f"fragment {f}: {got} vs {-trained[f]}"


# One fragment per tensor: eight fragments, one sent every two steps, taken back
# at the next send or one step after their own; 20 rounds, so the pushes the
# restart lost go with their fragment's next push.
_LOOPS = [(1, 2, 0, 10), (2, 2, 0, 10), (8, 16, 0, 20), (8, 16, 1, 20)]


@pytest.mark.parametrize("num_fragments, sync_every, delay, rounds", _LOOPS)
def test_the_training_loop_worker_through_a_restart(
    num_fragments, sync_every, delay, rounds, tmp_path
):
    """AsyncDiLoCo (whole model and fragments): every step it trains lands
    exactly once across a restart."""
    path = str(tmp_path / "s.pt")
    server = _server(path, num_fragments=num_fragments)
    trainers = _trainers(
        server, num_fragments, sync_every=sync_every, fragment_sync_delay=delay
    )
    trained, v = [0.0] * num_fragments, 0.0
    try:
        for t in trainers:
            t.__enter__()
        for round_ in range(rounds):
            if round_ == 3:
                server.save_checkpoint(path)
            if round_ == 6:
                server = _restart(
                    server, path, "sgd", *trainers, num_fragments=num_fragments
                )
            for t in trainers:
                for _ in range(2):  # one window (of a fragment, with eight)
                    v += 1.0
                    _train_step(t, v, trained)
        drained = _drained(trainers)
    finally:
        for t in trainers:
            t.__exit__(None, None, None)
    try:
        _assert_trained(server, trainers, _sent(trained, trainers, drained))
    finally:
        server.shutdown()


def _owing_at_the_end(tmp_path):
    """Two fragment workers whose pushes after the save the restart rolled
    back; one boundary after it, each still owes its other fragment's."""
    path = str(tmp_path / "s.pt")
    server = _server(path, num_fragments=2)
    trainers, trained, v = _trainers(server, 2), [0.0, 0.0], 0.0
    for t in trainers:
        t.__enter__()
    for step in range(8):
        if step == 3:
            server.save_checkpoint(path)
        for t in trainers:
            v += 1.0
            _train_step(t, v, trained)
    for t in trainers:
        t._inflight.thread.join()  # landed before the server died
    server = _restart(server, path, "sgd", *trainers, num_fragments=2)
    for t in trainers:
        v += 1.0
        _train_step(t, v, trained)  # refused: sends that fragment's own again
        t._inflight.thread.join()
        assert len(t._owed) == 1  # the other fragment's wait for its next push
    return server, trainers, trained


def test_what_a_worker_still_owes_is_sent_at_its_end(tmp_path):
    """With fragments, a fragment's next push may not come before the end:
    on a clean exit the worker sends what it owes once more, exactly once."""
    server, trainers, trained = _owing_at_the_end(tmp_path)
    for t in trainers:
        t.__exit__(None, None, None)
    try:
        assert all(not t._owed and t._unacked is None for t in trainers)
        _assert_trained(server, trainers, trained)
    finally:
        server.shutdown()


def test_what_a_worker_cannot_send_at_its_end_is_named(tmp_path, caplog):
    """The server is gone when the worker stops: one short try, then a
    warning that names the windows that never reached it."""
    server, trainers, _ = _owing_at_the_end(tmp_path)
    server.shutdown()
    owed = [next(iter(t._owed)) for t in trainers]
    with caplog.at_level("WARNING", logger=async_diloco.__name__):
        for t in trainers:
            t.__exit__(None, None, None)
    said = [r.getMessage() for r in caplog.records if "never have reached" in r.message]
    assert len(said) == 2
    for t, f, line in zip(trainers, owed, said):
        assert f"push {t._unacked.push_id} (fragment {f})" in line


def test_a_push_that_failed_last_is_sent_at_the_end(tmp_path):
    """The worker's last push never reached the server: sent at exit, once."""
    server = _server(str(tmp_path / "s.pt"))
    [t], trained = _trainers(server, 1, count=1), [0.0]
    t.__enter__()
    _train_step(t, 1.0, trained), _train_step(t, 2.0, trained)
    gone = urllib.error.URLError(ConnectionRefusedError(111, "refused"))
    with patch("urllib.request.urlopen", side_effect=gone):
        _train_step(t, 4.0, trained), _train_step(t, 8.0, trained)
    assert t._unacked is not None
    t.__exit__(None, None, None)
    try:
        assert t._unacked is None
        _assert_trained(server, [t], trained)
    finally:
        server.shutdown()


def test_a_copy_sent_again_that_fails_on_the_server_is_kept():
    """The first copy landed and its reply was lost; the copy sent again
    fails on the server (HTTP 500), which may have applied it: it is kept and
    sent again later, never dropped and trained again."""
    server, w = _server(), _Windows()
    try:
        client = _client(server)
        client.pull()
        _unanswered_push(client, w)
        failed = urllib.error.HTTPError(server.address(), 500, "failed", {}, None)
        with patch("urllib.request.urlopen", side_effect=failed):
            with pytest.raises(urllib.error.HTTPError):
                w.push(client)
        assert client._unacked is not None
        w.push(client)
        _assert_oracle(_value(server), w)
    finally:
        server.shutdown()
