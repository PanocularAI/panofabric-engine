# Copyright (c) Panocular AI
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""The staged exchange: one parameter-server push/pull split over several
connections must move exactly the bytes one connection moves."""

import copy
import logging
import threading
import urllib.error
import urllib.request
from unittest.mock import patch

import pytest
import torch
from torch import nn, optim

from panoengine.decentralized import async_diloco
from panoengine.decentralized.async_diloco import (
    AsyncDiLoCo,
    AsyncDiLoCoServer,
    hub_connections,
)


@pytest.fixture
def small_parts(monkeypatch):
    """Split even the test model's few kilobytes: ranges of 64 bytes."""
    monkeypatch.setattr(async_diloco, "_PART_BYTES", 64)


def _model() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 64))


def _numel(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def _client(server, model, connections, **kw) -> AsyncDiLoCo:
    worker = copy.deepcopy(model)
    return AsyncDiLoCo(
        server.address(), worker, optim.SGD(worker.parameters(), lr=0.1),
        sync_every=1, connections=connections, **kw,
    )


def _recording():
    """A urlopen that records each request's method, and the list it fills."""
    real_urlopen = urllib.request.urlopen
    methods: list[str] = []

    def record(request, *args, **kwargs):
        methods.append(
            request.get_method() if isinstance(request, urllib.request.Request) else "GET")
        return real_urlopen(request, *args, **kwargs)

    return record, methods


def _put(server, session, offset, data, total, worker="w"):
    request = urllib.request.Request(
        f"{server.address()}?session={session}&worker={worker}"
        f"&offset={offset}&total={total}",
        data=data, method="PUT")
    with urllib.request.urlopen(request) as resp:
        return resp.status


def _exchange(connections, server_kw, **client_kw):
    """Initial pull, two push/pulls, and what the server holds after."""
    model = _model()
    server = AsyncDiLoCoServer(
        model, optim.SGD(model.parameters(), lr=0.1), port=0, **server_kw)
    try:
        numel = _numel(model)
        with _client(server, model, connections, **client_kw) as ad:
            first = ad._session_roundtrip(1.0, 1.0, torch.linspace(-1.0, 1.0, numel))
            second = ad._session_roundtrip(1.0, 1.0, torch.linspace(1.0, -1.0, numel))
        held = torch.cat([v.flatten() for v in model.state_dict().values()])
        return first, second, held, len(server._uploads) + len(server._replies)
    finally:
        server.shutdown()


@pytest.mark.parametrize(
    ("server_kw", "client_kw"),
    [
        ({}, {"wire_bf16": False}),
        ({}, {"wire_bf16": True}),
        ({}, {"wire_bf16": True, "should_quantize": True}),
        ({"grace_period": 0.2}, {"wire_bf16": True}),
    ],
)
def test_staged_exchange_is_bitwise_identical_to_one_connection(
    small_parts, server_kw, client_kw
):
    one = _exchange(1, server_kw, **client_kw)
    seven = _exchange(7, server_kw, **client_kw)
    for a, b in zip(one[:2], seven[:2]):
        assert torch.equal(a[0], b[0])
        assert a[1:] == b[1:]
    assert torch.equal(one[2], seven[2])
    assert seven[3] == 0, "a finished exchange leaves nothing staged on the server"


def test_a_small_exchange_takes_the_plain_path():
    """A body or reply under two ranges is not split: the split costs a round trip."""
    model = _model()
    server = AsyncDiLoCoServer(model, optim.SGD(model.parameters(), lr=0.1), port=0)
    record, methods = _recording()
    try:
        with _client(server, model, 8) as ad, patch("urllib.request.urlopen", side_effect=record):
            ad._session_roundtrip(0.0, 0.0, None)
            ad._session_roundtrip(1.0, 1.0, torch.zeros(_numel(model)))
    finally:
        server.shutdown()
    assert methods == ["POST", "POST"]


def test_busy_server_keeps_the_staged_body_for_the_retry(small_parts):
    model = _model()
    server = AsyncDiLoCoServer(model, optim.SGD(model.parameters(), lr=0.1), port=0)
    real_urlopen = urllib.request.urlopen
    methods: list[str] = []

    def busy_once(request, *args, **kwargs):
        method = request.get_method() if isinstance(request, urllib.request.Request) else "GET"
        methods.append(method)
        if method == "POST" and methods.count("POST") == 1:
            raise urllib.error.HTTPError(
                server.address(), 503, "busy", {"Retry-After": "0"}, None)
        return real_urlopen(request, *args, **kwargs)

    try:
        with _client(server, model, 4, wire_bf16=False) as ad, \
                patch("urllib.request.urlopen", side_effect=busy_once):
            _, _, revision, applied = ad._session_roundtrip(1.0, 1.0, torch.zeros(_numel(model)))
    finally:
        server.shutdown()
    assert (revision, applied) == (1, True)
    assert methods.count("PUT") == 1 + 4, "the body goes up once, not once per attempt"
    assert methods.count("POST") == 2


def test_open_uploads_count_against_max_sessions():
    model = _model()
    server = AsyncDiLoCoServer(
        model, optim.SGD(model.parameters(), lr=0.1), port=0, max_sessions=1)
    try:
        assert _put(server, "s0", 0, b"", 100, worker="a") == 200
        with pytest.raises(urllib.error.HTTPError) as busy:
            _put(server, "s1", 0, b"", 100, worker="b")
        assert busy.value.code == 503
        # Worker a starting again drops its own earlier upload.
        assert _put(server, "s2", 0, b"", 100, worker="a") == 200
        assert list(server._uploads) == ["s2"]
        assert server._uploads["s2"].buf is None, "no bytes yet, nothing allocated"
    finally:
        server.shutdown()


def test_a_busy_upload_slot_is_waited_for(small_parts):
    model = _model()
    server = AsyncDiLoCoServer(
        model, optim.SGD(model.parameters(), lr=0.1), port=0, max_sessions=1)
    try:
        _put(server, "other", 0, b"", 100, worker="other")
        threading.Timer(0.3, server._drop_staged, args=("other",)).start()
        with _client(server, model, 4, busy_retries=3) as ad:
            _, _, revision, applied = ad._session_roundtrip(1.0, 1.0, torch.zeros(_numel(model)))
    finally:
        server.shutdown()
    assert (revision, applied) == (1, True)


def test_overlapping_ranges_are_refused():
    model = _model()
    server = AsyncDiLoCoServer(model, optim.SGD(model.parameters(), lr=0.1), port=0)
    try:
        assert _put(server, "x", 0, b"a" * 50, 100) == 200
        with pytest.raises(urllib.error.HTTPError) as overlap:
            _put(server, "x", 25, b"a" * 50, 100)
        assert overlap.value.code == 400
        with pytest.raises(ValueError, match="50 of 100 bytes"):
            server._take_body("x", "w")
    finally:
        server.shutdown()


def test_idle_cleanup_keeps_an_upload_with_a_range_in_flight():
    model = _model()
    server = AsyncDiLoCoServer(model, optim.SGD(model.parameters(), lr=0.1), port=0)
    try:
        server._stage_range("slow", "a", 0, 10, 20)   # its bytes are still coming
        server._stage_range("stale", "b", 0, 0, 20)
        server._staged_idle_s = -1.0                  # everything is idle now
        server._stage_range("new", "c", 0, 0, 20)
        assert sorted(server._uploads) == ["new", "slow"]
    finally:
        server.shutdown()


def test_a_server_without_staged_uploads_gets_one_connection(small_parts, caplog):
    """An older server answers PUT with 501: the client says so once and goes on
    with the plain POST."""
    model = _model()
    server = AsyncDiLoCoServer(model, optim.SGD(model.parameters(), lr=0.1), port=0)
    del server._server.RequestHandlerClass.do_PUT
    record, methods = _recording()
    try:
        with _client(server, model, 4) as ad, \
                patch("urllib.request.urlopen", side_effect=record), \
                caplog.at_level(logging.WARNING, logger=async_diloco.__name__):
            for _ in range(2):
                _, _, _, applied = ad._session_roundtrip(1.0, 1.0, torch.zeros(_numel(model)))
                assert applied
    finally:
        server.shutdown()
    assert ad._connections == 1
    assert methods == ["PUT", "POST", "POST"]
    assert caplog.text.count("cannot split a transfer") == 1


def test_hub_connections():
    assert hub_connections({}) == 1
    assert hub_connections({"PF_HUB_CONNECTIONS": "6"}) == 6
    assert hub_connections({"PF_HUB_CONNECTIONS": "0"}) == 1
    assert hub_connections({"PF_HUB_CONNECTIONS": "1000"}) == 32
    assert hub_connections({"PF_HUB_CONNECTIONS": "eight"}) == 1


def test_a_range_counted_late_still_completes_the_upload(small_parts):
    """The server counts a range before answering it: the client posts as soon
    as its last range is answered, so a handler thread that stalls after its
    reply must not make the POST find the upload short."""
    model = _model()
    server = AsyncDiLoCoServer(model, optim.SGD(model.parameters(), lr=0.1), port=0)
    real = server._staged_moved

    def late(table, session, nbytes):  # the handler thread losing the GIL for a while
        if table is server._uploads:
            threading.Event().wait(0.05)
        real(table, session, nbytes)

    server._staged_moved = late
    try:
        with _client(server, model, 4, wire_bf16=False) as ad:
            _, _, revision, applied = ad._session_roundtrip(1.0, 1.0, torch.zeros(_numel(model)))
    finally:
        server.shutdown()
    assert (revision, applied) == (1, True)


def test_a_retried_upload_starts_a_fresh_session(small_parts):
    """A range refused after the upload opened sends the body again under a new
    session, not over the ranges the first attempt already claimed."""
    model = _model()
    server = AsyncDiLoCoServer(model, optim.SGD(model.parameters(), lr=0.1), port=0)
    real_urlopen = urllib.request.urlopen
    sessions: list[str] = []
    refused = threading.Event()

    def busy_range_once(request, *args, **kwargs):
        if isinstance(request, urllib.request.Request) and request.get_method() == "PUT":
            sessions.append(request.full_url.split("session=")[1].split("&")[0])
            if request.data and not refused.is_set():
                refused.set()
                raise urllib.error.HTTPError(
                    server.address(), 503, "busy", {"Retry-After": "0"}, None)
        return real_urlopen(request, *args, **kwargs)

    try:
        with _client(server, model, 4, wire_bf16=False) as ad, \
                patch("urllib.request.urlopen", side_effect=busy_range_once):
            _, _, revision, applied = ad._session_roundtrip(1.0, 1.0, torch.zeros(_numel(model)))
    finally:
        server.shutdown()
    assert (revision, applied) == (1, True)
    assert len(set(sessions)) == 2
    assert not server._uploads, "the first attempt's session is dropped"
