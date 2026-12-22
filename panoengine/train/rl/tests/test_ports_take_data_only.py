"""No port of a coordinator takes an object: only the formats it names, and what it
refuses is never loaded, neither there nor at the site that reads from it."""

import asyncio
import io
import pickle
import urllib.error
import urllib.request
from pathlib import Path

import aiohttp
import pytest
import torch
from aiohttp.test_utils import TestServer

from panoengine.decentralized.parameter_server import build_server
from panoengine.decentralized.relay import (
    RelayClient,
    RelayServer,
    build_manifest,
    reassemble_state_dict,
)
from panoengine.decentralized.rollout_queue import (
    VERSION_HEADER,
    WORKER_ID_HEADER,
    RolloutQueuePopClient,
    RolloutQueueServer,
)
from panoengine.decentralized.wire_format import WireFormatError


class _LeavesAMark:
    """An object that creates a file when it is loaded."""

    def __init__(self, path: Path):
        self.path = path

    def __reduce__(self):
        return Path.touch, (self.path,)


@pytest.fixture
def mark(tmp_path):
    path = tmp_path / "loaded"
    pickle.loads(pickle.dumps(_LeavesAMark(path)))
    assert path.exists()  # the object does what the tests look for
    path.unlink()
    return path


async def _post(url: str, data: bytes, headers=None) -> int:
    async with aiohttp.ClientSession() as session:
        async with session.post(url, data=data, headers=headers) as resp:
            return resp.status


def test_the_rollout_queue_refuses_an_object(mark):
    async def scenario():
        server = TestServer(RolloutQueueServer().app())
        await server.start_server()
        base = str(server.make_url("")).rstrip("/")
        try:
            status = await _post(f"{base}/rollouts", pickle.dumps([_LeavesAMark(mark)]),
                                 {WORKER_ID_HEADER: "1", VERSION_HEADER: "1"})
            assert await RolloutQueuePopClient(base).pop() is None
            assert not mark.exists()
            assert status == 415
        finally:
            await server.close()

    asyncio.run(scenario())


def test_the_relay_refuses_an_object(mark):
    saved = io.BytesIO()
    torch.save({"weight": _LeavesAMark(mark)}, saved)

    async def scenario():
        server = TestServer(RelayServer().app())
        await server.start_server()
        base = str(server.make_url("")).rstrip("/")
        try:
            objects = pickle.dumps(_LeavesAMark(mark))
            # The third is far larger than what the relay reads before it refuses.
            for version, shard in ((1, objects), (2, saved.getvalue()),
                                   (4, objects + bytes(100_000_000))):
                manifest = build_manifest(version, [shard])
                with pytest.raises(WireFormatError, match="panoengine-checkpoint"):
                    await RelayClient([base]).publish(version, [shard], manifest)
                # A relay that let it through: the site that fetches it refuses it too.
                with pytest.raises(WireFormatError, match="panoengine-checkpoint"):
                    reassemble_state_dict([shard], manifest)
            assert await _post(f"{base}/publish/3/manifest", saved.getvalue()) == 400
            endless = b'{"version": 1e999, "num_shards": 0, "shard_checksums": [], "shard_sizes": []}'
            assert await _post(f"{base}/publish/3/manifest", endless) == 400
            assert await _post(f"{base}/publish/1/shard/0", b"short") == 415
            assert await RelayClient([base]).fetch_latest() is None
            assert not mark.exists()
        finally:
            await server.close()

    asyncio.run(scenario())


def test_the_parameter_server_refuses_an_object(mark):
    server = build_server(torch.nn.Linear(2, 2), host="127.0.0.1")
    try:
        before = {k: v.clone() for k, v in server._model.state_dict().items()}
        url = f"http://127.0.0.1:{server._port()}/sync"
        objects = pickle.dumps(_LeavesAMark(mark)) + b"\n"
        for body in (objects, b'{"flag": 1, "dtype": "pickle", "numel": 6}\n' + objects):
            with pytest.raises(urllib.error.HTTPError, match="500"):
                urllib.request.urlopen(url, data=body, timeout=10)
        assert not mark.exists()
        assert server.status()["applied_pushes"] == 0
        assert all(torch.equal(v, before[k]) for k, v in server._model.state_dict().items())
    finally:
        server.shutdown()
