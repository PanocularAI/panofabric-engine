# Copyright (c) Panocular AI.
#
# async-inference relay swarm: relay sharding round-trip/integrity,
# RelayServer publish/fetch, the rollout-return queue wire protocol,
# AsyncInferenceWorker's free-running poll loop, and the pure-learner
# AsyncInferenceReplica (remote-rollout consumer, fail-fast buffer liveness,
# staleness dropping against the published checkpoint version, publish
# cadence, and an end-to-end train loop that proves zero local generation).
# CPU-only: no GPU, no vLLM, no Monarch actors -- everything above the wire
# is faked.

import asyncio
import itertools
import os
import socket
import subprocess
import tempfile
import threading
import time
from types import SimpleNamespace

import aiohttp
import pytest
import torch
from aiohttp import web
from aiohttp.test_utils import TestServer
from torchtitan.rl.observability.metrics import MetricsProcessor
from torchtitan.rl.rollout.types import RolloutStatus

import panoengine.decentralized.relay as relay_mod
import panoengine.train.rl.worker as worker_mod
from panoengine.decentralized.relay import (
    BackgroundPublisher,
    RelayClient,
    RelayServer,
    ShardIntegrityError,
    build_manifest,
    reassemble_state_dict,
    shard_state_dict,
    verify_shard,
)
from panoengine.decentralized.rollout_queue import (
    VERSION_HEADER,
    WORKER_ID_HEADER,
    RolloutQueuePopClient,
    RolloutQueuePushClient,
    RolloutQueueServer,
)
from panoengine.decentralized.wire_format import WireFormatError
from panoengine.train.metrics import StdoutJsonLogger
from panoengine.train.rl.replicas import AsyncInferenceReplica
from panoengine.train.rl.rollout_format import encode
from panoengine.train.rl.worker import AsyncInferenceWorker


def _ep(fn):
    """A Monarch-endpoint stand-in: exposes .call(...)."""
    return SimpleNamespace(call=fn)


def _ep_one(fn):
    """A Monarch-endpoint stand-in for a single actor: exposes .call_one(...)."""
    return SimpleNamespace(call_one=fn)


def _state_dict():
    return {
        "layer.weight": torch.randn(8, 4),
        "layer.bias": torch.randn(8),
        "small": torch.randn(1),
    }


# --------------------------------------------------------------------- #
# relay.py: sharding.
# --------------------------------------------------------------------- #


def test_shard_reassemble_round_trip_and_integrity():
    sd = _state_dict()
    shards = shard_state_dict(sd, num_shards=3)
    assert len(shards) == 3
    # 3 shards for 3 tensors of very different sizes -- balanced bin-packing
    # should not dump everything into one shard.
    sizes = [len(s) for s in shards]
    assert max(sizes) < sum(sizes)  # no single shard holds everything
    assert all(size > 0 for size in sizes)  # an empty shard is still a file

    manifest = build_manifest(version=3, shard_bytes=shards)
    assert manifest.version == 3 and manifest.num_shards == 3
    assert len(manifest.shard_checksums) == 3 and len(manifest.shard_sizes) == 3

    restored = reassemble_state_dict(shards, manifest)
    assert restored.keys() == sd.keys()
    for name in sd:
        assert torch.equal(restored[name], sd[name])
    # consume=True (the fetch path) frees each shard's bytes as it is loaded.
    pieces = list(shards)
    restored = reassemble_state_dict(pieces, manifest, consume=True)
    assert pieces == [None] * 3 and all(torch.equal(restored[n], sd[n]) for n in sd)

    # Every dtype and shape a published model can hold.
    odd = {str(dt): torch.zeros(3, 2, dtype=dt) for dt in (
        torch.bfloat16, torch.float16, torch.float64, torch.int64, torch.bool, torch.complex64)}
    odd |= {"scalar": torch.tensor(7), "none": torch.empty(0, 4),
            "transposed": torch.arange(6.0).view(2, 3).T}
    shards_odd = shard_state_dict(odd, 2)
    restored = reassemble_state_dict(shards_odd, build_manifest(1, shards_odd))
    for name, t in odd.items():
        assert restored[name].dtype == t.dtype and torch.equal(restored[name], t), name

    # A shard that holds less or more than its first line says.
    whole = bytes(shards[0])
    head = whole.split(b"\n")[0]
    for wrong in (whole[:-1], whole + b"\0", head,
                  whole.replace(b'"float32"', b'"load"', 1),  # not a dtype
                  whole.replace(b'"float32"', b'"qint8"', 1),  # not one a shard holds
                  whole.replace(b'"float32"', b"32", 1),
                  whole.replace(b'"tensors"', b'"others"', 1),
                  whole.replace(b'"float32", [', b'"float32", [-', 1),
                  whole.replace(b'"float32", [', b'"float32", [0, 1%s, ' % (b"0" * 30), 1),
                  head[:-1] + b", 1]}\n",
                  head[: head.index(b"[")] + b"[" * 100_000 + b"\n"):
        with pytest.raises(ValueError, match="shard"):
            reassemble_state_dict([wrong], build_manifest(1, [wrong]))

    # A corrupted shard is rejected by checksum, both when verified alone and
    # at reassembly.
    corrupted = bytearray(shards[0])
    corrupted[0] ^= 0xFF
    with pytest.raises(ShardIntegrityError, match="checksum mismatch"):
        verify_shard(0, bytes(corrupted), manifest)
    with pytest.raises(ShardIntegrityError):
        reassemble_state_dict([bytes(corrupted), shards[1], shards[2]], manifest)


# --------------------------------------------------------------------- #
# relay.RelayServer (aiohttp's own TestServer -- a real loopback socket,
# aiohttp's documented way to test a web.Application without manual binding).
# --------------------------------------------------------------------- #


async def _start_relay(retain_last=5):
    relay = RelayServer(retain_last=retain_last)
    server = TestServer(relay.app())
    await server.start_server()
    base_url = str(server.make_url("")).rstrip("/")
    return relay, server, base_url


def test_relay_server_publish_and_fetch_round_trip(monkeypatch):
    monkeypatch.setattr(relay_mod, "_IN_USE_S", 0.0)  # count-based eviction only
    async def scenario():
        relay, server, base_url = await _start_relay(retain_last=2)
        try:
            client = RelayClient([base_url])
            assert await client.fetch_latest() is None  # nothing published yet

            sd = _state_dict()
            shards = shard_state_dict(sd, num_shards=2)
            manifest = build_manifest(7, shards)
            await client.publish(7, shards, manifest)

            assert relay.latest_version() == 7
            assert relay.get_manifest(7).to_json() == manifest.to_json()
            assert relay.get_shard(7, 0) == shards[0]
            assert relay.get_shard(7, 1) == shards[1]

            result = await client.fetch_latest(min_version=0)
            assert result is not None
            version, restored = result
            assert version == 7
            for name in sd:
                assert torch.equal(restored[name], sd[name])

            # min_version gating: nothing newer than what's published.
            assert await client.fetch_latest(min_version=7) is None
            assert await client.fetch_latest(min_version=10) is None

            # retain_last=2: two more publishes evict version 7.
            for version in (8, 9):
                one_shard = shard_state_dict(sd, num_shards=1)
                await client.publish(
                    version, one_shard, build_manifest(version, one_shard)
                )
            assert relay.get_manifest(7) is None
            assert relay.latest_version() == 9
        finally:
            await server.close()

    asyncio.run(scenario())


def test_relay_fetch_splits_shards_over_its_connections(monkeypatch):
    ranges = []
    serve = relay_mod._handle_get_shard

    async def recording(request):
        ranges.append(request.headers.get("Range"))
        return await serve(request)

    monkeypatch.setattr(relay_mod, "_handle_get_shard", recording)

    async def scenario():
        relay, server, base_url = await _start_relay()
        try:
            sd = _state_dict()
            shards = shard_state_dict(sd, num_shards=2)
            await RelayClient([base_url]).publish(3, shards, build_manifest(3, shards))
            version, restored = await RelayClient([base_url], connections=8).fetch_latest()
        finally:
            await server.close()
        assert version == 3
        assert all(torch.equal(restored[name], sd[name]) for name in sd)

    asyncio.run(scenario())
    assert len(ranges) == 8 and all(r and r.startswith("bytes=") for r in ranges)


def test_a_failed_relay_fetch_stops_its_other_downloads():
    """One shard failing ends the fetch: nothing keeps downloading that version
    while the caller moves on to the next relay."""
    shards = shard_state_dict(_state_dict(), num_shards=4)
    manifest = build_manifest(1, shards)
    started = []

    async def shard(request):
        idx = int(request.match_info["idx"])
        started.append(idx)
        if idx == 0:
            return web.Response(status=500)
        await asyncio.sleep(0.2)
        return web.Response(body=bytes(shards[idx]))

    async def scenario():
        app = web.Application()
        app.router.add_get("/shard/{version}/{idx}", shard)
        server = TestServer(app)
        await server.start_server()
        url = str(server.make_url("")).rstrip("/")
        try:
            async with aiohttp.ClientSession() as session:
                got = await RelayClient([url], connections=1)._fetch_shards(
                    session, url, manifest)
                at_return = len(started)
                await asyncio.sleep(1.0)
        finally:
            await server.close()
        return got, at_return

    got, at_return = asyncio.run(scenario())
    assert got is None
    assert len(started) == at_return, started


def test_relay_spools_shards_to_disk_and_evicts_them(tmp_path, monkeypatch):
    """Shards live on disk, not in the relay's memory: a 9B checkpoint is ~18 GB
    per version and the in-memory store OOM-killed a 16 GB hub mid-publish. A
    shard bigger than one upload chunk must stream in intact, be served back
    byte-for-byte, and leave disk when its version is evicted."""
    monkeypatch.setattr(relay_mod, "_IN_USE_S", 0.0)  # count-based eviction only
    async def scenario():
        relay = RelayServer(retain_last=1, spool_dir=str(tmp_path))
        server = TestServer(relay.app())
        await server.start_server()
        base_url = str(server.make_url("")).rstrip("/")
        try:
            client = RelayClient([base_url])
            sd = {"big": torch.arange(3_000_000, dtype=torch.float32)}  # ~12 MB > 4 MB chunk
            shards = shard_state_dict(sd, num_shards=1)
            await client.publish(1, shards, build_manifest(1, shards))
            assert (tmp_path / "1" / "0").read_bytes() == shards[0]
            assert not list((tmp_path / "1").glob(".*.part"))   # no temp left behind

            version, restored = await client.fetch_latest()
            assert version == 1 and torch.equal(restored["big"], sd["big"])

            await client.publish(2, shards, build_manifest(2, shards))
            assert not (tmp_path / "1").exists()   # evicted from disk, not just the index
            assert relay.latest_version() == 2
        finally:
            await server.close()

    asyncio.run(scenario())


def test_relay_spools_in_ram_only_when_it_fits(tmp_path, monkeypatch):
    """Auto spool: a version goes to /dev/shm while RAM has 4x its size free
    (~13x faster uploads than the dev box's disk), else to disk. Creating a
    spool sweeps ones whose relay died (in RAM they would pin memory until
    reboot) and leaves a live relay's alone."""
    ram, disk = tmp_path / "shm", tmp_path / "disk"
    ram.mkdir()
    disk.mkdir()
    monkeypatch.setattr(relay_mod, "_RAM_SPOOL", ram)
    monkeypatch.setattr(tempfile, "tempdir", str(disk))
    room = {"bytes": 1 << 40}
    monkeypatch.setattr(relay_mod, "_ram_room", lambda: room["bytes"])
    dead = subprocess.Popen(["true"])
    dead.wait()
    for name, pid in (("pf-relay-dead", dead.pid), ("pf-relay-live", os.getpid())):
        (ram / name).mkdir()
        (ram / name / ".owner").write_text(f"{socket.gethostname()} {pid}")

    relay = RelayServer(retain_last=1)
    shards = [b"x" * 100]
    relay.publish_manifest(1, build_manifest(1, shards))
    relay.publish_shard(1, 0, shards[0])
    assert relay.shard_path(1, 0).is_relative_to(ram)
    assert not (ram / "pf-relay-dead").exists()
    assert (ram / "pf-relay-live").exists()

    room["bytes"] = 399  # under 4 x 100
    relay.publish_manifest(2, build_manifest(2, shards))
    relay.publish_shard(2, 0, shards[0])
    assert relay.shard_path(2, 0).is_relative_to(disk)
    assert relay.get_shard(2, 0) == shards[0]
    assert not list(ram.glob("pf-relay-*/1"))  # v1 evicted from RAM


@pytest.mark.parametrize(
    ("cgroup", "files", "room"),
    [
        # A Slurm job under cgroup v2 sees the host's tree: its limit sits deep in it.
        ("0::/slurm/job_7/step_0\n",
         {"slurm/job_7/memory.max": "1000", "slurm/job_7/memory.current": "300",
          "slurm/job_7/step_0/memory.max": "max"}, [700]),
        # v1's memory controller, listed before a hybrid host's v2 line.
        ("4:memory:/slurm/job_7\n0::/user.slice\n",
         {"memory/slurm/job_7/memory.limit_in_bytes": "1000",
          "memory/slurm/job_7/memory.usage_in_bytes": "100"}, [900]),
        # A container without a cgroup namespace of its own: its cgroup is the root.
        ("0::/docker/abc\n", {"memory.max": "500", "memory.current": "200"}, [300]),
        ("0::/user.slice\n", {"user.slice/memory.max": "max"}, []),
    ],
)
def test_relay_ram_room_reads_the_limits_on_its_own_cgroup(tmp_path, cgroup, files, room):
    (tmp_path / "cgroup").write_text(cgroup)
    for rel, text in files.items():
        (tmp_path / "fs" / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "fs" / rel).write_text(text)
    assert relay_mod._cgroup_headroom(tmp_path / "cgroup", tmp_path / "fs") == room


def test_relay_spools_on_disk_when_its_memory_limits_cannot_be_read(tmp_path, monkeypatch):
    (tmp_path / "cgroup").write_text("3:cpu,cpuacct:/job_7\n")  # no memory controller
    real = relay_mod._cgroup_headroom
    with pytest.raises(ValueError, match="no memory cgroup"):
        real(tmp_path / "cgroup", tmp_path)
    monkeypatch.setattr(relay_mod, "_cgroup_headroom", lambda: real(tmp_path / "cgroup", tmp_path))
    assert relay_mod._ram_room() == 0


def _site_sd():
    return {f"w{i}": torch.full((64,), float(i)) for i in range(4)}


async def _publish(relay_url, version, sd, num_shards=4):
    shards = shard_state_dict(sd, num_shards=num_shards)
    await RelayClient([relay_url]).publish(version, shards, build_manifest(version, shards))
    return shards


def _count_shard_gets(relay, monkeypatch):
    """Count GETs per (version, shard) the relay serves."""
    counts = {}
    real = relay.shard_path

    def counting(version, idx):
        counts[(version, idx)] = counts.get((version, idx), 0) + 1
        return real(version, idx)

    monkeypatch.setattr(relay, "shard_path", counting)
    return counts


def test_site_cache_fetches_each_shard_once_per_site(tmp_path, monkeypatch):
    """Fetchers sharing a site cache split a version's shards between them: the
    relay serves each shard ONCE, not once per fetcher (four generators behind
    one Slurm login node pulled 4 x 18 GB per version through ~1 Gbps)."""
    import panoengine.decentralized.relay as relay_mod
    monkeypatch.setattr(relay_mod, "_SITE_POLL_S", 0.01)

    async def scenario():
        relay, server, base_url = await _start_relay()
        try:
            sd = _site_sd()
            await _publish(base_url, 1, sd)
            counts = _count_shard_gets(relay, monkeypatch)
            clients = [RelayClient([base_url], site_cache_dir=str(tmp_path))
                       for _ in range(4)]
            results = await asyncio.gather(*(c.fetch_latest() for c in clients))
            for version, restored in results:
                assert version == 1
                assert all(torch.equal(restored[k], sd[k]) for k in sd)
            assert counts == {(1, i): 1 for i in range(4)}
            vdir = next((tmp_path).glob("*/v1-*"))
            assert sorted(p.name for p in vdir.iterdir()) == ["0", "1", "2", "3"]
        finally:
            await server.close()

    asyncio.run(scenario())


def test_site_cache_recovers_from_stale_claims_and_bad_shards(tmp_path, monkeypatch):
    """A claim whose holder died is taken over once idle past the timeout, and a
    cached shard that fails its checksum is fetched again rather than trusted."""
    import os

    import panoengine.decentralized.relay as relay_mod
    monkeypatch.setattr(relay_mod, "_SITE_POLL_S", 0.01)

    async def scenario():
        relay, server, base_url = await _start_relay()
        try:
            sd = _site_sd()
            shards = await _publish(base_url, 1, sd)
            client = RelayClient([base_url], site_cache_dir=str(tmp_path))
            manifest = build_manifest(1, shards)
            vdir = client._site_version_dir(base_url, manifest)
            vdir.mkdir(parents=True)
            (vdir / ".claim-0").write_text("dead-host:1")        # holder died
            old = time.time() - relay_mod._SITE_CLAIM_STALE_S - 1
            os.utime(vdir / ".claim-0", (old, old))
            (vdir / "1").write_bytes(b"corrupted")               # bad cached shard

            version, restored = await client.fetch_latest()
            assert version == 1 and all(torch.equal(restored[k], sd[k]) for k in sd)
            assert (vdir / "0").read_bytes() == shards[0]
            assert (vdir / "1").read_bytes() == shards[1]
            assert not list(vdir.glob(".claim-*")) and not list(vdir.glob("*.part"))
        finally:
            await server.close()

    asyncio.run(scenario())


def test_site_cache_keeps_only_the_two_newest_versions(tmp_path, monkeypatch):
    monkeypatch.setattr(relay_mod, "_IN_USE_S", 0.0)  # count-based eviction only
    async def scenario():
        relay, server, base_url = await _start_relay()
        try:
            client = RelayClient([base_url], site_cache_dir=str(tmp_path))
            for version in (1, 2, 3):
                await _publish(base_url, version, _site_sd())
                # min_version = the version held, as the worker passes it
                assert (await client.fetch_latest(min_version=version - 1))[0] == version
                time.sleep(0.01)   # distinct mtimes for the newest-first prune
            names = sorted(p.name.split("-")[0] for p in tmp_path.glob("*/v*"))
            assert names == ["v2", "v3"]
        finally:
            await server.close()

    asyncio.run(scenario())


def test_site_fetchers_join_the_version_their_site_already_started(tmp_path, monkeypatch):
    """A fetcher that gets ready after a newer version came out still takes the
    version its site already has -- split once over the relay link -- instead
    of the relay's latest; a same-numbered dir with other content (another
    run's) is never taken for it."""
    monkeypatch.setattr(relay_mod, "_SITE_POLL_S", 0.01)

    async def scenario():
        relay, server, base_url = await _start_relay()
        try:
            sd = _site_sd()
            await _publish(base_url, 1, sd)
            first = RelayClient([base_url], site_cache_dir=str(tmp_path))
            assert (await first.fetch_latest())[0] == 1   # the site now holds v1
            await _publish(base_url, 2, {k: v + 1 for k, v in sd.items()})
            relay_dir = next(tmp_path.iterdir())
            (relay_dir / "v2-0123456789ab").mkdir()        # v2 by number, wrong content
            counts = _count_shard_gets(relay, monkeypatch)
            late = RelayClient([base_url], site_cache_dir=str(tmp_path))
            version, restored = await late.fetch_latest()
            assert version == 1 and counts == {}            # joined v1 from the cache
            assert all(torch.equal(restored[k], sd[k]) for k in sd)
            version, restored = await late.fetch_latest(min_version=1)
            assert version == 2 and len(counts) == 4        # then moved on, downloading
            assert torch.equal(restored["w0"], sd["w0"] + 1)
        finally:
            await server.close()

    asyncio.run(scenario())


def test_relay_spares_a_version_still_being_fetched(monkeypatch):
    """Eviction keeps a version a fetcher touched recently even past
    retain_last (downloads to a Slurm site outlast retain_last publishes), and
    /manifest/{v} serves only complete, retained versions."""

    async def scenario():
        relay, server, base_url = await _start_relay(retain_last=1)
        try:
            sd = _site_sd()
            await _publish(base_url, 1, sd)
            async with aiohttp.ClientSession() as session:
                async with session.get(f"{base_url}/manifest/1") as resp:
                    assert resp.status == 200               # a fetcher starts on v1
                await _publish(base_url, 2, sd)
                assert relay.complete_manifest(1) is not None   # spared, in use
                monkeypatch.setattr(relay_mod, "_IN_USE_S", 0.0)
                await _publish(base_url, 3, sd)
                assert relay.latest_version() == 3
                assert relay.complete_manifest(1) is None and relay.complete_manifest(2) is None
                relay.publish_manifest(4, build_manifest(4, [b"x"]))   # no shards yet
                for version in (1, 4):
                    async with session.get(f"{base_url}/manifest/{version}") as resp:
                        assert resp.status == 404
        finally:
            await server.close()

    asyncio.run(scenario())


def test_worker_site_cache_dir(monkeypatch):
    """Generators share shards where `make ensure` finds a shared cache root,
    and download directly elsewhere."""
    monkeypatch.delenv("PF_RELAY_SITE_CACHE", raising=False)
    monkeypatch.delenv("PF_ENV_CACHE_DIR", raising=False)
    monkeypatch.setenv("HOME", "/home/u/.sky_clusters/sym-r1-i1-abc")   # a Slurm job
    assert worker_mod._site_relay_cache() == "/home/u/.panofabric-cache/relay"
    monkeypatch.setenv("PF_ENV_CACHE_DIR", "/scratch/u/pf-cache")
    assert worker_mod._site_relay_cache() == "/scratch/u/pf-cache/relay"
    monkeypatch.setenv("PF_RELAY_SITE_CACHE", "0")
    assert worker_mod._site_relay_cache() is None
    monkeypatch.delenv("PF_RELAY_SITE_CACHE")
    monkeypatch.delenv("PF_ENV_CACHE_DIR")
    monkeypatch.setenv("HOME", "/root")                                  # a cloud VM
    assert worker_mod._site_relay_cache() is None


def test_worker_refuses_a_site_relay_without_its_site():
    with pytest.raises(ValueError, match="needs site"):
        AsyncInferenceWorker(SimpleNamespace(site_relay_host="10.0.0.7", site=""))


def test_relay_advertises_only_complete_versions():
    """A manifest whose shards are still landing is not "latest": a fetcher
    would 404 on the missing shards and re-download the rest on every retry."""
    async def scenario():
        relay, server, base_url = await _start_relay()
        try:
            client = RelayClient([base_url])
            sd = _state_dict()
            shards = shard_state_dict(sd, num_shards=2)
            await client.publish(1, shards, build_manifest(1, shards))

            relay.publish_manifest(2, build_manifest(2, shards))
            relay.publish_shard(2, 0, shards[0])
            assert relay.latest_version() == 1
            version, _ = await client.fetch_latest(min_version=0)
            assert version == 1
            assert await client.fetch_latest(min_version=1) is None

            relay.publish_shard(2, 1, shards[1])
            assert relay.latest_version() == 2
        finally:
            await server.close()

    asyncio.run(scenario())


# --------------------------------------------------------------------- #
# The rollout-return queue (workers -> trainer).
# --------------------------------------------------------------------- #


async def _start_rollout_queue(maxsize=64):
    server = RolloutQueueServer(maxsize=maxsize)
    test_server = TestServer(server.app())
    await test_server.start_server()
    base_url = str(test_server.make_url("")).rstrip("/")
    return server, test_server, base_url


def test_rollout_queue_wire_protocol_and_client_robustness():
    """push/pop round trip over the wire; a push to a full queue WAITS until a
    pop makes room (backpressure: the worker slows to the trainer's pace
    instead of piling up rollouts that go stale); malformed metadata gets 400
    without crashing the server, and a truncated payload is dropped by pop()
    rather than raised; and send() reports failure as False rather than
    raising -- a dead queue endpoint must not take the worker down."""

    async def scenario():
        # Nothing listening: send() must return False, not raise.
        assert (
            await RolloutQueuePushClient("http://localhost:1").send(0, 1, ["g"])
            is False
        )
        server, test_server, base_url = await _start_rollout_queue(maxsize=1)
        try:
            pusher = RolloutQueuePushClient(base_url, full_retry_s=0.02)
            popper = RolloutQueuePopClient(base_url)
            assert await popper.pop() is None  # nothing pushed yet
            accepted = await pusher.send(worker_id=3, version=7, groups=["g1", "g2"])
            assert accepted is True
            # Nothing has popped yet, so the queue (maxsize=1) is now full:
            # the next push waits instead of dropping its batch.
            waiting = asyncio.create_task(pusher.send(0, 8, ["g3"]))
            await asyncio.sleep(0.2)
            assert not waiting.done() and server.num_rejected >= 1

            assert await popper.pop() == (3, 7, ["g1", "g2"])
            assert await asyncio.wait_for(waiting, 5) is True
            assert await popper.pop() == (0, 8, ["g3"])
            assert server.num_received == 2 and server.num_popped == 2
            assert await popper.pop() is None  # drained (at-most-once claims)

            ok_headers = {WORKER_ID_HEADER: "1", VERSION_HEADER: "9"}
            async with aiohttp.ClientSession() as session:
                for headers, payload in (
                    ({}, encode(["g"])),  # no metadata
                    ({WORKER_ID_HEADER: "1"}, encode(["g"])),  # no version
                    ({WORKER_ID_HEADER: "x", VERSION_HEADER: "9"}, encode(["g"])),
                    (ok_headers, b""),  # empty payload
                ):
                    async with session.post(
                        f"{base_url}/rollouts", data=payload, headers=headers
                    ) as resp:
                        assert resp.status == 400
                assert server.num_received == 2  # nothing malformed was enqueued

                # The server reads only a payload's format, so one that ends
                # early is accepted -- and pop() drops it instead of raising.
                async with session.post(
                    f"{base_url}/rollouts", data=encode(["g"])[:-3], headers=ok_headers
                ) as resp:
                    assert resp.status == 204
            assert await popper.pop() is None
            assert server.num_popped == 3
        finally:
            await test_server.close()

    asyncio.run(scenario())


def test_a_worker_of_another_version_is_named_on_both_ends(monkeypatch):
    """Two engine versions can meet in one run. The queue refuses a batch in another
    format: that worker stops with an error naming both formats, and so does the
    trainer once it happens three times in a row -- it must not wait for its stall
    timeout and then blame dead workers."""

    async def scenario():
        server, test_server, base_url = await _start_rollout_queue()
        try:
            pusher = RolloutQueuePushClient(base_url)
            popper = RolloutQueuePopClient(base_url)
            other = encode(["g"]).replace(b"rollouts/1", b"rollouts/2", 1)
            monkeypatch.setattr("panoengine.train.rl.rollout_format.encode", lambda g: other)
            both = r"'panoengine-rollouts/1'.*'panoengine-rollouts/2'"
            for _ in range(2):
                with pytest.raises(WireFormatError, match=both):
                    await pusher.send(4, 11, ["g"])
            monkeypatch.undo()
            assert await pusher.send(5, 11, ["g"]) is True
            assert await popper.pop() is None
            assert await popper.pop() is None
            assert await popper.pop() == (5, 11, ["g"])  # a good batch ends the run of bad ones
            assert server.num_received == server.num_popped == 1

            server.queue.put_nowait((4, 11, other))  # as from a queue that does not check
            assert await popper.pop() is None
            for _ in range(2):
                server.queue.put_nowait((4, 11, "the rollout queue refused ..."))
            assert await popper.pop() is None
            with pytest.raises(RuntimeError, match="in a row .* the rollout queue refused"):
                await popper.pop()
        finally:
            await test_server.close()

    asyncio.run(scenario())


def test_pop_raises_once_batches_stay_unreadable():
    """One unreadable batch is corruption: dropped. A run of them means the
    workers send what this trainer can't read (different code), so pop()
    raises -- killing the consumer stops the trainer with that cause, instead
    of starving it until a stall timeout blames dead workers."""

    async def scenario():
        server, test_server, base_url = await _start_rollout_queue()
        headers = {WORKER_ID_HEADER: "2", VERSION_HEADER: "7"}
        try:
            async with aiohttp.ClientSession() as session:
                async def push(payload):
                    async with session.post(
                        f"{base_url}/rollouts", data=payload, headers=headers
                    ) as resp:
                        assert resp.status == 204

                popper = RolloutQueuePopClient(base_url, max_unreadable_in_a_row=3)
                junk = encode(["g"])[:-3]
                for payload in (junk, junk, encode(["g"])):
                    await push(payload)
                assert await popper.pop() is None
                assert await popper.pop() is None
                assert await popper.pop() == (2, 7, ["g"])  # resets the run

                for _ in range(3):
                    await push(junk)
                assert await popper.pop() is None
                assert await popper.pop() is None
                with pytest.raises(RuntimeError, match="3 rollout batches in a row"):
                    await popper.pop()
        finally:
            await test_server.close()

    asyncio.run(scenario())


def test_pop_swallows_slow_queue_timeout():
    """Regression: pop() promises never to raise, but aiohttp reports a slow
    server as plain asyncio.TimeoutError (NOT a ClientError) -- one slow
    response killed a replica's rollout consumer mid-benchmark. It must come
    back as None instead."""

    async def scenario():
        async def hang(request):
            await asyncio.sleep(30)

        app = web.Application()
        app.router.add_post("/rollouts/pop", hang)
        server = TestServer(app)
        await server.start_server()
        try:
            client = RolloutQueuePopClient(
                str(server.make_url("")).rstrip("/"), timeout_s=0.1
            )
            assert await asyncio.wait_for(client.pop(), 5) is None
        finally:
            await server.close()

    asyncio.run(scenario())


# --------------------------------------------------------------------- #
# AsyncInferenceReplica's remote-rollout consumer: worker-pushed batches must land
# in the SAME buffer the local per-engine producers feed, tagged with the
# batch's version exactly like a local producer tags its own puts.
# --------------------------------------------------------------------- #


class _FakeRelayClient:
    """Stands in for RelayClient on both ends of the relay tier: records
    publishes (trainer side) and pops canned fetch_latest results (worker
    side)."""

    def __init__(self, results=()):
        self.published = []
        self._results = list(results)

    async def publish(self, version, shard_bytes, manifest):
        self.published.append((version, len(shard_bytes), manifest))

    async def fetch_latest(self, min_version=0):
        return self._results.pop(0) if self._results else None


def make_async_inference_replica():
    """A pure-learner AsyncInferenceReplica with only the publish state,
    skipping RLTrainer.__init__ (no actors, no generators). Its fake trainer
    acts like SnapshotPolicyTrainer.publish_to_relay: it starts an upload when
    the previous one finished (``r.upload_done``) and reports finished ones."""
    r = object.__new__(AsyncInferenceReplica)
    r.config = SimpleNamespace(replica_id=0, num_shards=2, full_copy_every=10)
    r._relay_urls = ["http://relay"]
    r._latest_published = r._window_published = 0
    r._policy_version = r._version_base = 0
    r.offered, r.started, r.upload_done = [], [], True
    pending = []

    async def publish_to_relay(*, version, relay_urls, num_shards, full_copy_every):
        r.offered.append(version)
        reports = []
        if r.upload_done and pending:
            reports = [{"version": pending.pop(), "num_shards": num_shards,
                        "bytes": 10**9, "seconds": 1.0}]
        if not r.upload_done or pending:
            return {0: {"started": False, "reports": reports}}
        r.started.append(version)
        pending.append(version)
        r.upload_done = False
        return {0: {"started": True, "reports": reports}}

    r.trainer = SimpleNamespace(
        all_ranks=SimpleNamespace(publish_to_relay=_ep(publish_to_relay))
    )
    r._buffer = asyncio.Queue()
    r._num_dropped = 0
    return r


def test_publishes_after_any_step_whose_previous_upload_finished():
    """No cadence: every step offers its weights (as version step + 1), and the
    trainer starts an upload only once the previous one is done; the window
    boundary just reports what got published."""

    async def scenario():
        r = make_async_inference_replica()
        for step in range(1, 6):
            r._policy_version = step
            if step == 3:
                r.upload_done = True  # v2's upload finishes during step 3
            await r._after_inner_step(0.0)
        assert r.offered == [2, 3, 4, 5, 6]
        assert r.started == [2, 4]  # 3 found v2 still uploading; 5, 6 found v4
        stats = await r._window_sync(t0=0.0)
        assert stats == ("buffer: depth=0 dropped=0 | relay: 1 published, latest v2")
        assert (await r._window_sync(t0=0.0)).endswith("relay: 0 published, latest v2")

    asyncio.run(scenario())


def test_background_publisher_uploads_off_the_caller_and_reports(tmp_path):
    """The trainer-side half: stage() copies into reused host buffers, start()
    returns at once and uploads on a thread, a second stage() while that runs
    is refused, and outcomes -- including a dead relay -- come back as reports
    instead of exceptions on the thread."""

    async def scenario():
        relay, server, base_url = await _start_relay(retain_last=2)
        try:
            pub = BackgroundPublisher()
            sd = _state_dict()
            for name, t in sd.items():
                pub.stage(name, t)
            gate = threading.Event()
            real_upload = pub._upload
            pub._upload = lambda *a: (gate.wait(5), real_upload(*a))
            pub.start(7, [base_url], 2, 1)  # full copies only: the buffers are reused
            assert pub.busy()
            with pytest.raises(RuntimeError, match="previous upload"):
                pub.stage("layer.bias", sd["layer.bias"])
            gate.set()
            await asyncio.to_thread(pub.join)
            [report] = pub.take_reports()
            assert report["version"] == 7 and report["num_shards"] == 2
            version, restored = await RelayClient([base_url]).fetch_latest()
            assert version == 7
            assert all(torch.equal(restored[k], sd[k]) for k in sd)

            buf = pub._buffers["layer.weight"]
            pub.stage("layer.weight", sd["layer.weight"] + 1)  # reused, not regrown
            assert pub._buffers["layer.weight"] is buf
            pub._upload = real_upload
            pub.start(8, ["http://127.0.0.1:9"], 1, 1)  # nothing listens there
            await asyncio.to_thread(pub.join)
            [report] = pub.take_reports()
            assert report["version"] == 8 and "error" in report
        finally:
            await server.close()

    asyncio.run(scenario())


# --------------------------------------------------------------------- #
# AsyncInferenceWorker poll loop.
# --------------------------------------------------------------------- #


class _FakeRollouter:
    def __init__(self):
        self.groups_run = []

    def get_training_sample(self):
        return 0, "sample"

    async def run_group_rollouts(
        self, *, generate_fn, release_session_fn, sample, group_id, group_size, sampling
    ):
        self.groups_run.append(group_id)
        # Stands in for a real RolloutGroup: one rollout of 3 generated tokens.
        turn = SimpleNamespace(completion_token_ids=[0] * 3)
        return SimpleNamespace(group_id=group_id, rollouts=[SimpleNamespace(turns=[turn])])


class _FakeRolloutQueueClient:
    def __init__(self):
        self.sent = []
        self.paces = []
        self.share = None

    async def send(self, worker_id, version, groups, pace=None):
        self.sent.append((worker_id, version, list(groups)))
        self.paces.append(pace)
        return True


class _SharingQueueClient(_FakeRolloutQueueClient):
    """A queue that asks a worker for ``share`` groups in flight once it reports
    its pace, unless the worker is set to keep its own (rollout_queue.split_groups)."""

    def __init__(self, share):
        super().__init__()
        self._share = share

    async def send(self, worker_id, version, groups, pace=None):
        await super().send(worker_id, version, groups, pace)
        if pace is not None:
            self.share = self._share if pace.split == "speed" else pace.groups
        return True


class _TimedRollouter(_FakeRollouter):
    """Each group takes a moment; notes how many run when one starts."""

    def __init__(self):
        super().__init__()
        self.running = 0
        self.load_at_start = []

    async def run_group_rollouts(self, **kwargs):
        self.running += 1
        self.load_at_start.append(self.running)
        try:
            await asyncio.sleep(0.01)
            return await super().run_group_rollouts(**kwargs)
        finally:
            self.running -= 1


class _FakeTorchStore:
    """TorchStore's layout for a state dict: one entry per tensor under
    ``<key>/<name>`` plus ``<key>/MAPPING``."""

    def __init__(self):
        self.store = {}

    async def put_state_dict(self, state_dict, key):
        self.store.update({f"{key}/{k}": v for k, v in state_dict.items()})
        self.store[f"{key}/MAPPING"] = sorted(state_dict)



def make_worker(
    monkeypatch, results, *, num_rounds=0, groups_per_round=1, work_split="speed"
):
    fake_ts = _FakeTorchStore()
    monkeypatch.setattr(worker_mod, "ts", fake_ts)

    pull_calls = []
    released = []

    async def fake_pull(version):
        pull_calls.append(version)

    async def fake_release_groups(group_ids):
        released.extend(group_ids)

    w = object.__new__(AsyncInferenceWorker)
    w.config = SimpleNamespace(
        worker_id=0,
        num_rounds=num_rounds,
        poll_interval_s=0,
        groups_per_round=groups_per_round,
        group_size=1,
        round_slowdown_factor=1.0,
        work_split=work_split,
    )
    w._version = 0
    w._pace_speed = w._pace_seconds = 0.0
    w._pace_in_flight = w._paced = 0
    w._relay_client = _FakeRelayClient(results)
    w._rollout_queue_client = _FakeRolloutQueueClient()
    w.generator_router = SimpleNamespace(
        pull_model_state_dict=_ep_one(fake_pull),
        release_groups=_ep_one(fake_release_groups),
    )
    w._rollouter = _FakeRollouter()
    w._sampling = None
    w._released_groups = released
    return w, fake_ts, pull_calls


def test_worker_free_runs_without_a_newer_checkpoint(monkeypatch):
    """Regression for the heloco_async_inference window-0 deadlock: the
    worker loads the first checkpoint (v1), then keeps generating rounds at
    that SAME version even though the relay never publishes anything newer
    (fetch_latest returns None forever after the first). A checkpoint-gated
    worker would produce exactly ONE round and then idle, starving a trainer
    whose only rollout source is this worker."""
    # Only ONE checkpoint ever exists; every later poll returns None.
    results_dict = {"w": torch.zeros(1)}
    results = [(1, results_dict), None, None, None]
    w, fake_ts, pull_calls = make_worker(
        monkeypatch, results, num_rounds=3, groups_per_round=1
    )

    asyncio.run(w.run())

    # Three rounds ran despite only one checkpoint fetch, all tagged v1.
    assert pull_calls == [1]  # loaded the checkpoint exactly once
    assert w._version == 1
    # The fetched dict is released once TorchStore holds the weights;
    # TorchStore keeps its copy (a repeated put reuses its segments in place).
    assert results_dict == {} and "model_state_dict/w" in fake_ts.store
    assert len(w._rollouter.groups_run) == 3  # 1 group/round x 3 rounds
    # Each group's cache salts are released once it is done generating.
    assert w._released_groups == w._rollouter.groups_run
    sent = w._rollout_queue_client.sent
    assert [(wid, ver, len(g)) for wid, ver, g in sent] == [
        (0, 1, 1),
        (0, 1, 1),
        (0, 1, 1),
    ]


@pytest.mark.parametrize(
    "work_split, share, last_load", [("speed", 2, 2), ("even", 2, 4), ("speed", 10**6, 8)]
)
def test_worker_keeps_the_share_the_queue_gives_it(monkeypatch, work_split, share, last_load):
    """A worker reports its pace once a round of its groups has finished, and from
    then on keeps as many groups in flight as the queue answers (which keeps a
    worker set to "even" at its own groups_per_round), but never more than twice
    its own. A new number of groups in flight is measured afresh before the worker
    reports its pace again."""
    w, _, _ = make_worker(
        monkeypatch, [(1, {"w": torch.zeros(1)})], num_rounds=6, groups_per_round=4,
        work_split=work_split,
    )
    w._rollouter = _TimedRollouter()
    w._rollout_queue_client = _SharingQueueClient(share=share)

    asyncio.run(w.run())

    paces = w._rollout_queue_client.paces
    # 6 rounds of 4 groups, each sent whole; the last finished groups go out together.
    assert len(paces) >= 24
    assert paces[:3] == [None] * 3
    measured = [p for p in paces if p is not None]
    assert all(
        (p.groups, p.split) == (4, work_split) and p.speed > 0 and p.seconds > 0
        for p in measured
    )
    assert measured[0] == paces[3] and measured[0].in_flight == 4
    assert {p.in_flight for p in measured[1:]} == {last_load}
    assert w._rollouter.load_at_start[:4] == [1, 2, 3, 4]
    assert max(w._rollouter.load_at_start[-8:]) == last_load


def test_worker_seeds_its_pace_with_the_first_rounds_mean(monkeypatch):
    w, _, _ = make_worker(monkeypatch, [], groups_per_round=4)
    turn = SimpleNamespace(completion_token_ids=[0] * 3)
    group = SimpleNamespace(rollouts=[SimpleNamespace(turns=[turn])])

    paces = [w._measure(group, 4, seconds) for seconds in (1.0, 2.0, 3.0, 6.0, 8.0)]

    assert paces[:3] == [None] * 3
    assert paces[3].seconds == 3.0  # the first round's mean
    assert paces[4].seconds == pytest.approx(3.0 + 0.2 * (8.0 - 3.0))
    # A new number of groups in flight starts a new measurement.
    assert w._measure(group, 2, 10.0) is None
    assert w._measure(group, 2, 20.0).seconds == 15.0


def _group(num_tokens=4, reward=0.5):
    turn = SimpleNamespace(
        prompt_token_ids=[0] * 2, completion_token_ids=[0] * (num_tokens - 1),
        metrics=[],
    )
    rollout = SimpleNamespace(
        turns=[turn], reward=reward, logs={}, status=RolloutStatus.COMPLETED
    )
    return SimpleNamespace(rollouts=[rollout])


def _packed(min_policy_versions):
    """What the training batch builder returns for a group: ``(batch,
    group_is_trainable)``, the batch being one DP rank's microbatch grid, its
    token counts, and the per-sample generator policy versions the staleness
    panel reads."""
    return SimpleNamespace(
        microbatch_groups=[[["mb"]]],  # group -> row -> DP rank
        global_loss_token_counts=[4],
        global_routing_token_counts=[4],
        min_policy_versions=list(min_policy_versions),
        group_ids=[0],
    ), True


def _passthrough_pipeline(r, *, min_policy_versions=(0,)):
    """Wire a fake training batch builder actor onto a fake replica: it packs
    one batch per group it's given."""

    async def add_group(*, rollout_group):
        return _packed(min_policy_versions)

    r.training_batch_builder = SimpleNamespace(
        add_group=_ep_one(add_group),
        maybe_release_oldest_batch=SimpleNamespace(broadcast=lambda: None),
        sync_log_step=SimpleNamespace(broadcast=lambda step: None),
    )


async def _noop(*a, **k):
    return None


async def _return(value):
    return value


def make_replica(*, max_staleness=4, policy_version=9):
    """A pure-learner AsyncInferenceReplica with only the consumer state,
    skipping RLTrainer.__init__ (no actors, no generators)."""
    r = object.__new__(AsyncInferenceReplica)
    r.config = SimpleNamespace(
        replica_id=0,
        sync_every=2,
        num_outer_steps=1,
        train_seconds=0.0,
        async_loop=SimpleNamespace(num_prompts_per_train_step=2),
        buffer_groups=8,
        max_staleness=max_staleness,
        queue_poll_interval_s=0,
        rollout_stall_timeout_s=0,
    )
    r._buffer = asyncio.Queue(maxsize=8)
    r._num_dropped = 0
    r._policy_version = policy_version  # reference = policy_version + 1
    r._version_base = 0
    r.generator_router = None  # as Controller.__init__ leaves it: a pure learner spawns none
    r._producers_started = False
    return r


async def _boom():
    raise RuntimeError("consumer exploded")


@pytest.mark.parametrize(
    "consumer, match",
    [
        (_boom, "remote rollout consumer died"),
        (_noop, "remote rollout consumer exited"),
    ],
)
def test_buffer_get_fails_fast_when_consumer_dies(consumer, match):
    async def scenario():
        r = make_replica()
        r._remote_consumer_task = asyncio.create_task(consumer())
        await asyncio.sleep(0.01)
        with pytest.raises(RuntimeError, match=match):
            await r._buffer_get_checked()

    asyncio.run(scenario())


def test_buffer_get_fails_fast_on_rollout_stall():
    """Regression for the silent 15h hang: a crashed remote WORKER leaves the
    consumer task alive and the queue reachable-but-empty forever, which the
    consumer-death check can't see -- the stall timeout must bound the wait."""

    async def scenario():
        r = make_replica()
        r.config.rollout_stall_timeout_s = 0.05
        # Consumer stays alive but never feeds the buffer (dead worker pool).
        r._remote_consumer_task = asyncio.create_task(asyncio.sleep(30))
        with pytest.raises(RuntimeError, match="no rollout arrived"):
            await asyncio.wait_for(r._buffer_get_checked(), 5)
        r._remote_consumer_task.cancel()

    asyncio.run(scenario())


def test_batch_staleness_is_steps_since_the_generating_weights():
    """The logged staleness must live in the SAME space as the max_staleness
    consume gate. Versions are trainer steps (the weights after step k publish
    as v{k+1}), so after step 9 the reference is v10 and a batch whose oldest
    sample came from v8 is 2 steps stale -- whatever the pre-optim counter
    the mixin passes in (once a per-publish counter, which grew without bound
    against per-step policy versions)."""
    r = make_replica(policy_version=9)
    assert r._batch_staleness(999, [8, 9, 10]) == 2  # (9 + 1) - min(8,9,10)
    assert r._batch_staleness(999, []) == 0


def test_collect_and_build_drops_groups_more_steps_stale_than_the_bound():
    async def scenario():
        r = make_replica(max_staleness=4, policy_version=9)
        r.trainer = SimpleNamespace(
            all_ranks=SimpleNamespace(sync_log_step=_ep(lambda step: _noop()))
        )
        _passthrough_pipeline(r, min_policy_versions=[8])
        r._remote_consumer_task = asyncio.create_task(asyncio.sleep(30))
        await r._buffer.put((_group(num_tokens=5), 3))  # 10-3=7 > 4 -> dropped
        await r._buffer.put((_group(num_tokens=5), 8))  # 10-8=2 <= 4 -> kept
        packed, rollout_groups = await asyncio.wait_for(r._collect_and_build(1), 1)
        assert r._num_dropped == 1
        assert len(rollout_groups) == 1
        r._remote_consumer_task.cancel()

    asyncio.run(scenario())


def test_restarted_trainer_numbers_above_the_relay_and_drops_old_rollouts():
    """A restarted trainer begins at step 0 while the relay holds the previous
    attempt's versions. Numbering from latest + max_staleness + 1 makes its 
    weights the relay's newest, and every rollout the old attempt left queued 
    too stale to train on."""

    async def scenario():
        relay, server, base_url = await _start_relay()
        try:
            assert await RelayClient([base_url]).latest_version() == 0  # empty relay
            await _publish(base_url, 85, _site_sd())
            assert await RelayClient([base_url]).latest_version() == 85
        finally:
            await server.close()

        r = make_replica(max_staleness=30, policy_version=0)
        r._version_base = 85 + 30 + 1
        assert r._weights_version() == 117
        r.trainer = SimpleNamespace(
            all_ranks=SimpleNamespace(sync_log_step=_ep(lambda step: _noop()))
        )
        _passthrough_pipeline(r, min_policy_versions=[117])
        r._remote_consumer_task = asyncio.create_task(asyncio.sleep(30))
        await r._buffer.put((_group(num_tokens=5), 85))   # old attempt's: dropped
        await r._buffer.put((_group(num_tokens=5), 117))  # this attempt's: kept
        _, rollout_groups = await asyncio.wait_for(r._collect_and_build(1), 1)
        assert r._num_dropped == 1 and len(rollout_groups) == 1
        r._remote_consumer_task.cancel()

    asyncio.run(scenario())


# --------------------------------------------------------------------- #
# End-to-end controller loop on fakes (mirrors the GPU smoke's shape) for the
# PURE-LEARNER trainer: no generators, consume from a fake embedded queue,
# publish to a fake relay. generator_router is never set -- if any code path
# touched a generator the test would AttributeError, proving zero generation.
# --------------------------------------------------------------------- #


class _InfiniteQueueClient:
    """Pop client on a queue that always has a batch tagged at ``version``
    (the remote worker pool, never empty)."""

    def __init__(self, *, version=1, groups_per_batch=4):
        self.version = version
        self.groups_per_batch = groups_per_batch

    async def pop(self):
        return (
            0,
            self.version,
            [_group(num_tokens=5) for _ in range(self.groups_per_batch)],
        )

    async def generator_metrics(self):
        return {}


def test_train_end_to_end_pure_learner_on_fakes():
    async def scenario():
        r = object.__new__(AsyncInferenceReplica)
        r.config = SimpleNamespace(
            replica_id=0,
            sync_every=2,
            num_outer_steps=2,
            train_seconds=0.0,
            async_loop=SimpleNamespace(num_prompts_per_train_step=2),
            buffer_groups=0,
            max_staleness=4,
            queue_poll_interval_s=0,
            rollout_stall_timeout_s=0,
            num_shards=2,
            full_copy_every=10,
        )
        r._policy_version = r._version_base = 0
        r._num_dropped = 0
        r._relay_urls = ["http://relay"]
        r._latest_published = r._window_published = 0
        # As Controller.__init__ leaves them: a pure learner spawns no generator.
        r.generator_router = None
        r._producers_started = False
        r._pull_task = None
        r._rollouter = SimpleNamespace(state_dict=dict)
        # As the engine's loader leaves every run's metrics processor.
        r.metrics_processor = MetricsProcessor.Config(
            loggers=[StdoutJsonLogger.Config()]
        ).build(log_dir="unused")
        # Rollouts arrive tagged v1 (the initial weights); 4 steps later they
        # are 4 steps stale, still within max_staleness=4 -> nothing dropped.
        r._queue_client = _InfiniteQueueClient(version=1)

        versions = itertools.count(1)
        offered = []

        async def publish_to_relay(*, version, relay_urls, num_shards, full_copy_every):
            offered.append(version)
            return {"started": True, "reports": []}

        fwd_bwd = []

        async def forward_backward(columns, loss_token_counts, routing_token_counts):
            fwd_bwd.append(columns)
            return {0: {"loss/mean": 0.25}}

        r.trainer = SimpleNamespace(
            all_ranks=SimpleNamespace(
                sync_log_step=_ep(_noop),
                optim_step=_ep(
                    lambda resume_state: _return(
                        SimpleNamespace(policy_version=next(versions))
                    )
                ),
                publish_to_relay=_ep(publish_to_relay),
                finish_export=_ep(_noop),
            ),
            by_dp_rank=[SimpleNamespace(forward_backward=_ep(forward_backward))],
        )
        r._get_rank_0_value = lambda x: x
        _passthrough_pipeline(r, min_policy_versions=[r._policy_version])
        r._aggregate_validation = lambda metrics: {}

        await asyncio.wait_for(r.train(), 15)

        assert r._policy_version == 4  # 2 windows x sync_every=2 optim steps
        assert offered == [2, 3, 4, 5]  # each step offered its weights as step + 1
        # Each step's rank got its column of the microbatch grid.
        assert fwd_bwd == [[["mb"]]] * 4
        assert r._remote_consumer_task.done()  # cleaned up
        # Never spawned a generator (nothing set it; a weight refresh would
        # have called into it and failed train()).
        assert r.generator_router is None

    asyncio.run(scenario())


def test_relay_transfer_timeout_does_not_cap_total_transfer_time():
    """A checkpoint transfer must not be bounded by a stopwatch.

    `RelayClient` used to wrap publish/fetch in ClientTimeout(total=30s),
    covering the manifest plus EVERY shard. At Qwen3-4B (~8.8 GB bf16 over 4
    shards) that made publishing arithmetically impossible: run a033803b3539
    logged 26 consecutive `publish of checkpoint v1 failed ()` -- an empty
    str(), i.e. asyncio.TimeoutError -- with shards 0-2 landing and shard 3
    always 404, so no worker assembled a checkpoint and generation never
    started. 0.6B (~1.2 GB) fit in 30 s, so only a 4B run exposed it.

    The bound must be on symptoms of a BROKEN relay (can't connect, went quiet)
    and never on how long a healthy multi-GB upload legitimately takes.
    """
    client = RelayClient(["http://localhost:1"], timeout_s=30.0,
                         stall_timeout_s=120.0)
    t = client._transfer_timeout
    assert t.total is None, (
        "a total timeout caps the whole multi-GB transfer regardless of "
        f"progress; got total={t.total}"
    )
    assert t.sock_connect == 30.0
    assert t.sock_read == 120.0


def test_relay_publish_survives_a_transfer_slower_than_the_old_total():
    """End-to-end: a publish that takes longer than the old 30 s total budget
    must still complete. Simulated by a relay whose shard handler is slow,
    with the bounds compressed so the test stays fast."""
    async def scenario():
        relay, server, base_url = await _start_relay(retain_last=2)
        try:
            sd = _state_dict()
            shards = shard_state_dict(sd, num_shards=2)
            manifest = build_manifest(11, shards)

            # total=None is what matters: each shard takes longer than the
            # whole budget would have allowed, but neither stalls.
            client = RelayClient([base_url], timeout_s=5.0, stall_timeout_s=5.0)
            slow = relay.publish_shard_file

            def slow_put(version, idx, tmp):
                time.sleep(0.15)
                return slow(version, idx, tmp)

            relay.publish_shard_file = slow_put
            await client.publish(11, shards, manifest)
            assert relay.latest_version() == 11
            assert relay.get_shard(11, 0) == shards[0]
            assert relay.get_shard(11, 1) == shards[1]
        finally:
            await server.close()

    asyncio.run(scenario())


def test_collect_and_build_drops_rollouts_from_the_future():
    """Regression: a run whose relay restarted fresh while the rollout queue
    lived on trained window 0 on 48 rollouts the previous run's worker had
    queued under v~33 (logged staleness=-32): the staleness gate only bounds
    how OLD a rollout is. The sole publisher knows nothing newer than its own
    weights can exist, so it must drop those."""

    async def scenario():
        r = make_replica(max_staleness=50, policy_version=0)  # its weights: v1
        r.trainer = SimpleNamespace(
            all_ranks=SimpleNamespace(sync_log_step=_ep(lambda step: _noop()))
        )
        _passthrough_pipeline(r, min_policy_versions=[1])
        r._remote_consumer_task = asyncio.create_task(asyncio.sleep(30))
        await r._buffer.put((_group(num_tokens=5), 33))  # another run's: dropped
        await r._buffer.put((_group(num_tokens=5), 2))   # also never published
        await r._buffer.put((_group(num_tokens=5), 1))   # this run's: kept
        _, rollout_groups = await asyncio.wait_for(r._collect_and_build(1), 1)
        assert r._num_dropped == 2 and len(rollout_groups) == 1
        assert r._window_yield_snapshot()["dropped_future"] == 2
        r._remote_consumer_task.cancel()

    asyncio.run(scenario())


def test_shared_version_strategies_have_no_future_ceiling():
    """HeLoCo trainers share the parameter server's revision, and a worker may
    hold one this trainer has not synced to yet -- a ceiling there would drop
    good rollouts, so only the sole-publisher strategy sets one."""
    from panoengine.train.rl.controller import PureLearnerReplica
    from panoengine.train.rl.replicas import HeLoCoAsyncInferenceReplica

    assert (HeLoCoAsyncInferenceReplica._newest_possible_version
            is PureLearnerReplica._newest_possible_version)
    assert make_replica(policy_version=9)._newest_possible_version() == 10
