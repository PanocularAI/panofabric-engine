# Copyright (c) Panocular AI.
#
# Site relays: a relay that pulls from the hub relay once per shard and streams it to
# its site's fetchers while it still arrives, checks every shard against the hub's
# checksum, and leaves its fetchers on the hub relay when it is gone or serves bad
# bytes.

import asyncio
import collections

import aiohttp
import pytest
import torch
from aiohttp import web
from aiohttp.test_utils import TestServer

import panoengine.decentralized.relay as relay_mod
from panoengine.decentralized.relay import (
    BackgroundPublisher,
    RelayClient,
    RelayServer,
    build_manifest,
    shard_state_dict,
    site_relay,
)
from panoengine.decentralized.tests.relay_patches_test import (
    _assert_is,
    _publish,
    _versions,
)

TOKEN = "t0ken"


async def _serve(app):
    server = TestServer(app)
    await server.start_server()
    return server, str(server.make_url("")).rstrip("/")


async def _hub():
    relay = RelayServer()
    server, url = await _serve(relay.app())
    return relay, server, url


def _count_shards(relay, monkeypatch):
    """The (version, shard) pairs ``relay`` serves, counted."""
    served = collections.Counter()
    real = relay.shard_path

    def counting(version, idx):
        served[version, idx] += 1
        return real(version, idx)

    monkeypatch.setattr(relay, "shard_path", counting)
    return served


def _state(seed):
    gen = torch.Generator().manual_seed(seed)
    return {"w": torch.randn(64, 64, generator=gen), "b": torch.randn(64, generator=gen)}


async def _publish_raw(hub, version, state, num_shards=2):
    shards = [bytes(s) for s in shard_state_dict(state, num_shards)]
    manifest = build_manifest(version, shards)
    hub.publish_manifest(version, manifest)
    for idx, data in enumerate(shards):
        hub.publish_shard(version, idx, data)
    return shards


class _SlowUpstream:
    """A relay that sends shard 0 of version 1 in two halves, the second only once
    ``release`` is set."""

    def __init__(self, data: bytes):
        self.data = data
        self.manifest = build_manifest(1, [data])
        self.release = asyncio.Event()
        self.app = web.Application()
        self.app.add_routes([web.get("/manifest/{version}", self._manifest),
                             web.get("/shard/{version}/{idx}", self._shard)])

    async def _manifest(self, request):
        return web.json_response(self.manifest.to_json())

    async def _shard(self, request):
        resp = web.StreamResponse()
        resp.content_length = len(self.data)
        await resp.prepare(request)
        half = len(self.data) // 2
        await resp.write(self.data[:half])
        await self.release.wait()
        await resp.write(self.data[half:])
        await resp.write_eof()
        return resp


def test_a_site_relay_streams_a_shard_while_it_still_arrives():
    async def scenario():
        data = bytes(range(256)) * 4096  # 1 MiB
        upstream = _SlowUpstream(data)
        up_server, up_url = await _serve(upstream.app)
        relay = RelayServer(upstream=up_url)
        server, url = await _serve(relay.app())
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(f"{url}/shard/1/0") as resp:
                    assert resp.status == 200
                    first = await resp.content.readexactly(len(data) // 2)
                    assert relay.shard_path(1, 0) is None  # still landing
                    upstream.release.set()
                    rest = await resp.content.read()
            assert first + rest == data
            await asyncio.sleep(0)  # the pull lands once its last write returns
            assert relay.get_shard(1, 0) == data
        finally:
            await server.close()
            await up_server.close()

    asyncio.run(scenario())


def test_a_site_relay_pulls_each_shard_once_for_all_its_fetchers(monkeypatch):
    async def scenario():
        hub, hub_server, hub_url = await _hub()
        from_hub = _count_shards(hub, monkeypatch)
        shards = await _publish_raw(hub, 1, _state(0))
        relay = RelayServer(upstream=hub_url)
        server, url = await _serve(relay.app())
        try:
            async with aiohttp.ClientSession() as session:

                async def get(idx):
                    async with session.get(f"{url}/shard/1/{idx}") as resp:
                        return await resp.read()

                got = await asyncio.gather(*(get(i) for i in (0, 1, 0, 1, 0)))
                assert got == [shards[i] for i in (0, 1, 0, 1, 0)]
                # A byte range, as a fetcher with more connections than shards asks.
                async with session.get(f"{url}/shard/1/0",
                                       headers={"Range": "bytes=10-19"}) as resp:
                    assert resp.status == 206 and await resp.read() == shards[0][10:20]
            assert from_hub == {(1, 0): 1, (1, 1): 1}
        finally:
            await server.close()
            await hub_server.close()

    asyncio.run(scenario())


def test_patches_reach_a_sites_fetchers_through_its_relay_bit_for_bit(monkeypatch):
    """F P P F P P with the hub; two fetchers of one site take every shard through
    the site relay, which pulls each from the hub once."""

    async def scenario():
        hub, hub_server, hub_url = await _hub()
        from_hub = _count_shards(hub, monkeypatch)
        versions = _versions(6)
        pub = BackgroundPublisher()
        async with site_relay(hub_url, "site-a", "127.0.0.1", TOKEN) as url:
            clients = [RelayClient([hub_url], site="site-a", token=TOKEN) for _ in range(2)]
            try:
                kinds = []
                for v, state in enumerate(versions, 1):
                    kinds.append(await _publish(pub, v, state, [hub_url]))
                    for client in clients:
                        version, got = await client.fetch_latest(min_version=v - 1)
                        assert version == v
                        _assert_is(got, state)
                assert kinds == ["full", "patch", "patch", "full", "patch", "patch"]
                assert url.startswith("http://127.0.0.1:")
                assert from_hub and set(from_hub.values()) == {1}
            finally:
                await hub_server.close()

    asyncio.run(scenario())


def test_fetchers_fall_back_to_the_hub_when_their_site_relay_is_gone():
    async def scenario():
        hub, hub_server, hub_url = await _hub()
        client = RelayClient([hub_url], site="site-a", token=TOKEN)
        try:
            async with site_relay(hub_url, "site-a", "127.0.0.1", TOKEN):
                await _publish_raw(hub, 1, _state(1))
                assert (await client.fetch_latest())[0] == 1
            # Gone, though the hub still names it until it stops hearing from it.
            state = _state(2)
            await _publish_raw(hub, 2, state)
            version, got = await client.fetch_latest(min_version=1)
            assert version == 2 and all(torch.equal(got[k], state[k]) for k in state)
        finally:
            await hub_server.close()

    asyncio.run(scenario())


def test_a_site_relay_keeps_no_shard_that_fails_its_checksum():
    async def scenario():
        data = bytes(1000)
        upstream = _SlowUpstream(data)
        upstream.manifest = build_manifest(1, [b"\x01" * 1000])  # not what it sends
        upstream.release.set()
        up_server, up_url = await _serve(upstream.app)
        relay = RelayServer(upstream=up_url)
        server, url = await _serve(relay.app())
        try:
            async with aiohttp.ClientSession() as session:
                with pytest.raises(aiohttp.ClientPayloadError):
                    async with session.get(f"{url}/shard/1/0") as resp:
                        await resp.read()
            assert relay.shard_path(1, 0) is None
        finally:
            await server.close()
            await up_server.close()

    asyncio.run(scenario())


def test_a_fetcher_leaves_a_site_relay_whose_bytes_fail_the_hubs_checksum(monkeypatch):
    async def scenario():
        hub, hub_server, hub_url = await _hub()
        from_hub = _count_shards(hub, monkeypatch)
        state = _state(3)
        await _publish_raw(hub, 1, state)
        relay = RelayServer(upstream=hub_url)
        server, url = await _serve(relay.app())
        hub.register_site("site-a", url)
        client = RelayClient([hub_url], site="site-a")
        try:
            async with aiohttp.ClientSession() as session:  # the site relay lands v1
                for idx in (0, 1):
                    async with session.get(f"{url}/shard/1/{idx}") as resp:
                        await resp.read()
            relay.shard_path(1, 0).write_bytes(b"\x00" * len(relay.get_shard(1, 0)))
            assert await client.fetch_latest() is None  # its bytes, refused
            version, got = await client.fetch_latest()  # the hub's, from now on
            assert version == 1 and all(torch.equal(got[k], state[k]) for k in state)
            assert from_hub == {(1, 0): 2, (1, 1): 2}  # the site relay's pulls, then ours
        finally:
            await server.close()
            await hub_server.close()

    asyncio.run(scenario())


def test_a_site_relay_drops_a_version_published_again():
    """Versions start over when a trainer starts over: the hub then holds a version
    the site relay kept with other content, and the fetcher's checksum says so."""

    async def scenario():
        hub, hub_server, hub_url = await _hub()
        async with site_relay(hub_url, "site-a", "127.0.0.1"):
            try:
                await _publish_raw(hub, 1, _state(4))
                await RelayClient([hub_url], site="site-a").fetch_latest()
                again = _state(5)
                await _publish_raw(hub, 1, again)
                version, got = await RelayClient([hub_url], site="site-a").fetch_latest()
                assert version == 1 and all(torch.equal(got[k], again[k]) for k in again)
            finally:
                await hub_server.close()

    asyncio.run(scenario())


def test_a_site_relay_refuses_requests_without_the_runs_token():
    async def scenario():
        hub, hub_server, hub_url = await _hub()
        shards = await _publish_raw(hub, 1, _state(6))
        relay = RelayServer(upstream=hub_url, token=TOKEN)
        server, url = await _serve(relay.app())
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(f"{url}/shard/1/0") as resp:
                    assert resp.status == 401
                async with session.get(f"{url}/shard/1/0",
                                       headers={"Authorization": "Bearer nope"}) as resp:
                    assert resp.status == 401
                async with session.get(f"{url}/shard/1/0",
                                       headers={"Authorization": f"Bearer {TOKEN}"}) as resp:
                    assert resp.status == 200 and await resp.read() == shards[0]
        finally:
            await server.close()
            await hub_server.close()

    asyncio.run(scenario())


def test_a_relay_names_a_site_relay_only_while_it_keeps_registering(monkeypatch):
    relay = RelayServer()
    relay.register_site("site-a", "http://10.0.0.7:4100")
    assert relay.site_relay("site-a") == "http://10.0.0.7:4100"
    assert relay.site_relay("site-b") is None
    monkeypatch.setattr(relay_mod, "_SITE_TTL_S", -1.0)
    assert relay.site_relay("site-a") is None


def test_a_relay_refuses_a_site_relay_address_that_is_not_a_url():
    async def scenario():
        hub, hub_server, hub_url = await _hub()
        try:
            async with aiohttp.ClientSession() as session:
                for body in ({"site": "a", "url": "10.0.0.7:4100"}, {"site": "a"},
                             {"site": "", "url": "http://10.0.0.7:4100"}):
                    async with session.post(f"{hub_url}/site_relay", json=body) as resp:
                        assert resp.status == 400
            assert hub.site_relay("a") is None
        finally:
            await hub_server.close()

    asyncio.run(scenario())


def test_a_site_cache_and_a_site_relay_work_together(tmp_path, monkeypatch):
    """A Slurm site has both: its fetchers split the shards through the shared cache
    and download their share from the site relay."""

    async def scenario():
        hub, hub_server, hub_url = await _hub()
        from_hub = _count_shards(hub, monkeypatch)
        state = _state(7)
        await _publish_raw(hub, 1, state, num_shards=4)
        async with site_relay(hub_url, "site-a", "127.0.0.1", TOKEN):
            clients = [RelayClient([hub_url], site="site-a", token=TOKEN,
                                   site_cache_dir=str(tmp_path)) for _ in range(2)]
            try:
                got = await asyncio.gather(*(c.fetch_latest() for c in clients))
                for version, sd in got:
                    assert version == 1 and all(torch.equal(sd[k], state[k]) for k in state)
                assert from_hub == {(1, i): 1 for i in range(4)}
            finally:
                await hub_server.close()

    asyncio.run(scenario())
