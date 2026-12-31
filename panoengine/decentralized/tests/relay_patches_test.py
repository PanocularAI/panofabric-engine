# Copyright (c) Panocular AI.
#
# Relay patches end to end: a publisher sends most versions as patches on the
# one before; fetchers that keep up, skip versions, start late or share a site
# cache all assemble every version bit for bit, and fetchers, publishers and
# relays from before patches keep working on full copies.

import asyncio

import aiohttp
import pytest
import torch
from aiohttp.test_utils import TestServer

import panoengine.decentralized.relay as relay_mod
from panoengine.decentralized.relay import (
    BackgroundPublisher,
    CheckpointManifest,
    RelayClient,
    RelayServer,
    build_manifest,
    reassemble_state_dict,
    shard_patch,
    shard_state_dict,
)
from panoengine.decentralized import weight_patch

FULL, PATCH = "full", "patch"


async def _start_relay(retain_last=5):
    relay = RelayServer(retain_last=retain_last)
    server = TestServer(relay.app())
    await server.start_server()
    return relay, server, str(server.make_url("")).rstrip("/")


def _versions(n):
    """n published versions of a small model: bf16 weights after small fp32 steps
    (most values do not change) and an fp32 head that changes everywhere."""
    gen = torch.Generator().manual_seed(0)
    master = {"w": torch.randn(64, 128, generator=gen) * 0.02,
              "b": torch.randn(128, generator=gen) * 0.02,
              "head": torch.randn(16, 8, generator=gen)}
    out = []
    for _ in range(n):
        out.append({"w": master["w"].bfloat16(), "b": master["b"].bfloat16(),
                    "head": master["head"].clone()})
        for t in master.values():
            t.add_(torch.randn(t.shape, generator=gen).sign() * 2e-7)
    return out


async def _publish(pub, version, state, urls, full_copy_every=3, num_shards=2):
    for name, t in state.items():
        pub.stage(name, t)
    pub.start(version, urls, num_shards, full_copy_every)
    await asyncio.to_thread(pub.join)
    [report] = pub.take_reports()
    assert "error" not in report, report
    return PATCH if "base" in report else FULL


def _assert_is(got, want):
    """Bit for bit, and the relay's sha256 shard checks of a full copy pass."""
    assert got.keys() == want.keys()
    assert all(torch.equal(weight_patch._bits(got[n]), weight_patch._bits(want[n]))
               for n in want)
    checksums = [build_manifest(0, shard_state_dict(s, 2)).shard_checksums for s in (got, want)]
    assert checksums[0] == checksums[1]


def _versions_fetched(relay, monkeypatch):
    """The versions whose shards the relay serves, in order."""
    served = []
    real = relay.shard_path

    def recording(version, idx):
        if not served or served[-1] != version:
            served.append(version)
        return real(version, idx)

    monkeypatch.setattr(relay, "shard_path", recording)
    return served


def test_fetchers_that_keep_up_skip_or_start_late_assemble_every_version(monkeypatch):
    """F P P F P P F P with a full copy every 3 versions. A fetcher that keeps up
    downloads one patch per version; one that skips applies the patches since
    the version it holds, or starts again from the newest full copy when that
    is nearer; one that starts late takes that full copy and the patches after
    it. A caller emptying the dict it got (as the worker does) changes nothing."""

    async def scenario():
        relay, server, url = await _start_relay(retain_last=2)
        served = _versions_fetched(relay, monkeypatch)
        versions = _versions(8)
        pub, kinds = BackgroundPublisher(), []
        clients = {"every": RelayClient([url]), "skipper": RelayClient([url]),
                   "late": RelayClient([url])}
        fetches = {"every": range(1, 9), "skipper": (1, 3, 6, 8), "late": (6, 7, 8)}
        held = dict.fromkeys(clients, 0)
        downloads = []
        try:
            for v, state in enumerate(versions, 1):
                kinds.append(await _publish(pub, v, state, [url]))
                for name, client in clients.items():
                    if v not in fetches[name]:
                        continue
                    served.clear()
                    version, got = await client.fetch_latest(min_version=held[name])
                    assert version == v
                    _assert_is(got, state)
                    got.clear()
                    held[name] = v
                    downloads.append((name, v, list(served)))
        finally:
            await server.close()
        return kinds, downloads

    kinds, downloads = asyncio.run(scenario())
    assert kinds == [FULL, PATCH, PATCH, FULL, PATCH, PATCH, FULL, PATCH]
    every = [served for name, _, served in downloads if name == "every"]
    assert every == [[v] for v in range(1, 9)]
    assert [(v, s) for name, v, s in downloads if name == "skipper"] == [
        (1, [1]), (3, [2, 3]), (6, [4, 5, 6]), (8, [7, 8])]
    assert [(v, s) for name, v, s in downloads if name == "late"] == [
        (6, [4, 5, 6]), (7, [7]), (8, [8])]


def test_a_site_cache_shares_patches_too(tmp_path, monkeypatch):
    monkeypatch.setattr(relay_mod, "_SITE_POLL_S", 0.01)

    async def scenario():
        relay, server, url = await _start_relay()
        versions = _versions(3)
        pub = BackgroundPublisher()
        clients = [RelayClient([url], site_cache_dir=str(tmp_path)) for _ in range(3)]
        try:
            for v, state in enumerate(versions, 1):
                await _publish(pub, v, state, [url], num_shards=3)
                counts = {}
                real = relay.shard_path

                def counting(version, idx, real=real, counts=counts):
                    counts[(version, idx)] = counts.get((version, idx), 0) + 1
                    return real(version, idx)

                monkeypatch.setattr(relay, "shard_path", counting)
                results = await asyncio.gather(
                    *(c.fetch_latest(min_version=v - 1) for c in clients))
                monkeypatch.setattr(relay, "shard_path", real)
                for version, got in results:
                    assert version == v
                    _assert_is(got, state)
                assert counts == {(v, i): 1 for i in range(3)}
        finally:
            await server.close()

    asyncio.run(scenario())


def test_older_fetchers_get_full_copies(monkeypatch):
    """A fetcher from before patches asks for the newest version with no query:
    the relay offers it the newest full copy, which it decodes as ever."""

    async def scenario():
        relay, server, url = await _start_relay()
        versions = _versions(3)
        pub = BackgroundPublisher()
        try:
            for v, state in enumerate(versions, 1):
                await _publish(pub, v, state, [url])
            async with aiohttp.ClientSession() as session:
                async with session.get(f"{url}/manifest/latest") as resp:
                    manifest = CheckpointManifest.from_json(await resp.json())
                async with session.get(f"{url}/manifest/latest?patches=1") as resp:
                    newest = CheckpointManifest.from_json(await resp.json())
                shards = []
                for idx in range(manifest.num_shards):
                    async with session.get(f"{url}/shard/{manifest.version}/{idx}") as resp:
                        shards.append(await resp.read())
        finally:
            await server.close()
        assert (manifest.version, manifest.base, newest.version, newest.base) == (1, None, 3, 2)
        _assert_is(reassemble_state_dict(shards, manifest), versions[0])

    asyncio.run(scenario())


def test_relays_from_before_patches_get_full_copies(monkeypatch):
    """A relay from before patches lists no "base" in its manifests: the publisher
    sends it full copies, and a fetcher gets every version from it."""
    to_json = CheckpointManifest.to_json

    def old_to_json(self):
        data = to_json(self)
        del data["base"], data["digest"]
        return data

    monkeypatch.setattr(CheckpointManifest, "to_json", old_to_json)

    async def scenario():
        relay, server, url = await _start_relay()
        pub, client, kinds = BackgroundPublisher(), RelayClient([url]), []
        try:
            for v, state in enumerate(_versions(3), 1):
                kinds.append(await _publish(pub, v, state, [url]))
                version, got = await client.fetch_latest(min_version=v - 1)
                assert version == v
                _assert_is(got, state)
        finally:
            await server.close()
        return kinds

    assert asyncio.run(scenario()) == [FULL, FULL, FULL]


def test_a_relay_takes_only_the_format_its_manifest_names():
    """What keeps a patch from reaching a fetcher as a full copy: an older relay
    refuses patch shards outright (it knows one format), and this one checks
    each shard against its version's manifest."""
    versions = _versions(2)
    full = shard_state_dict(versions[0], 1)
    patch = shard_patch(weight_patch.diff(versions[0], versions[1]), 1)

    async def scenario():
        relay, server, url = await _start_relay()
        statuses = []
        try:
            async with aiohttp.ClientSession() as session:
                for version, manifest, shard in (
                    (1, build_manifest(1, full), patch[0]),
                    (2, build_manifest(2, patch, base=1, digest="d"), full[0]),
                ):
                    await session.post(f"{url}/publish/{version}/manifest",
                                       json=manifest.to_json())
                    async with session.post(f"{url}/publish/{version}/shard/0",
                                            data=bytes(shard)) as resp:
                        statuses.append(resp.status)
        finally:
            await server.close()
        return statuses

    assert asyncio.run(scenario()) == [415, 415]


def test_the_relay_keeps_every_version_a_patch_needs(monkeypatch):
    monkeypatch.setattr(relay_mod, "_IN_USE_S", 0.0)  # count-based eviction only

    async def scenario():
        relay, server, url = await _start_relay(retain_last=1)
        pub, held = BackgroundPublisher(), []
        try:
            for v, state in enumerate(_versions(5), 1):
                await _publish(pub, v, state, [url])
                held.append(sorted(relay._manifests))
        finally:
            await server.close()
        return held

    assert asyncio.run(scenario()) == [[1], [1, 2], [1, 2, 3], [1, 2, 3, 4], [4, 5]]


def test_a_relay_without_the_base_gets_a_full_copy():
    """A relay that restarted lost the version the next patch would apply to."""

    async def scenario():
        _, first, url = await _start_relay()
        _, second, restarted = await _start_relay()
        versions, pub = _versions(2), BackgroundPublisher()
        try:
            kinds = [await _publish(pub, 1, versions[0], [url]),
                     await _publish(pub, 2, versions[1], [url, restarted])]
            version, got = await RelayClient([restarted]).fetch_latest()
        finally:
            await first.close()
            await second.close()
        assert version == 2
        _assert_is(got, versions[1])
        return kinds

    assert asyncio.run(scenario()) == [FULL, FULL]


def test_a_patch_no_smaller_than_the_weights_goes_as_a_full_copy():
    async def scenario():
        _, server, url = await _start_relay()
        pub = BackgroundPublisher()
        state = {"w": torch.randn(1000)}
        try:
            return [await _publish(pub, 1, state, [url]),
                    await _publish(pub, 2, {"w": state["w"] + 1}, [url])]
        finally:
            await server.close()

    assert asyncio.run(scenario()) == [FULL, FULL]


def test_a_patch_that_does_not_check_out_is_dropped_for_the_full_chain():
    """Weights that came out wrong (here, a held copy changed behind the client's
    back) fail the digest: that fetch gives nothing, and the next one starts
    again from the full copy."""

    async def scenario():
        _, server, url = await _start_relay()
        versions, pub, client = _versions(2), BackgroundPublisher(), RelayClient([url])
        try:
            await _publish(pub, 1, versions[0], [url])
            await client.fetch_latest()
            client._held[1]["w"].view(torch.int16)[0] ^= 1
            await _publish(pub, 2, versions[1], [url])
            first = await client.fetch_latest(min_version=1)
            version, got = await client.fetch_latest(min_version=1)
        finally:
            await server.close()
        assert first is None and version == 2
        _assert_is(got, versions[1])

    asyncio.run(scenario())


def test_full_copy_every_one_keeps_no_second_copy():
    """1 turns patches off, and with them the base the publisher would keep."""

    async def scenario():
        _, server, url = await _start_relay()
        pub, versions = BackgroundPublisher(), _versions(3)
        try:
            kinds = [await _publish(pub, v, s, [url], full_copy_every=1)
                     for v, s in enumerate(versions, 1)]
        finally:
            await server.close()
        assert pub._base == {}
        return kinds

    assert asyncio.run(scenario()) == [FULL, FULL, FULL]


def test_a_patch_manifest_names_its_digest():
    data = {"version": 2, "num_shards": 0, "shard_checksums": [], "shard_sizes": [], "base": 1}
    with pytest.raises(ValueError, match="digest"):
        CheckpointManifest.from_json(data)
