# Copyright (c) Panocular AI.
#
# Relay patches end to end: a publisher sends most versions as patches on the
# one before; fetchers that keep up, skip versions, start late or share a site
# cache all assemble every version bit for bit, and fetchers, publishers and
# relays from before patches keep working on full copies.

import asyncio
import dataclasses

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
    return report["kind"]


def _assert_is(got, want):
    """Bit for bit, and the relay's sha256 shard checks of a full copy pass."""
    assert got.keys() == want.keys()
    assert all(torch.equal(weight_patch._bits(got[n]), weight_patch._bits(want[n]))
               for n in want)
    checksums = [build_manifest(0, shard_state_dict(s, 2)).shard_checksums for s in (got, want)]
    assert checksums[0] == checksums[1]


def _shards_served(relay, monkeypatch):
    """The (version, shard) pairs the relay serves."""
    served = set()
    real = relay.shard_path

    def recording(version, idx):
        served.add((version, idx))
        return real(version, idx)

    monkeypatch.setattr(relay, "shard_path", recording)
    return served


def _full(v):
    return {(v, 0), (v, 1)}  # also a pure patch's two shards


def _patch_of_full(v):
    return {(v, 2), (v, 3)}  # the patch that follows a full copy's two shards


def test_fetchers_that_keep_up_skip_or_start_late_assemble_every_version(monkeypatch):
    """F P P F P P F P with a full copy every 3 versions, each with the patch
    alongside. A fetcher that keeps up downloads only patches, one that skips
    applies the patches since the version it holds, and one that starts late
    takes the newest full copy and the patches after it. A caller emptying
    the dict it got (as the worker does) changes nothing."""

    async def scenario():
        relay, server, url = await _start_relay(retain_last=2)
        served = _shards_served(relay, monkeypatch)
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
                    downloads.append((name, v, set(served)))
        finally:
            await server.close()
        return kinds, downloads

    kinds, downloads = asyncio.run(scenario())
    assert kinds == [FULL, PATCH, PATCH, FULL, PATCH, PATCH, FULL, PATCH]
    every = [served for name, _, served in downloads if name == "every"]
    assert every == [_full(1), _full(2), _full(3), _patch_of_full(4), _full(5), _full(6),
                     _patch_of_full(7), _full(8)]
    assert [(v, s) for name, v, s in downloads if name == "skipper"] == [
        (1, _full(1)), (3, _full(2) | _full(3)),
        (6, _patch_of_full(4) | _full(5) | _full(6)), (8, _patch_of_full(7) | _full(8))]
    assert [(v, s) for name, v, s in downloads if name == "late"] == [
        (6, _full(4) | _full(5) | _full(6)), (7, _patch_of_full(7)), (8, _full(8))]


def test_a_fetcher_far_behind_takes_a_full_copy_when_that_costs_less(monkeypatch):
    """Patches that change ~40% of the values each: from v1 to v5, four of them
    cost more than the full copy v4 and the patch v5."""
    gen = torch.Generator().manual_seed(0)
    versions = [{"w": torch.randn(4096, generator=gen).bfloat16()}]
    for _ in range(4):
        w = versions[-1]["w"].clone()
        w[torch.rand(4096, generator=gen) < 0.4] += 1
        versions.append({"w": w})

    async def scenario():
        relay, server, url = await _start_relay()
        served = _shards_served(relay, monkeypatch)
        pub, client, kinds = BackgroundPublisher(), RelayClient([url]), []
        try:
            for v, state in enumerate(versions, 1):
                kinds.append(await _publish(pub, v, state, [url]))
                if v == 1:
                    await client.fetch_latest()
            served.clear()
            version, got = await client.fetch_latest(min_version=1)
        finally:
            await server.close()
        assert kinds == [FULL, PATCH, PATCH, FULL, PATCH] and version == 5
        _assert_is(got, versions[-1])
        assert served == _full(4) | _full(5)

    asyncio.run(scenario())


def test_a_site_cache_shares_patches_too(tmp_path, monkeypatch):
    """Fetchers on one site download each patch shard once between them."""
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
    # A patch's dir is not one a fetcher from before patches would join, and the
    # full copy the patches apply to stays.
    assert sorted(d.name[:3] for d in tmp_path.glob("*/*")) == ["p2-", "p3-", "v1-"]


def _counting_shards(relay, monkeypatch):
    """Every (version, shard) the relay serves, repeats included."""
    served = []
    real = relay.shard_path

    def recording(version, idx):
        served.append((version, idx))
        return real(version, idx)

    monkeypatch.setattr(relay, "shard_path", recording)
    return served


def test_a_site_keeps_the_chain_a_slower_fetcher_still_walks(tmp_path, monkeypatch):
    """Two fetchers on one site walk the full copy v1 and the patches after it; the
    first gets ahead while the second still reads v1. The first one's pruning
    leaves v1 in place, so the second assembles v4 from the cache alone."""
    monkeypatch.setattr(relay_mod, "_SITE_POLL_S", 0.01)

    async def scenario():
        relay, server, url = await _start_relay()
        versions, pub = _versions(4), BackgroundPublisher()
        try:
            for v, state in enumerate(versions, 1):
                await _publish(pub, v, state, [url], full_copy_every=10)
            served = _counting_shards(relay, monkeypatch)
            a, b = (RelayClient([url], site_cache_dir=str(tmp_path)) for _ in range(2))
            a_done = asyncio.Event()
            real = RelayClient._read_cached_shard

            async def slow_read(path, idx, manifest):
                if path.parent.name.startswith("v1-") and idx == 1:
                    await a_done.wait()   # b reads v1 slowly
                return await real(path, idx, manifest)

            b._read_cached_shard = slow_read
            ta = asyncio.create_task(a.fetch_latest())
            ta.add_done_callback(lambda _: a_done.set())
            results = await asyncio.gather(ta, b.fetch_latest())
        finally:
            await server.close()
        for version, got in results:
            assert version == 4
            _assert_is(got, versions[-1])
        assert sorted(served) == sorted(set(served))   # each shard crossed once

    asyncio.run(scenario())


def test_a_site_cache_drops_what_no_chain_needs(tmp_path, monkeypatch):
    """A site keeps the newest full copy and the patches after it, plus one older
    dir. At the next full-copy version (here the patch sent with it) the older
    chain goes, and so does a dir another run left behind."""
    import os
    import time

    async def scenario():
        relay, server, url = await _start_relay()
        versions, pub = _versions(7), BackgroundPublisher()
        client = RelayClient([url], site_cache_dir=str(tmp_path))
        seen = {}
        try:
            for v, state in enumerate(versions, 1):
                await _publish(pub, v, state, [url])
                assert (await client.fetch_latest(min_version=v - 1))[0] == v
                if v == 1:   # another run's newer version number, in an older dir
                    other = next(tmp_path.iterdir()) / "v9-0123456789ab"
                    other.mkdir()
                    os.utime(other, (1, 1))
                seen[v] = sorted(d.name.split("-")[0] for d in tmp_path.glob("*/*"))
                time.sleep(0.01)   # distinct mtimes
        finally:
            await server.close()
        assert seen[3] == ["p2", "p3", "v1", "v9"]
        assert seen[6] == ["p3", "p4", "p5", "p6"]
        assert seen[7] == ["p6", "p7"]

    asyncio.run(scenario())


def test_a_fetcher_carries_on_when_its_site_dir_is_pruned(tmp_path, monkeypatch):
    """Another fetcher (an older one, say) removes the version's dir mid-download:
    the shard just downloaded is still used, the dir comes back, and only the
    shards the site lost cross the link again, not the whole copy."""
    monkeypatch.setattr(relay_mod, "_SITE_POLL_S", 0.01)

    async def scenario():
        relay, server, url = await _start_relay()
        versions, pub = _versions(1), BackgroundPublisher()
        try:
            await _publish(pub, 1, versions[0], [url])
            served = _counting_shards(relay, monkeypatch)
            client = RelayClient([url], site_cache_dir=str(tmp_path))
            real, pruned = relay_mod.verify_shard, []

            def prune_once(idx, data, manifest):
                if not pruned:   # shard 0 is downloaded; its dir vanishes
                    vdir = next(tmp_path.glob("*/v1-*"))
                    pruned.append(vdir)
                    relay_mod.shutil.rmtree(vdir)
                return real(idx, data, manifest)

            monkeypatch.setattr(relay_mod, "verify_shard", prune_once)
            version, got = await client.fetch_latest()
        finally:
            await server.close()
        assert version == 1
        _assert_is(got, versions[0])
        assert sorted(served) == [(1, 0), (1, 1)]
        assert sorted(p.name for p in pruned[0].iterdir()) == ["1"]   # back, with shard 1

    asyncio.run(scenario())


def test_older_fetchers_get_full_copies():
    """A fetcher from before patches asks for the newest version with no query:
    the relay offers it the newest full copy. It reads only the keys it knows,
    so it fetches the full copy's own shards and not the patch after them."""

    async def scenario():
        _, server, url = await _start_relay()
        versions, pub = _versions(5), BackgroundPublisher()
        try:
            for v, state in enumerate(versions, 1):
                await _publish(pub, v, state, [url])
            async with aiohttp.ClientSession() as session:
                async with session.get(f"{url}/manifest/latest") as resp:
                    data = await resp.json()
                async with session.get(f"{url}/manifest/latest?patches=1") as resp:
                    newest = CheckpointManifest.from_json(await resp.json())
                old = CheckpointManifest(**{k: data[k] for k in (
                    "version", "num_shards", "shard_checksums", "shard_sizes")})
                shards = []
                for idx in range(old.num_shards):
                    async with session.get(f"{url}/shard/{old.version}/{idx}") as resp:
                        shards.append(await resp.read())
        finally:
            await server.close()
        assert (old.version, data["patch"]["base"], newest.version, newest.base) == (4, 3, 5, 4)
        _assert_is(reassemble_state_dict(shards, old), versions[3])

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

    with_patch = dataclasses.replace(build_manifest(3, full), patch=build_manifest(
        3, patch, base=2, digest="d", first_shard=1))

    async def scenario():
        relay, server, url = await _start_relay()
        statuses = []
        try:
            async with aiohttp.ClientSession() as session:
                for version, manifest, idx, shard in (
                    (1, build_manifest(1, full), 0, patch[0]),
                    (2, build_manifest(2, patch, base=1, digest="d"), 0, full[0]),
                    (3, with_patch, 1, full[0]),
                    (3, with_patch, 0, full[0]),
                    (3, with_patch, 1, patch[0]),
                ):
                    await session.post(f"{url}/publish/{version}/manifest",
                                       json=manifest.to_json())
                    async with session.post(f"{url}/publish/{version}/shard/{idx}",
                                            data=bytes(shard)) as resp:
                        statuses.append(resp.status)
        finally:
            await server.close()
        return statuses, relay.complete_manifest(3)

    statuses, complete = asyncio.run(scenario())
    assert statuses == [415, 415, 415, 204, 204] and complete == with_patch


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


def test_a_patch_on_a_full_copy_without_a_digest_applies_in_the_same_fetch():
    """A fetcher keeps no full copy that lacks a digest, but a patch on one still
    applies while it walks the chain."""
    versions = _versions(2)
    full = shard_state_dict(versions[0], 2)
    patch = shard_patch(weight_patch.diff(versions[0], versions[1]), 2)

    async def scenario():
        _, server, url = await _start_relay()
        client = RelayClient([url])
        try:
            await client.publish(1, full, build_manifest(1, full))
            await client.publish(2, patch, build_manifest(
                2, patch, base=1, digest=weight_patch.digest(versions[1])))
            version, got = await client.fetch_latest()
        finally:
            await server.close()
        assert version == 2 and client._held[0] == 2
        _assert_is(got, versions[1])

    asyncio.run(scenario())


def test_full_copy_every_one_keeps_no_second_copy():
    """1 turns patches off, and with them the base the publisher and every
    fetcher would keep."""

    async def scenario():
        _, server, url = await _start_relay()
        pub, versions, client = BackgroundPublisher(), _versions(3), RelayClient([url])
        try:
            kinds = []
            for v, state in enumerate(versions, 1):
                kinds.append(await _publish(pub, v, state, [url], full_copy_every=1))
                version, got = await client.fetch_latest(min_version=v - 1)
                assert version == v and client._held is None
                _assert_is(got, state)
        finally:
            await server.close()
        assert pub._base == {}
        return kinds

    assert asyncio.run(scenario()) == [FULL, FULL, FULL]


def test_a_patch_manifest_names_its_digest():
    data = {"version": 2, "num_shards": 0, "shard_checksums": [], "shard_sizes": [], "base": 1}
    with pytest.raises(ValueError, match="digest"):
        CheckpointManifest.from_json(data)
