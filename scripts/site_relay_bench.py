# Copyright (c) Panocular AI.
"""Site relays against one hub relay, with real processes on one machine.

A hub relay sits behind a proxy that caps its uplink and counts the bytes it sends.
Two "sites" of two fetchers each then take a new checkpoint version three ways:

  hub         every fetcher downloads from the hub relay (a site without a shared disk)
  site-cache  the fetchers of a site share a directory (a site with a shared disk)
  site-relay  each site runs a site relay, which its fetchers download from

and the bench prints how long until every fetcher holds the version, and how many
bytes crossed the hub's uplink. Loopback stands in for each site's own network.

  python scripts/site_relay_bench.py --mb 256 --uplink-mbps 800
"""

import argparse
import asyncio
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

from panoengine.decentralized.relay import (
    RELAY_TOKEN_ENV,
    RelayClient,
    build_manifest,
    shard_state_dict,
    site_relay,
)

SITES = ("a", "b")
FETCHERS_PER_SITE = 2
TOKEN = "bench"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Uplink:
    """One link's worth of bytes per second, shared by every connection through it."""

    def __init__(self, mbps: float):
        self.rate = mbps * 1e6 / 8
        self.sent = 0
        self._free_at = time.monotonic()

    async def send(self, writer: asyncio.StreamWriter, data: bytes) -> None:
        now = time.monotonic()
        self._free_at = max(now, self._free_at) + len(data) / self.rate
        self.sent += len(data)
        await asyncio.sleep(self._free_at - now)
        writer.write(data)
        await writer.drain()


async def _proxy(listen: int, target: int, uplink: Uplink) -> asyncio.Server:
    async def pump(reader, writer, send):
        try:
            while data := await reader.read(1 << 16):
                await send(writer, data)
        except ConnectionError:
            pass
        finally:
            writer.close()

    async def plain(writer, data):
        writer.write(data)
        await writer.drain()

    async def handle(client_r, client_w):
        up_r, up_w = await asyncio.open_connection("127.0.0.1", target)
        await asyncio.gather(pump(client_r, up_w, plain), pump(up_r, client_w, uplink.send))

    return await asyncio.start_server(handle, "127.0.0.1", listen)


async def _wait_port(port: int) -> None:
    for _ in range(200):
        try:
            _, w = await asyncio.open_connection("127.0.0.1", port)
            w.close()
            return
        except OSError:
            await asyncio.sleep(0.05)
    raise RuntimeError(f"nothing listens on {port}")


def _spawn(*args: str) -> subprocess.Popen:
    env = {**os.environ, "PYTHONUNBUFFERED": "1", RELAY_TOKEN_ENV: TOKEN}
    return subprocess.Popen([sys.executable, *args], env=env, stdout=subprocess.PIPE, text=True)


async def _publish(hub: str, version: int, mb: int) -> None:
    gen = torch.Generator().manual_seed(version)
    state = {f"w{i}": torch.randn(mb * (1 << 18) // 4, generator=gen) for i in range(4)}
    shards = [bytes(s) for s in shard_state_dict(state, 4)]
    await RelayClient([hub]).publish(version, shards, build_manifest(version, shards))


async def _round(mode: str, args, cache: Path) -> tuple[float, float]:
    """Seconds until every fetcher holds version 2, and GB on the hub's uplink for it."""
    hub_port, up_port = _free_port(), _free_port()
    uplink = Uplink(args.uplink_mbps)
    proxy = await _proxy(up_port, hub_port, uplink)
    hub_url, behind = f"http://127.0.0.1:{hub_port}", f"http://127.0.0.1:{up_port}"
    procs = [_spawn("-m", "panoengine.decentralized.relay", "--host", "127.0.0.1",
                    "--port", str(hub_port), "--retain_last", "2")]
    try:
        await _wait_port(hub_port)
        if mode == "site-relay":
            procs += [_spawn(__file__, "site-relay", behind, site) for site in SITES]
            await asyncio.sleep(2)  # registered with the hub
        for site in SITES:
            for _ in range(FETCHERS_PER_SITE):
                extra = {"hub": [], "site-relay": ["--site", site],
                         "site-cache": ["--cache", str(cache / mode / site)]}[mode]
                procs.append(_spawn(__file__, "fetch", behind, *extra))
        fetchers = procs[1 + (len(SITES) if mode == "site-relay" else 0):]
        await _publish(hub_url, 1, args.mb)  # every fetcher starts out holding v1
        for p in fetchers:
            await asyncio.to_thread(p.stdout.readline)
        sent_before = uplink.sent
        await _publish(hub_url, 2, args.mb)
        t0 = time.time()
        held = [json.loads(await asyncio.to_thread(p.stdout.readline))["at"] for p in fetchers]
        return max(held) - t0, (uplink.sent - sent_before) / 1e9
    finally:
        for p in procs:
            p.terminate()
            p.wait(timeout=30)
        proxy.close()


async def _bench(args) -> None:
    with tempfile.TemporaryDirectory() as cache:
        print(f"{len(SITES)} sites x {FETCHERS_PER_SITE} fetchers, {args.mb} MB a version, "
              f"hub uplink {args.uplink_mbps:.0f} Mbit/s")
        for mode in args.modes.split(","):
            seconds, gb = await _round(mode, args, Path(cache))
            print(f"  {mode:<11} all hold v2 after {seconds:6.2f} s; "
                  f"{gb:5.2f} GB on the hub uplink")


async def _fetch(hub: str, site: str, cache: str | None) -> None:
    os.environ.setdefault("PF_HUB_CONNECTIONS", "1")
    client = RelayClient([hub], site=site, token=TOKEN, site_cache_dir=cache)
    version = 0
    while version < 2:
        got = await client.fetch_latest(min_version=version)
        if got is None:
            await asyncio.sleep(0.05)
            continue
        version = got[0]
        print(json.dumps({"version": version, "at": time.time()}), flush=True)


async def _site_relay(hub: str, site: str) -> None:
    async with site_relay(hub, site, "127.0.0.1", TOKEN):
        await asyncio.Event().wait()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd")
    fetch = sub.add_parser("fetch")
    fetch.add_argument("hub")
    fetch.add_argument("--site", default="")
    fetch.add_argument("--cache")
    relay = sub.add_parser("site-relay")
    relay.add_argument("hub")
    relay.add_argument("site")
    parser.add_argument("--mb", type=int, default=256, help="checkpoint size")
    parser.add_argument("--uplink-mbps", type=float, default=800.0)
    parser.add_argument("--modes", default="hub,site-cache,site-relay")
    args = parser.parse_args()
    if args.cmd == "fetch":
        asyncio.run(_fetch(args.hub, args.site, args.cache))
    elif args.cmd == "site-relay":
        asyncio.run(_site_relay(args.hub, args.site))
    else:
        asyncio.run(_bench(args))


if __name__ == "__main__":
    main()
