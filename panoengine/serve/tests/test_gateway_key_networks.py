# Copyright (c) Panocular AI.
#
# Keys held to networks (gateway/keys.py): where a client connects from decides, never what
# it says; and a name that leads to another endpoint carries the check along.

from __future__ import annotations

import asyncio
import ipaddress

import aiohttp
import pytest

from panoengine.serve.gateway.keys import (
    PASS_HEADER,
    from_networks,
    key_digest,
    names_pass,
    parse_key_set,
)
from panoengine.serve.gateway.names import parse_names
from panoengine.serve.tests.test_gateway_names import CHAT, Endpoint
from panoengine.serve.tests.test_gateway_routing import ADMIN

HOME, AWAY = "127.0.0.0/8", "203.0.113.0/24"
HI = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}


def _keys(*networks: str) -> dict:
    return {"set_hash": "h", "keys": [
        {"key_id": "ann", "sha256": key_digest("ann"), "networks": list(networks)}]}


async def _ask(s: aiohttp.ClientSession, url: str, **headers) -> tuple[int, dict]:
    sent = {"Authorization": "Bearer ann", **headers}
    async with s.post(url + CHAT, headers=sent, json=HI) as r:
        return r.status, await r.json()


def _run(scenario, *names: str) -> None:
    async def main() -> None:
        endpoints = [Endpoint(n) for n in names]
        for e in endpoints:
            await e.start()
        try:
            async with aiohttp.ClientSession() as s:
                await scenario(s, *endpoints)
        finally:
            for e in endpoints:
                await e.runner.cleanup()
                await e.replica.close()

    asyncio.run(main())


@pytest.mark.parametrize(("address", "inside"), [
    ("203.0.113.9", True), ("::ffff:203.0.113.9", True), ("2001:db8::1", True),
    ("fe80::1%eth0", False), ("198.51.100.1", False), ("", False), (None, False),
    ("not an address", False)])
def test_an_address_is_in_a_network_or_it_is_not_let_through(address, inside):
    networks = (ipaddress.ip_network(AWAY), ipaddress.ip_network("2001:db8::/32"))
    assert from_networks(networks, address) is inside


@pytest.mark.parametrize("bad", [[], "203.0.113.0/24", ["203.0.113.7/24"], ["home"], [1],
                                 ["10.0.0.1"] * 33, None])
def test_a_key_set_with_bad_networks_is_refused_whole(bad):
    body = {"keys": [{"key_id": "a", "sha256": "0" * 64, "networks": bad}]}
    with pytest.raises(ValueError):
        parse_key_set(body)


def test_a_key_works_from_its_networks_only_whatever_the_client_claims():
    async def scenario(s, e):
        e.gw.auth.replace(_keys(HOME))
        assert (await _ask(s, e.url))[0] == 200
        e.gw.auth.replace(_keys(AWAY))
        claims = {"X-Forwarded-For": "203.0.113.9", "Forwarded": "for=203.0.113.9",
                  "X-Real-IP": "203.0.113.9", PASS_HEADER: "guess"}
        for headers in ({}, claims):
            status, body = await _ask(s, e.url, **headers)
            assert (status, body["error"]["type"]) == (403, "permission_error")
        async with s.get(e.url + "/metrics", headers={"Authorization": "Bearer ann"}) as r:
            assert r.status == 403
        async with s.get(e.url + "/metrics", headers=ADMIN) as r:
            assert 'rejected_total{reason="network"} 3' in await r.text()
        assert len(e.got) == 1   # none of them reached the model

    _run(scenario, "m")


def test_a_name_carries_the_check_to_the_endpoint_it_leads_to():
    async def scenario(s, front, back):
        """The client is home; the second gateway sees the first one's address, which its
        copy of the key would refuse."""
        front.gw.auth.replace(_keys(HOME))
        back.gw.auth.replace(_keys(AWAY))
        target = {"endpoint": "b", "url": back.url, "model": "back", "weight": 1}
        for given, status in (({}, 503), ({"pass": names_pass("other")}, 503),
                              ({"pass": names_pass("adm")}, 200)):
            names = {"m": {"targets": [{**target, **given}]}}
            front.gw.names.replace({"set_hash": "n", "names": names})
            assert (await _ask(s, front.url))[0] == status, given
        # the replica behind it never sees the pass
        assert PASS_HEADER.lower() not in {h.lower() for h in back.got[0][1]}
        # a client away from home gets no further than the first
        front.gw.auth.replace(_keys(AWAY))
        assert (await _ask(s, front.url))[0] == 403

    _run(scenario, "front", "back")


def test_a_pass_shows_in_no_text_of_the_names():
    _, names = parse_names({"names": {"n": {"targets": [
        {"endpoint": "b", "url": "http://b", "model": "m", "weight": 1, "pass": "s3cret"}]}}})
    assert names["n"].targets[0].passes == "s3cret"
    assert "s3cret" not in repr(names)
