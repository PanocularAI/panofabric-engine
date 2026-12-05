# Copyright (c) Panocular AI.
#
# The gateway's TLS (gateway/tls.py): serving HTTPS from the first bind, taking a newer
# chain in place, reaching replicas whose certificate the fleet's CA signed, and the
# replica wrapper that hands vLLM its TLS files. Real sockets on loopback (port 0);
# the certificates are fixed test material (tls_fixtures.py).

from __future__ import annotations

import asyncio
import ssl
import stat
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from panoengine.serve.gateway import Gateway
from panoengine.serve.gateway.app import bind
from panoengine.serve.gateway.cli import launch_from
from panoengine.serve.gateway.tls import (
    TLS_CHAIN_ENV,
    TLS_KEY_ENV,
    UPSTREAM_CA_ENV,
    ServedCert,
    upstream_context,
)
from panoengine.serve.replica_tls import REPLICA_CERT_ENV, REPLICA_KEY_ENV, tls_command
from panoengine.serve.tests.tls_fixtures import (
    CA,
    CHAIN,
    KEY,
    NAME,
    NEWER_CHAIN,
    OTHER_KEY_CHAIN,
    REPLICA_CHAIN,
    REPLICA_KEY,
    STRANGER_REPLICA_CHAIN,
)

ADMIN = {"Authorization": "Bearer adm"}


def _client() -> ssl.SSLContext:
    ctx = ssl.create_default_context(cadata=CA)
    ctx.verify_flags |= ssl.VERIFY_X509_STRICT
    return ctx


def _backend() -> web.Application:
    async def health(_request):
        return web.Response(status=200)

    app = web.Application()
    app.add_routes([web.get("/health", health)])
    return app


def _der(chain_pem: str) -> bytes:
    first = chain_pem[: chain_pem.index("-----END CERTIFICATE-----") + 25]
    return ssl.PEM_cert_to_DER_cert(first)


def _served(scenario, *, tls: ServedCert | None) -> None:
    """Run `scenario(base_url)` against a gateway bound as main() binds it."""
    async def main() -> None:
        backend = TestServer(_backend())
        await backend.start_server()
        target = f"http://127.0.0.1:{backend.port}"
        gw = Gateway([target], admin_token="adm", tls=tls)
        gw.healthy[target] = True
        runner = await bind("127.0.0.1", 0, gw)
        scheme = "https" if tls is not None else "http"
        try:
            await scenario(f"{scheme}://127.0.0.1:{runner.addresses[0][1]}")
        finally:
            await runner.cleanup()
            await backend.close()

    asyncio.run(main())


def test_a_gateway_serves_its_chain_from_the_first_bind():
    async def scenario(base):
        async with aiohttp.ClientSession() as s, s.get(
                f"{base}/health", ssl=_client(), server_hostname=NAME) as r:
            assert r.status == 200

    _served(scenario, tls=ServedCert(KEY, CHAIN))


def test_plain_http_to_a_tls_gateway_gets_no_answer():
    async def scenario(base):
        async with aiohttp.ClientSession() as s:
            with pytest.raises(aiohttp.ClientError):
                await s.get(base.replace("https://", "http://") + "/health")

    _served(scenario, tls=ServedCert(KEY, CHAIN))


def test_a_pushed_chain_serves_new_handshakes_and_keeps_open_connections():
    newer = NEWER_CHAIN

    async def scenario(base):
        ctx = _client()
        host, port = base.removeprefix("https://").split(":")
        kept_r, kept_w = await asyncio.open_connection(host, int(port), ssl=ctx,
                                                       server_hostname=NAME)
        async with aiohttp.ClientSession() as s, s.put(
                f"{base}/gateway/tls/chain", data=newer, headers=ADMIN, ssl=ctx,
                server_hostname=NAME) as r:
            assert r.status == 200
        # the connection opened before the swap still answers
        kept_w.write(b"GET /health HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
        assert (await kept_r.readline()).startswith(b"HTTP/1.1 200")
        kept_w.close()
        # a new one gets the new chain
        _new_r, new_w = await asyncio.open_connection(host, int(port), ssl=ctx,
                                                     server_hostname=NAME)
        assert new_w.get_extra_info("ssl_object").getpeercert(binary_form=True) == _der(newer)
        new_w.close()

    _served(scenario, tls=ServedCert(KEY, CHAIN))


def test_the_same_chain_pushed_again_is_accepted():
    chain = CHAIN

    async def scenario(base):
        async with aiohttp.ClientSession() as s, s.put(
                f"{base}/gateway/tls/chain", data=chain, headers=ADMIN, ssl=_client(),
                server_hostname=NAME) as r:
            assert r.status == 200

    _served(scenario, tls=ServedCert(KEY, chain))


@pytest.mark.parametrize(("body", "headers", "status"), [
    ("other-key", ADMIN, 422),
    ("garbage", ADMIN, 422),
    ("x" * (64 * 1024 + 1), ADMIN, 413),
    ("same", {}, 401),
])
def test_the_chain_route_refuses(body, headers, status):
    bodies = {"other-key": OTHER_KEY_CHAIN, "garbage": "not a certificate", "same": CHAIN}

    async def scenario(base):
        async with aiohttp.ClientSession() as s, s.put(
                f"{base}/gateway/tls/chain", data=bodies.get(body, body), headers=headers,
                ssl=_client(), server_hostname=NAME) as r:
            assert r.status == status
        async with aiohttp.ClientSession() as s, s.get(
                f"{base}/health", ssl=_client(), server_hostname=NAME) as r:
            assert r.status == 200  # still serving what it had

    _served(scenario, tls=ServedCert(KEY, CHAIN))


def test_a_plain_gateway_has_no_chain_route():
    async def scenario(base):
        async with aiohttp.ClientSession() as s, s.put(
                f"{base}/gateway/tls/chain", data="x", headers=ADMIN) as r:
            assert r.status == 404

    _served(scenario, tls=None)


def test_a_gateway_reports_tls():
    assert "tls" in Gateway(["http://127.0.0.1:1"]).capabilities


def _fleet_probe(tmp_path: Path, replica_chain: str) -> bool:
    """Whether a fleet gateway trusting the run's CA counts as healthy a replica serving
    `replica_chain`."""
    async def main() -> bool:
        server = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
        (tmp_path / "c.pem").write_text(replica_chain)
        (tmp_path / "k.pem").write_text(REPLICA_KEY)
        server.load_cert_chain(tmp_path / "c.pem", tmp_path / "k.pem")
        runner = web.AppRunner(_backend())
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0, ssl_context=server)
        await site.start()
        target = f"https://127.0.0.1:{runner.addresses[0][1]}"
        gw = Gateway([target], upstream_tls=upstream_context(CA))
        try:
            await gw.probe_once()
            return gw.healthy[target]
        finally:
            await gw.close()
            await runner.cleanup()

    return asyncio.run(main())


def test_a_fleet_gateway_reaches_a_replica_its_ca_signed(tmp_path):
    assert _fleet_probe(tmp_path, REPLICA_CHAIN)


def test_a_fleet_gateway_refuses_a_replica_another_ca_signed(tmp_path):
    assert not _fleet_probe(tmp_path, STRANGER_REPLICA_CHAIN)


def test_launch_reads_its_tls_from_the_environment():
    env = {TLS_KEY_ENV: KEY, TLS_CHAIN_ENV: CHAIN, UPSTREAM_CA_ENV: CA}
    launch = launch_from(["--targets=https://127.0.0.1:9", "--port=8000"], env)
    assert launch.gateway.tls is not None


def test_launch_refuses_a_chain_for_another_key():
    env = {TLS_KEY_ENV: KEY, TLS_CHAIN_ENV: OTHER_KEY_CHAIN}
    with pytest.raises(SystemExit):
        launch_from(["--targets=http://127.0.0.1:9", "--port=8000"], env)


# ------------------------------------------------------------- the replica wrapper
def test_the_replica_wrapper_hands_vllm_private_tls_files():
    env = {REPLICA_KEY_ENV: "KEY", REPLICA_CERT_ENV: "CERT", "OTHER": "1"}
    command = tls_command(["--", "vllm", "serve"], env)
    assert command[:2] == ["vllm", "serve"]
    keyfile = Path(command[command.index("--ssl-keyfile") + 1])
    certfile = Path(command[command.index("--ssl-certfile") + 1])
    try:
        assert keyfile.read_text() == "KEY"
        assert certfile.read_text() == "CERT"
        assert stat.S_IMODE(keyfile.stat().st_mode) == 0o600
        assert stat.S_IMODE(keyfile.parent.stat().st_mode) == 0o700
        assert env == {"OTHER": "1"}  # vLLM inherits neither
    finally:
        keyfile.unlink()
        certfile.unlink()
        keyfile.parent.rmdir()


def test_the_replica_wrapper_needs_its_key_and_certificate():
    with pytest.raises(SystemExit, match=REPLICA_KEY_ENV):
        tls_command(["--", "vllm"], {REPLICA_CERT_ENV: "CERT"})


@pytest.mark.parametrize("only", [TLS_KEY_ENV, TLS_CHAIN_ENV])
def test_launch_refuses_a_key_without_a_chain_or_the_reverse(only):
    env = {only: KEY if only == TLS_KEY_ENV else CHAIN}
    with pytest.raises(SystemExit):
        launch_from(["--targets=http://127.0.0.1:9", "--port=8000"], env)


def test_the_replica_wrapper_removes_its_tls_files_when_vllm_exits(tmp_path):
    import os
    import subprocess
    import sys

    env = {**os.environ, REPLICA_KEY_ENV: "KEY", REPLICA_CERT_ENV: "CERT",
           "TMPDIR": str(tmp_path)}
    child = [sys.executable, "-c", "import sys; sys.exit(3)"]
    done = subprocess.run([sys.executable, "-m", "panoengine.serve.replica_tls", "--", *child],
                          env=env, timeout=60, check=False)
    assert done.returncode == 3
    assert list(tmp_path.iterdir()) == []


_SIGNAL_DURING_START = """
import os, signal, sys
from panoengine.serve import replica_tls

class Child:
    got = []
    def __init__(self, command):
        os.kill(os.getpid(), signal.SIGTERM)  # the wrapper is signalled while it starts vLLM
    def send_signal(self, signum):
        Child.got.append(signum)
    def wait(self):
        return -Child.got[0] if Child.got else 0

os.environ.update({replica_tls.REPLICA_KEY_ENV: "KEY", replica_tls.REPLICA_CERT_ENV: "CERT"})
code = replica_tls.main(["--", "vllm"], popen=Child)
print("forwarded", Child.got, "code", code)
"""


def test_a_signal_while_the_wrapper_starts_vllm_is_forwarded_to_it(tmp_path):
    import os
    import subprocess
    import sys

    done = subprocess.run([sys.executable, "-c", _SIGNAL_DURING_START],
                          env={**os.environ, "TMPDIR": str(tmp_path)},
                          capture_output=True, text=True, timeout=60, check=False)
    assert "forwarded [15] code 143" in done.stdout, (done.returncode, done.stderr[-500:])
