#!/usr/bin/env python3
# Copyright (c) Panocular AI.
"""Tether bench, no GPU: a stub OpenAI-like streaming backend (TLS) reached four ways.

    python scripts/tether_bench.py [--clients 16,64,256] [--requests 8] \\
        [--paths direct,tether,ssh,outbound]

- direct:   the client dials the backend.
- tether:    the client dials a tether edge on this machine; a tether agent next to the
            backend holds connections out to it (panoengine/serve/tether).
- ssh:      the client dials a port `ssh -R` forwards from a throwaway sshd container
            back to the backend (one TCP connection carries every client).
- outbound: the tether again, with the backend and agent in a container that publishes
            no port: everything reaches it through connections it dialed out.
            --rtt-ms delays what the container sends (netem), so the edge-agent leg
            has that round trip, as over a WAN.

Every request is a new TCP + TLS connection (the client's TLS ends at the backend on
every path) and streams --tokens events, --token-delay apart (0: a burst, to find the
ceiling). TTFB runs from the connect to the first byte of the first event, so it
includes connection setup; `cold p95` covers only each client's first request (for the
tether, a fresh edge and agent start each level with the agent's minimum pool), `warm
p95` the rest.
Throughput is streamed bytes over the level's wall time. CPU is in cores (CPU seconds
over wall time): the edge's and the agent's, or the sshd container's and the ssh
client's. The edge and agent run on uvloop when the Python running the bench has it
(the outbound container then installs it too), else on asyncio; the backend and the
clients always run on asyncio. Needs openssl, ssh, ssh-keygen and docker (for ssh and
outbound); containers are removed by name.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import re
import secrets
import socket
import ssl
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, suppress
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from panoengine.serve.tether.agent import K_MIN  # noqa: E402
from panoengine.serve.tether.protocol import status_token, token  # noqa: E402

NAME = "ep-bench.example.test"
TETHER = "tether.example.test"
SSHD = "tether-bench-sshd"
OUTBOUND = "tether-bench-outbound"
IMAGE = "alpine:latest"
REQUEST_TIMEOUT_S = 60.0
UVLOOP = importlib.util.find_spec("uvloop") is not None


# ------------------------------------------------------------- backend -- #

async def _backend(port: int, cert: str, key: str, tokens: int, token_bytes: int,
                   delay: float) -> None:
    ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    ctx.load_cert_chain(cert, key)
    event = ("data: " + json.dumps({"choices": [{"delta": {"content": "x" * token_bytes}}]})
             + "\n\n").encode()

    async def handle(r, w):
        with suppress(OSError, asyncio.IncompleteReadError, ValueError):
            head = await r.readuntil(b"\r\n\r\n")
            size = re.search(rb"content-length: *(\d+)", head, re.I)
            await r.readexactly(int(size.group(1)) if size else 0)
            w.write(b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n"
                    b"connection: close\r\n\r\n")
            for _ in range(tokens):
                w.write(event)
                await w.drain()
                if delay:
                    await asyncio.sleep(delay)
            w.write(b"data: [DONE]\n\n")
            await w.drain()
        w.close()

    srv = await asyncio.start_server(handle, "127.0.0.1", port, ssl=ctx, backlog=4096)
    print("READY", flush=True)
    await srv.serve_forever()


# -------------------------------------------------------------- client -- #

def _worker(host: str, port: int, ca: str, clients: int, requests: int) -> list:
    return asyncio.run(_clients(host, port, ca, clients, requests))


async def _clients(host: str, port: int, ca: str, clients: int, requests: int) -> list:
    ctx = ssl.create_default_context(cafile=ca)
    body = json.dumps({"model": "stub", "stream": True,
                       "messages": [{"role": "user", "content": "hi"}]}).encode()
    req = (f"POST /v1/chat/completions HTTP/1.1\r\nHost: {NAME}\r\n"
           f"content-type: application/json\r\ncontent-length: {len(body)}\r\n\r\n"
           ).encode() + body
    out = []

    async def one() -> tuple[float, int]:
        t0 = time.perf_counter()
        r, w = await asyncio.open_connection(host, port, ssl=ctx, server_hostname=NAME)
        try:
            w.write(req)
            await r.readuntil(b"\r\n\r\n")
            tail = await r.read(65536)
            ttfb, size = time.perf_counter() - t0, len(tail)
            while chunk := await r.read(65536):
                size, tail = size + len(chunk), tail[-64:] + chunk
            if not tail.endswith(b"data: [DONE]\n\n"):
                raise ValueError("the stream was cut short")
            return ttfb, size
        finally:
            w.close()

    async def client() -> None:
        for seq in range(requests):
            try:
                ttfb, size = await asyncio.wait_for(one(), REQUEST_TIMEOUT_S)
                out.append((seq, ttfb, size))
            except (OSError, TimeoutError, ValueError, asyncio.IncompleteReadError):
                out.append((seq, None, 0))

    await asyncio.gather(*(client() for _ in range(clients)))
    return out


def _level(host: str, port: int, ca: str, clients: int, requests: int, workers: int,
           cpu) -> dict:
    """One concurrency level: the clients spread over `workers` processes."""
    shares = [clients // workers + (i < clients % workers) for i in range(workers)]
    cpu0, t0 = cpu(), time.perf_counter()
    with ProcessPoolExecutor(len([s for s in shares if s])) as pool:
        parts = pool.map(_worker, *zip(*[(host, port, ca, s, requests) for s in shares if s]))
        rows = [row for part in parts for row in part]
    wall = time.perf_counter() - t0
    used = None if cpu0 is None else [None if a is None else b - a
                                      for a, b in zip(cpu0, cpu())]
    ok = [r for r in rows if r[1] is not None]
    ttfb = sorted(r[1] for r in ok)
    cold = sorted(r[1] for r in ok if r[0] == 0)
    warm = sorted(r[1] for r in ok if r[0] > 0)

    def pct(xs: list[float], q: float) -> float:
        return 1000 * xs[min(len(xs) - 1, int(q * len(xs)))] if xs else float("nan")

    return {"clients": clients, "requests": len(rows), "failed": len(rows) - len(ok),
            "p50": 1000 * statistics.median(ttfb) if ttfb else float("nan"),
            "p95": pct(ttfb, 0.95), "cold_p95": pct(cold, 0.95), "warm_p95": pct(warm, 0.95),
            "mb_s": sum(r[2] for r in ok) / wall / 1e6, "req_s": len(ok) / wall,
            "cpu": None if used is None else [u and u / wall for u in used]}


# ------------------------------------------------------------- helpers -- #

def _run(*cmd: str, **kw) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw).stdout


def _certs(d: Path) -> None:
    """A throwaway CA, and certificates it signed for NAME and TETHER."""
    ec = ("-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes")
    _run("openssl", "req", "-x509", *ec, "-keyout", "ca.key", "-out", "ca.pem", "-days", "2",
         "-subj", "/CN=bench CA", "-addext", "keyUsage=critical,keyCertSign,cRLSign", cwd=d)
    for name in (NAME, TETHER):
        (d / f"{name}.ext").write_text(
            f"subjectAltName=DNS:{name}\nauthorityKeyIdentifier=keyid\n"
            "basicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature\n"
            "extendedKeyUsage=serverAuth\n")
        _run("openssl", "req", "-new", *ec, "-keyout", f"{name}.key", "-out", f"{name}.csr",
             "-subj", f"/CN={name}", cwd=d)
        _run("openssl", "x509", "-req", "-in", f"{name}.csr", "-CA", "ca.pem", "-CAkey",
             "ca.key", "-CAcreateserial", "-days", "2", "-extfile", f"{name}.ext",
             "-out", f"{name}.pem", cwd=d)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _until(cond, timeout: float = 60.0, what: str = "") -> None:
    deadline = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > deadline:
            raise TimeoutError(f"timed out waiting for {what}")
        time.sleep(0.1)


def _connects(host: str, port: int) -> bool:
    try:
        socket.create_connection((host, port), timeout=1).close()
        return True
    except OSError:
        return False


def _proc_cpu(pid: int) -> float:
    fields = Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()
    return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")  # utime + stime


def _container_cpu(name: str) -> float:
    stat = _run("docker", "exec", name, "cat", "/sys/fs/cgroup/cpu.stat")
    return int(re.search(r"usage_usec (\d+)", stat).group(1)) / 1e6


def _python(*args: str, env: dict | None = None, **kw) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, *args],
                            env={**os.environ, "PYTHONPATH": str(REPO), **(env or {})}, **kw)


def _stop(*procs: subprocess.Popen) -> None:
    for p in procs:
        p.terminate()
    for p in procs:
        try:
            p.wait(10)
        except subprocess.TimeoutExpired:
            p.kill()


def _status(host: str, port: int, ca: str, secret: str) -> dict:
    async def read() -> dict:
        r, w = await asyncio.open_connection(host, port, ssl=ssl.create_default_context(
            cafile=ca), server_hostname=TETHER)
        w.write(json.dumps({"op": "status", "v": 1, "token": status_token(secret)}).encode()
                + b"\n")
        answer = json.loads(await r.readline())
        w.close()
        return answer
    return asyncio.run(read())


def _idle(host: str, port: int, ca: str, secret: str) -> int:
    routes = _status(host, port, ca, secret)["routes"]
    return routes[0]["idle"] if routes else 0


@contextmanager
def _edge(d: Path, listen: str, secret: str):
    edge = _python("-m", "panoengine.serve.tether.edge", "--listen", listen, "--name", TETHER,
                   "--cert", str(d / f"{TETHER}.pem"), "--key", str(d / f"{TETHER}.key"),
                   "--route-suffix", ".example.test",
                   env={"PANOFABRIC_TETHER_SECRETS": secret}, stdout=subprocess.PIPE, text=True)
    try:
        host, _, port = edge.stdout.readline().strip().partition("=")[2].rpartition(":")
        yield edge, host, int(port)
    finally:
        _stop(edge)


def _agent_env(d: Path, host: str, port: int, secret: str) -> dict:
    return {"PANOFABRIC_TETHER_HOST": TETHER, "PANOFABRIC_TETHER_PORT": str(port),
            "PANOFABRIC_TETHER_CA": (d / "ca.pem").read_text(), "PANOFABRIC_TETHER_NAME": NAME,
            "PANOFABRIC_TETHER_RUN": "bench", "PANOFABRIC_TETHER_GEN": "1",
            "PANOFABRIC_TETHER_TOKEN": token(secret, NAME, "bench", 1),
            "PANOFABRIC_TETHER_ADDRS": f"{host}:{port}"}


# --------------------------------------------------------------- paths -- #

def _bench_direct(d, backend, args) -> list[dict]:
    return [_level("127.0.0.1", backend[1], str(d / "ca.pem"), n, args.requests, args.workers,
                   lambda: None) for n in args.clients]


def _bench_tether(d, backend, args) -> list[dict]:
    rows = []
    for n in args.clients:  # a fresh edge and agent per level: its pool starts cold
        secret = secrets.token_hex(32)
        with _edge(d, "127.0.0.1:0", secret) as (edge, host, port):
            agent = _python("-m", "panoengine.serve.tether.agent", "--target",
                            f"127.0.0.1:{backend[1]}", env=_agent_env(d, host, port, secret))
            try:
                _until(lambda: _idle(host, port, str(d / "ca.pem"), secret) >= K_MIN,
                       what="agent")
                rows.append(_level(host, port, str(d / "ca.pem"), n, args.requests,
                                   args.workers,
                                   lambda: (_proc_cpu(edge.pid), _proc_cpu(agent.pid))))
            finally:
                _stop(agent)
    return rows


def _bench_ssh(d, backend, args) -> list[dict]:
    _run("ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(d / "ssh_key"))
    _run("docker", "rm", "-f", SSHD)
    try:
        _run("docker", "run", "-d", "--name", SSHD, "-e",
             f"PUBKEY={(d / 'ssh_key.pub').read_text().strip()}", IMAGE, "sh", "-c",
             "apk add --no-cache openssh-server >/dev/null && ssh-keygen -A >/dev/null && "
             "mkdir -p /root/.ssh && echo \"$PUBKEY\" > /root/.ssh/authorized_keys && "
             "chmod -R go= /root/.ssh && exec /usr/sbin/sshd -D -e -o GatewayPorts=yes "
             "-o AllowTcpForwarding=yes")
        ip = _run("docker", "inspect", "-f",
                  "{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}", SSHD).strip()
        _until(lambda: _connects(ip, 22), what="sshd")
        time.sleep(1)
        tunnel = subprocess.Popen(
            ["ssh", "-F", "/dev/null", "-N", "-i", str(d / "ssh_key"), "-o", "BatchMode=yes",
             "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
             "-o", "ExitOnForwardFailure=yes", "-o", "LogLevel=ERROR",
             "-R", f"0.0.0.0:9443:127.0.0.1:{backend[1]}", f"root@{ip}"])
        try:
            _until(lambda: _connects(ip, 9443), what="ssh -R")
            return [_level(ip, 9443, str(d / "ca.pem"), n, args.requests, args.workers,
                           lambda: (_container_cpu(SSHD), _proc_cpu(tunnel.pid)))
                    for n in args.clients]
        finally:
            _stop(tunnel)
    finally:
        _run("docker", "rm", "-f", SSHD)


def _bench_outbound(d, backend, args) -> list[dict]:
    """The backend and agent in a container with no published port; the edge listens on
    the docker bridge's host address, which the container dials out to."""
    bridge = _run("docker", "network", "inspect", "bridge", "-f",
                  "{{(index .IPAM.Config 0).Gateway}}").strip()
    rows = []
    for n in args.clients:
        secret = secrets.token_hex(32)
        with _edge(d, f"{bridge}:0", secret) as (edge, host, port):
            env = _agent_env(d, host, port, secret)
            (d / "tether.env").write_text("".join(  # the token and CA stay off argv
                f"export {k}='{v}'\n" for k, v in env.items()))
            _run("docker", "rm", "-f", OUTBOUND)
            try:
                netem = (f"apk add --no-cache iproute2-tc >/dev/null && "
                         f"tc qdisc add dev eth0 root netem delay {args.rtt_ms}ms && "
                         if args.rtt_ms else "")
                _run("docker", "run", "-d", "--name", OUTBOUND, "-v", f"{REPO}:/src:ro",
                     "-v", f"{d}:/bench:ro", "-e", "PYTHONPATH=/src",
                     *(["--cap-add", "NET_ADMIN"] if args.rtt_ms else []), IMAGE, "sh", "-c",
                     f"apk add --no-cache python3{' py3-uvloop' * UVLOOP} >/dev/null && "
                     f"{netem}. /bench/tether.env && "
                     f"(python3 /src/scripts/tether_bench.py --role backend --port 8443 "
                     f"--tokens {args.tokens} --token-bytes {args.token_bytes} "
                     f"--token-delay {args.token_delay} "
                     f"--cert /bench/{NAME}.pem --key /bench/{NAME}.key &) && "
                     "exec python3 -m panoengine.serve.tether.agent --target 127.0.0.1:8443")
                assert not _run("docker", "port", OUTBOUND).strip(), "a port is published"
                _until(lambda: _idle(host, port, str(d / "ca.pem"), secret) >= K_MIN,
                       what="containerized agent")
                rows.append(_level(host, port, str(d / "ca.pem"), n, args.requests,
                                   args.workers, lambda: (_proc_cpu(edge.pid), None)))
            finally:
                _run("docker", "rm", "-f", OUTBOUND)
    return rows


def _table(results: dict[str, list[dict]]) -> str:
    lines = ["| path | clients | requests | failed | TTFB p50 ms | TTFB p95 ms | cold p95 ms "
             "| warm p95 ms | MB/s | req/s | edge/sshd cores | agent/ssh cores |",
             "|" + "---|" * 12]
    for path, rows in results.items():
        for r in rows:
            cpu = [f"{c:.2f}" if c is not None else "-" for c in (r["cpu"] or [None, None])]
            lines.append(f"| {path} | {r['clients']} | {r['requests']} | {r['failed']} | "
                         f"{r['p50']:.1f} | {r['p95']:.1f} | {r['cold_p95']:.1f} | "
                         f"{r['warm_p95']:.1f} | "
                         f"{r['mb_s']:.1f} | {r['req_s']:.0f} | {cpu[0]} | {cpu[1]} |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--role", choices=["bench", "backend"], default="bench")
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--cert")
    p.add_argument("--key")
    p.add_argument("--clients", type=lambda s: [int(x) for x in s.split(",")],
                   default=[16, 64, 256])
    p.add_argument("--requests", type=int, default=8, help="per client, one connection each")
    p.add_argument("--tokens", type=int, default=64, help="streamed events per answer")
    p.add_argument("--token-bytes", type=int, default=64)
    p.add_argument("--token-delay", type=float, default=0.02,
                   help="seconds between events (0: as fast as possible)")
    p.add_argument("--workers", type=int, default=4, help="client processes")
    p.add_argument("--paths", default="direct,tether,ssh,outbound")
    p.add_argument("--rtt-ms", type=float, default=0,
                   help="outbound: delay the container's packets, so the edge-agent leg "
                        "has this round trip")
    args = p.parse_args()
    if args.role == "backend":
        asyncio.run(_backend(args.port, args.cert, args.key, args.tokens, args.token_bytes,
                             args.token_delay))
        return
    print(f"edge and agent event loop: {'uvloop' if UVLOOP else 'asyncio'}", flush=True)
    with tempfile.TemporaryDirectory(prefix="tether-bench-") as tmp:
        d = Path(tmp)
        _certs(d)
        port = _free_port()
        proc = _python(__file__, "--role", "backend", "--port", str(port),
                       "--tokens", str(args.tokens), "--token-bytes", str(args.token_bytes),
                       "--token-delay", str(args.token_delay),
                       "--cert", str(d / f"{NAME}.pem"), "--key", str(d / f"{NAME}.key"),
                       stdout=subprocess.PIPE, text=True)
        try:
            assert proc.stdout.readline().strip() == "READY"
            benches = {"direct": _bench_direct, "tether": _bench_tether, "ssh": _bench_ssh,
                       "outbound": _bench_outbound}
            results = {}
            for path in args.paths.split(","):
                results[path] = benches[path](d, (proc, port), args)
                print(_table({path: results[path]}), flush=True)
        finally:
            _stop(proc)
    print()
    print(_table(results))


if __name__ == "__main__":
    main()
