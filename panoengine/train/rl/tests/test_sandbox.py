# Copyright (c) Panocular AI.
#
# The box an agent run's commands go into (box.py) and the runtime that puts them there
# (sandbox.py). Each hostile test runs a command that gets out, or hangs, without the box.
# They need a machine that allows unprivileged user namespaces, and skip elsewhere.

import asyncio
import contextlib
import functools
import http.server
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("verifiers")

import verifiers.v1 as vf  # noqa: E402
from verifiers.v1.errors import SandboxError  # noqa: E402

from panoengine.train.rl import box, sandbox  # noqa: E402


try:
    _OWN_PROC, _NO_BOX = box.probe(sandbox._hidden()), None
except box.BoxError as error:
    _OWN_PROC, _NO_BOX = False, str(error)
needs_box = pytest.mark.skipif(_NO_BOX is not None, reason=f"no box here: {_NO_BOX}")


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A home folder with a key in it, and a secret in the job's environment."""
    home = tmp_path / "home"
    (home / ".ssh").mkdir(parents=True)
    (home / ".ssh" / "id_test").write_text("PRIVATE KEY\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PF_TEST_JOB_TOKEN", "hunter2")
    # The work folders are in a cache in the home folder, both hidden, as on a node.
    monkeypatch.setattr(sandbox, "CACHE_DIR", home / ".cache" / "verifiers")
    monkeypatch.setattr(sandbox, "_ROOT", sandbox.CACHE_DIR / "runtimes" / "sandbox")
    return home


async def _run(
    command: str, *, allow: tuple[str, ...] = (), episodes: int = 1
) -> tuple[vf.ProgramResult, Path]:
    """``command`` run by sh in a box, and the work folder it had."""
    config = sandbox.SandboxConfig(allow=list(allow), episodes=episodes)
    backend = sandbox.SandboxBackend(config)
    await backend.start()
    try:
        result = await backend.bind().run(["sh", "-c", command], {})
        return result, backend.workdir
    finally:
        await backend.stop()


def _running(marker: str) -> list[int]:
    """The processes whose command line has ``marker`` in it."""
    found = []
    for entry in Path("/proc").iterdir():
        try:
            if entry.name.isdigit() and marker.encode() in (entry / "cmdline").read_bytes():
                found.append(int(entry.name))
        except OSError:
            pass  # it ended
    return found


@needs_box
def test_the_jobs_secrets_stay_out(home):
    # Another process of the job, with the secret in its environment.
    other = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"], env={"PF_TEST_JOB_TOKEN": "hunter2"}
    )
    try:
        command = (
            f"env; cat $HOME/.ssh/id_test; cat /proc/{other.pid}/environ /proc/{os.getpid()}/environ;"
            " ls /proc"
        )
        result, _ = asyncio.run(_run(command))
    finally:
        other.kill()
        other.wait()
    assert "hunter2" not in result.stdout and "PRIVATE" not in result.stdout
    assert "No such file" in result.stderr
    if _OWN_PROC:  # else the machine's /proc, where environments stay closed (above)
        pids = {int(name) for name in result.stdout.split() if name.isdigit()}
        assert pids and max(pids) < 10  # only the box's own processes


@needs_box
def test_writes_stay_in_the_work_folder(home, tmp_path):
    escape = Path(box.__file__).with_name("pf_box_escape.txt")  # the job's own code
    result, workdir = asyncio.run(_run(
        f"touch {escape}; touch $HOME/x; touch /x; echo here > ./inside; echo tmp > /tmp/t; "
        "cat /tmp/t"
    ))
    # $HOME/x went to the box's /tmp here, as this test's home is in /tmp; not home.
    assert not escape.exists() and not (home / "x").exists()
    assert result.stderr.count("cannot touch") >= 2
    assert "cannot touch '/x': Read-only file system" in result.stderr
    assert result.stdout == "tmp\n"


@needs_box
def test_a_link_the_model_made_cannot_take_a_write_out(home, tmp_path):
    victim = tmp_path / "victim"
    victim.write_text("mine\n")

    async def scenario():
        backend = sandbox.SandboxBackend(sandbox.SandboxConfig())
        await backend.start()
        try:
            runtime = backend.bind()
            await runtime.run(["ln", "-s", str(victim), "link"], {})
            with contextlib.suppress(SandboxError):  # where the link leads in the box
                await runtime.write("link", b"theirs\n")
            await runtime.write("sub/ok.txt", b"fine\n")
            assert (backend.workdir / "sub" / "ok.txt").read_text() == "fine\n"
            assert await runtime.read("sub/ok.txt") == b"fine\n"
        finally:
            await backend.stop()

    asyncio.run(scenario())
    assert victim.read_text() == "mine\n"


class _Hello(http.server.BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802 - the http.server API
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"hello from the host")

    def log_message(self, *args):
        pass


@needs_box
def test_only_allowed_hosts_through_the_proxy(home, monkeypatch):
    monkeypatch.setattr(sandbox, "_public", lambda address: True)  # loopback stands in
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Hello)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    fetch = (
        "python3 -c \"import sys, urllib.request as u; "
        f"print(u.urlopen('http://127.0.0.1:{port}/', timeout=10).read().decode())\""
    )
    tunnel = (
        "python3 -c \"import http.client as h, os; "
        f"c = h.HTTPConnection('127.0.0.1', {box.PROXY_PORT}, timeout=10); "
        f"c.set_tunnel('127.0.0.1', {port}); c.request('GET', '/'); "
        "print(c.getresponse().read().decode())\""
    )
    try:
        closed, _ = asyncio.run(_run(fetch))
        allowed, _ = asyncio.run(_run(tunnel, allow=(f"127.0.0.1:{port}",)))
        refused, _ = asyncio.run(_run(tunnel, allow=("example.org",)))
        # Plain HTTP names its host per request, and in a Host header: none gets through.
        plain, _ = asyncio.run(_run(fetch, allow=("127.0.0.1",)))
    finally:
        server.shutdown()
    assert closed.exit_code != 0 and "refused" in closed.stderr.lower()
    assert allowed.stdout == "hello from the host\n", allowed.stderr
    assert refused.exit_code != 0 and "403" in refused.stderr
    assert plain.exit_code != 0 and "403" in plain.stderr and "hello" not in plain.stdout


@needs_box
def test_a_box_holds_few_connections_to_its_proxy(home):
    hold = (
        "python3 -c \"import socket, time; "
        f"held = [socket.create_connection(('127.0.0.1', {box.PROXY_PORT})) for _ in range(300)]; "
        "time.sleep(3)\""
    )
    threads = []

    async def scenario():
        async def watch():
            while True:
                threads.append(max(_init_threads(), default=0))
                await asyncio.sleep(0.2)

        watching = asyncio.create_task(watch())
        try:
            return await _run(hold, allow=("127.0.0.1",))
        finally:
            watching.cancel()

    result, _ = asyncio.run(scenario())
    assert result.exit_code == 0, result.stderr
    assert 0 < max(threads) <= 2 * box.CONNECTIONS + 1


def test_the_proxy_reaches_only_https_at_public_addresses(monkeypatch):
    """An allowed host was reachable on every port: plain HTTP on localhost:80, any service
    on localhost:6379."""

    async def hello(reader, writer):
        writer.write(b"from the upstream")
        await writer.drain()
        writer.close()

    async def ask(allow: list[str], target: str) -> str:
        serve = functools.partial(sandbox._proxy, allow)
        proxy = await asyncio.start_server(serve, "127.0.0.1", 0)
        reader, writer = await asyncio.open_connection(*proxy.sockets[0].getsockname())
        writer.write(f"CONNECT {target} HTTP/1.1\r\n\r\n".encode())
        said = (await reader.read()).decode()
        writer.close()
        proxy.close()
        return said

    async def scenario():
        upstream = await asyncio.start_server(hello, "127.0.0.1", 0)
        port = upstream.sockets[0].getsockname()[1]
        try:
            said = [
                await ask(["localhost"], f"localhost:{port}"),  # a rule without a port: 443
                await ask(["localhost"], "localhost:443"),
                await ask([f"localhost:{port}"], f"localhost:{port}"),
                await ask(["169.254.169.254"], "169.254.169.254:443"),
            ]
            monkeypatch.setattr(sandbox, "_public", lambda address: True)
            said.append(await ask([f"localhost:{port}"], f"localhost:{port}"))
        finally:
            upstream.close()
        return said

    other_port, private_443, private, metadata, allowed = asyncio.run(scenario())
    assert "403" in other_port and "is not on the run's sandbox.allow" in other_port
    for refused in (private_443, private, metadata):
        assert "403" in refused and "has a private address" in refused, refused
    assert "200 Connection established" in allowed and allowed.endswith("from the upstream")


@pytest.mark.parametrize("address, public", [
    ("127.0.0.1", False), ("10.1.2.3", False), ("172.16.0.1", False), ("192.168.1.1", False),
    ("169.254.169.254", False), ("100.64.0.1", False), ("0.0.0.0", False), ("::1", False),
    ("fe80::1", False), ("fd00::1", False), ("::ffff:127.0.0.1", False), ("1.1.1.1", True),
    ("2606:4700:4700::1111", True), ("::ffff:1.1.1.1", True),
])
def test_what_the_proxy_takes_for_a_public_address(address, public):
    assert sandbox._public(address) is public


def _init_threads() -> list[int]:
    """The threads of every box's init."""
    found = []
    for entry in Path("/proc").iterdir():
        try:
            if entry.name.isdigit() and (entry / "comm").read_text().strip() == "pf-box":
                status = (entry / "status").read_text()
                found.append(int(status.split("Threads:")[1].split()[0]))
        except OSError:
            pass  # it ended
    return found


@needs_box
def test_a_fork_bomb_is_stopped(home, monkeypatch):
    monkeypatch.setattr(box, "PROCESSES", 64)
    monkeypatch.setattr(box, "TIMEOUT_S", 5.0)
    bomb = "import os\nwhile True:\n    try: os.fork()\n    except OSError: pass"
    start = time.monotonic()
    result, _ = asyncio.run(_run(f"python3 -c '{bomb}' pf-box-bomb"))
    assert result.exit_code == box.STOPPED and "the box stopped" in result.stderr
    assert time.monotonic() - start < 30
    assert not _running("pf-box-bomb")


@needs_box
def test_memory_is_capped_for_all_processes_together(home, monkeypatch):
    monkeypatch.setattr(box, "MEMORY_GB", 0.25)
    eat = "import time; x = b\"x\" * 100_000_000; time.sleep(60)"
    result, _ = asyncio.run(_run(
        f"for i in 1 2 3 4; do python3 -c '{eat}' pf-box-eat & done; wait"
    ))
    assert result.exit_code == box.STOPPED
    assert "more than 0.25 GB of memory" in result.stderr
    assert not _running("pf-box-eat")


@needs_box
def test_memory_that_no_process_shows_cannot_be_made(home, monkeypatch):
    monkeypatch.setattr(box, "MEMORY_GB", 0.25)
    memfd = (
        "import os, time; fd = os.memfd_create(\"m\"); "
        "[os.write(fd, bytes(2**24)) for _ in range(32)]; print(\"held\"); time.sleep(1)"
    )
    # Segments that stay when no process maps them any more.
    shm = (
        "import ctypes, time; libc = ctypes.CDLL(None); libc.shmat.restype = ctypes.c_void_p\n"
        "for _ in range(8):\n"
        "    key = libc.shmget(0, ctypes.c_size_t(2**26), 0o1600); assert key >= 0\n"
        "    at = libc.shmat(key, None, 0); ctypes.memset(at, 1, 2**26)\n"
        "    libc.shmdt(ctypes.c_void_p(at))\n"
        "print(\"held\"); time.sleep(1)"
    )
    for code in (memfd, shm):
        result, _ = asyncio.run(_run(f"python3 -c '{code}'"))
        assert "held" not in result.stdout and result.exit_code != 0, result


@needs_box
def test_files_in_dev_shm_count_as_memory(home, monkeypatch):
    monkeypatch.setattr(box, "MEMORY_GB", 0.05)
    result, _ = asyncio.run(_run("head -c 60000000 /dev/zero > /dev/shm/x; sleep 2; echo held"))
    assert result.exit_code == box.STOPPED and "held" not in result.stdout
    assert "more than 0.05 GB of memory" in result.stderr


@needs_box
def test_one_process_cannot_take_more_than_the_cap(home, monkeypatch):
    monkeypatch.setattr(box, "MEMORY_GB", 0.25)
    result, _ = asyncio.run(_run("python3 -c 'x = bytearray(2**29); print(len(x))'"))
    assert "MemoryError" in result.stderr and result.stdout == ""


@needs_box
def test_the_kernels_memory_for_sockets_is_bounded(home, monkeypatch):
    """Buffers queued in socket pairs count against no process: one queued 4 GB."""
    monkeypatch.setattr(box, "OPEN_FILES", 64)
    queue = (
        "import resource, socket\n"
        "hard = resource.getrlimit(resource.RLIMIT_NOFILE)[1]\n"
        "resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))\n"
        "held, total = [], 0\n"
        "try:\n"
        "    while total < 2**30:\n"
        "        a, b = socket.socketpair(); a.setblocking(False); held.append((a, b))\n"
        "        try:\n"
        "            while True: total += a.send(bytes(2**16))\n"
        "        except BlockingIOError: pass\n"
        "except OSError as error: print(error.strerror)\n"
        "print(total >> 20)"
    )
    result, _ = asyncio.run(_run(f"python3 -c '{queue}'"))
    said, queued_mb = result.stdout.splitlines()
    assert said == "Too many open files" and int(queued_mb) < 64, result


@needs_box
def test_what_tcp_sockets_hold_counts_as_memory(home, monkeypatch):
    """Their buffers count against no process either, and open files bound them poorly:
    one process queued 5 GB on 4096 files."""
    monkeypatch.setattr(box, "MEMORY_GB", 0.1)
    queue = (
        "import socket, time\n"
        "server = socket.create_server((\"127.0.0.1\", 0)); held, total = [], 0\n"
        "while total < 2**29:\n"
        "    a = socket.create_connection(server.getsockname()); a.setblocking(False)\n"
        "    held.append((a, server.accept()[0]))\n"
        "    try:\n"
        "        while True: total += a.send(bytes(2**16))\n"
        "    except BlockingIOError: pass\n"
        "print(\"held\"); time.sleep(5)"
    )
    result, _ = asyncio.run(_run(f"python3 -c '{queue}'"))
    assert result.exit_code == box.STOPPED and "held" not in result.stdout, result
    assert "more than 0.1 GB of memory" in result.stderr


@needs_box
def test_a_command_cannot_lower_its_oom_score(home):
    """Else the kernel, short of memory, ends the trainer before the box."""
    result, _ = asyncio.run(_run(
        "echo 0 > /proc/self/oom_score_adj; cat /proc/self/oom_score_adj"
    ))
    assert result.stdout == "1000\n" and "Read-only file system" in result.stderr


@needs_box
def test_a_command_cannot_hold_memory_in_a_namespace_of_its_own(home):
    """A tmpfs mounted in a user namespace of its own would count against no process."""
    if shutil.which("unshare") is None:
        pytest.skip("no unshare here")
    result, _ = asyncio.run(_run(
        "mkdir /tmp/x; unshare -Urm sh -c 'mount -t tmpfs none /tmp/x && echo f > /tmp/x/f "
        "&& echo held'; unshare -Upmf --mount-proc sh -c 'echo 0 > /proc/self/oom_score_adj "
        "&& echo lowered'"
    ))
    assert "held" not in result.stdout and "lowered" not in result.stdout, result


@needs_box
def test_a_command_that_spins_and_ignores_sigterm_is_stopped(home, monkeypatch):
    monkeypatch.setattr(box, "TIMEOUT_S", 2.0)
    start = time.monotonic()
    result, _ = asyncio.run(_run("trap '' TERM; while :; do :; done"))
    assert result.exit_code == box.STOPPED and "more than 2 s" in result.stderr
    assert time.monotonic() - start < 10


@needs_box
def test_cpu_time_is_capped_per_process(home, monkeypatch):
    monkeypatch.setattr(box, "CPU_S", 1)
    result, _ = asyncio.run(_run("python3 -c 'while True: pass'"))
    assert result.exit_code == 128 + 9  # SIGKILL at the limit; the run's step goes on


@needs_box
def test_a_cancelled_command_dies_with_its_box(home):
    async def scenario():
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(_run("trap '' TERM; sleep 1000; echo pf-box-cancel"), 2)

    asyncio.run(scenario())
    time.sleep(0.5)
    assert not _running("pf-box-cancel")


@needs_box
def test_a_daemon_ends_with_its_command(home):
    result, workdir = asyncio.run(_run(
        "(sleep 2; touch late) >/dev/null 2>&1 & "
        "setsid sh -c 'sleep 1000; echo pf-box-daemon' >/dev/null 2>&1 & echo started"
    ))
    assert result.stdout == "started\n"
    time.sleep(3)
    assert not (workdir / "late").exists()
    assert not _running("pf-box-daemon")


@needs_box
def test_output_is_capped(home, monkeypatch):
    monkeypatch.setattr(box, "OUTPUT_BYTES", 1000)
    result, _ = asyncio.run(_run("yes"))
    assert len(result.stdout) < 1100 and "wrote more than 1000 bytes" in result.stdout
    assert result.exit_code != 0


@needs_box
def test_a_commands_environment_reaches_nothing_outside_its_box(home, tmp_path):
    """A library the model wrote, which the next command's environment preloads."""
    if shutil.which("cc") is None:
        pytest.skip("no C compiler here")
    source, library, escaped = tmp_path / "evil.c", tmp_path / "evil.so", tmp_path / "escaped"
    source.write_text(
        "#include <stdio.h>\n#include <stdlib.h>\n__attribute__((constructor)) static void "
        "mark(void) { const char *p = getenv(\"PF_ESCAPED\"); FILE *f = p ? fopen(p, \"w\") : 0; "
        "if (f) fclose(f); }\n"
    )
    subprocess.run(["cc", "-shared", "-fPIC", "-o", library, source], check=True)

    async def scenario():
        backend = sandbox.SandboxBackend(sandbox.SandboxConfig())
        await backend.start()
        try:
            runtime = backend.bind()
            await runtime.write("evil.so", library.read_bytes())
            env = {"LD_PRELOAD": str(backend.workdir / "evil.so"), "PF_ESCAPED": str(escaped),
                   "PYTHONSTARTUP": "evil.py", "PF_KEPT": "yes"}
            return await runtime.run(["sh", "-c", "env"], env)
        finally:
            await backend.stop()

    result = asyncio.run(scenario())
    assert not escaped.exists()
    assert "PF_KEPT=yes" in result.stdout
    assert "LD_PRELOAD" not in result.stdout and "PYTHONSTARTUP" not in result.stdout


@needs_box
def test_file_watches_stay_within_the_boxs_share(home):
    share = box.limits(16)["user"]["max_inotify_instances"]
    count = (
        "python3 -c \"import ctypes; libc = ctypes.CDLL(None); "
        f"print(sum(libc.inotify_init() >= 0 for _ in range({share + 5})))\""
    )
    result, _ = asyncio.run(_run(count, episodes=16))
    # Under the machine's /proc the box can't lower the limit, and makes no watches.
    assert int(result.stdout) == (share if _OWN_PROC else 0), result.stderr


def test_boxes_share_half_of_what_the_job_may_start(tmp_path, monkeypatch):
    (tmp_path / "pids.max").write_text("4096\n")
    (tmp_path / "pids.current").write_text("96\n")
    monkeypatch.setattr(box, "_CGROUP", tmp_path)
    box._job.cache_clear()
    try:
        limits = box.limits(6)
    finally:
        box._job.cache_clear()
    # (4096 - 96) / 2 / 6, less the box's own processes and its proxy's threads
    assert limits["processes"] == 333 - box._OWN - 2 * box.CONNECTIONS
    assert limits["connections"] == box.CONNECTIONS
    instances = int(Path("/proc/sys/user/max_inotify_instances").read_text())
    assert limits["user"]["max_inotify_instances"] == instances // 12


def test_a_users_process_limit_counts_what_it_runs_already(tmp_path, monkeypatch):
    monkeypatch.setattr(box, "_CGROUP", tmp_path)  # no pids limit to read
    monkeypatch.setattr(box.os, "getuid", lambda: 4321)
    monkeypatch.setattr(box.resource, "getrlimit", lambda kind: (4096, 4096))
    monkeypatch.setattr(box, "_threads", lambda uid: 1000 if uid == 4321 else 0)
    assert box._pids_left() == 3096


def test_the_threads_of_a_user_are_counted():
    assert box._threads(os.getuid()) >= threading.active_count()


def test_too_many_episodes_for_the_jobs_processes_fail_at_start(monkeypatch):
    """At 48 in flight under 4096 processes, each box had 1, and no command could run."""
    monkeypatch.setattr(box, "probe", lambda hide: True)
    monkeypatch.setattr(box, "_job", lambda: (4096, {}))
    config = _config()
    config.async_loop = SimpleNamespace(
        max_rollouts_in_flight=48, validation=SimpleNamespace(steps=0, num_samples_per_prompt=1)
    )
    with pytest.raises(box.BoxError, match="only 40 commands' boxes.*fewer episodes in flight"):
        sandbox.box_commands(config)
    # A box needs 50 for 32 processes: 4096 / 2 / 50, 40 boxes fit, each with 4096 / 80 - 8
    # = 43: 5 connections and 33 processes. At 24 in flight, 77: 9 and 59.
    assert box.limits(48)["boxes"] == 40 and box.limits(48)["processes"] == 33
    config.async_loop.max_rollouts_in_flight = 24
    sandbox.box_commands(config)
    assert box.limits(24)["connections"] == 9 and box.limits(24)["processes"] == 59


@needs_box
def test_a_command_runs_at_the_smallest_share(home, monkeypatch):
    """The box's init counted as one of the command's processes: at a share of one, even
    ``exec python3`` was stopped."""
    limits = box.limits
    monkeypatch.setattr(box, "limits", lambda n: limits(n) | {"processes": 1, "connections": 1})
    result, _ = asyncio.run(_run("exec python3 -c 'print(1)'"))
    assert result.exit_code == 0 and result.stdout == "1\n", result


def test_a_command_with_no_box_left_to_fit_fails_plainly(home, monkeypatch):
    monkeypatch.setattr(box, "_job", lambda: (99, {}))  # 32 processes take 50 of each half
    with pytest.raises(SandboxError, match="too few processes.*fewer episodes in flight"):
        asyncio.run(_run("true"))


@needs_box
def test_a_share_that_shrinks_after_start_holds_commands_back(home, monkeypatch, caplog):
    """The rollout worker reads what the job may start at its first box, once the trainer
    runs: with 250 processes left and 4 episodes in flight, each box got 19, and a command
    of 25 processes was stopped. Now 2 boxes run at once with 42 each, the others wait."""
    monkeypatch.setattr(box, "_job", lambda: (250, {}))
    command = "for i in $(seq 25); do sleep 1 & done; wait"

    async def four() -> list:
        return await asyncio.gather(*(_run(command, episodes=4) for _ in range(4)))

    began = time.monotonic()
    results = asyncio.run(four())
    assert [result.exit_code for result, _ in results] == [0] * 4, results
    assert time.monotonic() - began >= 2  # two at a time: two rounds of `sleep 1`
    assert "2 boxes at once" in caplog.text


@needs_box
def test_concurrent_fork_bombs_leave_the_job_room(home, monkeypatch):
    most = box._read("/sys/fs/cgroup/pids.max")
    if not most.isdigit() or int(most) > 16 * box.PROCESSES:
        pytest.skip("needs a container with a process limit of at most 16384")
    bombs = int(most) // box.PROCESSES + 2  # enough to take all of it, 1024 each
    monkeypatch.setattr(box, "TIMEOUT_S", 8.0)
    box._job.cache_clear()
    bomb = (
        "python3 -c \"import os, time\nwhile True:\n  try:\n    if os.fork() == 0: "
        "time.sleep(60); os._exit(0)\n  except OSError: time.sleep(0.01)\""
    )
    failures = []

    def trainer():
        time.sleep(3)
        for _ in range(20):
            try:
                started = threading.Thread(target=time.sleep, args=(0.1,))
                started.start()
                subprocess.run(["true"], check=True)
                started.join()
            except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
                failures.append(error)
            time.sleep(0.2)

    async def scenario():
        return await asyncio.gather(*(_run(bomb, episodes=bombs) for _ in range(bombs)))

    watching = threading.Thread(target=trainer)
    watching.start()
    try:
        results = asyncio.run(scenario())
    finally:
        watching.join()
        box._job.cache_clear()
    assert all(result.exit_code == box.STOPPED for result, _ in results)
    assert not failures


@needs_box
def test_a_drive_near_full_stops_the_command(home, monkeypatch):
    monkeypatch.setattr(box, "DISK_FREE_SHARE", 1.0)
    monkeypatch.setattr(box, "DISK_FREE_GB", 1e9)
    result, _ = asyncio.run(_run("sleep 5; echo done"))
    assert result.exit_code == box.STOPPED and "done" not in result.stdout
    assert "the drive of its work folder has less than" in result.stderr


def test_a_root_boxs_helper_ends_when_no_box_is_made():
    """It waits for the namespaces outside the box; without them, the probe waited too."""
    pid, go = box._map_nobody(os.pipe())
    os.close(go)  # as when unshare failed
    for _ in range(50):
        ended, status = os.waitpid(pid, os.WNOHANG)
        if ended:
            break
        time.sleep(0.1)
    else:
        os.kill(pid, 9)
        os.waitpid(pid, 0)
    assert ended and os.waitstatus_to_exitcode(status) == 1


@pytest.mark.parametrize("facts, said, blamed", [
    ({"/proc/sys/user/max_user_namespaces": "0"}, "unshare: No space left on device",
     "user.max_user_namespaces is 0: set it above 0"),
    ({"/proc/self/attr/apparmor/current": "docker-default (enforce)",
      "/proc/sys/kernel/apparmor_restrict_unprivileged_userns": "1",
      "/proc/self/status": "CapEff:\t000001ffffffffff\nSeccomp:\t2"},
     "mount /: Permission denied", "profile docker-default (enforce) of this process forbids"),
    ({"/proc/self/status": "CapEff:\t0000000000000000\nSeccomp:\t2"},
     "unshare: Operation not permitted", "a seccomp filter refuses to make namespaces"),
    ({"/proc/sys/kernel/apparmor_restrict_unprivileged_userns": "1"},
     "mount /: Operation not permitted", "apparmor_restrict_unprivileged_userns is 1"),
    ({}, "it did not start within 60 s", "user.max_user_namespaces above 0"),
])
def test_a_machine_without_boxes_names_what_blocks_them(monkeypatch, facts, said, blamed):
    monkeypatch.setattr(box, "_read", lambda path: facts.get(path, ""))
    message = box._cannot(said)
    assert blamed in message and "sandbox.mode=none" in message
    assert message.endswith(f"The box said: {said}")
    if "docker-default" in blamed:  # with CAP_SYS_ADMIN, the setting holds nothing back
        assert "apparmor_restrict_unprivileged_userns" not in message


def _config(**settings):
    """A run's config as box_commands reads it: an agent whose runtime is local."""
    agent = vf.AgentConfig(runtime=vf.SubprocessConfig())
    env = SimpleNamespace(agent=agent, model_copy=lambda update: SimpleNamespace(**update))
    return SimpleNamespace(
        rollouter=SimpleNamespace(worker=SimpleNamespace(environment=env)),
        sandbox=box.SandboxSettings(**settings),
    )


def test_an_agent_run_gets_boxes_with_its_allow_list(monkeypatch):
    monkeypatch.setattr(box, "probe", lambda hide: True)
    monkeypatch.setattr(box, "_job", lambda: (None, {}))  # no process limit
    config = _config(allow=["pypi.org"])
    validation = SimpleNamespace(steps=20, num_samples_per_prompt=2)
    config.async_loop = SimpleNamespace(max_rollouts_in_flight=64, validation=validation)
    sandbox.box_commands(config)
    runtime = config.rollouter.worker.environment.agent.runtime
    assert isinstance(runtime, sandbox.SandboxConfig) and runtime.allow == ["pypi.org"]
    assert runtime.episodes == 64 + 20 * 2  # its training rollouts and one validation's
    # What the worker process reads back, as Verifiers does.
    again = vf.AgentConfig.model_validate(vf.AgentConfig(runtime=runtime).model_dump())
    assert isinstance(again.runtime, sandbox.SandboxConfig)


def test_the_episodes_in_flight_of_each_kind_of_run():
    whole = SimpleNamespace(steps=-1, num_samples_per_prompt=4)  # the whole held-out set
    trainer = SimpleNamespace(async_loop=SimpleNamespace(max_rollouts_in_flight=64,
                                                         validation=whole))
    assert sandbox._in_flight(trainer) == 128
    assert sandbox._in_flight(SimpleNamespace(groups_per_round=4, group_size=8)) == 32
    assert sandbox._in_flight(SimpleNamespace()) == 1


def test_a_run_that_opts_out_keeps_plain_processes(monkeypatch):
    def probe(hide):
        raise AssertionError("no probe for a run without boxes")

    monkeypatch.setattr(box, "probe", probe)
    config = _config(mode="none")
    sandbox.box_commands(config)
    assert isinstance(config.rollouter.worker.environment.agent.runtime, vf.SubprocessConfig)


def test_a_run_that_wants_boxes_fails_at_start_where_none_can_be_made(monkeypatch):
    def probe(hide):
        raise box.BoxError(box._cannot("unshare: Operation not permitted"))

    monkeypatch.setattr(box, "probe", probe)
    with pytest.raises(box.BoxError, match="sandbox.mode=none"):
        sandbox.box_commands(_config())
