# Copyright (c) Panocular AI.
#
# The box an agent run's commands go into (box.py) and the runtime that puts them there
# (sandbox.py). Each hostile test runs a command that gets out, or hangs, without the box.
# They need a machine that allows unprivileged user namespaces, and skip elsewhere.

import asyncio
import contextlib
import http.server
import os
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


async def _run(command: str, *, allow: tuple[str, ...] = ()) -> tuple[vf.ProgramResult, Path]:
    """``command`` run by sh in a box, and the work folder it had."""
    backend = sandbox.SandboxBackend(sandbox.SandboxConfig(allow=list(allow)))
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
def test_only_allowed_hosts_through_the_proxy(home):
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
        allowed, _ = asyncio.run(_run(f"{fetch}; {tunnel}", allow=("127.0.0.1",)))
        refused, _ = asyncio.run(_run(fetch, allow=("example.org",)))
    finally:
        server.shutdown()
    assert closed.exit_code != 0 and "refused" in closed.stderr.lower()
    assert allowed.stdout.count("hello from the host") == 2, allowed.stderr
    assert refused.exit_code != 0 and "403" in refused.stderr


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


def test_a_machine_without_boxes_says_what_to_allow():
    message = box._cannot("unshare: Operation not permitted")
    assert "user.max_user_namespaces" in message
    assert "sandbox.mode=none" in message
    assert message.endswith("The box said: unshare: Operation not permitted")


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
    config = _config(allow=["pypi.org"])
    sandbox.box_commands(config)
    runtime = config.rollouter.worker.environment.agent.runtime
    assert isinstance(runtime, sandbox.SandboxConfig) and runtime.allow == ["pypi.org"]
    # What the worker process reads back, as Verifiers does.
    again = vf.AgentConfig.model_validate(vf.AgentConfig(runtime=runtime).model_dump())
    assert isinstance(again.runtime, sandbox.SandboxConfig)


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
