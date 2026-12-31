# Copyright (c) Panocular AI.
#
# The Verifiers runtime of an agent run's episodes when their commands go into boxes
# (box.py): one box per command, the episode's work folder and /tmp shared between them.
# box_commands puts it into a run's config.

from __future__ import annotations

import asyncio
import contextlib
import functools
import ipaddress
import logging
import os
import shutil
import signal
import socket
import threading
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import verifiers.v1 as vf
from verifiers.v1.configs.runtime import CustomRuntimeConfig
from verifiers.v1.errors import SandboxError
from verifiers.v1.runtimes.backends.custom import CustomRuntimeInfo
from verifiers.v1.runtimes.backends.subprocess import SubprocessProcess, signal_process
from verifiers.v1.runtimes.base import RuntimeBackend, RuntimeProcess
from verifiers.v1.runtimes.runtime import Runtime
from verifiers.v1.utils.network import network_rule_matches
from verifiers.v1.utils.paths import CACHE_DIR

from panoengine.train.rl import box

logger = logging.getLogger(__name__)

#: Where the episodes' folders are: hidden from every box, but for its own.
_ROOT = CACHE_DIR / "runtimes" / "sandbox"
#: Seconds the proxy waits for a request, or for an allowed host to answer.
_PROXY_WAIT_S = 30.0
#: Seconds between two looks for a box that ended, while a command waits for one (_Gate).
_HELD_S = 0.1


class SandboxConfig(CustomRuntimeConfig):
    """Commands in boxes (box.py), with no network but to the hosts in ``allow``."""

    import_path: str = "panoengine.train.rl.sandbox.SandboxBackend"
    allow: list[str] = []
    """Hosts the commands may reach through the box's proxy (SandboxSettings.allow)."""
    episodes: int = 1
    """The run's episodes in flight at once, whose boxes share the job's limits (box.limits)."""


class SandboxBackend(RuntimeBackend):
    """Runs each command of an episode in a box of its own. Files move through a box too,
    so that a link the model made can't take them out of it."""

    # The harness runs in the rollout worker, and reaches the model on its loopback.
    is_local = True
    config_class = SandboxConfig

    def __init__(self, config: SandboxConfig, name: str | None = None) -> None:
        super().__init__(name)
        self.config = config
        self.info = CustomRuntimeInfo(**config.model_dump())
        self.workdir: Path | None = None
        self._proxy: asyncio.Server | None = None

    async def start(self) -> None:
        root = _ROOT / self.name
        self.workdir, _ = box.folders(root)
        self.info.id = str(self.workdir)
        if self.config.allow:
            sock = socket.socket(socket.AF_UNIX)
            folder = os.open(root, os.O_PATH)
            try:  # a socket's path has at most 107 bytes; this one stays short
                sock.bind(f"/proc/self/fd/{folder}/proxy.sock")
            finally:
                os.close(folder)
            serve = functools.partial(_proxy, self.config.allow)
            self._proxy = await asyncio.start_unix_server(serve, sock=sock)

    async def exec(self, runtime: Runtime, argv: list[str], env: dict[str, str]) -> RuntimeProcess:
        return _Boxed(await self._spawn(runtime, argv, env))

    async def write(self, runtime: Runtime, path: str, data: bytes) -> None:
        script = 'mkdir -p -- "$(dirname -- "$1")" && cat > "$1"'
        process = await self._spawn(runtime, ["sh", "-c", script, "sh", path], {})
        try:
            _, err = await process.communicate(data)
        except BaseException:
            signal_process(process, signal.SIGKILL)  # cancelled: the box goes with it
            raise
        if process.returncode:
            raise SandboxError(f"write {path!r}: {err.decode(errors='replace').strip()[-500:]}")

    async def _spawn(
        self, runtime: Runtime, argv: list[str], env: dict[str, str]
    ) -> asyncio.subprocess.Process:
        if self.workdir is None:
            raise SandboxError("the runtime was not started")
        root = self.workdir.parent
        proxy = str(root / "proxy.sock") if self._proxy is not None else None
        limits = box.limits(self.config.episodes)
        command, start = box.command_line(
            argv, workdir=str(self.workdir), tmp=str(root / "tmp"), hide=_hidden(), proxy=proxy,
            env=box.environment(runtime.process_env(env), proxied=proxy is not None),
            limits=limits,
        )
        gate = _gate(limits["boxes"], limits["processes"], self.config.episodes)
        if gate is not None:
            await gate.enter()
        pid = None
        try:
            process = await asyncio.create_subprocess_exec(
                *command,
                env=start,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,  # its own process group, which kill() ends
            )
            pid = process.pid
        finally:
            if gate is not None:
                gate.started(pid)
        return process

    async def teardown(self) -> None:
        if self._proxy is not None:
            self._proxy.close()
        await super().teardown()

    def cleanup(self) -> None:
        if self.workdir is not None:
            shutil.rmtree(self.workdir.parent, ignore_errors=True)


@functools.cache
def _gate(boxes: int, processes: int, episodes: int) -> _Gate | None:
    """What holds back the boxes of this worker's episodes beyond the ``boxes`` that may
    run at once (box.limits), or None when every episode's box may run. It reads what the
    job may start at its first box, once the trainer runs, which can leave less than at
    the start. Says so once."""
    if boxes >= max(episodes, 1):
        return None
    if boxes == 0:
        raise SandboxError(
            "this job may now start too few processes for a command's box to get "
            f"{box.MIN_PROCESSES}, the least a command needs, with half of them kept for the "
            "trainer. Have fewer episodes in flight, raise the job's process limit (its "
            "container's pids limit, or its user's ulimit -u), or run the commands without a "
            "box: set sandbox.mode=none in the run's overrides."
        )
    logger.warning(
        "%d episodes are in flight, but this job may now start processes for only %d boxes "
        "at once, %d processes each: the commands of the other episodes wait for a box to "
        "end. Have fewer episodes in flight, or raise the job's process limit",
        episodes, boxes, processes,
    )
    return _Gate(boxes)


class _Gate:
    """Lets ``boxes`` boxes run at once; a command waits for one to end. It looks at the
    boxes' processes itself, not through an event loop: a box started on an agent loop
    that was given up (harness._AgentLoop) still frees its place when it ends."""

    def __init__(self, boxes: int) -> None:
        self.boxes = boxes
        self._lock = threading.Lock()  # the agent loop runs in a thread of its own
        self._pids: list[int] = []
        self._starting = 0

    async def enter(self) -> None:
        """Wait for a place; then call started() once the box started, or failed to."""
        while True:
            with self._lock:
                self._pids = [pid for pid in self._pids if not _ended(pid)]
                if len(self._pids) + self._starting < self.boxes:
                    self._starting += 1
                    return
            await asyncio.sleep(_HELD_S)

    def started(self, pid: int | None) -> None:
        """The box whose place enter() gave started as ``pid``, or None: it did not."""
        with self._lock:
            self._starting -= 1
            if pid is not None:
                self._pids.append(pid)


def _ended(pid: int) -> bool:
    """Whether this process's child ``pid`` has ended. Its event loop still reaps it."""
    try:
        return os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
    except ChildProcessError:
        return True  # reaped already


def _hidden() -> list[str]:
    """What a box shows empty: box.hidden, and the runtimes' cache with other episodes'
    work folders in it."""
    return box.hidden(str(CACHE_DIR))


class _Boxed(SubprocessProcess):
    """A command in its box, whose output stops at box.OUTPUT_BYTES: then it is killed."""

    def __init__(self, process: asyncio.subprocess.Process) -> None:
        super().__init__(process)
        budget = [box.OUTPUT_BYTES]
        self.stdout = _capped(process, process.stdout, budget)
        self.stderr = _capped(process, process.stderr, budget)


async def _capped(
    process: asyncio.subprocess.Process, reader: asyncio.StreamReader, budget: list[int]
) -> AsyncIterator[bytes]:
    while chunk := await reader.read(1 << 16):
        if len(chunk) <= budget[0]:
            budget[0] -= len(chunk)
            yield chunk
            continue
        signal_process(process, signal.SIGKILL)
        if budget[0] >= 0:  # the first of its two streams to go over says so
            note = f"\n[the box stopped the command: it wrote more than {box.OUTPUT_BYTES} bytes]\n"
            yield chunk[: budget[0]] + note.encode()
            budget[0] = -1
        return


async def _proxy(
    allow: list[str], client: asyncio.StreamReader, writer: asyncio.StreamWriter
) -> None:
    """One connection to a box's proxy: an HTTPS tunnel (CONNECT) to a host on ``allow``
    (Verifiers' host patterns: ``pypi.org``, ``*.github.com``), on port 443 unless the rule
    names another, and only at a public address. Plain HTTP is refused: its later requests
    on the connection, and its Host header, could name another host. What the client sends
    in the tunnel is not read, so a host behind a CDN can still serve it another site of
    the same CDN (domain fronting)."""
    upstream: asyncio.StreamWriter | None = None

    def refuse(why: str) -> None:
        writer.write(b"HTTP/1.1 403 Forbidden\r\nContent-Type: text/plain\r\n\r\n")
        writer.write(f"{why}\n".encode())

    try:
        head = await asyncio.wait_for(client.readuntil(b"\r\n\r\n"), _PROXY_WAIT_S)
        method, target, _ = head.split(b"\r\n", 1)[0].decode("latin-1").split(" ", 2)
        if method != "CONNECT":
            refuse("the box's proxy carries HTTPS only; plain HTTP is refused")
            return
        host, _, port = target.rpartition(":")
        host = host.strip("[]")
        # A rule without a scheme would match every port: as https://, it means 443.
        rules = [rule if "://" in rule else f"https://{rule}" for rule in allow]
        if not any(network_rule_matches(rule, "https", host, int(port)) for rule in rules):
            refuse(f"{host}:{port} is not on the run's sandbox.allow")
            return
        # Looked up once, so that the address checked is the one connected to.
        found = await asyncio.wait_for(
            asyncio.get_running_loop().getaddrinfo(host, int(port), type=socket.SOCK_STREAM),
            _PROXY_WAIT_S,
        )
        addresses = [info[4][0] for info in found]
        if not addresses or not all(map(_public, addresses)):
            refuse(f"{host} has a private address, which the box's proxy does not reach")
            return
        for address in addresses:  # the next when one does not answer, as a client would
            with contextlib.suppress(OSError):
                reader, upstream = await asyncio.wait_for(
                    asyncio.open_connection(address, int(port)), _PROXY_WAIT_S
                )
                break
        if upstream is None:
            return
        writer.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
        await asyncio.gather(_pipe(client, upstream), _pipe(reader, writer))
    except (OSError, ValueError, TimeoutError, asyncio.IncompleteReadError,
            asyncio.LimitOverrunError):
        pass  # a broken request or connection ends only itself
    finally:
        for stream in (writer, upstream):
            if stream is not None:
                stream.close()


def _public(address: str) -> bool:
    """Whether ``address`` is on the internet: not loopback, private, link-local (where a
    cloud machine's metadata is, 169.254.169.254) or otherwise reserved."""
    ip = ipaddress.ip_address(address)
    return (getattr(ip, "ipv4_mapped", None) or ip).is_global


async def _pipe(source: asyncio.StreamReader, sink: asyncio.StreamWriter) -> None:
    with contextlib.suppress(OSError):  # the other side is gone
        while data := await source.read(1 << 16):
            sink.write(data)
            await sink.drain()
        if sink.can_write_eof():
            sink.write_eof()


def box_commands(config: Any) -> None:
    """Have the commands of a Verifiers agent run's episodes run in boxes (box.py), as the
    run's ``sandbox`` settings say. Raises box.BoxError when the run wants boxes and this
    machine can make none, or none that a command can use."""
    if getattr(config, "num_generators", 1) == 0:
        return  # a pure learner: its rollouts arrive done
    environment = getattr(getattr(config, "rollouter", None), "worker", None)
    environment = getattr(environment, "environment", None)
    agent = getattr(environment, "agent", None)
    # A container runtime the run chose stays: it has its own walls.
    if not isinstance(getattr(agent, "runtime", None), vf.SubprocessConfig):
        return
    settings: box.SandboxSettings = getattr(config, "sandbox", box.SandboxSettings())
    if settings.mode == "none":
        logger.warning(
            "the commands of this run's episodes run without a box (sandbox.mode=none): they "
            "can read the job's files and secrets, write where it can, reach any host and "
            "outlive their episode"
        )
        return
    if not box.probe(_hidden()):
        logger.warning(
            "this machine hides parts of /proc (as a container does by default), so the "
            "commands' boxes keep its /proc: they see the command line, mounts and network "
            "connections of every process of the container, the run's and other episodes' "
            "commands too, but not their environment or memory. They can't make file watches, "
            "and their namespaces count against the job's user without a share of their own. "
            "Keep secrets out of command lines"
        )
    episodes = _in_flight(config)
    limits = box.limits(episodes)
    if limits["boxes"] < episodes:
        raise box.BoxError(
            f"With {episodes} episodes in flight, this job may start processes for only "
            f"{limits['boxes']} commands' boxes at once: the boxes share half of what it may "
            f"start, and a command needs at least {box.MIN_PROCESSES} (a shell, the program it "
            "runs and a few helpers or threads). Have fewer episodes in flight, raise the job's "
            "process limit (its container's pids limit, or its user's ulimit -u), or run the "
            "commands without a box: set sandbox.mode=none in the run's overrides."
        )
    if limits["processes"] < box.PROCESSES:
        logger.info(
            "each command's box may start %d processes: its share of what the job may start, "
            "with %d episodes in flight", limits["processes"], episodes,
        )
    runtime = SandboxConfig(allow=list(settings.allow), episodes=episodes)
    config.rollouter.worker.environment = environment.model_copy(
        update={"agent": agent.model_copy(update={"runtime": runtime})}
    )


def _in_flight(config: Any) -> int:
    """The episodes a run can have in flight at once: its training rollouts and those of
    one validation (with validation.steps=-1, as many again as training's)."""
    if hasattr(config, "groups_per_round"):  # a generator island's worker, which validates not
        return config.groups_per_round * config.group_size
    loop = getattr(config, "async_loop", None)
    if loop is None:
        return 1
    training, validation = loop.max_rollouts_in_flight, loop.validation
    held_out = validation.steps * validation.num_samples_per_prompt
    return training + (held_out if validation.steps >= 0 else training)
