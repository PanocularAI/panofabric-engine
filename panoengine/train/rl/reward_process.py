# Copyright (c) Panocular AI.
#
# A process for code that is not the engine's: a run's reward functions and what they
# start. One long-lived process per rollout worker, a fresh interpreter, never a fork.
#
#   RewardProcess(limits, factory, *args)    builds factory(*args) in the process
#   await process.call(*args)                awaits it there; many calls overlap, as
#                                            they do on a rollout worker's event loop
#
# A call that raises, breaks a limit or ends the process raises RewardFailure; the other
# calls go on. A call that only waits for too long is cancelled. One that blocks the
# process, or leaves something running, takes it down with everything it started, and
# the other calls run again in a new one. So do several cancelled calls in a row: they
# may have left something broken that the later ones need, such as a lock. What the
# process gets of the job's environment is an allow list, and it cannot read the rest
# from the job's other processes. It answers in JSON, so the job loads no object it made.

from __future__ import annotations

import asyncio
import atexit
import contextvars
import ctypes
import faulthandler
import json
import logging
import mmap
import os
import pickle
import queue
import re
import resource
import selectors
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from collections import deque
from collections.abc import Callable, Coroutine
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

#: Seconds between two looks at the process's time and memory.
_TICK_S = 0.2
#: Seconds a call that was cancelled for its time has to end, with its threads and the
#: programs it started, before the whole process is stopped.
_END_S = 2.0
#: Cancelled calls without a result between them after which the process is replaced.
_MAX_CANCELLED = 3
#: Seconds to import the reward code and build it (a reward model may load here).
_START_TIMEOUT_S = 1800.0
#: The kernel's own limit sits this far above memory_gb. It counts memory a process only
#: reserves, of which torch alone holds 3-4 GB, and stops what is faster than _TICK_S.
_RESERVED_GB = 8.0

#: What the process gets of the job's environment, besides LC_*: what Python, its
#: libraries and the network need. A proxy address with a login in it stays out.
_PASSED = frozenset(
    "PATH HOME USER LOGNAME LANG LANGUAGE TZ TMPDIR PYTHONPATH PYTHONHASHSEED "
    "LD_LIBRARY_PATH VIRTUAL_ENV CONDA_PREFIX XDG_CACHE_HOME "
    "HF_HOME HF_HUB_CACHE HF_HUB_OFFLINE HF_DATASETS_CACHE HF_ENDPOINT "
    "SSL_CERT_FILE SSL_CERT_DIR REQUESTS_CA_BUNDLE CURL_CA_BUNDLE "
    "OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS TOKENIZERS_PARALLELISM "
    "HTTP_PROXY HTTPS_PROXY ALL_PROXY NO_PROXY "
    "http_proxy https_proxy all_proxy no_proxy".split()
)


@dataclass(kw_only=True, slots=True)
class RewardLimits:
    """How a run's own reward code is run: in a process of its own per rollout worker,
    with these limits and none of the job's secrets. Rewards that come with the engine
    run as they always did."""

    timeout_s: float = 120.0
    """Longest one reward may take. One that takes longer is stopped, and its rollout gets
    the rubric's ``error_reward`` (0 when unset). Time in which the process runs another
    reward's code does not count; time a reward waits in a queue of its own does, such as
    for a semaphore or a free thread of ``asyncio.to_thread``. A Verifiers task that sets
    a scoring limit is held to that one."""

    memory_gb: float = 16.0
    """Most memory the reward process and the programs it starts may use together."""

    env: list[str] = field(default_factory=list)
    """Environment variables your rewards need: ``NAME`` passes on the job's value,
    ``NAME=value`` sets one (not for a secret: the config is printed). The process sees no
    GPU unless you give it one here: ``CUDA_VISIBLE_DEVICES=7``."""

    in_process: bool = False
    """Run rewards inside the rollout worker, without limits and with the job's whole
    environment. For a reward that needs an object of that process."""

    def environment(self) -> dict[str, str]:
        """The process's environment. Raises ValueError when it cannot be built."""
        if self.timeout_s <= 0 or self.memory_gb <= 0:
            raise ValueError("rewards.timeout_s and rewards.memory_gb must be positive")
        env = {
            name: value
            for name, value in os.environ.items()
            if (name in _PASSED or name.startswith("LC_"))
            and not (name.lower().endswith("_proxy") and "@" in value)
        }
        env["CUDA_VISIBLE_DEVICES"] = ""
        for entry in self.env:
            name, given, value = entry.partition("=")
            if not given and name not in os.environ:
                raise ValueError(
                    f"rewards.env names {name}, which is not set in this run's environment"
                )
            env[name] = value if given else os.environ[name]
        return env


class RewardError(RuntimeError):
    """The reward code could not be started; the message has its traceback."""


class RewardFailure(Exception):
    """A call without a result. ``kind`` says why: the reward code raised ("error"), broke
    a limit ("timeout", "memory"), or the process ended ("crash")."""

    def __init__(self, kind: str, reason: str) -> None:
        super().__init__(reason)
        self.kind = kind


def _too_long(limit_s: float, setting_s: float) -> str:
    whose = "rewards.timeout_s" if limit_s == setting_s else "the task's own scoring limit"
    return f"a reward took more than {limit_s:g} s ({whose})"


# --------------------------------------------------------------------------- #
# The rollout worker's side.
# --------------------------------------------------------------------------- #

_LENGTH = struct.Struct("<Q")
#: Shared with the process: the call whose code runs right now (0: none), since when,
#: and when its event loop last got a turn. Readable even while that code never lets go
#: of the interpreter lock.
_MARK = struct.Struct("<Qdd")
#: In front of a call's arguments: its id and its time limit.
_CALL = struct.Struct("<Qd")
#: In place of the id of the call that made the process stop.
_UNKNOWN, _NOBODY = 0, -1


@dataclass(eq=False, slots=True)
class _Call:
    id: int
    limit_s: float
    payload: bytes
    future: Future

    def settle(self, result: Any = None, failure: RewardFailure | None = None) -> None:
        # False once its caller has given up: that cancelled the future.
        if self.future.set_running_or_notify_cancel():
            if failure is None:
                self.future.set_result(result)
            else:
                self.future.set_exception(failure)


class RewardProcess:
    def __init__(self, limits: RewardLimits, factory: Callable[..., Any], *args: Any) -> None:
        """Start the process and build ``factory(*args)`` in it. Raises RewardError when
        that fails, ValueError when ``limits`` is wrong."""
        import cloudpickle  # what carried the config here; a class of __main__ works too

        self._limits = limits
        self._env = limits.environment()
        self._setup = cloudpickle.dumps((factory, args))
        self._ids = iter(range(1, 2**62))
        self._wake_r, self._wake_w = socket.socketpair()
        self._wake_w.setblocking(False)
        self._inbox: queue.SimpleQueue[_Call | None] = queue.SimpleQueue()
        self._lock = threading.Lock()  # a call either gets into the inbox or finds _ended
        self._ended: str | None = None
        # The owner thread's own: the process, the calls to send to it, and those that
        # were in one that died and nobody could be blamed for. These run one at a time:
        # the one that kills it again did it.
        self._child: _Child | None = None
        self._waiting: deque[_Call] = deque()
        self._suspects: deque[_Call] = deque()
        self._alone = False
        started: Future = Future()
        # One thread owns the process: it must outlive it (the process dies with the
        # thread that started it), and it keeps watch while the event loop is busy.
        self._thread = threading.Thread(
            target=self._own, args=(started,), name="reward-process", daemon=True
        )
        self._thread.start()
        try:
            started.result()
        except RewardError as error:
            raise RewardError(f"{error}{self._withheld(str(error))}") from None
        atexit.register(self.close)

    async def call(self, *args: Any, limit_s: float | None = None) -> Any:
        """The JSON value the built object returned for ``args``. ``limit_s`` replaces the
        limits' ``timeout_s`` for this call."""
        import cloudpickle

        limit_s = limit_s or self._limits.timeout_s
        call = _Call(next(self._ids), limit_s, cloudpickle.dumps(args), Future())
        with self._lock:
            if self._ended is not None:
                raise RewardFailure("crash", self._ended)
            self._inbox.put(call)
        self._wake()
        return await asyncio.wrap_future(call.future)

    def close(self) -> None:
        """Stop the process and everything it started. Open and later calls fail."""
        atexit.unregister(self.close)
        self._inbox.put(None)
        self._wake()
        self._thread.join()

    def _wake(self) -> None:
        try:
            self._wake_w.send(b"\0")
        except BlockingIOError:
            pass  # full of earlier ones: the owner thread is about to look

    def _own(self, started: Future) -> None:
        ended = "the reward process was closed"
        try:
            self._child = self._start()
            started.set_result(None)
            while self._turn():
                pass
        except BaseException as exc:
            if not started.done():
                started.set_exception(exc)
                return
            logger.exception("the thread that looks after the reward process failed")
            ended = f"rewards can no longer be run: {exc!r}"
        with self._lock:
            self._ended = ended
        self._fail_open(ended)
        if self._child is not None:
            self._child.stop()

    def _start(self) -> _Child:
        return _Child(self._setup, self._env, self._limits)

    def _fail_open(self, reason: str) -> None:
        """Fail every call that has not been answered."""
        while not self._inbox.empty():
            if (call := self._inbox.get()) is not None:
                self._waiting.append(call)
        sent = [] if self._child is None else self._child.calls.values()
        for call in (*sent, *self._suspects, *self._waiting):
            call.settle(failure=RewardFailure("crash", reason))
        self._suspects.clear()
        self._waiting.clear()

    def _turn(self) -> bool:
        """Take in new calls, send them on and look after the process. False: closed."""
        while not self._inbox.empty():
            call = self._inbox.get()
            if call is None:
                return False
            self._waiting.append(call)
        if self._child is None and (self._waiting or self._suspects):
            try:
                self._child = self._start()
            except (RewardError, OSError) as error:
                self._fail_open(str(error))  # the next call tries again
        child = self._child
        if child is None:
            _wait(self._wake_r)
            self._wake_r.recv(4096)
            return True
        if not child.calls:
            self._alone = child.send_first(self._suspects)
        if not self._alone:
            while child.send_first(self._waiting):
                pass
        ready = _wait(self._wake_r, child.sock, writing=bool(child.unsent), timeout=_TICK_S)
        if self._wake_r in ready:
            self._wake_r.recv(4096)
        stop = child.exchange() or child.broken()
        if stop is not None:
            self._replace(*stop)
        return True

    def _replace(self, kind: str, reason: str, call_id: int) -> None:
        """Stop the process; the next turn starts one for the calls that did not cause it."""
        child, self._child = self._child, None
        culprit = child.calls.pop(call_id, None)
        if call_id == _UNKNOWN and len(child.calls) == 1:
            culprit = child.calls.popitem()[1]
        others = [call for call in child.calls.values() if not call.future.cancelled()]
        if call_id == _UNKNOWN and culprit is None:
            self._suspects.extend(others)
        else:
            self._waiting.extendleft(reversed(others))
        try:
            child.stop(show_stack=kind == "timeout")
        finally:
            if culprit is not None:
                culprit.settle(failure=RewardFailure(kind, reason))
        logger.warning(
            "the reward process was stopped: %s%s", reason,
            f"; {len(others)} other rewards run again in a new one" if others else "",
        )

    def failure(self, failure: RewardFailure) -> str:
        """What ``failure`` says, and what to do when a missing variable may be why."""
        return f"{failure}{self._withheld(str(failure)) if failure.kind == 'error' else ''}"

    def _withheld(self, text: str) -> str:
        """What to add to an error of the reward code when a variable the process did not
        get may be why; empty when none is named in ``text``."""
        named = sorted(
            name
            for name in os.environ
            if len(name) > 3 and name not in self._env and re.search(rf"\b{name}\b", text)
        )
        hint = ""
        if named:
            hint = (
                f"\n{', '.join(named)}: set for the run, but not passed to rewards. To pass "
                f"it on, name it in rewards.env, e.g. --rewards.env='{json.dumps(named)}'."
            )
        if not self._env["CUDA_VISIBLE_DEVICES"] and re.search(r"CUDA|NVIDIA", text):
            hint += (
                "\nRewards see no GPU. To give them one, add CUDA_VISIBLE_DEVICES=<index> "
                "to rewards.env."
            )
        return hint


class _Child:
    """One life of the process, used from RewardProcess's thread only."""

    def __init__(self, setup: bytes, env: dict[str, str], limits: RewardLimits) -> None:
        self._limits = limits
        self.calls: dict[int, _Call] = {}
        self.unsent: deque[memoryview] = deque()
        self._received = bytearray()
        self.sock, theirs = socket.socketpair()
        shared = tempfile.TemporaryFile()
        shared.truncate(_MARK.size)
        self._mark = mmap.mmap(shared.fileno(), _MARK.size)
        self._ran_at = time.monotonic()
        options = {"timeout_s": limits.timeout_s, "memory_gb": limits.memory_gb,
                   "gpu": bool(env["CUDA_VISIBLE_DEVICES"]), "parent": os.getpid()}
        boot = (
            "import json, sys; path, options, sock, mark = map(json.loads, sys.argv[1:]); "
            "sys.path[:] = path; "
            "from panoengine.train.rl.reward_process import _main; _main(options, sock, mark)"
        )
        self._process = subprocess.Popen(
            [sys.executable, "-c", boot, json.dumps(sys.path), json.dumps(options),
             str(theirs.fileno()), str(shared.fileno())],
            env=env,
            stdin=subprocess.DEVNULL,
            pass_fds=(theirs.fileno(), shared.fileno()),
            start_new_session=True,
        )
        theirs.close()
        shared.close()
        self.sock.setblocking(False)
        try:
            self._wait_until_built(setup)
        except BaseException:
            self.stop()
            raise

    def _wait_until_built(self, setup: bytes) -> None:
        self._put(setup)
        deadline = time.monotonic() + _START_TIMEOUT_S
        while True:
            _wait(self.sock, writing=bool(self.unsent), timeout=_TICK_S)
            failure = self._exchange()
            for answer in self._answers():
                if "failed" in answer:
                    raise RewardError(f"the reward code could not be started:\n{answer['failed']}")
                if not answer["closed_off"]:
                    logger.warning(
                        "this machine's kernel cannot keep reward code from reading the "
                        "environment variables of the run's other processes, secrets included"
                    )
                return
            failure = failure or self._over_memory()
            if failure is None and time.monotonic() > deadline:
                failure = ("timeout", f"it was not ready after {_START_TIMEOUT_S:.0f} s", 0)
            if failure is not None:
                raise RewardError(f"the reward code could not be started: {failure[1]}")

    def send_first(self, calls: deque[_Call]) -> bool:
        """Send the first of ``calls`` whose caller still waits for it, if there is one."""
        while calls:
            call = calls.popleft()
            if not call.future.cancelled():
                self.calls[call.id] = call
                self._put(_CALL.pack(call.id, call.limit_s) + call.payload)
                return True
        return False

    def _put(self, body: bytes) -> None:
        self.unsent.append(memoryview(_LENGTH.pack(len(body)) + body))

    def exchange(self) -> tuple[str, str, int] | None:
        """Move bytes both ways and settle the calls that were answered. Returns ``(kind,
        reason, id of the call that caused it)`` when the process has to be stopped."""
        ended = self._exchange()
        for answer in self._answers():
            if "stop" in answer:
                return "timeout", answer["stop"], _NOBODY
            call = self.calls.pop(answer["id"])
            if "failed" in answer:
                call.settle(failure=RewardFailure(answer["failed"], answer["reason"]))
            else:
                call.settle(answer["result"])
        return ended

    def _exchange(self) -> tuple[str, str, int] | None:
        try:
            while self.unsent:
                sent = self.sock.send(self.unsent[0])
                if sent < len(self.unsent[0]):
                    self.unsent[0] = self.unsent[0][sent:]
                else:
                    self.unsent.popleft()
        except OSError:
            pass  # full; or it is gone, and the read says so
        ended = False
        try:
            while not ended:
                chunk = self.sock.recv(1 << 20)
                self._received += chunk
                ended = not chunk
        except BlockingIOError:
            pass
        except OSError:
            ended = True
        # A program it started can hold the socket open, so the exit counts too.
        if not ended and self._process.poll() is None:
            return None
        try:
            code = self._process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            return "crash", "it closed its connection", _UNKNOWN
        if code < 0:
            how = f"it was killed by {signal.Signals(-code).name}"
            if -code == signal.SIGKILL:
                how += ", as the kernel does when the machine runs out of memory"
        else:
            how = f"it exited with code {code}"
        return "crash", how, _UNKNOWN

    def _answers(self):
        while len(self._received) >= _LENGTH.size:
            (size,) = _LENGTH.unpack_from(self._received)
            end = _LENGTH.size + size
            if len(self._received) < end:
                return
            body = bytes(self._received[_LENGTH.size : end])
            del self._received[:end]
            yield json.loads(body)

    def broken(self) -> tuple[str, str, int] | None:
        """A limit the process breaks right now, as ``exchange`` returns it. A call that
        waits, and leaves the process working, is the process's own to stop."""
        call_id, since, turn = _MARK.unpack_from(self._mark)
        now = time.monotonic()
        setting = self._limits.timeout_s
        if call_id:
            self._ran_at = now
            limit = self.calls[call_id].limit_s if call_id in self.calls else setting
            # Read again: the first look can fall between two of its updates.
            if now - since > limit and _MARK.unpack_from(self._mark)[:2] == (call_id, since):
                return "timeout", _too_long(limit, setting), call_id
        elif self.calls:
            limit = max(call.limit_s for call in self.calls.values())
            if now - max(self._ran_at, turn) > limit:
                return "timeout", _too_long(limit, setting), _UNKNOWN
        return self._over_memory()

    def _over_memory(self) -> tuple[str, str, int] | None:
        limit = self._limits.memory_gb
        if sum(map(_memory, _tree(self._process.pid))) <= limit * 2**30:
            return None
        reason = f"rewards used more than {limit:g} GB of memory (rewards.memory_gb)"
        return "memory", reason, _UNKNOWN

    def stop(self, show_stack: bool = False) -> None:
        """Kill the process and all it started, also what left its process group."""
        pid = self._process.pid
        if show_stack and self._process.poll() is None:
            # Prints where its Python code is, even while that holds the interpreter lock.
            os.kill(pid, signal.SIGUSR1)
            time.sleep(0.2)
        if self._process.poll() is None:
            # Stopped before its children are listed, so that it starts no more of them.
            for found in _tree(pid, signal.SIGSTOP):
                _signal(found, signal.SIGKILL)
        try:
            os.killpg(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        self._process.wait()
        self.sock.close()
        self._mark.close()


def _wait(
    *socks: socket.socket, writing: bool = False, timeout: float | None = None
) -> set[socket.socket]:
    """Wait until one of ``socks`` can be read, or the last one written when ``writing``."""
    with selectors.DefaultSelector() as selector:
        for sock in socks:
            write = writing and sock is socks[-1]
            events = selectors.EVENT_READ | (selectors.EVENT_WRITE if write else 0)
            selector.register(sock, events)
        return {key.fileobj for key, _ in selector.select(timeout)}


def _signal(pid: int, signum: signal.Signals) -> None:
    try:
        os.kill(pid, signum)
    except (ProcessLookupError, PermissionError):
        pass


def _tree(pid: int, signum: signal.Signals | None = None) -> list[int]:
    """``pid`` and all processes below it, each sent ``signum`` before its children are
    read. An orphan stays below: the reward process adopts them (see _confine)."""
    found, todo = [], [pid]
    while todo:
        pid = todo.pop()
        found.append(pid)
        if signum is not None:
            _signal(pid, signum)
        todo += _children(pid)
    return found


def _children(pid: int) -> list[int]:
    children: list[int] = []
    for listed in Path(f"/proc/{pid}/task").glob("*/children"):
        try:
            children += map(int, listed.read_text().split())
        except OSError:
            pass  # that thread or process has ended
    return children


def _memory(pid: int) -> int:
    """Bytes in use, with a page that n processes share counted as 1/n."""
    try:
        text = Path(f"/proc/{pid}/smaps_rollup").read_text()
        return int(re.search(r"^Pss:\s+(\d+)", text, re.MULTILINE)[1]) * 1024
    except (OSError, TypeError):
        pass  # it has ended, or runs as another user: then count shared pages in full
    try:
        return int(Path(f"/proc/{pid}/statm").read_text().split()[1]) * resource.getpagesize()
    except OSError:
        return 0


# --------------------------------------------------------------------------- #
# The reward process's side.
# --------------------------------------------------------------------------- #


def _main(options: dict, sock_fd: int, mark_fd: int) -> None:
    closed_off = _confine(options)
    sock = socket.socket(fileno=sock_fd)
    # Neither of them is for the programs a reward starts.
    os.set_inheritable(sock_fd, False)
    os.set_inheritable(mark_fd, False)
    faulthandler.register(signal.SIGUSR1)
    mark = _Mark(mmap.mmap(mark_fd, _MARK.size))
    asyncio.run(_serve(sock, mark, options["timeout_s"], closed_off))


def _confine(options: dict) -> bool:
    """Set this process's own limits, before any reward code is loaded. Returns whether
    the job's other processes are closed to it."""
    libc = ctypes.CDLL(None, use_errno=True)
    prctl = libc.prctl
    _close_off(libc)
    # After _close_off, which can reset the first one.
    prctl(1, signal.SIGKILL, 0, 0, 0)  # PR_SET_PDEATHSIG: die with the rollout worker
    # PR_SET_CHILD_SUBREAPER: adopt orphans, so that they are found.
    # shortcut: an orphan that ends stays a zombie as long as this process lives; reap
    # them here if a reward leaves thousands.
    prctl(36, 1, 0, 0, 0)
    if os.getppid() != options["parent"]:
        os._exit(1)  # it died before the first prctl
    Path("/proc/self/oom_score_adj").write_text("1000")  # the kernel's first choice, not the trainer
    if not options["gpu"]:  # CUDA reserves far more than it uses
        limit = int((options["memory_gb"] + _RESERVED_GB) * 2**30)
        hard = resource.getrlimit(resource.RLIMIT_DATA)[1]
        if hard == resource.RLIM_INFINITY or limit < hard:
            resource.setrlimit(resource.RLIMIT_DATA, (limit, limit))
    try:
        with open(f"/proc/{options['parent']}/environ", "rb") as environ:
            return not environ.read(1)
    except OSError:
        return True


def _close_off(libc: ctypes.CDLL) -> None:
    """Take away what lets a process read the environment and memory of the user's other
    processes through /proc and ptrace. Neither way needs any right: a Landlock domain
    (Linux 5.13) may not look into processes outside it, nor may a user namespace.

    The Landlock rules forbid nothing else but mounting. Linux 5.13 to 5.18 would also
    refuse to move a file to another folder, so a user namespace comes first there."""
    create, add_rule, restrict = 444, 445, 446  # the same on every architecture
    move, make_device = 1 << 13, 1 << 11  # LANDLOCK_ACCESS_FS_REFER, _MAKE_BLOCK
    libc.prctl(38, 1, 0, 0, 0)  # PR_SET_NO_NEW_PRIVS, which Landlock asks for
    version = libc.syscall(create, None, 0, 1)
    if version < 2:
        uid, gid = os.getuid(), os.getgid()
        if libc.unshare(0x10000000) == 0:  # CLONE_NEWUSER
            for name, text in (("uid_map", f"{uid} {uid} 1"), ("setgroups", "deny"),
                               ("gid_map", f"{gid} {gid} 1")):
                try:
                    Path(f"/proc/self/{name}").write_text(text)
                except OSError:
                    pass  # it then sees itself as "nobody"; its access is the same
            libc.prctl(4, 1, 0, 0, 0)  # PR_SET_DUMPABLE, which unshare took away
            return
        if version < 1:
            return
    handled = move if version >= 2 else make_device
    ruleset = libc.syscall(create, struct.pack("=Q", handled), 8, 0)
    if ruleset < 0:
        return
    if version >= 2:
        root = os.open("/", os.O_PATH)
        libc.syscall(add_rule, ruleset, 1, struct.pack("=Qi", move, root), 0)
        os.close(root)
    libc.syscall(restrict, ruleset, 0)
    os.close(ruleset)


_CURRENT: contextvars.ContextVar[_Running | None] = contextvars.ContextVar(
    "reward_call", default=None
)


class _Mark:
    """The shared memory, and how long any call's code has run in all."""

    def __init__(self, memory: mmap.mmap) -> None:
        self._memory = memory
        self.busy = 0.0

    def turn(self) -> None:
        struct.pack_into("<d", self._memory, 16, time.monotonic())

    def enter(self, call_id: int, now: float) -> None:
        struct.pack_into("<d", self._memory, 8, now)
        struct.pack_into("<Q", self._memory, 0, call_id)

    def leave(self) -> None:
        struct.pack_into("<Q", self._memory, 0, 0)


class _Running:
    """One call in the process, and the time it has taken so far."""

    def __init__(self, call_id: int, limit_s: float, mark: _Mark) -> None:
        self.id = call_id
        self.limit_s = limit_s
        self.mark = mark
        self.threads: set[object] = set()
        self._first: float | None = None
        self._busy_before = 0.0
        self._own = 0.0

    def step(self, resume: Callable[[Any], Any], value: Any) -> Any:
        """Run this call's code to its next await, marked as running."""
        now = time.monotonic()
        if self._first is None:
            self._first, self._busy_before = now, self.mark.busy
        self.mark.enter(self.id, now)
        try:
            return resume(value)
        except (SystemExit, KeyboardInterrupt) as exc:
            # asyncio lets these two out of a task, which would end the process and every
            # other call in it.
            raise RuntimeError(f"reward code raised {exc!r}") from exc
        finally:
            self.mark.leave()
            took = time.monotonic() - now
            self.mark.busy += took
            self._own += took

    def in_thread(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """``fn``, counted in ``threads`` while it runs."""
        def counted(*args: Any) -> Any:
            running = object()
            self.threads.add(running)
            try:
                return fn(*args)
            finally:
                self.threads.discard(running)

        return counted

    def overdue(self) -> bool:
        """Whether it has taken too long, without the time in which other calls' code ran."""
        if self._first is None:
            return False
        others = self.mark.busy - self._busy_before - self._own
        return time.monotonic() - self._first - others > self.limit_s

    def tasks(self) -> list[asyncio.Task]:
        """Its tasks that have not ended."""
        return [
            task for task in asyncio.all_tasks()
            if isinstance(coro := task.get_coro(), _Marked) and coro.call is self
        ]

    def print_stacks(self) -> None:
        """Where it waits, as a traceback would show it."""
        print("A reward that took too long was waiting at (outermost call first):", file=sys.stderr)
        for task in self.tasks():
            coro = task.get_coro().coro
            while coro is not None:
                if (frame := getattr(coro, "cr_frame", None)) is not None:
                    code = frame.f_code
                    print(f'  File "{code.co_filename}", line {frame.f_lineno} in {code.co_name}',
                          file=sys.stderr)
                coro = getattr(coro, "cr_await", None)


class _Marked(Coroutine):
    """A coroutine of a call: every stretch of it is marked with that call."""

    def __init__(self, coro: Coroutine, call: _Running) -> None:
        self.coro, self.call = coro, call

    def send(self, value: Any) -> Any:
        return self.call.step(self.coro.send, value)

    def throw(self, *exc: Any) -> Any:
        return self.call.step(lambda exc: self.coro.throw(*exc), exc)

    def close(self) -> None:
        self.coro.close()

    def __await__(self):
        return self.coro.__await__()


def _task(loop: asyncio.AbstractEventLoop, coro: Coroutine, **kwargs: Any) -> asyncio.Task:
    """Task factory: a task that a call starts is marked with it, like the call itself."""
    context = kwargs.get("context")
    call = _CURRENT.get() if context is None else context.get(_CURRENT)
    return asyncio.Task(_Marked(coro, call) if call else coro, loop=loop, **kwargs)


def plain(value: Any) -> Any:
    """For json.dumps(default=...): numpy numbers and arrays, and tensors, as numbers and
    lists, anything else as text."""
    if hasattr(value, "tolist") and not isinstance(value, type):
        return value.tolist()
    return str(value)


async def _serve(
    sock: socket.socket, mark: _Mark, timeout_s: float, closed_off: bool
) -> None:
    # What reward code prints goes to the log, line by line: a kill flushes nothing.
    os.dup2(2, 1)
    sys.stdout.reconfigure(line_buffering=True)
    reader, writer = await asyncio.open_connection(sock=sock)

    def packed(**message: Any) -> bytes:
        body = json.dumps(message, default=plain).encode()
        return _LENGTH.pack(len(body)) + body

    def answer(**message: Any) -> None:
        writer.write(packed(**message))

    async def receive() -> bytes:
        (size,) = _LENGTH.unpack(await reader.readexactly(_LENGTH.size))
        return await reader.readexactly(size)

    try:
        factory, args = pickle.loads(await receive())
        target = factory(*args)
    except BaseException:
        answer(failed=traceback.format_exc())
        await writer.drain()
        return
    running: dict[int, _Running] = {}
    cancelled = 0  # since the last result
    shown: set[int] = set()  # hashes of the tracebacks in the log

    async def run(call: _Running, payload: memoryview) -> None:
        nonlocal cancelled
        out_of_memory = "a reward ran out of memory (rewards.memory_gb)"
        try:
            reply = packed(id=call.id, result=await target(*pickle.loads(payload)))
            cancelled = 0
        except MemoryError:
            # What it filled may still be held, so the process goes too.
            reply = packed(id=call.id, failed="memory", reason=out_of_memory)
            reply += packed(stop=out_of_memory)
        except BaseException as exc:
            if call.id not in running:
                return  # it took too long, and watch() cancelled it
            text = traceback.format_exc()
            if hash(text) not in shown:
                shown.add(hash(text))
                print(text, file=sys.stderr, flush=True)
            reason = "".join(traceback.format_exception_only(exc)).strip()
            reply = packed(id=call.id, failed="error", reason=reason)
        if running.pop(call.id, None) is not None:
            writer.write(reply)

    async def watch() -> None:
        nonlocal cancelled
        ending: list[_Ending] = []
        while True:
            mark.turn()
            now = time.monotonic()
            overdue = [call for call in running.values() if call.overdue()]
            for call in overdue:
                del running[call.id]
                reason = _too_long(call.limit_s, timeout_s)
                answer(id=call.id, failed="timeout", reason=reason)
                call.print_stacks()
                for task in call.tasks():
                    task.cancel()
                cancelled += 1
                ending.append(_Ending(call, now, _programs(), set(running.values()) - {*overdue}))
            if cancelled >= _MAX_CANCELLED:
                answer(stop=f"{cancelled} rewards took too long, and none was computed in between")
                return
            for end in list(ending):
                if not (end.call.tasks() or end.call.threads):
                    end.programs &= _programs()
                    if not end.programs:
                        ending.remove(end)
                        continue
                    if end.others & set(running.values()):
                        end.since = now  # the programs may be theirs
                if now - end.since > _END_S:
                    answer(stop="a reward that took too long left something running")
                    return
            await asyncio.sleep(min(1.0, timeout_s / 4))

    loop = asyncio.get_running_loop()
    in_executor = loop.run_in_executor

    def run_in_executor(executor: Any, fn: Callable[..., Any], *args: Any) -> asyncio.Future:
        call = _CURRENT.get()
        if call is not None and isinstance(executor, (ThreadPoolExecutor, type(None))):
            fn = call.in_thread(fn)
        return in_executor(executor, fn, *args)

    tasks = {asyncio.create_task(watch())}
    loop.set_task_factory(_task)
    loop.run_in_executor = run_in_executor
    answer(closed_off=closed_off)
    while True:
        try:
            frame = await receive()
        except (asyncio.IncompleteReadError, ConnectionError):
            return
        call = _Running(*_CALL.unpack_from(frame), mark)
        running[call.id] = call
        context = contextvars.copy_context()
        context.run(_CURRENT.set, call)
        task = asyncio.create_task(run(call, memoryview(frame)[_CALL.size:]), context=context)
        tasks.add(task)
        task.add_done_callback(tasks.discard)


@dataclass(eq=False, slots=True)
class _Ending:
    """A cancelled call, until nothing of it runs any more."""

    call: _Running
    since: float
    programs: set[int]
    """The programs that ran when it was cancelled: its own, or those of ``others``."""
    others: set[_Running]
    """The calls that ran then."""


def _programs() -> set[int]:
    """The programs that this process started, or adopted, and that still run."""
    found = set()
    for pid in _children(os.getpid()):
        try:
            if Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0] != "Z":
                found.add(pid)
        except OSError:
            pass  # it has ended
    return found
