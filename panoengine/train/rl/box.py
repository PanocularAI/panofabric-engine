# Copyright (c) Panocular AI.
#
# A box for what a model's output can make run: the commands of an agent's episode. Each
# command gets a box of its own, made with Linux namespaces, without root or any program
# but Python (Linux 5.14 or newer):
#
#   - new user, mount, pid, network, IPC and UTS namespaces; the command runs as the
#     job's user (nobody for a root job), without privileges;
#   - the file system read only, but for the episode's work folder and its own /tmp. The
#     home folder, /run, /var/tmp and the runtimes' cache are empty folders in it;
#   - a /proc of its own, and a /dev with only null, zero, full, random and urandom;
#   - no network: only hosts on an allow list, through a proxy outside the box;
#   - an environment from an allow list;
#   - limits on wall time, CPU time, memory and processes. When one is broken, or the
#     command ends, every process in the box is killed.
#
#   command_line(command, ...)   what runs ``command`` in a box
#   environment(env, ...)        the environment to start it with
#   probe(hide)                  makes one box; says what the admin must allow when it can't
#
# The box's first processes run this module, so it imports the standard library only.

from __future__ import annotations

import ctypes
import fcntl
import json
import os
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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from panoengine.train.rl.reward_process import _PASSED, _RESERVED_GB, _memory, _tree

#: Seconds one command may run.
TIMEOUT_S = 600.0
#: Seconds of CPU time one process of a command may use.
CPU_S = 600
#: Memory all processes of one command may use together.
MEMORY_GB = 8.0
#: Processes and threads one command may have at a time.
PROCESSES = 1024
#: Bytes of output (stdout and stderr together) the runtime takes from one command.
OUTPUT_BYTES = 16 << 20
#: The port of the proxy inside the box.
PROXY_PORT = 3128
#: Exit code of a command whose box could not be made.
BOX_FAILED = 125
#: Exit code of a command the box stopped for breaking a limit.
STOPPED = 137
#: Who a job that runs as root runs its commands as, inside and outside the box.
_INSIDE, _NOBODY = 1000, 65534
#: The name of the box's first process, which a probe looks for in /proc/1/comm.
_INIT_NAME = b"pf-box"
#: Seconds between two looks at a command's time, memory and processes.
_TICK_S = 0.1
_DEVICES = ("null", "zero", "full", "random", "urandom")

_CLONE_NEWUSER, _CLONE_NEWNS, _CLONE_NEWPID = 0x10000000, 0x00020000, 0x20000000
_CLONE_NEWNET, _CLONE_NEWIPC, _CLONE_NEWUTS = 0x40000000, 0x08000000, 0x04000000
_MS_NOSUID, _MS_NODEV, _MS_NOEXEC = 0x2, 0x4, 0x8
_MS_BIND, _MS_REC, _MS_PRIVATE = 0x1000, 0x4000, 0x40000
_PR_SET_PDEATHSIG, _PR_SET_DUMPABLE, _PR_SET_NAME, _PR_SET_NO_NEW_PRIVS = 1, 4, 15, 38
_SYS_MOUNT_SETATTR, _AT_RECURSIVE, _MOUNT_ATTR_RDONLY = 442, 0x8000, 0x1


@dataclass(kw_only=True, slots=True)
class SandboxSettings:
    """Where the commands of an agent (Verifiers) run go: every command its episodes start
    through their runtime runs in a box of its own (box.py)."""

    mode: Literal["box", "none"] = "box"
    """"none" runs the commands without a box: as plain processes of the job's user, which
    can read its files and secrets, write where it can, reach any host and outlive their
    episode. (Not "off": YAML reads that as false.)"""

    allow: list[str] = field(default_factory=list)
    """Hosts the commands may reach, e.g. ``["pypi.org", "*.pythonhosted.org"]``. They get
    there through a proxy, so only programs that use HTTP_PROXY and HTTPS_PROXY can, such
    as curl, pip, uv, git and Python's urllib, requests and httpx. Empty: no network."""


class BoxError(RuntimeError):
    """No box can be made on this machine; the message says why and what to do."""


def command_line(
    command: list[str], *, workdir: str, tmp: str, hide: list[str], proxy: str | None
) -> list[str]:
    """What runs ``command`` in a box: in ``workdir``, with ``tmp`` as its /tmp, the folders
    ``hide`` empty, and the proxy at the unix socket ``proxy`` (None: no network)."""
    spec = {
        "workdir": workdir,
        "tmp": tmp,
        "hide": hide,
        # The Python the run uses, should it be in a hidden folder.
        "keep": sorted({sys.prefix, sys.base_prefix}),
        "proxy": proxy,
        "limits": {"timeout_s": TIMEOUT_S, "cpu_s": CPU_S, "memory_gb": MEMORY_GB,
                   "processes": PROCESSES},
    }
    boot = (
        "import json, sys; path, spec = map(json.loads, sys.argv[1:3]); sys.path[:] = path; "
        "from panoengine.train.rl.box import _main; _main(spec, sys.argv[3:])"
    )
    return [sys.executable, "-I", "-c", boot, json.dumps(sys.path), json.dumps(spec), *command]


def environment(env: dict[str, str], *, proxied: bool) -> dict[str, str]:
    """The environment a box starts with: what the reward process gets of the job's, but
    its proxies, then ``env``, the caller's own for this command."""
    passed = {
        name: value
        for name, value in os.environ.items()
        if (name in _PASSED or name.startswith("LC_")) and not name.lower().endswith("_proxy")
    }
    passed.update(env)
    passed["TMPDIR"] = "/tmp"
    if proxied:
        url = f"http://127.0.0.1:{PROXY_PORT}"
        passed |= dict.fromkeys(("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"), url)
    return passed


def hidden(*more: str) -> list[str]:
    """The folders a box shows empty: the job user's home, /run (where the sockets of
    Docker, Slurm's munge and the user's session live, and a pod's secrets), /var/tmp,
    and ``more``."""
    home = os.environ.get("HOME") or os.path.expanduser("~")
    return [home, "/run", "/var/tmp", *more]


def probe(hide: list[str]) -> bool:
    """Make one box, with the folders ``hide`` empty. Returns whether it has a /proc of
    its own: a container that hides
    parts of its /proc (as Docker does by default) only lets it keep the machine's, where
    it sees the job's processes, but not their environment or memory. Raises BoxError,
    saying what the machine's admin must allow, when no box can be made here."""
    release = os.uname().release
    if tuple(map(int, re.findall(r"\d+", release)[:2])) < (5, 14):
        raise BoxError(_cannot(f"Linux {release} is older than 5.14, which the box needs"))
    with tempfile.TemporaryDirectory(prefix="pf-box-probe-") as root:
        work, tmp = folders(Path(root))
        command = command_line(
            ["cat", "/proc/1/comm"], workdir=str(work), tmp=str(tmp), hide=hide, proxy=None
        )
        try:
            done = subprocess.run(
                command, env=environment({}, proxied=False), stdin=subprocess.DEVNULL,
                capture_output=True, timeout=60, check=False,
            )
        except subprocess.TimeoutExpired:
            raise BoxError(_cannot("it did not start within 60 s")) from None
    if done.returncode:
        said = done.stderr.decode(errors="replace").strip().splitlines() or [
            f"exit code {done.returncode}"
        ]
        raise BoxError(_cannot(said[-1]))
    return done.stdout.strip() == _INIT_NAME


def folders(root: Path) -> tuple[Path, Path]:
    """Make an episode's work folder and /tmp in ``root``, for its boxes to write to."""
    work, tmp = root / "work", root / "tmp"
    for path in (work, tmp):
        path.mkdir(parents=True)
        if os.getuid() == 0:  # the commands run as nobody (see _main)
            os.chown(path, _NOBODY, _NOBODY)
    return work, tmp


def _cannot(said: str) -> str:
    """The message of a run that wants a box where none can be made."""
    settings = {
        "user.max_user_namespaces": "0",
        "kernel.unprivileged_userns_clone": "0",
        "kernel.apparmor_restrict_unprivileged_userns": "1",
    }
    blocking = []
    for name, value in settings.items():
        try:
            if Path("/proc/sys", *name.split(".")).read_text().strip() == value:
                blocking.append(f"{name} is {value}")
        except OSError:
            pass  # this kernel has no such setting
    because = f" ({', '.join(blocking)})" if blocking else ""
    return (
        "The commands of an agent run go into a box made with Linux user namespaces, and "
        f"this machine does not allow them{because}. Ask its admin to allow unprivileged user "
        "namespaces (user.max_user_namespaces above 0; on Ubuntu 23.10 and newer "
        "kernel.apparmor_restrict_unprivileged_userns=0; in a container, CAP_SYS_ADMIN or a "
        "seccomp profile that allows them), or run the commands without a box: set "
        f"sandbox.mode=none in the run's overrides. The box said: {said}"
    )


# --------------------------------------------------------------------------- #
# Inside: the box's first two processes.
# --------------------------------------------------------------------------- #


def _main(spec: dict, command: list[str]) -> None:
    """The box's first process, outside its pid namespace: makes the namespaces, starts
    the box's init in them and ends as it does."""
    libc = ctypes.CDLL(None, use_errno=True)
    try:
        uid, gid = os.getuid(), os.getgid()
        # Root ignores the kernel's process limit and owns every root file, so a root
        # job's commands run as nobody (_start). Only a process left outside may map
        # nobody into the box: a helper, which waits for the namespaces.
        helper = _map_nobody(os.pipe()) if uid == 0 else None
        flags = (_CLONE_NEWUSER | _CLONE_NEWNS | _CLONE_NEWPID | _CLONE_NEWNET
                 | _CLONE_NEWIPC | _CLONE_NEWUTS)
        _check(libc.unshare(flags), "unshare")
        if helper is not None:
            pid, done = helper
            os.write(done, b"go")
            if os.waitpid(pid, 0)[1]:
                raise OSError(0, "the map of nobody could not be written")
        else:
            for name, text in (("uid_map", f"{uid} {uid} 1"), ("setgroups", "deny"),
                               ("gid_map", f"{gid} {gid} 1")):
                Path(f"/proc/self/{name}").write_text(text)
        libc.prctl(_PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)  # end with the rollout worker
        init = os.fork()  # the first process of the new pid namespace
    except OSError as error:
        _fail(error)
    if init == 0:
        _init(libc, spec, command)
    _, status = os.waitpid(init, 0)
    os._exit(_exit_code(status))


def _map_nobody(pipe: tuple[int, int]) -> tuple[int, int]:
    """Start the helper that maps root and nobody into this process's user namespace,
    once it has one: root (0) stays root there, nobody is _INSIDE. Returns its pid and
    the end of ``pipe`` that tells it to go."""
    wait, done = pipe
    pid = os.fork()
    if pid:
        os.close(wait)
        return pid, done
    try:
        if os.read(wait, 2) != b"go":
            os._exit(1)  # the namespaces could not be made
        for name in ("uid_map", "gid_map"):
            Path(f"/proc/{os.getppid()}/{name}").write_text(f"0 0 1\n{_INSIDE} {_NOBODY} 1")
    except OSError:
        os._exit(1)
    os._exit(0)


def _init(libc: ctypes.CDLL, spec: dict, command: list[str]):
    """Process 1 of the box: makes its file system, starts the command, keeps its limits
    and carries the proxy's connections. When it ends, the kernel kills all in the box."""
    try:
        libc.prctl(_PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)
        libc.prctl(_PR_SET_NAME, _INIT_NAME, 0, 0, 0)
        # Its files (the proxy's socket) are not for the processes in the box.
        libc.prctl(_PR_SET_DUMPABLE, 0, 0, 0, 0)
        # What the box needs from outside, opened before the mounts hide it (and in the
        # box's mount namespace, which a bind mount takes its source from).
        wanted = [spec["workdir"], spec["tmp"], *spec["keep"], *(f"/dev/{d}" for d in _DEVICES)]
        kept = {path: os.open(path, os.O_PATH) for path in wanted if os.path.exists(path)}
        proxy = os.open(spec["proxy"], os.O_PATH) if spec["proxy"] else None
        _mounts(libc, spec, kept)
        with socket.socket() as sock:  # SIOCSIFFLAGS lo: IFF_UP | IFF_LOOPBACK | IFF_RUNNING
            fcntl.ioctl(sock, 0x8914, struct.pack("16sH", b"lo", 0x1 | 0x8 | 0x40))
        listener = socket.create_server(("127.0.0.1", PROXY_PORT)) if proxy is not None else None
        for fd in kept.values():
            os.close(fd)
        # A process that ends wakes _watch at once.
        ended, ending = socket.socketpair()
        ending.setblocking(False)
        signal.set_wakeup_fd(ending.fileno())
        signal.signal(signal.SIGCHLD, lambda *_: None)
    except OSError as error:
        _fail(error)
    command_pid = os.fork()
    if command_pid == 0:
        _start(libc, command, spec)
    os._exit(_watch(command_pid, spec["limits"], ended, listener, proxy))


def _mounts(libc: ctypes.CDLL, spec: dict, kept: dict) -> None:
    _mount(libc, None, "/", None, _MS_REC | _MS_PRIVATE)
    # Real paths: a home folder can be a link, to where the Python install is too.
    hidden = [os.path.realpath(p) for p in spec["hide"] if os.path.isdir(p)]
    for path in hidden:
        if path != "/" and os.path.isdir(path):  # else in a folder hidden already
            _mount(libc, "tmpfs", path, "tmpfs", _MS_NOSUID | _MS_NODEV, "size=1m,mode=755")
    _mount(libc, "tmpfs", "/dev", "tmpfs", _MS_NOSUID | _MS_NOEXEC, "size=1m,mode=755")
    for name in _DEVICES:
        if f"/dev/{name}" in kept:
            Path(f"/dev/{name}").touch()
            _bind(libc, kept[f"/dev/{name}"], f"/dev/{name}")
    for name, target in (("fd", "/proc/self/fd"), ("stdin", "/proc/self/fd/0"),
                         ("stdout", "/proc/self/fd/1"), ("stderr", "/proc/self/fd/2")):
        os.symlink(target, f"/dev/{name}")
    os.mkdir("/dev/shm")
    _mount(libc, "tmpfs", "/dev/shm", "tmpfs", _MS_NOSUID | _MS_NODEV, "size=64m")
    _bind(libc, kept[spec["tmp"]], "/tmp")
    # The work folder, a mount of its own to be writable, and the Python install if hidden.
    keep = [p for p in spec["keep"]
            if any(os.path.commonpath([os.path.realpath(p), h]) == h for h in hidden if h != "/")]
    for path in (spec["workdir"], *keep):
        if path in kept:
            os.makedirs(path, exist_ok=True)
            _bind(libc, kept[path], path)
    _read_only(libc, "/", _AT_RECURSIVE, _MOUNT_ATTR_RDONLY, 0)
    for path in (spec["workdir"], "/tmp", "/dev/shm"):
        _read_only(libc, path, 0, 0, _MOUNT_ATTR_RDONLY)
    try:
        _mount(libc, "proc", "/proc", "proc", _MS_NOSUID | _MS_NODEV | _MS_NOEXEC)
    except PermissionError:
        pass  # a container hides parts of /proc: the box keeps the machine's (see probe)


def _start(libc: ctypes.CDLL, command: list[str], spec: dict) -> None:
    """Become the command, with the box's limits for each of its processes."""
    try:
        limits = spec["limits"]
        data = int((limits["memory_gb"] + _RESERVED_GB) * 2**30)  # what it may reserve
        # A few more for the box's own processes: _broken stops the box at the limit.
        for kind, value in ((resource.RLIMIT_NPROC, limits["processes"] + 8),
                            (resource.RLIMIT_CPU, limits["cpu_s"]),
                            (resource.RLIMIT_DATA, data)):
            hard = resource.getrlimit(kind)[1]
            if hard == resource.RLIM_INFINITY or value < hard:
                resource.setrlimit(kind, (value, value))
        if os.getuid() == 0:  # a root job's: as nobody, with no rights left
            os.setgroups([])
            os.setresgid(_INSIDE, _INSIDE, _INSIDE)
            os.setresuid(_INSIDE, _INSIDE, _INSIDE)
        # No set-user-ID program gains rights, not even one of root's.
        libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)
        os.chdir(spec["workdir"])
        os.execvp(command[0], command)
    except OSError as error:  # the work folder, or the program
        print(f"{error.filename or command[0]}: {error.strerror}", file=sys.stderr, flush=True)
    os._exit(127)


def _watch(command_pid: int, limits: dict, ended: socket.socket,
           listener: socket.socket | None, proxy: int | None):
    """Reap what ends (this is the box's init), carry the proxy's connections, and stop
    the box when a limit is broken. Returns the exit code the box ends with."""
    me = int(os.readlink("/proc/self"))  # 1, unless the box keeps the machine's /proc
    deadline = time.monotonic() + limits["timeout_s"]
    with selectors.DefaultSelector() as selector:
        selector.register(ended, selectors.EVENT_READ)
        if listener is not None:
            selector.register(listener, selectors.EVENT_READ)
        while True:
            while True:
                pid, status = os.waitpid(-1, os.WNOHANG)
                if pid == command_pid:
                    return _exit_code(status)
                if pid == 0:
                    break
            reason = _broken(me, deadline, limits)
            if reason is not None:
                os.kill(-1, signal.SIGKILL)  # every process in the box but this one
                print(f"the box stopped the command: {reason}", file=sys.stderr, flush=True)
                return STOPPED
            for key, _ in selector.select(_TICK_S):
                if key.fileobj is ended:
                    ended.recv(4096)
                    continue
                conn, _ = listener.accept()
                threading.Thread(target=_carry, args=(conn, proxy), daemon=True).start()


def _broken(me: int, deadline: float, limits: dict) -> str | None:
    """The limit the box breaks right now, in words."""
    if time.monotonic() > deadline:
        return f"it ran for more than {limits['timeout_s']:g} s"
    tree = _tree(me)
    if len(tree) > limits["processes"]:  # the kernel holds them a few above (_start)
        return f"it started more than {limits['processes']} processes"
    if sum(map(_memory, tree)) > limits["memory_gb"] * 2**30:
        return f"it used more than {limits['memory_gb']:g} GB of memory"
    return None


def _carry(conn: socket.socket, proxy: int) -> None:
    """One connection to the proxy in the box, carried to the proxy outside."""
    with conn, socket.socket(socket.AF_UNIX) as out:
        try:
            out.connect(f"/proc/self/fd/{proxy}")
        except OSError:
            return
        back = threading.Thread(target=_copy, args=(out, conn), daemon=True)
        back.start()
        _copy(conn, out)
        back.join()


def _copy(source: socket.socket, sink: socket.socket) -> None:
    try:
        while data := source.recv(1 << 16):
            sink.sendall(data)
        sink.shutdown(socket.SHUT_WR)
    except OSError:
        pass  # the other side is gone


def _exit_code(status: int) -> int:
    code = os.waitstatus_to_exitcode(status)
    return code if code >= 0 else 128 - code


def _mount(libc: ctypes.CDLL, source: Any, target: str, kind: Any, flags: int,
           data: str | None = None) -> None:
    def raw(text: Any) -> bytes | None:
        return text.encode() if isinstance(text, str) else text

    _check(libc.mount(raw(source), target.encode(), raw(kind), flags, raw(data)),
           f"mount {target}")


def _bind(libc: ctypes.CDLL, fd: int, target: str) -> None:
    # Recursive: the kernel refuses to bind alone a folder with locked mounts in it, such
    # as the files a GPU container's runtime mounts into /usr.
    _mount(libc, f"/proc/self/fd/{fd}", target, None, _MS_BIND | _MS_REC)


def _read_only(libc: ctypes.CDLL, path: str, flags: int, set_: int, clear: int) -> None:
    """mount_setattr: set or clear the read-only flag of a mount (and those below it)."""
    attr = struct.pack("QQQQ", set_, clear, 0, 0)
    _check(libc.syscall(_SYS_MOUNT_SETATTR, -100, path.encode(), flags, attr, len(attr)),
           f"mount_setattr {path}")


def _check(result: int, what: str) -> None:
    if result != 0:
        number = ctypes.get_errno()
        raise OSError(number, f"{what}: {os.strerror(number)}")


def _fail(error: OSError) -> None:
    what = error.strerror or str(error)
    if error.filename:
        what += f": {error.filename}"
    print(f"the box could not be made: {what}", file=sys.stderr, flush=True)
    os._exit(BOX_FAILED)
