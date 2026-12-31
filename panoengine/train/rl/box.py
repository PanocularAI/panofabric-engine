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
#   - a /proc of its own, read only, and a /dev with only null, zero, full, random and
#     urandom; no user namespaces of its own;
#   - no network: only hosts on an allow list, through a proxy outside the box;
#   - an environment from an allow list, set only once the box is made;
#   - limits on wall time, CPU time, memory, processes and the free space of the work
#     folder's drive. When one is broken, or the command ends, every process in the box is
#     killed. Memory that no process's own pages show (memfd_create, SysV shared memory)
#     can't be made in a box at all; what its TCP and UDP sockets hold counts, and the
#     files a process may open bound what its unix sockets and pipes hold. Short of
#     memory, the kernel ends the box's processes first;
#   - its share of what the job's processes count against together: the processes its
#     cgroup may start, and its user's file watches and namespaces.
#
#   command_line(command, ...)   what runs ``command`` in a box
#   environment(env, ...)        the environment of the command
#   limits(episodes)             the limits of one box
#   probe(hide)                  makes one box; says what the admin must allow when it can't
#
# The box's first processes run this module, so it imports the standard library only.

from __future__ import annotations

import contextlib
import ctypes
import errno
import fcntl
import functools
import itertools
import json
import logging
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
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from panoengine.train.rl.reward_process import _PASSED, _memory, _tree

#: Seconds one command may run.
TIMEOUT_S = 600.0
#: Seconds of CPU time one process of a command may use.
CPU_S = 600
#: Memory all processes of one command may use together.
MEMORY_GB = 8.0
#: Files one process of a command may have open. The memory the kernel holds for its
#: unix sockets and pipes counts against no process; this bounds it (about 0.5 GB). What
#: its TCP and UDP sockets hold counts against the box's memory (_queued).
OPEN_FILES = 4096
#: Processes and threads one command may have at a time, at most (see limits).
PROCESSES = 1024
#: Processes a command needs at least, or its box is of no use: a shell, the program it
#: runs and a few helpers or threads (the kernel counts a thread as a process). A run
#: whose boxes get a smaller share of what the job may start fails at start; should the
#: share shrink later, fewer boxes run at once (limits).
MIN_PROCESSES = 32
#: Connections to the proxy one box may hold at once, at most (see limits). Its init
#: carries each with two threads, and closes the ones above.
CONNECTIONS = 32
#: The box stops a command when the drive of its work folder has less free space than
#: the smaller of these two: a share of the drive, and a size.
DISK_FREE_SHARE, DISK_FREE_GB = 0.05, 10.0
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
#: The box's own processes, which its kernel process limit leaves room for.
_OWN = 8
_DEVICES = ("null", "zero", "full", "random", "urandom")
_CGROUP = Path("/sys/fs/cgroup")
#: What a command's own environment may not set: what makes a program load code before
#: its own or at its start. The loader's LD_* (LD_PRELOAD, LD_AUDIT, LD_LIBRARY_PATH),
#: glibc's GCONV_PATH, the files and functions sh and bash read at start, and the
#: startup files, paths and options of Python, Perl, Ruby, Node and Java.
_LOADING = re.compile(
    r"(LD_|BASH_FUNC_)|(GCONV_PATH|BASH_ENV|ENV|PYTHON(STARTUP|PATH|HOME|USERBASE|BREAKPOINT)"
    r"|PERL5?LIB|PERL5OPT|RUBY(LIB|OPT)|NODE_(OPTIONS|PATH)|_?JAVA(_TOOL)?_OPTIONS)$"
)
#: The system calls a box refuses, by machine: its seccomp audit architecture, the calls
#: that make memory no process's own pages show (memfd_create, memfd_secret, SysV shared
#: memory and message queues), and those that make file watches, which it refuses when it
#: can't lower its user's limits for them (see _lower).
_SYSCALLS = {
    "x86_64": (0xC000003E, (319, 447, 29, 68), (253, 294, 300)),
    "aarch64": (0xC00000B7, (279, 447, 194, 186), (26, 262)),
}
_warned: set[str] = set()

_CLONE_NEWUSER, _CLONE_NEWNS, _CLONE_NEWPID = 0x10000000, 0x00020000, 0x20000000
_CLONE_NEWNET, _CLONE_NEWIPC, _CLONE_NEWUTS = 0x40000000, 0x08000000, 0x04000000
_MS_NOSUID, _MS_NODEV, _MS_NOEXEC = 0x2, 0x4, 0x8
_MS_BIND, _MS_REC, _MS_PRIVATE = 0x1000, 0x4000, 0x40000
_PR_SET_PDEATHSIG, _PR_SET_DUMPABLE, _PR_SET_NAME, _PR_SET_NO_NEW_PRIVS = 1, 4, 15, 38
_PR_SET_SECCOMP, _SECCOMP_MODE_FILTER = 22, 2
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
    """Hosts the commands may reach over HTTPS, e.g. ``["pypi.org", "*.pythonhosted.org"]``:
    on port 443 unless one names another (``example.org:8443``), and only at public
    addresses. They get there through a proxy, so only programs that use HTTPS_PROXY can,
    such as curl, pip, uv, git and Python's urllib, requests and httpx. Empty: no network."""


class BoxError(RuntimeError):
    """No box can be made on this machine; the message says why and what to do."""


def command_line(
    command: list[str], *, workdir: str, tmp: str, hide: list[str], proxy: str | None,
    env: dict[str, str], limits: dict,
) -> tuple[list[str], dict[str, str]]:
    """What runs ``command`` in a box, and the environment to start it with: in
    ``workdir``, with ``tmp`` as its /tmp, the folders ``hide`` empty, the proxy at the
    unix socket ``proxy`` (None: no network), the environment ``env`` (environment()) and
    the ``limits`` of limits()."""
    spec = {
        "path": sys.path,
        "workdir": workdir,
        "tmp": tmp,
        "hide": hide,
        # The Python the run uses, should it be in a hidden folder.
        "keep": sorted({sys.prefix, sys.base_prefix}),
        "proxy": proxy,
        "env": env,
        "limits": limits,
    }
    boot = (
        "import json, os, sys; spec = json.loads(os.environ.pop('PF_BOX')); "
        "sys.path[:] = spec['path']; "
        "from panoengine.train.rl.box import _main; _main(spec, sys.argv[1:])"
    )
    # The box's first processes run outside it: nothing a command chose may reach them,
    # only the job's own loader path, which its Python may need. The command's
    # environment travels in the spec, which only the job's user can read.
    start = {"PF_BOX": json.dumps(spec)}
    if "LD_LIBRARY_PATH" in os.environ:
        start["LD_LIBRARY_PATH"] = os.environ["LD_LIBRARY_PATH"]
    return [sys.executable, "-I", "-c", boot, *command], start


def environment(env: dict[str, str], *, proxied: bool) -> dict[str, str]:
    """The environment of a command in a box: what the reward process gets of the job's,
    but its proxies, then ``env``, the caller's own for this command, without what makes
    a program load code (_LOADING)."""
    passed = {
        name: value
        for name, value in os.environ.items()
        if (name in _PASSED or name.startswith("LC_")) and not name.lower().endswith("_proxy")
    }
    dropped = sorted({name for name in env if _LOADING.match(name)} - _warned)
    if dropped:
        _warned.update(dropped)
        logging.getLogger(__name__).warning(
            "the box drops %s from the environment of commands: it makes programs load code",
            ", ".join(dropped),
        )
    passed.update((name, value) for name, value in env.items() if not _LOADING.match(name))
    passed["TMPDIR"] = "/tmp"
    if proxied:
        url = f"http://127.0.0.1:{PROXY_PORT}"
        passed |= dict.fromkeys(("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"), url)
    return passed


def limits(episodes: int) -> dict:
    """The limits of one box of a run with ``episodes`` in flight at once. Of what the
    job's processes count against together, the boxes get half, split between the boxes
    that run at once ("boxes"): one per episode, or fewer when one per episode would give
    a box less than MIN_PROCESSES (0: not even one box gets that many). The other half
    stays for the trainer. A box gets no more than PROCESSES processes and CONNECTIONS
    connections to its proxy, and one connection per 8 processes of its share."""
    left, user = _job()
    boxes = max(episodes, 1)
    processes, connections = PROCESSES, CONNECTIONS
    if left is not None:
        least = next(part for part in itertools.count(1) if _share(part)[0] >= MIN_PROCESSES)
        boxes = min(boxes, left // (2 * least))
        processes, connections = _share(left // (2 * max(boxes, 1)))
    parts = 2 * max(boxes, 1)
    return {
        "timeout_s": TIMEOUT_S, "cpu_s": CPU_S, "memory_gb": MEMORY_GB,
        "open_files": OPEN_FILES, "disk_free": [DISK_FREE_SHARE, DISK_FREE_GB],
        "processes": processes, "connections": connections, "boxes": boxes,
        "user": {name: most // parts for name, most in user.items()},
    }


def _share(part: int) -> tuple[int, int]:
    """The processes and proxy connections of a box given ``part`` of what the job may
    start: the box's own processes, and its proxy's two threads a connection, count too."""
    share = part - _OWN
    connections = max(1, min(CONNECTIONS, share // 8))
    return max(1, min(PROCESSES, share - 2 * connections)), connections


@functools.cache
def _job() -> tuple[int | None, dict[str, int]]:
    """Read at the job's first box: the processes it may still start (None: no limit),
    and its user's limits of file watches and namespaces, which its boxes count against."""
    user = {path.name: int(most) for path in Path("/proc/sys/user").glob("max_*")
            if (most := _read(str(path))).isdigit()}
    return _pids_left(), user


def _pids_left() -> int | None:
    """The processes the job may still start: the least room a level of its cgroup has
    (pids.max less pids.current), else its user's process limit less the threads it runs,
    else None."""
    left = None
    for line in _read("/proc/self/cgroup").splitlines():
        _, kinds, path = line.split(":", 2)
        if kinds and "pids" not in kinds.split(","):
            continue
        root = _CGROUP if not kinds else _CGROUP / "pids"
        own = Path(path.lstrip("/"))
        for level in (own, *own.parents):
            most, now = _read(f"{root / level}/pids.max"), _read(f"{root / level}/pids.current")
            if most.isdigit() and now.isdigit():
                room = int(most) - int(now)
                left = room if left is None else min(left, room)
    if left is None and os.getuid() != 0:  # the kernel ignores root's
        soft = resource.getrlimit(resource.RLIMIT_NPROC)[0]
        left = None if soft == resource.RLIM_INFINITY else soft - _threads(os.getuid())
    return left


def _threads(uid: int) -> int:
    """The threads the user ``uid`` runs on this machine: what its process limit counts."""
    count = 0
    for status in Path("/proc").glob("[0-9]*/status"):
        text = _read(str(status))
        if re.search(rf"^Uid:\s+{uid}\s", text, re.MULTILINE):
            count += int(re.search(r"^Threads:\s+(\d+)", text, re.MULTILINE)[1])
    return count


def hidden(*more: str) -> list[str]:
    """The folders a box shows empty: the job user's home, /run (where the sockets of
    Docker, Slurm's munge and the user's session live, and a pod's secrets), /var/tmp,
    and ``more``."""
    home = os.environ.get("HOME") or os.path.expanduser("~")
    return [home, "/run", "/var/tmp", *more]


def probe(hide: list[str]) -> bool:
    """Make one box, with the folders ``hide`` empty. Returns whether it has a /proc of
    its own: a container that hides parts of its /proc (as Docker does by default) only
    lets it keep the machine's, where it sees the command lines of all the container's
    processes, but not their environment or memory. Raises BoxError, saying what the
    machine's admin must allow, when no box can be made here."""
    release, machine = os.uname().release, os.uname().machine
    if tuple(map(int, re.findall(r"\d+", release)[:2])) < (5, 14):
        raise BoxError(_cannot(f"Linux {release} is older than 5.14, which the box needs"))
    if machine not in _SYSCALLS:
        raise BoxError(
            f"The box of an agent run's commands knows the system calls of x86_64 and aarch64 "
            f"machines only, and this one is {machine}. Run the commands without a box: set "
            "sandbox.mode=none in the run's overrides."
        )
    with tempfile.TemporaryDirectory(prefix="pf-box-probe-") as root:
        work, tmp = folders(Path(root))
        command, start = command_line(
            ["cat", "/proc/1/comm"], workdir=str(work), tmp=str(tmp), hide=hide, proxy=None,
            env=environment({}, proxied=False), limits=limits(1),
        )
        try:
            done = subprocess.run(
                command, env=start, stdin=subprocess.DEVNULL, capture_output=True, timeout=60,
                check=False,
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
    """The message of a run that wants a box where none can be made: what blocks it, as
    far as this process can tell from what the box ``said``, and what to change."""
    status = _read("/proc/self/status")
    caps = re.search(r"^CapEff:\s+([0-9a-f]+)", status, re.MULTILINE)
    admin = caps is not None and int(caps[1], 16) >> 21 & 1  # CAP_SYS_ADMIN
    blocks = []
    for name, value, fix, everyone in (
        ("user.max_user_namespaces", "0", "set it above 0", True),
        # These two only hold back a process without CAP_SYS_ADMIN.
        ("kernel.unprivileged_userns_clone", "0", "set it to 1", False),
        ("kernel.apparmor_restrict_unprivileged_userns", "1",
         "set it to 0, or give the job's Python an AppArmor profile that allows user namespaces",
         False),
    ):
        if (everyone or not admin) and _read(f"/proc/sys/{name.replace('.', '/')}") == value:
            blocks.append(f"the setting {name} is {value}: {fix}")
    profile = _read("/proc/self/attr/apparmor/current")
    if "Permission denied" in said and profile and not profile.startswith("unconfined"):
        blocks.append(
            f"the AppArmor profile {profile} of this process forbids mounts (Docker's default "
            "does): run the container with --security-opt apparmor=unconfined, or under a "
            "profile that allows mount"
        )
    if "unshare: Operation not permitted" in said and "Seccomp:\t2" in status:
        blocks.append(
            "a seccomp filter refuses to make namespaces: run the container with a seccomp "
            "profile that allows unshare and mount (Docker's default does, with "
            "--cap-add SYS_ADMIN)"
        )
    what = "; ".join(blocks) or (
        "ask its admin to allow unprivileged user namespaces (user.max_user_namespaces above "
        "0; on Ubuntu 23.10 and newer kernel.apparmor_restrict_unprivileged_userns=0; in a "
        "container, CAP_SYS_ADMIN, a seccomp profile that allows unshare and mount, and an "
        "AppArmor profile that allows mount)"
    )
    return (
        "The commands of an agent run go into a box made with Linux user namespaces, and "
        f"this machine does not allow them: {what}. Or run the commands without a box: set "
        f"sandbox.mode=none in the run's overrides. The box said: {said}"
    )


def _read(path: str) -> str:
    """The text of a /proc file, stripped; empty when it can't be read."""
    try:
        return Path(path).read_text().strip()
    except OSError:
        return ""


# --------------------------------------------------------------------------- #
# Inside: the box's first two processes.
# --------------------------------------------------------------------------- #


def _main(spec: dict, command: list[str]) -> None:
    """The box's first process, outside its pid namespace: makes the namespaces, starts
    the box's init in them and ends as it does."""
    libc = ctypes.CDLL(None, use_errno=True)
    # Should the machine run short of memory, the kernel ends the box's processes first.
    # They inherit it, and can't lower it: their /proc is read only (_init).
    with contextlib.suppress(OSError):
        Path("/proc/self/oom_score_adj").write_text("1000")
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
        os.close(done)  # so that it reads the end when the namespaces could not be made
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
        arch, memory, watches = _SYSCALLS[os.uname().machine]  # probe() checks the machine
        refused = memory if _lower(spec["limits"]["user"]) else memory + watches
        # Its own /proc too (the machine's is read only already): no command can lower its
        # OOM score there, or map users into a namespace of its own.
        _read_only(libc, "/proc", 0, _MOUNT_ATTR_RDONLY, 0)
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
        _start(libc, command, spec, arch, refused)
    os._exit(_watch(command_pid, spec, ended, listener, proxy))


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


def _lower(user: dict[str, int]) -> bool:
    """Lower the limits of the box's user namespace (/proc/sys/user: file watches and
    namespaces) to ``user``: what the box holds of them counts against the job's user
    too. No user namespace at all: in one, a command could mount a /proc it may write to.
    Returns whether it could: not under the machine's /proc, which is read only."""
    try:
        for name, value in (user | {"max_user_namespaces": 0}).items():
            Path("/proc/sys/user", name).write_text(str(value))
    except OSError:
        return False
    return True


def _start(libc: ctypes.CDLL, command: list[str], spec: dict, arch: int,
           refused: tuple[int, ...]) -> None:
    """Become the command, with the box's limits for each of its processes, the system
    calls ``refused`` (of the seccomp architecture ``arch``), and its environment."""
    try:
        limits = spec["limits"]
        # A few more for the box's own processes: _broken stops the box at the limit.
        for kind, value in ((resource.RLIMIT_NPROC, limits["processes"] + _OWN),
                            (resource.RLIMIT_CPU, limits["cpu_s"]),
                            (resource.RLIMIT_DATA, int(limits["memory_gb"] * 2**30)),
                            (resource.RLIMIT_NOFILE, limits["open_files"])):
            hard = resource.getrlimit(kind)[1]
            if hard == resource.RLIM_INFINITY or value < hard:
                resource.setrlimit(kind, (value, value))
        if os.getuid() == 0:  # a root job's: as nobody, with no rights left
            os.setgroups([])
            os.setresgid(_INSIDE, _INSIDE, _INSIDE)
            os.setresuid(_INSIDE, _INSIDE, _INSIDE)
        # No set-user-ID program gains rights, not even one of root's.
        libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)
        _refuse(libc, arch, refused)
    except OSError as error:
        _fail(error)
    try:
        os.chdir(spec["workdir"])
        os.execvpe(command[0], command, spec["env"])
    except OSError as error:  # the work folder, or the program
        print(f"{error.filename or command[0]}: {error.strerror}", file=sys.stderr, flush=True)
    os._exit(127)


def _refuse(libc: ctypes.CDLL, arch: int, calls: tuple[int, ...]) -> None:
    """A seccomp filter: the system ``calls`` fail with ENOSYS, which programs read as an
    old kernel and fall back from; so does every call of another architecture than
    ``arch`` (a 64-bit process can make 32-bit ones) and of x32."""
    load, equal, above, give = 0x20, 0x15, 0x35, 0x06  # BPF_LD|W|ABS, JEQ, JGE, RET
    deny, allow, n = 0x00050000 | errno.ENOSYS, 0x7FFF0000, len(calls)
    program = [(load, 0, 0, 4), (equal, 1, 0, arch), (give, 0, 0, deny), (load, 0, 0, 0),
               (above, n + 1, 0, 0x40000000)]  # x32's calls
    program += [(equal, n - i, 0, call) for i, call in enumerate(calls)]
    program += [(give, 0, 0, allow), (give, 0, 0, deny)]
    code = ctypes.create_string_buffer(b"".join(struct.pack("HBBI", *op) for op in program))
    fprog = ctypes.create_string_buffer(struct.pack("HP", len(program), ctypes.addressof(code)))
    _check(libc.prctl(_PR_SET_SECCOMP, _SECCOMP_MODE_FILTER, fprog, 0, 0), "seccomp")


def _watch(command_pid: int, spec: dict, ended: socket.socket,
           listener: socket.socket | None, proxy: int | None):
    """Reap what ends (this is the box's init), carry the proxy's connections, and stop
    the box when a limit is broken. Returns the exit code the box ends with."""
    me = int(os.readlink("/proc/self"))  # 1, unless the box keeps the machine's /proc
    limits = spec["limits"]
    deadline = time.monotonic() + limits["timeout_s"]
    slots = threading.BoundedSemaphore(limits["connections"])
    look = 0.0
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
            if time.monotonic() >= look:  # once a tick, however often it wakes
                look = time.monotonic() + _TICK_S
                reason = _broken(me, deadline, limits, spec["workdir"])
                if reason is not None:
                    os.kill(-1, signal.SIGKILL)  # every process in the box but this one
                    print(f"the box stopped the command: {reason}", file=sys.stderr, flush=True)
                    return STOPPED
            for key, _ in selector.select(_TICK_S):
                if key.fileobj is ended:
                    ended.recv(4096)
                    continue
                conn, _ = listener.accept()
                if not slots.acquire(blocking=False):
                    conn.close()  # it holds all it may already
                    continue
                try:
                    threading.Thread(
                        target=_carry, args=(conn, proxy, slots), daemon=True
                    ).start()
                except RuntimeError:  # no thread to be had
                    slots.release()
                    conn.close()


def _broken(me: int, deadline: float, limits: dict, workdir: str) -> str | None:
    """The limit the box breaks right now, in words."""
    if time.monotonic() > deadline:
        return f"it ran for more than {limits['timeout_s']:g} s"
    tree = _tree(me)
    # This init is in the tree too. The kernel holds them a few above (_start).
    if len(tree) - 1 > limits["processes"]:
        return f"it started more than {limits['processes']} processes"
    shm = os.statvfs("/dev/shm")  # its files are memory too, mapped or not
    held = (shm.f_blocks - shm.f_bfree) * shm.f_frsize + _queued()
    cap = limits["memory_gb"] * 2**30
    # Resident pages first, which are fast to read: a process's share is no more. The
    # share is slow to read of a big process, so it reads them all at once.
    if held + sum(map(_resident, tree)) > cap:
        with ThreadPoolExecutor(8) as pool:
            if held + sum(pool.map(_memory, tree)) > cap:
                return f"it used more than {limits['memory_gb']:g} GB of memory"
    disk, (share, size_gb) = os.statvfs(workdir), limits["disk_free"]
    floor = min(share * disk.f_blocks * disk.f_frsize, size_gb * 2**30)
    if disk.f_bavail * disk.f_frsize < floor:
        return f"the drive of its work folder has less than {floor / 2**30:.1f} GB free"
    return None


def _queued() -> int:
    """Bytes queued in the box's TCP and UDP sockets (its network namespace's): memory of
    the kernel's, which no process's pages show, and open files do not bound."""
    queued = 0
    for kind in ("tcp", "tcp6", "udp", "udp6"):
        for line in _read(f"/proc/self/net/{kind}").splitlines()[1:]:
            sent, received = line.split()[4].split(":")  # tx_queue:rx_queue, in hex
            queued += int(sent, 16) + int(received, 16)
    return queued


def _resident(pid: int) -> int:
    try:
        return int(Path(f"/proc/{pid}/statm").read_text().split()[1]) * resource.getpagesize()
    except OSError:
        return 0  # it has ended


def _carry(conn: socket.socket, proxy: int, slots: threading.BoundedSemaphore) -> None:
    """One connection to the proxy in the box, carried to the proxy outside."""
    with conn, socket.socket(socket.AF_UNIX) as out:
        try:
            out.connect(f"/proc/self/fd/{proxy}")
            back = threading.Thread(target=_copy, args=(out, conn), daemon=True)
            back.start()
            _copy(conn, out)
            back.join()
        except (OSError, RuntimeError):
            pass  # the proxy outside is gone, or no thread to be had
        finally:
            slots.release()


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
