# Copyright (c) Panocular AI.
"""The eval runner's bookkeeping: pure functions over ``vf-run``'s traces.jsonl.

Standard library only, so the CPU test suite runs it without Verifiers installed. The
runner (``panoengine.eval.__main__``) does the I/O and calls ``vf-run``.

One traces.jsonl line is one Verifiers *episode*. With ``-r R`` a task's R tries are R
episodes sharing ``task.key``/``task.hash`` and nothing records which try is which, so
the runner numbers them itself. ``task.hash`` covers the whole task data, its index in
the taskset included: it pins the exact taskset, order and Verifiers version, which is
why the plan is fixed on the first start and every later trace is checked against it.
It does not cover the reward, harness or tool code, so the plan also records a digest
of the taskset's code.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from urllib.parse import urlsplit

CAPTURE_HEADER = ("X-PanoFabric-Capture", "off")
# The engine image's venv. Installing an overlay writes into the resolved `models`
# package, which must only ever be a throwaway container's.
IMAGE_VENV = Path("/opt/panoengine/.venv")
# Verifiers' Trace.is_truncated stop conditions (framework limits).
LIMIT_STOPS = frozenset({
    "max_turns", "max_input_tokens", "max_output_tokens", "max_total_tokens",
    "max_turn_tokens", "compaction_failed",
})
ERROR_CHARS = 300
# Upstream read timeout without --timeout-s: unbounded in Verifiers by default.
READ_TIMEOUT_S = 600.0
PLAN_CONFIG = ("model", "base_url", "max_tokens", "temperature", "timeout_s")


class Refusal(Exception):
    """A reason not to start, or not to go on: printed as is, exit status 2."""


# ------------------------------------------------------------------ checks

def check_key_env(name: str, environ: Mapping[str, str]) -> None:
    """The key's env var must be set, and named so harness subprocesses never see it."""
    if "API_KEY" not in name.upper():
        raise Refusal(
            f"--api-key-env {name!r} must contain API_KEY: the subprocess runtime strips "
            "only such names from the environment it hands harness programs"
        )
    if not environ.get(name):
        raise Refusal(
            f"${name} is unset or empty; set it to the endpoint's key "
            "(Verifiers would otherwise send 'Bearer EMPTY')"
        )


def check_base_url(url: str) -> None:
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise Refusal(f"--base-url {url!r} is not an http(s) URL")
    if parts.username is not None or parts.password is not None:
        raise Refusal("--base-url must not carry credentials; the key goes in --api-key-env")
    if parts.query or parts.fragment or url.rstrip().endswith(("?", "#")):
        raise Refusal("--base-url must not carry a query string or fragment")


def _tree(root: Path) -> dict[str, bytes]:
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in root.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
    }


def _packages(overlay: Path) -> list[Path]:
    src = overlay / "models"
    pkgs = sorted(
        p for p in (src.iterdir() if src.is_dir() else ())
        if p.is_dir() and p.name != "__pycache__"
    )
    if not pkgs:
        raise Refusal(f"--overlay {overlay} holds no models/<pkg>/ directory")
    return pkgs


def code_digest(files: Mapping[str, bytes]) -> str:
    """sha256 hex over the sorted file names and the sha256 of each file's bytes."""
    h = hashlib.sha256()
    for name in sorted(files):
        h.update(name.encode() + b"\0" + hashlib.sha256(files[name]).digest())
    return h.hexdigest()


def overlay_digest(overlay: Path) -> str:
    """The digest of every file of the overlay's packages, bytecode left out."""
    return code_digest({f"{pkg.name}/{rel}": data for pkg in _packages(overlay)
                        for rel, data in _tree(pkg).items()})


def taskset_root(module_name: str, module_file: Path) -> Path:
    """Where the code of an already-installed taskset lives: ``models/<pkg>/`` for
    ``models.<pkg>.<mod>``, else the top-level package's directory, or the file itself
    for a top-level module."""
    parts = module_name.split(".")
    depth = 2 if parts[0] == "models" and len(parts) > 1 else 1
    root = module_file
    for _ in range(len(parts) - depth + (module_file.name == "__init__.py")):
        root = root.parent
    return root


def taskset_digest(module_name: str, module_file: Path) -> str:
    """The digest of the taskset's whole package tree (see ``taskset_root``), keyed like
    ``overlay_digest`` so an installed one-package overlay digests the same."""
    root = taskset_root(module_name, module_file)
    if root.is_file():
        return code_digest({root.name: root.read_bytes()})
    return code_digest({f"{root.name}/{rel}": data for rel, data in _tree(root).items()})


def install_overlay(overlay: Path, models_dir: Path, allow_install: bool) -> list[Path]:
    """Copy each ``overlay/models/<pkg>/`` into ``models_dir`` (the resolved ``models``
    package). ``PYTHONPATH`` cannot do this: the engine's own ``models`` package shadows
    an overlay's. A package already there with the same files is left alone (a resume in
    the same container); one that differs is refused, never overwritten. Everything is
    checked before anything is copied, and a copy that fails midway is removed again.
    Returns the package directories it created, for the caller to remove if a later
    check refuses the start."""
    pkgs = _packages(overlay)
    if not allow_install and not models_dir.resolve().is_relative_to(IMAGE_VENV):
        raise Refusal(
            f"refusing to install the overlay into {models_dir}: it is outside the engine "
            f"image's venv ({IMAGE_VENV}). Run this in a throwaway engine container, or "
            "pass --allow-install for an environment you mean to change"
        )
    fresh = []
    for pkg in pkgs:
        dest = models_dir / pkg.name
        if not dest.exists():
            fresh.append(pkg)
        elif _tree(dest) != _tree(pkg):
            raise Refusal(f"{dest} already exists and differs from {pkg}; not overwriting it")
    created = []
    try:
        for pkg in fresh:
            dest = models_dir / pkg.name
            # Claim it atomically: mkdir fails if another runner made it meanwhile, and
            # only what this call made is ever removed. Recorded before copying, as a
            # failed copy is partial.
            dest.mkdir()
            created.append(dest)
            shutil.copytree(pkg, dest, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    except BaseException:
        for path in created:
            shutil.rmtree(path, ignore_errors=True)
        raise
    return created


# ------------------------------------------------------------------ plan

def make_plan(taskset: str, tasks: list[tuple[str, str]], tries: int, config: dict, *,
              code_digest: str, verifiers_version: str) -> dict:
    """plan.json: ``tasks`` is ``[key, hash]`` per planned task, in index order."""
    keys = Counter(key for key, _ in tasks)
    if dups := [k for k, n in keys.items() if n > 1]:
        raise Refusal(f"the taskset yields {len(dups)} duplicate task key(s); "
                      "the runner selects tasks by key")
    if not tasks:
        raise Refusal("the taskset yields no tasks")
    return {
        "taskset": taskset,
        "tasks": [[key, h] for key, h in tasks],
        "tries": tries,
        "config": {k: config[k] for k in PLAN_CONFIG},
        "code_digest": code_digest,
        "verifiers_version": verifiers_version,
    }


def plan_change(old: dict, new: dict) -> str | None:
    """Why ``new`` cannot continue ``old`` (an existing plan.json), or None."""
    if old.get("taskset") != new["taskset"]:
        return f"taskset changed: {old.get('taskset')!r} -> {new['taskset']!r}"
    if old.get("tries") != new["tries"]:
        return f"--tries changed: {old.get('tries')} -> {new['tries']}"
    old_cfg = old.get("config") or {}
    if changed := [k for k in PLAN_CONFIG if old_cfg.get(k) != new["config"][k]]:
        return "config changed: " + ", ".join(
            f"{k} {old_cfg.get(k)!r} -> {new['config'][k]!r}" for k in changed)
    if old.get("verifiers_version") != new["verifiers_version"]:
        return (f"Verifiers version changed: {old.get('verifiers_version')} -> "
                f"{new['verifiers_version']}")
    if old.get("code_digest") != new["code_digest"]:
        return ("taskset code changed: the overlay's files (or the taskset module) differ "
                "from the first start's, so its rewards may score differently")
    if old.get("tasks") != new["tasks"]:
        before = {tuple(t) for t in old.get("tasks") or []}
        after = {tuple(t) for t in new["tasks"]}
        gone, added = before - after, after - before
        if not gone and not added:
            return "taskset changed: the planned tasks come in another order"
        return (f"planned tasks changed (--tasks or the taskset): {len(gone)} no longer "
                f"planned, {len(added)} new or changed; {len(before)} planned before, "
                f"{len(after)} now")
    return None


# ------------------------------------------------------------------ traces -> rows

def read_episodes(data: bytes) -> tuple[list[dict], int]:
    """The episodes of one traces.jsonl, and how many torn lines were skipped: at most
    the last one, cut off by a kill mid-write (possibly inside a UTF-8 character). Lines
    split on ``\\n`` only: Verifiers writes raw UTF-8, and a reply can hold U+2028,
    U+2029 or U+0085, which ``str.splitlines`` also splits on. Any other unparseable
    line is an error."""
    lines = [line for line in data.split(b"\n") if line.strip()]
    episodes, torn = [], 0
    for i, line in enumerate(lines):
        try:
            episodes.append(json.loads(line.decode("utf-8")))
        except ValueError:  # UnicodeDecodeError, JSONDecodeError
            if i != len(lines) - 1:
                raise ValueError(f"traces.jsonl line {i + 1} is not JSON") from None
            torn = 1
    return episodes, torn


def _truncated(trace: dict) -> bool:
    return trace.get("stop_condition") in LIMIT_STOPS or any(
        call.get("finish_reason") == "length" for call in trace.get("calls") or ())


def _unscored(trace: dict) -> bool:
    """Ok, but with no reward signal: dropped, scoring skipped, or no reward recorded."""
    return (trace.get("dropped") is not None
            or bool((trace.get("info") or {}).get("scoring_skipped"))
            or all(r is None for r in (trace.get("rewards") or {}).values()))


def classify(episode: dict) -> str:
    """``error`` (the episode is not ok, an infrastructure failure, or a trace carries no
    score), ``timeout`` (a deadline expired; Verifiers still scores it, usually 0),
    ``truncated`` (a reply hit its length limit, or the agent a framework limit; scored
    normally), else ``scored``."""
    traces = episode.get("traces") or []
    if not episode.get("ok") or not traces or any(_unscored(t) for t in traces):
        return "error"
    if any(t.get("is_timeout") for t in traces):
        return "timeout"
    if any(_truncated(t) for t in traces):
        return "truncated"
    return "scored"


def _value(reward: dict | None) -> float:
    return 0.0 if reward is None else reward["score"] * reward.get("weight", 1.0)


def _reward(trace: dict) -> float:
    """Verifiers' Trace.reward: the weighted sum of the trace's rewards."""
    return sum(_value(r) for r in (trace.get("rewards") or {}).values() if r is not None)


def _error(episode: dict) -> str:
    """The last error's class and HTTP status. Never its message: a harness exception
    can quote the model's reply, and a provider error the request."""
    traces = episode.get("traces") or ()
    if episode.get("ok") and traces:
        return "Unscored"
    errors = episode.get("errors") or [e for t in traces for e in t.get("errors") or ()]
    if not errors:
        return "NoTrace" if not traces else "NotOk"
    last = errors[-1]
    text = str(last.get("type") or "Error")
    if last.get("status_code"):
        text += f" (HTTP {last['status_code']})"
    return text[:ERROR_CHARS]


def try_row(episode: dict, n: int) -> dict:
    """One tries.jsonl row. ``score`` is the mean over the episode's traces of
    Verifiers' ``Trace.reward``, summed per trace first as Verifiers does; ``scores`` is
    each reward function's weighted value, averaged the same way. ``latency_s`` is the
    time spent in model calls."""
    status = classify(episode)
    traces = episode.get("traces") or []
    scores: dict[str, float] = defaultdict(float)
    for t in traces:
        for name, reward in (t.get("rewards") or {}).items():
            scores[name] += _value(reward) / len(traces)
    spans = [c["time"]["end"] - c["time"]["start"]
             for t in traces for c in t.get("calls") or ()
             if (c.get("time") or {}).get("start") is not None
             and (c.get("time") or {}).get("end") is not None]
    error = status == "error"
    return {
        "task_key": episode["task"]["key"],
        "task_hash": episode["task"]["hash"],
        "try": n,
        "status": status,
        "score": None if error else sum(_reward(t) for t in traces) / len(traces),
        "scores": {} if error else dict(scores),
        "input_tokens": int(episode.get("num_input_tokens") or 0),
        "output_tokens": int(episode.get("num_output_tokens") or 0),
        "latency_s": round(sum(spans), 6) if spans else None,
        "error": _error(episode) if error else None,
    }


def merge(plan: dict, attempts: Iterable[list[dict]]) -> list[dict]:
    """tries.jsonl rows in plan order, from the episodes of each attempt (oldest first).

    A task's tries all come from the latest attempt that ran it: a task short of good
    tries is run again whole, so its older rows are dropped. Tries are numbered 0.. in
    the order that attempt finished them. A trace of an unplanned key, or of a planned
    key with another hash, means the taskset changed under the plan: refused."""
    planned = {key: h for key, h in plan["tasks"]}
    latest: dict[str, list[dict]] = {}
    for episodes in attempts:
        ran: dict[str, list[dict]] = defaultdict(list)
        for ep in episodes:
            key, h = ep["task"]["key"], ep["task"]["hash"]
            if key not in planned:
                raise Refusal(f"taskset changed: a trace has the unplanned task key {key[:16]}")
            if planned[key] != h:
                raise Refusal(f"taskset changed: task {key[:16]} now hashes to {h[:16]}, "
                              f"planned {planned[key][:16]}")
            ran[key].append(ep)
        latest.update(ran)
    return [try_row(ep, n) for key, _ in plan["tasks"]
            for n, ep in enumerate(latest.get(key, ()))]


def done_keys(rows: Iterable[dict], tries: int) -> set[str]:
    """Tasks with ``tries`` tries that did not error. An error (an outage, a key not yet
    live, a try left unscored) is retried on the next start, never kept as a result."""
    good = Counter(r["task_key"] for r in rows if r["status"] != "error")
    return {key for key, n in good.items() if n >= tries}


def progress(plan: dict, rows: list[dict]) -> str:
    done = len(done_keys(rows, plan["tries"]))
    errors = sum(r["status"] == "error" for r in rows)
    return f"{done}/{len(plan['tasks'])} tasks done, {errors} errors"


def exit_status(vf_status: int | str | None, wrote_episodes: bool, complete: bool,
                progressed: bool) -> int:
    """The runner's exit status after a start; ``vf_status`` is None when no attempt ran,
    ``progressed`` is ``made_progress``.

    0 complete; 130 interrupted; 2 vf-run ran but matched none of the planned keys (the
    taskset changed); 3 the attempt failed without writing a single episode (vf-run
    crashed or refused its config), or made no progress (a taskset that never scores, a
    total outage, a task that half-fails every start): an automatic retry would only
    resend the same requests, though a rerun by hand still runs them; 1 some tasks still
    need tries, which a rerun of the same command retries."""
    if complete:
        return 0
    if vf_status == 130:
        return 130
    if vf_status is not None and not wrote_episodes:
        return 2 if vf_status == 0 else 3
    if vf_status is not None and not progressed:
        return 3
    return 1


def good_tries(episodes: Iterable[dict]) -> Counter:
    """Tries that did not error, per task key."""
    return Counter(ep["task"]["key"] for ep in episodes if classify(ep) != "error")


def made_progress(done_before: set[str], done_after: set[str], prior: list[list[dict]],
                  attempt: list[dict]) -> bool:
    """Whether a start finished a task, or gave a pending task more good tries than any
    earlier attempt (``prior``) did. A task short of good tries is run again whole, so its
    good tries never add up across starts: this caps the starts that exit 1 at ``tries``
    per task, where "any good try" would let a task that half-fails every start loop."""
    best = Counter()
    for episodes in prior:
        best |= good_tries(episodes)
    return len(done_after) > len(done_before) or any(
        n > best[key] for key, n in good_tries(attempt).items() if key not in done_before)


def error_classes(rows: Iterable[dict], top: int = 3) -> str:
    """The most common ``error`` values of the error rows, e.g. ``Unscored x4``."""
    counts = Counter(r["error"] for r in rows if r["status"] == "error")
    return ", ".join(f"{err} x{n}" for err, n in counts.most_common(top)) or "none"


# ------------------------------------------------------------------ outputs

def fingerprint(hashes: Iterable[str]) -> str:
    """sha256 hex of the sorted task hashes joined by newlines."""
    return hashlib.sha256("\n".join(sorted(hashes)).encode()).hexdigest()


def header(plan: dict, *, verifiers_version: str, concurrency: int, started_at: str,
           finished_at: str | None, complete: bool) -> dict:
    """eval.json."""
    cfg = plan["config"]
    return {
        "taskset": plan["taskset"],
        "taskset_fingerprint": fingerprint(h for _, h in plan["tasks"]),
        "verifiers_version": verifiers_version,
        "model": cfg["model"],
        "base_url": cfg["base_url"],
        "tasks": len(plan["tasks"]),
        "tries": plan["tries"],
        "config": {"max_tokens": cfg["max_tokens"], "temperature": cfg["temperature"],
                   "timeout_s": cfg["timeout_s"], "concurrency": concurrency},
        "started_at": started_at,
        "finished_at": finished_at,
        "complete": complete,
    }


def _toml(value) -> str:
    # JSON strings, finite numbers and arrays of them are valid TOML.
    return json.dumps(value)


def vf_config(*, out_dir: str, run_dir: str, model: str, base_url: str, key_env: str,
              tries: int, concurrency: int, include: list[str], exclude: list[str],
              max_tokens: int | None = None, temperature: float | None = None,
              timeout_s: float | None = None) -> str:
    """The ``vf-run`` TOML for one attempt (headers must not go through dotted flags,
    which rewrite their hyphens). ``include`` pins the plan and ``exclude`` drops the
    done tasks: never ``-n``/``-s``/``skip``, which apply after ``exclude`` and would
    pull in unplanned tasks. Verifiers' retries stay 0 (a blanket rule retries 4xx too).
    ``timeout_s`` is the deadline per try and caps each upstream read, which is
    otherwise READ_TIMEOUT_S."""
    sampling = {k: v for k, v in (("max_tokens", max_tokens), ("temperature", temperature))
                if v is not None}
    read = READ_TIMEOUT_S if timeout_s is None else timeout_s
    lines = [
        f"output_dir = {_toml(out_dir)}",
        f"model = {_toml(model)}",
        f"num_rollouts = {tries}",
        f"max_concurrent = {concurrency}",
        "", "[run]", f"dir = {_toml(run_dir)}",
        "", "[client]", f"base_url = {_toml(base_url)}", f"api_key_var = {_toml(key_env)}",
        "", "[client.headers]", f"{_toml(CAPTURE_HEADER[0])} = {_toml(CAPTURE_HEADER[1])}",
        "", "[client.timeout]", f"read = {_toml(read)}",
        "", "[env.agent.runtime]", 'type = "subprocess"',
        "", "[env.agent.retries]", "max_retries = 0",
        "", "[env.retries]", "max_retries = 0",
    ]
    if timeout_s is not None:
        lines += ["", "[env.agent.timeout]", f"rollout = {_toml(timeout_s)}"]
    if sampling:
        lines += ["", "[sampling]", *(f"{k} = {_toml(v)}" for k, v in sampling.items())]
    lines += ["", "[select.include]", f"keys = {_toml(include)}",
              "", "[select.exclude]", f"keys = {_toml(exclude)}", ""]
    return "\n".join(lines)


def write_atomic(path: Path, text: str) -> None:
    """Replace ``path`` whole, readable by everyone (the runner may run as root in its
    container, and the user uploads the files)."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        os.fchmod(fd, 0o644)
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


# ------------------------------------------------------------------ task checks

# What each of Verifiers' checks (vf-validate) gives the grader, and why one could not run.
CHECKED = {"gold": "the reference answer", "noop": "an empty answer"}
NOT_CHECKED = {"gold": "no reference answer (the task has no validate())",
               "noop": "no reward to check"}
CHECK_STATUSES = ("ok", "broken", "flaky", "unchecked")


def _outcome(result: dict) -> str:
    reward = result.get("reward")
    # + 0.0: a sum of rewards can be -0.0 one run and 0.0 the next.
    return result["reason"] + ("" if reward is None else f" (reward {reward + 0.0:g})")


def _failure(check: str, result: dict) -> str:
    if result["reason"] == "invalid":
        return ("the reference answer does not pass" if check == "gold"
                else f"an empty answer passes (reward {result['reward']:g})")
    if result["reason"] == "timeout":
        return f"{CHECKED[check]}: the check timed out"
    return f"{CHECKED[check]}: the check raised {result.get('error_type') or 'an error'}"


def check_status(runs: list[dict]) -> tuple[str, str | None]:
    """A task's status from its vf-validate rows (mode ``all``), one per run of the
    checks: ``broken`` when a check passes in no run (the reference answer does not
    pass, an empty answer passes, or the check raises or times out, the same way or
    not), ``flaky`` when a check passes in some runs only or the empty answer's reward
    differs between runs, ``unchecked`` when a check cannot run, else ``ok``; and why,
    for all but ``ok``."""
    why: dict[str, str] = {}
    for check in CHECKED:
        results = [run[check] for run in runs]
        outcomes = Counter(_outcome(r) for r in results)
        listed = ", ".join(f"{outcome} x{n}" for outcome, n in outcomes.items())
        reasons = {r["reason"] for r in results}
        if reasons == {"unchecked"}:
            why.setdefault("unchecked", NOT_CHECKED[check])
        elif "valid" not in reasons:
            why.setdefault("broken", _failure(check, results[0]) if len(outcomes) == 1
                           else f"{CHECKED[check]}: no run passes the check ({listed})")
        elif len(outcomes) > 1:
            why.setdefault("flaky", f"{CHECKED[check]}: {listed}")
    for status in CHECK_STATUSES[1:]:
        if status in why:
            return status, why[status]
    return "ok", None


# ------------------------------------------------------------------ difficulty filter

def by_difficulty(rows: Iterable[dict], *, solved_score: float, max_rate: float,
                  min_solves: int) -> tuple[list[dict], Counter]:
    """The tasks worth training on, from a complete eval's tries.jsonl rows: those solved
    (a try scoring at least ``solved_score``) in at most ``max_rate`` of their tries, and
    either solved at least ``min_solves`` times or scored unevenly (partial credit that
    differs between tries). A group of answers that all score the same teaches nothing,
    and training drops it. Errored tries do not count. Returns one row per kept
    task (``task_key``, ``task_hash``, ``solves``, ``tries``, ``mean_score``) in the
    eval's order, and how many tasks were ``kept``, ``too_easy`` and ``too_hard``."""
    scores: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        if row["status"] != "error":
            scores[row["task_key"], row["task_hash"]].append(row["score"])
    kept, counts = [], Counter(kept=0, too_easy=0, too_hard=0)
    for (key, task_hash), got in scores.items():
        solves = sum(score >= solved_score for score in got)
        if solves / len(got) > max_rate:
            counts["too_easy"] += 1
        elif solves < min_solves and len(set(got)) == 1:
            counts["too_hard"] += 1
        else:
            counts["kept"] += 1
            kept.append({"task_key": key, "task_hash": task_hash, "solves": solves,
                         "tries": len(got), "mean_score": sum(got) / len(got)})
    return kept, counts
