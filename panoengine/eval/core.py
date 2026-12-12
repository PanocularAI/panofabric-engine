# Copyright (c) Panocular AI.
"""The eval runner's bookkeeping: pure functions over ``vf-run``'s traces.jsonl.

Standard library only, so the CPU test suite runs it without Verifiers installed. The
runner (``panoengine.eval.__main__``) does the I/O and calls ``vf-run``.

One traces.jsonl line is one Verifiers *episode*. With ``-r R`` a task's R tries are R
episodes sharing ``task.key``/``task.hash`` and nothing records which try is which, so
the runner numbers them itself. ``task.hash`` covers the whole task data, its index in
the taskset included: it pins the exact taskset, order and Verifiers version, which is
why the plan is fixed on the first start and every later trace is checked against it.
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


def _tree(root: Path) -> dict[str, bytes]:
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in root.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
    }


def install_overlay(overlay: Path, models_dir: Path, allow_install: bool) -> list[str]:
    """Copy each ``overlay/models/<pkg>/`` into ``models_dir`` (the resolved ``models``
    package). ``PYTHONPATH`` cannot do this: the engine's own ``models`` package shadows
    an overlay's. A package already there with the same files is left alone (a resume in
    the same container); one that differs is refused, never overwritten. Everything is
    checked before anything is copied. Returns the package names."""
    src = overlay / "models"
    pkgs = sorted(
        p for p in (src.iterdir() if src.is_dir() else ())
        if p.is_dir() and p.name != "__pycache__"
    )
    if not pkgs:
        raise Refusal(f"--overlay {overlay} holds no models/<pkg>/ directory")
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
    for pkg in fresh:
        shutil.copytree(pkg, models_dir / pkg.name,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    return [p.name for p in pkgs]


# ------------------------------------------------------------------ plan

def make_plan(taskset: str, tasks: list[tuple[str, str]], tries: int, config: dict) -> dict:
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
    if old.get("tasks") != new["tasks"]:
        before = {tuple(t) for t in old.get("tasks") or []}
        after = {tuple(t) for t in new["tasks"]}
        return (f"taskset changed: {len(after - before)} planned task(s) differ in key or "
                f"hash ({len(old.get('tasks') or [])} planned before, {len(new['tasks'])} now)")
    return None


# ------------------------------------------------------------------ traces -> rows

def read_episodes(text: str) -> tuple[list[dict], int]:
    """The episodes of one traces.jsonl, and how many torn lines were skipped: at most
    the last one, cut off by a kill mid-write. Any other unparseable line is an error."""
    lines = [line for line in text.splitlines() if line.strip()]
    episodes, torn = [], 0
    for i, line in enumerate(lines):
        try:
            episodes.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise ValueError(f"traces.jsonl line {i + 1} is not JSON") from None
            torn = 1
    return episodes, torn


def _truncated(trace: dict) -> bool:
    return trace.get("stop_condition") in LIMIT_STOPS or any(
        call.get("finish_reason") == "length" for call in trace.get("calls") or ())


def classify(episode: dict) -> str:
    """``error`` (the episode is not ok: an infrastructure failure), ``timeout`` (a
    deadline expired; Verifiers still scores it, usually 0), ``truncated`` (a reply hit
    its length limit, or the agent a framework limit; scored normally), else ``scored``."""
    traces = episode.get("traces") or []
    if not episode.get("ok") or not traces:
        return "error"
    if episode.get("is_timeout") or any(t.get("is_timeout") for t in traces):
        return "timeout"
    if any(_truncated(t) for t in traces):
        return "truncated"
    return "scored"


def _value(reward: dict | None) -> float:
    return 0.0 if reward is None else reward["score"] * reward.get("weight", 1.0)


def _error(episode: dict) -> str:
    """The last error's class and HTTP status. Never its message: a harness exception
    can quote the model's reply, and a provider error the request."""
    errors = episode.get("errors") or [
        e for t in episode.get("traces") or () for e in t.get("errors") or ()]
    if not errors:
        return "NoTrace" if not episode.get("traces") else "NotOk"
    last = errors[-1]
    text = str(last.get("type") or "Error")
    if last.get("status_code"):
        text += f" (HTTP {last['status_code']})"
    return text[:ERROR_CHARS]


def try_row(episode: dict, n: int) -> dict:
    """One tries.jsonl row. ``score`` is the mean of the traces' rewards (Verifiers'
    ``Trace.reward``: the weighted sum of its reward functions), ``scores`` the same per
    reward function. ``latency_s`` is the time spent in model calls."""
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
        "score": None if error else
        sum(_value(r) for t in traces for r in (t.get("rewards") or {}).values()) / len(traces),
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
    live) is retried on the next start, never kept as a result."""
    good = Counter(r["task_key"] for r in rows if r["status"] != "error")
    return {key for key, n in good.items() if n >= tries}


def progress(plan: dict, rows: list[dict]) -> str:
    done = len(done_keys(rows, plan["tries"]))
    errors = sum(r["status"] == "error" for r in rows)
    return f"{done}/{len(plan['tasks'])} tasks done, {errors} errors"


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
    # JSON strings, numbers and arrays of them are valid TOML.
    return json.dumps(value)


def vf_config(*, out_dir: str, run_dir: str, model: str, base_url: str, key_env: str,
              tries: int, concurrency: int, include: list[str], exclude: list[str],
              max_tokens: int | None = None, temperature: float | None = None,
              timeout_s: float | None = None) -> str:
    """The ``vf-run`` TOML for one attempt (headers must not go through dotted flags,
    which rewrite their hyphens). ``include`` pins the plan and ``exclude`` drops the
    done tasks: never ``-n``/``-s``/``skip``, which apply after ``exclude`` and would
    pull in unplanned tasks. Verifiers' retries stay 0 (a blanket rule retries 4xx too)."""
    sampling = {k: v for k, v in (("max_tokens", max_tokens), ("temperature", temperature))
                if v is not None}
    lines = [
        f"output_dir = {_toml(out_dir)}",
        f"model = {_toml(model)}",
        f"num_rollouts = {tries}",
        f"max_concurrent = {concurrency}",
        "", "[run]", f"dir = {_toml(run_dir)}",
        "", "[client]", f"base_url = {_toml(base_url)}", f"api_key_var = {_toml(key_env)}",
        "", "[client.headers]", f"{_toml(CAPTURE_HEADER[0])} = {_toml(CAPTURE_HEADER[1])}",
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
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
