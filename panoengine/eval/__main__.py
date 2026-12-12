# Copyright (c) Panocular AI.
"""``python -m panoengine.eval``: see the package docstring (panoengine/eval/__init__.py).

Exit status: 0 complete, 1 some tasks still need tries (rerun the same command),
2 refused (nothing was sent, or the taskset changed under the plan), 130 interrupted.
Stdout carries counts only, never model text.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import importlib.metadata
import itertools
import json
import os
import signal
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

from panoengine.eval import core


def _positive(kind):
    def parse(text):
        value = kind(text)
        if value <= 0:
            raise argparse.ArgumentTypeError(f"must be > 0, got {text}")
        return value
    return parse


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m panoengine.eval",
        description="Score an OpenAI-compatible endpoint on a Verifiers taskset "
        "(resumable: rerun the same command with the same --out).",
    )
    p.add_argument("--overlay", type=Path,
                   help="directory holding models/<pkg>/ (a code overlay), copied into the "
                   "engine's models package; omit when the taskset is already importable")
    p.add_argument("--taskset", required=True,
                   help="dotted module exporting the Taskset and its Harness, "
                   "e.g. models.rl_tool_agent.parcels")
    p.add_argument("--base-url", required=True,
                   help="the endpoint's OpenAI-compatible base URL, e.g. https://host/v1")
    p.add_argument("--model", required=True, help="the model name the endpoint serves")
    p.add_argument("--api-key-env", default="PF_EVAL_API_KEY",
                   help="env var holding the endpoint key; its name must contain API_KEY "
                   "(default: %(default)s)")
    p.add_argument("--tasks", type=_positive(int), help="the first N tasks (default: all)")
    p.add_argument("--tries", type=_positive(int), default=1, help="tries per task (default: 1)")
    p.add_argument("--concurrency", type=_positive(int), default=8,
                   help="tries in flight at once (default: 8); may change on a resume")
    p.add_argument("--max-tokens", type=_positive(int), help="sampling max_tokens per reply")
    p.add_argument("--temperature", type=float, help="sampling temperature")
    p.add_argument("--timeout-s", type=_positive(float),
                   help="deadline per try in seconds; a try past it is status 'timeout', "
                   "scored as Verifiers scores it (default: none)")
    p.add_argument("--out", type=Path, default=Path("eval-out"),
                   help="output directory (default: ./eval-out)")
    p.add_argument("--allow-install", action="store_true",
                   help="allow installing --overlay outside the engine image's venv")
    return p.parse_args(argv)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _plan_tasks(module: str, limit: int | None) -> tuple[str, list[tuple[str, str]]]:
    """The taskset's Verifiers id and its first ``limit`` ``(key, hash)`` pairs, built
    the way ``vf-run`` builds it (iterating stamps each task's index)."""
    import verifiers.v1 as vf

    from panoengine.train.rl.harness import local_taskset_id

    try:
        taskset_id = local_taskset_id(module)
    except (ImportError, ValueError) as e:
        raise core.Refusal(str(e)) from None
    taskset = vf.load_taskset(vf.taskset_config_type(taskset_id)(id=taskset_id))
    if not taskset.bounded:
        raise core.Refusal(f"{module} is an unbounded taskset; the runner selects tasks by "
                           "key, which Verifiers refuses on one")
    return taskset_id, [(t.key, t.hash) for t in itertools.islice(taskset, limit)]


def _attempts(out: Path) -> list[Path]:
    root = out / "attempts"
    return sorted((p for p in root.iterdir() if p.is_dir() and p.name.isdigit()),
                  key=lambda p: int(p.name)) if root.is_dir() else []


def _episodes(attempt: Path) -> tuple[list[dict], int]:
    traces = attempt / "traces.jsonl"
    return core.read_episodes(traces.read_text()) if traces.exists() else ([], 0)


class _Progress(threading.Thread):
    """Prints the counts to ``out`` whenever the running attempt's traces.jsonl changes
    them."""

    # ponytail: re-parses the whole running attempt every 5 s; tail the file from the
    # last offset if evals near the tens of thousands of tries make that heavy.
    def __init__(self, plan: dict, prior: list[list[dict]], traces: Path, out):
        super().__init__(daemon=True)
        self.plan, self.prior, self.traces, self.out = plan, prior, traces, out
        self.stop = threading.Event()

    def run(self):
        last = None
        while not self.stop.wait(5):
            try:
                episodes, _ = _episodes(self.traces.parent)
                line = core.progress(self.plan, core.merge(self.plan, [*self.prior, episodes]))
            except Exception:  # noqa: BLE001 - a half-written file; the final merge reports
                continue
            if line != last:
                print(line, file=self.out, flush=True)
                last = line


def _vf_run(config: Path, taskset_id: str) -> int | str:
    """``vf-run`` in this process (the taskset alias lives in this process's modules).
    Its SystemExit is a status, not a crash: 1 means some try failed. Its summary line
    (a mean reward) goes to stderr: stdout carries counts only."""
    from verifiers.v1.cli.run import main

    try:
        with contextlib.redirect_stdout(sys.stderr):
            main(["@", str(config), "--env.taskset.id", taskset_id])
    except SystemExit as e:
        return 0 if e.code is None else e.code
    except KeyboardInterrupt:
        return 130
    finally:
        # vf-run swallows every signal after the first; restore the defaults.
        signal.signal(signal.SIGINT, signal.default_int_handler)
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
    return 0


def run(args: argparse.Namespace) -> int:
    core.check_base_url(args.base_url)
    core.check_key_env(args.api_key_env, os.environ)
    if args.overlay is not None:
        import models  # the engine's recipe package, where an overlay's packages go

        core.install_overlay(args.overlay, Path(models.__path__[0]), args.allow_install)
        importlib.invalidate_caches()
    taskset_id, tasks = _plan_tasks(args.taskset, args.tasks)
    plan = core.make_plan(args.taskset, tasks, args.tries, {
        "model": args.model, "base_url": args.base_url, "max_tokens": args.max_tokens,
        "temperature": args.temperature, "timeout_s": args.timeout_s,
    })

    out = args.out
    plan_path, header_path = out / "plan.json", out / "eval.json"
    if plan_path.exists():
        if why := core.plan_change(json.loads(plan_path.read_text()), plan):
            raise core.Refusal(f"{why}. {out} holds another eval: pass a new --out")
    else:
        out.mkdir(parents=True, exist_ok=True)
        core.write_atomic(plan_path, json.dumps(plan, indent=1) + "\n")
    before = json.loads(header_path.read_text()) if header_path.exists() else {}
    started_at = before.get("started_at") or _now()

    prior = [_episodes(a)[0] for a in _attempts(out)]
    done = core.done_keys(core.merge(plan, prior), plan["tries"])
    pending = [key for key, _ in plan["tasks"] if key not in done]
    status: int | str = 0
    attempt = None
    try:
        if pending:
            n = int(_attempts(out)[-1].name) + 1 if prior else 1
            attempt = out / "attempts" / f"{n:03d}"
            attempt.mkdir(parents=True)
            config = attempt / "runner.toml"
            config.write_text(core.vf_config(
                out_dir=str((out / "attempts").resolve()), run_dir=attempt.name,
                model=args.model, base_url=args.base_url, key_env=args.api_key_env,
                tries=args.tries, concurrency=args.concurrency,
                include=[key for key, _ in plan["tasks"]], exclude=sorted(done),
                max_tokens=args.max_tokens, temperature=args.temperature,
                timeout_s=args.timeout_s,
            ))
            print(f"attempt {attempt.name}: {len(pending)} of {len(plan['tasks'])} tasks, "
                  f"{args.tries} tries each", flush=True)
            watcher = _Progress(plan, prior, attempt / "traces.jsonl", sys.stdout)
            watcher.start()
            try:
                status = _vf_run(config, taskset_id)
            finally:
                watcher.stop.set()
                watcher.join()
    finally:
        torn = 0
        attempts = []
        for a in _attempts(out):
            episodes, t = _episodes(a)
            attempts.append(episodes)
            torn += t
        rows = core.merge(plan, attempts)
        complete = len(core.done_keys(rows, plan["tries"])) == len(plan["tasks"])
        core.write_atomic(out / "tries.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
        core.write_atomic(header_path, json.dumps(core.header(
            plan, verifiers_version=importlib.metadata.version("verifiers"),
            concurrency=args.concurrency, started_at=started_at,
            finished_at=(before.get("finished_at") or _now()) if complete else None,
            complete=complete,
        ), indent=1) + "\n")
        print(core.progress(plan, rows) + (f", {torn} torn trace line(s) skipped" if torn else ""),
              flush=True)

    if status == 130:
        print("interrupted: rerun the same command to continue", flush=True)
        return 130
    if isinstance(status, str):  # vf-run refused its config
        raise core.Refusal(f"vf-run: {status}")
    if complete:
        print(f"complete: {out / 'tries.jsonl'}", flush=True)
        return 0
    if attempt is not None and not _episodes(attempt)[0] and status == 0:
        raise core.Refusal("vf-run ran none of the planned tasks: the taskset no longer "
                           "yields the planned keys")
    print("some tasks still need tries: rerun the same command to retry them", flush=True)
    return 1


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        return run(args)
    except core.Refusal as e:
        print(f"panoengine.eval: {e}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
