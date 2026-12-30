# Copyright (c) Panocular AI.
"""``python -m panoengine.eval.validate``: check a taskset's grader before a run.

For every task, Verifiers' own two checks (``vf-validate``), on the local subprocess
runtime, with no model: the reference answer (the task's ``validate()`` method) must
pass, and an empty answer (the task scored untouched) must not reach a reward of 1. Each
check runs ``--tries`` times, so a grader that answers differently on the same answer
shows up as flaky. Takes the same ``--overlay`` and ``--taskset`` as the eval runner::

    python -m panoengine.eval.validate --overlay ./my-overlay --taskset models.my_pkg.tasks

Writes ``--out/run-N/`` (Verifiers' results of each run) and ``--out/checks.jsonl``: one
row per task with its status (``ok``, ``broken``, ``flaky`` or ``unchecked``) and why.
Stdout carries counts and reasons only.

It imports the taskset and runs its code and graders as local processes, with your
rights and your environment (all but variables whose names contain ``API_KEY``, so an
``HF_TOKEN`` or ``AWS_*`` reaches the task's code), as the eval runner does. Run it only
on a taskset you trust, or in a container started with ``--network none``.

Exit status: 0 no task is broken (flaky and unchecked tasks are listed); 1 some task is
broken; 2 refused (a bad flag, an overlay that does not fit, a taskset that needs a
container or never runs out of tasks, or yields other tasks on each run); 3 the checks
could not run.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import panoengine.eval.__main__ as runner
from panoengine.eval import core

#: Non-ok tasks listed on stdout; checks.jsonl has them all.
SHOWN = 20


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m panoengine.eval.validate",
        description="Check that a Verifiers taskset's grader passes each task's reference "
        "answer and fails an empty one, with no model.",
    )
    p.add_argument("--overlay", type=Path,
                   help="directory holding models/<pkg>/ (a code overlay), copied into the "
                   "engine's models package; omit when the taskset is already importable")
    p.add_argument("--taskset", required=True,
                   help="dotted module exporting the Taskset and its Harness, "
                   "e.g. models.rl_tool_agent.parcels")
    positive_int = runner._number(int, positive=True)
    p.add_argument("--tasks", type=positive_int, help="the first N tasks (default: all)")
    p.add_argument("--tries", type=positive_int, default=3,
                   help="runs of each check per task, to catch a flaky grader (default: 3)")
    p.add_argument("--out", type=Path, default=Path("validate-out"),
                   help="output directory (default: ./validate-out)")
    p.add_argument("--allow-install", action="store_true",
                   help="allow installing --overlay outside the engine image's venv")
    return p.parse_args(argv)


def _check(taskset_id: str, args: argparse.Namespace) -> list[list[dict]]:
    """Verifiers' checks of every task, run ``args.tries`` times: their rows per run."""
    import verifiers.v1 as vf
    from verifiers.v1.cli.validate import run_validate
    from verifiers.v1.configs.cli.validate import ValidateConfig

    def config(n: int) -> ValidateConfig:
        return ValidateConfig(
            taskset=vf.taskset_config_type(taskset_id)(id=taskset_id),
            select={"limit": args.tasks},
            # Never Verifiers' default, a cloud sandbox per task.
            runtime=vf.SubprocessConfig(),
            output_dir=args.out,
            run={"dir": f"run-{n}"},
        )

    first = config(1)
    if not vf.load_taskset(first.taskset).select(first.select).bounded:
        raise core.Refusal(f"{args.taskset} never runs out of tasks: pass --tasks N to "
                           "check its first N")
    runs = []
    for n in range(1, args.tries + 1):
        try:
            runs.append(asyncio.run(run_validate(config(n))))
        except SystemExit:  # the only one run_validate raises: a task needs a container
            raise core.Refusal("this taskset needs a container; validate runs tasks only "
                               "as local processes") from None
    return runs


def run(args: argparse.Namespace) -> int:
    started = time.monotonic()
    created = []
    try:
        if args.overlay is not None:
            import models  # the engine's recipe package, where an overlay's packages go

            created = core.install_overlay(args.overlay, Path(models.__path__[0]),
                                           args.allow_install)
            importlib.invalidate_caches()
        from panoengine.train.rl.harness import local_taskset_id

        try:
            taskset_id = local_taskset_id(args.taskset)
        except (ImportError, ValueError) as e:
            raise core.Refusal(str(e)) from None
        runs = _check(taskset_id, args)
    finally:
        for path in created:
            shutil.rmtree(path, ignore_errors=True)

    by_task: dict[int, list[dict]] = defaultdict(list)
    for rows in runs:
        for row in rows:
            same = by_task[row["task_position"]]
            if same and same[0]["task_key"] != row["task_key"]:
                raise core.Refusal(f"task {row['task_position']} changed between runs: the "
                                   "taskset yields other tasks each time it loads (seed its "
                                   "randomness), so no check can be compared")
            same.append(row)
    checks = []
    for _, rows in sorted(by_task.items()):
        status, why = core.check_status(rows)
        checks.append({"task_key": rows[0]["task_key"], "index": rows[0]["index"],
                       "name": rows[0]["name"], "status": status, "why": why})
    core.write_atomic(args.out / "checks.jsonl", "".join(json.dumps(c) + "\n" for c in checks))

    counts = Counter(c["status"] for c in checks)
    print(f"{len(checks)} tasks, each check run {args.tries} times: "
          + ", ".join(f"{counts[s]} {s}" for s in core.CHECK_STATUSES)
          + f" ({time.monotonic() - started:.1f} s)", flush=True)
    listed = [c for c in checks if c["status"] != "ok"]
    for c in listed[:SHOWN]:
        name = f" ({c['name']})" if c["name"] else ""
        print(f"{c['status']:<9} task {c['index']}{name}: {c['why']}", flush=True)
    if len(listed) > SHOWN:
        print(f"and {len(listed) - SHOWN} more: {args.out / 'checks.jsonl'}", flush=True)
    return 1 if counts["broken"] else 0


def main(argv: list[str] | None = None) -> int:
    return runner.guarded(run, parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
