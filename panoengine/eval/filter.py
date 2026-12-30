# Copyright (c) Panocular AI.
"""``python -m panoengine.eval.filter``: keep only the tasks worth training on.

During RL, a group of answers to one task that all score the same teaches nothing, and
training drops it. This drops such tasks before the run: it runs the eval runner (all
of ``python -m panoengine.eval``'s flags; ``--tries`` defaults to 8 here), then writes
``--out/kept.jsonl``, the tasks the endpoint solved in at most ``--max-solve-rate`` of
their tries, and either solved at least ``--min-solves`` times or scored unevenly (a
task with partial credit that differs between tries teaches something too). A try
counts as solved when it scores at least ``--solved-score`` (default 1): for a graded
reward, set it to the score that means solved. Pass the temperature the run samples at
(``--temperature 1``), so that the solve rates are the run's. Train on the kept tasks
with ``verifiers_rollouter(..., tasks_file=...)``.

It scores the taskset with its default settings, and a task's key covers all of the
task, its system prompt too: train with the taskset config at those defaults (e.g.
``MyTasksetConfig()``), or the run will not find the kept tasks. To keep other
settings, make them the config's defaults before you filter.

Exit status: 0 once kept.jsonl is written, else the runner's (1: rerun the same command
to finish the eval; see ``panoengine/eval/__main__.py``). A rerun of a finished eval
with other ``--max-solve-rate``, ``--min-solves`` or ``--solved-score`` only filters
again.
"""

from __future__ import annotations

import argparse
import json
import sys

import panoengine.eval.__main__ as runner
from panoengine.eval import core

TRIES = 8
KEPT = "kept.jsonl"


def _rate(text: str) -> float:
    value = runner._number(float)(text)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError(f"must be between 0 and 1, got {text}")
    return value


def _count(text: str) -> int:
    value = runner._number(int)(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {text}")
    return value


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = runner.parser()
    p.prog = "python -m panoengine.eval.filter"
    p.description = ("Score every task of a Verifiers taskset several times against an "
                     "endpoint, and keep the tasks it solves only some of the time.")
    p.set_defaults(tries=TRIES)
    p.add_argument("--max-solve-rate", type=_rate, default=0.75,
                   help="keep tasks solved in at most this share of their tries "
                   "(default: %(default)s)")
    p.add_argument("--min-solves", type=_count, default=1,
                   help="and solved at least this many times; 0 keeps tasks never solved "
                   "(default: %(default)s)")
    p.add_argument("--solved-score", type=runner._number(float), default=1.0,
                   help="a try counts as solved when it scores at least this "
                   "(default: %(default)s)")
    return p.parse_args(argv)


def run(args: argparse.Namespace) -> int:
    if args.min_solves > args.tries:
        raise core.Refusal(f"--min-solves {args.min_solves} is more than --tries "
                           f"{args.tries}: no task could be kept")
    code = runner.run(args)
    if code != 0:
        return code
    rows = [json.loads(line) for line in (args.out / "tries.jsonl").read_text().splitlines()
            if line.strip()]
    kept, counts = core.by_difficulty(rows, solved_score=args.solved_score,
                                      max_rate=args.max_solve_rate,
                                      min_solves=args.min_solves)
    path = args.out / KEPT
    core.write_atomic(path, "".join(json.dumps(task) + "\n" for task in kept))
    total = sum(counts.values())
    hard = ("never solved" if args.min_solves == 1
            else f"solved fewer than {args.min_solves} times")
    print(f"kept {counts['kept']} of {total} tasks: {counts['too_easy']} solved in more "
          f"than {args.max_solve_rate:.0%} of their tries, {counts['too_hard']} {hard} "
          f"with the same score every try; "
          f"{path}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    return runner.guarded(run, parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
