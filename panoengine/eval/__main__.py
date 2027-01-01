# Copyright (c) Panocular AI.
"""``python -m panoengine.eval``: see the package docstring (panoengine/eval/__init__.py).

Exit status:

- 0: complete.
- 1: some tasks still need tries (an error try is never kept): rerun the same command.
- 2: refused, with the reason on stderr: a bad flag or key, an overlay or plan that does
  not fit, or a taskset that changed under the plan. Rerunning as is will not help.
- 3: the attempt failed and an automatic retry will not help: vf-run wrote no episode
  and exited with an error, something raised before it ran (e.g. the overlay fails to
  import), or no progress: no task finished, and none got more good tries than in an
  earlier start (a taskset that never scores, a total outage, a task that half-fails
  every start). One line on stderr says which. A rerun by hand still runs
  the remaining tasks.
- 130: interrupted; rerun the same command to continue.

Stdout carries counts only, never model text.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import importlib.metadata
import itertools
import json
import math
import os
import shutil
import signal
import sys
import threading
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from panoengine.eval import core


def _number(kind, *, positive=False):
    def parse(text):
        try:
            value = kind(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
        if not math.isfinite(value):
            raise argparse.ArgumentTypeError(f"must be finite, got {text}")
        if positive and value <= 0:
            raise argparse.ArgumentTypeError(f"must be > 0, got {text}")
        return value
    return parse


def parser() -> argparse.ArgumentParser:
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
    positive_int = _number(int, positive=True)
    p.add_argument("--tasks", type=positive_int, help="the first N tasks (default: all)")
    p.add_argument("--tries", type=positive_int, default=1,
                   help="tries per task (default: %(default)s)")
    p.add_argument("--concurrency", type=positive_int, default=8,
                   help="tries in flight at once (default: 8); may change on a resume")
    p.add_argument("--max-tokens", type=positive_int, help="sampling max_tokens per reply")
    p.add_argument("--temperature", type=_number(float), help="sampling temperature")
    p.add_argument("--timeout-s", type=_number(float, positive=True),
                   help="deadline per try in seconds; a try past it is status 'timeout', "
                   "scored as Verifiers scores it. Also caps each upstream read "
                   f"(default: no deadline, reads capped at {core.READ_TIMEOUT_S:.0f} s)")
    p.add_argument("--out", type=Path, default=Path("eval-out"),
                   help="output directory (default: ./eval-out)")
    p.add_argument("--allow-install", action="store_true",
                   help="allow installing --overlay outside the engine image's venv")
    return p


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    return parser().parse_args(argv)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _plan_tasks(module_name: str, limit: int | None) -> tuple[str, list[tuple[str, str]], Path]:
    """The taskset's Verifiers id, its first ``limit`` ``(key, hash)`` pairs, built the
    way ``vf-run`` builds it (iterating stamps each task's index), and the module's file."""
    import verifiers.v1 as vf

    from panoengine.train.rl.harness import local_taskset_id

    try:
        taskset_id = local_taskset_id(module_name)
    except (ImportError, ValueError) as e:
        raise core.Refusal(str(e)) from None
    module = sys.modules[module_name]
    exported = [getattr(module, name, None) for name in getattr(module, "__all__", ())]
    if any(isinstance(o, type) and issubclass(o, vf.Env) and o is not vf.SingleAgentEnv
           for o in exported):
        raise core.Refusal(f"{module_name} exports its own Env; the runner runs single-agent "
                           "tasksets only (another env's roles keep the library's defaults)")
    taskset = vf.load_taskset(vf.taskset_config_type(taskset_id)(id=taskset_id))
    if not taskset.bounded:
        raise core.Refusal(f"{module_name} is an unbounded taskset; the runner selects tasks "
                           "by key, which Verifiers refuses on one")
    tasks = [(t.key, t.hash) for t in itertools.islice(taskset, limit)]
    return taskset_id, tasks, Path(module.__file__)


def _attempts(out: Path) -> list[Path]:
    root = out / "attempts"
    return sorted((p for p in root.iterdir() if p.is_dir() and p.name.isdigit()),
                  key=lambda p: int(p.name)) if root.is_dir() else []


def _episodes(attempt: Path) -> tuple[list[dict], int]:
    traces = attempt / "traces.jsonl"
    return core.read_episodes(traces.read_bytes()) if traces.exists() else ([], 0)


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


def _prepare(args: argparse.Namespace) -> tuple[str, dict]:
    """Install the overlay, check the taskset and build the plan: the taskset id and the
    plan. A refused start removes the overlay packages it installed."""
    created = []
    try:
        if args.overlay is not None:
            import models  # the engine's recipe package, where an overlay's packages go

            digest = core.overlay_digest(args.overlay)
            created = core.install_overlay(args.overlay, Path(models.__path__[0]),
                                           args.allow_install)
            importlib.invalidate_caches()
        taskset_id, tasks, module_file = _plan_tasks(args.taskset, args.tasks)
        if args.overlay is None:
            digest = core.taskset_digest(args.taskset, module_file)
        plan = core.make_plan(args.taskset, tasks, args.tries, {
            "model": args.model, "base_url": args.base_url, "max_tokens": args.max_tokens,
            "temperature": args.temperature, "timeout_s": args.timeout_s,
        }, code_digest=digest, verifiers_version=importlib.metadata.version("verifiers"))
        plan_path = args.out / "plan.json"
        if plan_path.exists():
            if why := core.plan_change(json.loads(plan_path.read_text()), plan):
                raise core.Refusal(f"{why}. {args.out} holds another eval: pass a new --out")
    except BaseException:
        for path in created:
            shutil.rmtree(path, ignore_errors=True)
        raise
    return taskset_id, plan


def run(args: argparse.Namespace) -> int:
    core.check_base_url(args.base_url)
    core.check_key_env(args.api_key_env, os.environ)
    out = args.out
    plan_path, header_path = out / "plan.json", out / "eval.json"
    if not plan_path.exists() and (out / "attempts").exists():
        raise core.Refusal(f"{out}/attempts exists but {plan_path} is missing: "
                           "pass a new --out")
    taskset_id, plan = _prepare(args)
    if not plan_path.exists():
        out.mkdir(parents=True, exist_ok=True)
        core.write_atomic(plan_path, json.dumps(plan, indent=1) + "\n")
    before = json.loads(header_path.read_text()) if header_path.exists() else {}
    started_at = before.get("started_at") or _now()

    prior = [_episodes(a)[0] for a in _attempts(out)]
    done = core.done_keys(core.merge(plan, prior), plan["tries"])
    pending = [key for key, _ in plan["tasks"] if key not in done]
    status: int | str | None = None
    attempt = crash = None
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
            except Exception as e:  # noqa: BLE001 - resumable if it wrote episodes first
                crash, status = e, 1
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
        done_now = core.done_keys(rows, plan["tries"])
        complete = len(done_now) == len(plan["tasks"])
        core.write_atomic(out / "tries.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
        core.write_atomic(header_path, json.dumps(core.header(
            plan, verifiers_version=plan["verifiers_version"],
            concurrency=args.concurrency, started_at=started_at,
            finished_at=(before.get("finished_at") or _now()) if complete else None,
            complete=complete,
        ), indent=1) + "\n")
        print(core.progress(plan, rows) + (f", {torn} torn trace line(s) skipped" if torn else ""),
              flush=True)

    ran_episodes = _episodes(attempt)[0] if attempt is not None else []
    wrote = bool(ran_episodes)
    if crash is not None:
        if not wrote:
            raise crash
        print(f"panoengine.eval: the attempt crashed after writing episodes: "
              f"{type(crash).__name__}"[:core.ERROR_CHARS], file=sys.stderr, flush=True)
    code = core.exit_status(status, wrote, complete,
                            core.made_progress(done, done_now, prior, ran_episodes))
    if code == 0:
        print(f"complete: {out / 'tries.jsonl'}", flush=True)
    elif code == 130:
        print("interrupted: rerun the same command to continue", flush=True)
    elif code == 1:
        print("some tasks still need tries: rerun the same command to retry them", flush=True)
    elif code == 2:
        raise core.Refusal("vf-run ran none of the planned tasks: the taskset no longer "
                           "yields the planned keys")
    elif wrote:
        classes = core.error_classes(core.try_row(ep, 0) for ep in ran_episodes)
        print(f"panoengine.eval: no progress: no task got more good tries than in an earlier "
              f"start ({classes[:200]}); rerun by hand if the cause was temporary",
              file=sys.stderr, flush=True)
    else:
        detail = (str(status).splitlines() or [""])[0]
        print(f"panoengine.eval: attempt failed, not retryable: vf-run wrote no episode "
              f"and exited with {detail}"[:core.ERROR_CHARS], file=sys.stderr, flush=True)
    return code


def guarded(command: Callable[[argparse.Namespace], int], args: argparse.Namespace) -> int:
    """``command(args)``'s exit status; a refusal exits 2 and any other error 3, each with
    one line on stderr."""
    try:
        return command(args)
    except core.Refusal as e:
        print(f"panoengine.eval: {e}", file=sys.stderr, flush=True)
        return 2
    except Exception as e:  # noqa: BLE001 - one line, then a status a retry loop can read
        detail = (str(e).splitlines() or [""])[0]
        print(f"panoengine.eval: attempt failed, not retryable: {type(e).__name__}: "
              f"{detail}"[:core.ERROR_CHARS], file=sys.stderr, flush=True)
        return 3


def main(argv: list[str] | None = None) -> int:
    return guarded(run, parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
