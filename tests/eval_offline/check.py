# Copyright (c) Panocular AI.
"""End-to-end check of ``python -m panoengine.eval`` inside the engine image, offline.

Run by scripts/eval_offline_check.sh in ``docker run --rm --network none``: the runner,
a stand-in OpenAI endpoint (stub_server.py) on 127.0.0.1 and a fake key share one
throwaway container. No GPU, no network. Exits non-zero on the first failed check.

1. examples/rl_tool_agent as the overlay: SIGINT once the first try is written, then a
   resume that runs exactly the missing tasks, with the planned hashes.
2. eval_toy (this directory's overlay): every try status, a task with one errored try
   redone whole on the next start, and a rerun of a complete eval doing nothing.
3. Refusals before any request (exit 2): key var name, unset key, changed config or
   --tries, a taskset with no harness or with its own Env, a differing overlay package,
   reward code changed under an existing --out, attempts without a plan.json, non-finite
   flags, an overlay target outside the image venv; exit 3 for an overlay that fails to
   import or to copy. A refused or failed start removes the packages it installed.
4. A taskset that never scores exits 3 (no progress), also on a rerun by hand; a
   sibling module of an installed taskset, edited under an existing --out, is refused.
5. --tries 2 with a flaky task that needs three starts: 1, 1, then 0, never "no progress".
6. --tries 8 with a task that half-fails every start: 1, then 3 (no progress), not 1 forever.
"""

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

import models
import verifiers.v1 as vf

from panoengine.eval import core
from panoengine.train.rl.harness import local_taskset_id

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
WORK = Path(tempfile.mkdtemp(prefix="eval-check-"))
MODELS = Path(models.__path__[0])  # where overlays are installed
KEY = "sk-offline-check-0000"
PORT = 18080
BASE_URL = f"http://127.0.0.1:{PORT}/v1"
REPLY_TEXT = ("The answer is", "Submitted the total", "I do not know")
ENV = {**os.environ, "PF_EVAL_API_KEY": KEY}
TOY_FLAGS = ("--tries", "2", "--concurrency", "1", "--timeout-s", "4")


def TOY_SOURCE():  # noqa: N802
    return (HERE / "models" / "eval_toy" / "__init__.py").read_text()


def check(cond, what):
    if not cond:
        sys.exit(f"FAIL: {what}")
    print(f"ok   {what}", flush=True)


class Stub:
    def __init__(self, name, *args):
        self.log = WORK / f"{name}.stub.jsonl"
        self.log.touch()
        self.proc = subprocess.Popen([sys.executable, str(HERE / "stub_server.py"),
                                      "--port", str(PORT), "--log", str(self.log), *args])
        for _ in range(100):
            if subprocess.run([sys.executable, "-c", "import socket; socket.create_connection("
                               f"('127.0.0.1', {PORT}), 0.2)"], capture_output=True).returncode == 0:
                return
            time.sleep(0.1)
        sys.exit("FAIL: the stand-in endpoint did not start")

    def requests(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def stop(self):
        self.proc.terminate()
        self.proc.wait()


def runner_cmd(out, overlay, taskset, *extra):
    return [sys.executable, "-m", "panoengine.eval",
            *(["--overlay", str(overlay)] if overlay else []),
            "--taskset", taskset, "--base-url", BASE_URL, "--model", "served-name",
            "--out", str(out), *extra]


def run(cmd, env=ENV, cwd=WORK):
    p = subprocess.run(cmd, env=env, cwd=cwd, capture_output=True, text=True, timeout=600)
    sys.stderr.write(p.stderr[-3000:] if p.returncode not in (0, 1) else "")
    return p.returncode, p.stdout, p.stderr


def episodes(out, attempt):
    path = out / "attempts" / attempt / "traces.jsonl"
    return core.read_episodes(path.read_bytes())[0] if path.exists() else []


def outputs(out):
    rows = [json.loads(line) for line in (out / "tries.jsonl").read_text().splitlines()]
    return json.loads((out / "plan.json").read_text()), rows, json.loads((out / "eval.json").read_text())


def first_user(messages):
    return next(m["content"] for m in messages if m["role"] == "user")


# Everything the runner may print on stdout: counts and hints, never a score or reply.
STDOUT_LINES = re.compile(
    r"attempt \d{3}: \d+ of \d+ tasks, \d+ tries each"
    r"|\d+/\d+ tasks done, \d+ errors(, \d+ torn trace line\(s\) skipped)?"
    r"|interrupted: rerun the same command to continue"
    r"|some tasks still need tries: rerun the same command to retry them"
    r"|complete: \S+/tries\.jsonl")


def common_checks(out, stub, stdouts, stderrs):
    plan, rows, head = outputs(out)
    planned = dict(map(tuple, plan["tasks"]))
    local_taskset_id(plan["taskset"])  # Verifiers' models resolve the harness by this alias
    check(all(planned[r["task_key"]] == r["task_hash"] for r in rows), "row hashes match the plan")
    for attempt in sorted(p.name for p in (out / "attempts").iterdir()):
        for raw in episodes(out, attempt):
            ep = vf.Episode.model_validate(raw)
            ours = core.try_row(raw, 0)
            theirs = [t.reward for t in ep.traces]
            want = None if ours["status"] == "error" else sum(theirs) / len(theirs)
            if ours["score"] != want:
                sys.exit(f"FAIL: score {ours['score']} != Verifiers' own {want} ({attempt})")
            if planned.get(ep.task.key) != ep.task.hash:
                sys.exit(f"FAIL: attempt {attempt} traced an unplanned key/hash")
    check(True, "every score equals Verifiers' own trace reward; every trace is planned")
    reqs = stub.requests()
    check(reqs and all(r["headers"].get("X-PanoFabric-Capture") == "off" for r in reqs),
          f"all {len(reqs)} requests carry X-PanoFabric-Capture: off")
    check(all(r["headers"].get("_token_prefix") == KEY[:4] for r in reqs),
          "every request sends the key from PF_EVAL_API_KEY")
    check(all(r["body"]["model"] == "served-name" for r in reqs), "the model name is sent verbatim")
    files = [p for p in out.rglob("*") if p.is_file()]
    check(not any(KEY.encode() in p.read_bytes() for p in files) and
          not any(KEY in s for s in [*stdouts, *stderrs]),
          "the key is in no output file, not on stdout and not on stderr")
    bad = [line for s in stdouts for line in s.splitlines() if not STDOUT_LINES.fullmatch(line)]
    check(not bad, f"stdout holds only the runner's count lines {bad[:3]}")
    shipped = (out / "tries.jsonl").read_text() + (out / "eval.json").read_text()
    check(not any(t in s for t in REPLY_TEXT for s in [*stdouts, shipped]),
          "no model text on stdout, in tries.jsonl or in eval.json")
    check(all((out / f).stat().st_mode & 0o777 == 0o644
              for f in ("plan.json", "tries.jsonl", "eval.json")),
          "plan.json, tries.jsonl and eval.json are readable by everyone (mode 0644)")
    check(head["taskset_fingerprint"] == core.fingerprint(planned.values())
          and head["tasks"] == len(planned) and head["base_url"] == BASE_URL
          and head["verifiers_version"] == version("verifiers") and head["model"] == "served-name",
          "eval.json header fields")
    return plan, rows, head


def scenario_overlay_interrupt_resume():
    print("== examples/rl_tool_agent: SIGINT mid-run, then resume", flush=True)
    stub = Stub("parcels", "--delay", "0.4")
    out = WORK / "parcels"
    cmd = runner_cmd(out, REPO / "examples" / "rl_tool_agent", "models.rl_tool_agent.parcels",
                     "--tasks", "6", "--tries", "2", "--concurrency", "2")
    proc = subprocess.Popen(cmd, env=ENV, cwd=WORK, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    traces = out / "attempts" / "001" / "traces.jsonl"
    deadline = time.time() + 300
    while not (traces.exists() and traces.read_text().count("\n") >= 1):
        if proc.poll() is not None or time.time() > deadline:
            sys.exit(f"FAIL: no trace line before the runner ended (rc={proc.poll()})")
        time.sleep(0.1)
    plan_bytes = (out / "plan.json").read_bytes()
    proc.send_signal(signal.SIGINT)
    stdout1, stderr1 = proc.communicate(timeout=300)
    check(proc.returncode == 130, f"SIGINT exits 130 (got {proc.returncode})")
    plan, rows, head = outputs(out)
    check(head["complete"] is False and head["finished_at"] is None, "interrupted eval is incomplete")
    first = episodes(out, "001")
    done1 = core.done_keys(core.merge(plan, [first]), 2)
    check(len(done1) < 6, f"the interrupt left tasks to do ({len(done1)}/6 done)")
    prompts1 = {ep["task"]["data"]["prompt"]: ep["task"]["key"] for ep in first}
    n1 = len(stub.requests())
    with traces.open("a") as f:  # what a SIGKILL mid-write leaves behind
        f.write('{"id": "torn-by-a-kill", "task": {"key"')

    rc, stdout2, stderr2 = run(cmd)
    check(rc == 0, f"the resume completes (rc={rc})")
    check("1 torn trace line(s) skipped" in stdout2, "the resume skips and counts a torn line")
    print("     runner stdout, start then resume:\n" + "".join(
        f"     | {line}\n" for line in (stdout1 + stdout2).splitlines()), end="", flush=True)
    check((out / "plan.json").read_bytes() == plan_bytes, "plan.json is unchanged by the resume")
    second = episodes(out, "002")
    missing = {key for key, _ in plan["tasks"]} - done1
    check({ep["task"]["key"] for ep in second} == missing,
          f"the resume ran exactly the {len(missing)} missing tasks")
    check(len(second) == 2 * len(missing), "each missing task was run whole (2 tries)")
    done_prompts = {p for p, key in prompts1.items() if key in done1}
    resumed = [first_user(r["body"]["messages"]) for r in stub.requests()[n1:]]
    check(resumed and not any(p in done_prompts for p in resumed),
          "the resume sent no request for a task already done")
    plan, rows, head = common_checks(out, stub, [stdout1, stdout2], [stderr1, stderr2])
    check(head["complete"] is True and head["finished_at"], "the resumed eval is complete")
    check(len(rows) == 12 and all(r["status"] == "scored" for r in rows),
          "12 rows, all scored")
    by_task = {}
    for r in rows:
        by_task.setdefault(r["task_key"], []).append(r["try"])
    check(all(t == [0, 1] for t in by_task.values()), "tries are numbered 0, 1 per task")
    check(all(r["score"] == 1.0 for r in rows), "the stand-in's parcel loop scores 1.0")
    stub.stop()


def scenario_statuses_and_redo():
    print("== eval_toy: statuses, a partly failed task redone whole", flush=True)
    stub = Stub("toy", "--slow", "8", "--flaky-failures", "3")
    out = WORK / "toy"
    cmd = runner_cmd(out, HERE, "models.eval_toy", *TOY_FLAGS)
    rc, stdout1, stderr1 = run(cmd)
    check(rc == 1, f"a start with an errored try exits 1 (got {rc})")
    plan, rows, head = outputs(out)
    names = {ep["task"]["key"]: ep["task"]["data"]["id"] for ep in episodes(out, "001")}
    status = {}
    for r in rows:
        status.setdefault(names[r["task_key"]], []).append((r["status"], r["score"]))
    check(status["add-0-10"] == [("scored", 0.0)] * 2 and status["add-4-11"] == [("scored", 1.0)] * 2,
          "scored tries, wrong and right")
    raw = (out / "attempts" / "001" / "traces.jsonl").read_bytes()
    check(status["add-separators"] == [("scored", 1.0)] * 2 and "\u2028".encode() in raw,
          "a prompt holding U+2028, U+2029 and U+0085 (raw in the traces) is read back whole")
    check(status["fault-TRUNC"] == [("truncated", 1.0)] * 2, "a length-cut reply is truncated, still scored")
    check(status["fault-SLOW"] == [("timeout", 0.0)] * 2, "a try past --timeout-s is timeout, scored 0")
    check(sorted(status["fault-FLAKY"], key=str) == [("error", None), ("scored", 1.0)],
          "an upstream 500 try is error with a null score")
    err = next(r for r in rows if r["status"] == "error")
    check(err["error"] == "ProviderError (HTTP 500)", f"the error is class + status ({err['error']!r})")
    check(head["complete"] is False, "an eval with an errored try is incomplete")

    rc, stdout2, stderr2 = run(cmd)
    check(rc == 0, f"the next start completes it (rc={rc})")
    second = episodes(out, "002")
    check({names[ep["task"]["key"]] for ep in second} == {"fault-FLAKY"} and len(second) == 2,
          "only the partly failed task ran again, whole")
    plan, rows, head = common_checks(out, stub, [stdout1, stdout2], [stderr1, stderr2])
    flaky = [r for r in rows if names[r["task_key"]] == "fault-FLAKY"]
    check([(r["try"], r["status"]) for r in flaky] == [(0, "scored"), (1, "scored")],
          "its old rows are dropped and the new ones numbered 0, 1")
    check(head["complete"] is True and len(rows) == 16, "complete, 8 tasks x 2 tries")

    n = len(stub.requests())
    rc, _, _ = run(cmd)
    check(rc == 0 and len(stub.requests()) == n and not (out / "attempts" / "003").exists(),
          "rerunning a complete eval sends nothing")
    stub.stop()
    return cmd


def scenario_refusals(toy_cmd):
    print("== refusals, before any request", flush=True)
    stub = Stub("refusals")

    def refused(cmd, needle, env=ENV, cwd=WORK, what=""):
        rc, out, err = run(cmd, env=env, cwd=cwd)
        check(rc == 2 and needle in err and not stub.requests(),
              f"refuses {what or needle!r} (rc={rc}) with no request sent")

    toy = lambda out, *x: runner_cmd(WORK / out, HERE, "models.eval_toy", *x)  # noqa: E731
    refused([*toy("r1"), "--api-key-env", "PF_EVAL_TOKEN"], "must contain API_KEY",
            env={**ENV, "PF_EVAL_TOKEN": KEY}, what="a key var not named *API_KEY*")
    refused(toy("r2"), "unset or empty",
            env={k: v for k, v in ENV.items() if k != "PF_EVAL_API_KEY"}, what="an unset key")
    refused([*toy_cmd, "--temperature", "0.5"], "config changed", what="a changed config")
    refused([*toy_cmd[:-len(TOY_FLAGS)], "--tries", "3", *TOY_FLAGS[2:]],
            "--tries changed", what="changed --tries")

    bare = WORK / "bare" / "models" / "eval_bare"
    bare.mkdir(parents=True)
    (bare / "__init__.py").write_text(
        "import verifiers.v1 as vf\n"
        "class T(vf.Task[vf.TaskData]):\n    pass\n"
        "class S(vf.Taskset[T, vf.TasksetConfig]):\n"
        "    def load(self):\n        return [T(vf.TaskData(prompt='hi'), self.config.task)]\n"
        "__all__ = ['S']\n")
    refused(runner_cmd(WORK / "r3", WORK / "bare", "models.eval_bare"),
            "must export its AgentHarness", what="a taskset with no harness of its own")

    env_ov = WORK / "envov" / "models" / "eval_env"
    env_ov.mkdir(parents=True)
    (env_ov / "__init__.py").write_text(
        (HERE / "models" / "eval_toy" / "__init__.py").read_text()
        + "\nclass OwnEnv(vf.SingleAgentEnv):\n    pass\n\n"
        "__all__ = ['AddTaskset', 'AddHarness', 'OwnEnv']\n")
    refused(runner_cmd(WORK / "r6", WORK / "envov", "models.eval_env"), "exports its own Env",
            what="a taskset that exports its own Env")
    check(not (MODELS / "eval_env").exists(), "a refused start removes the overlay it installed")

    differ = WORK / "differ" / "models" / "eval_toy"
    differ.mkdir(parents=True)
    source = (HERE / "models" / "eval_toy" / "__init__.py").read_text()
    edited = source.replace("return 1.0 if numbers", "return 0.5 if numbers")
    check(edited != source, "the reward edit applies")
    (differ / "__init__.py").write_text(edited)
    refused(runner_cmd(WORK / "r4", WORK / "differ", "models.eval_toy"), "differs",
            what="an overlay package that differs from the installed one")
    # A new container starts without the installed package: the plan's code digest is
    # what notices that the reward changed under an existing --out.
    shutil.rmtree(MODELS / "eval_toy")
    refused(runner_cmd(WORK / "toy", WORK / "differ", "models.eval_toy", *TOY_FLAGS),
            "taskset code changed",
            what="a resume whose reward code changed")
    check(not (MODELS / "eval_toy").exists(), "and leaves no edited package installed")

    noplan = WORK / "noplan"
    shutil.copytree(WORK / "toy", noplan)
    (noplan / "plan.json").unlink()
    refused(runner_cmd(noplan, HERE, "models.eval_toy", *TOY_FLAGS), "is missing",
            what="attempts without a plan.json")
    for flag in (["--temperature", "nan"], ["--timeout-s", "inf"]):
        rc, _, err = run([*toy("r7"), *flag])
        check(rc == 2 and "must be finite" in err and not (WORK / "r7").exists()
              and not stub.requests(), f"refuses {' '.join(flag)} before starting")
    # From the repo root, `models` resolves to the checkout, not the image venv.
    refused(runner_cmd(WORK / "r5", HERE, "models.eval_toy"), "outside the engine image's venv",
            cwd=REPO, what="installing the overlay outside the image venv")

    broken = WORK / "broken" / "models" / "eval_broken"
    broken.mkdir(parents=True)
    (broken / "__init__.py").write_text("undefined_name_in_overlay  # fails at import\n")
    rc, _, err = run(runner_cmd(WORK / "r8", WORK / "broken", "models.eval_broken"))
    last = err.strip().splitlines()[-1]
    check(rc == 3 and "attempt failed, not retryable: NameError" in last and not stub.requests(),
          f"an overlay that fails to import exits 3, not retryable ({last[:80]!r})")
    check(not (MODELS / "eval_broken").exists(), "and its package is removed again")

    dangle = WORK / "dangle" / "models" / "eval_dangle"
    dangle.mkdir(parents=True)
    (dangle / "__init__.py").write_text(TOY_SOURCE())
    (dangle / "data.json").symlink_to("/nonexistent/data.json")
    rc, _, err = run(runner_cmd(WORK / "r9", WORK / "dangle", "models.eval_dangle"))
    check(rc == 3 and not (MODELS / "eval_dangle").exists() and not stub.requests(),
          f"an overlay copy that fails midway exits 3 and leaves nothing installed (rc={rc})")
    stub.stop()


def scenario_no_progress_and_installed_code():
    print("== no progress; an installed taskset's sibling module edited", flush=True)
    stub = Stub("progress")
    noreward = WORK / "noreward" / "models" / "eval_noreward"
    noreward.mkdir(parents=True)
    source = TOY_SOURCE()
    unscored = source.replace("    @vf.reward(weight=1.0)\n", "")
    check(unscored != source, "the reward decorator is removed")
    (noreward / "__init__.py").write_text(unscored)
    cmd = runner_cmd(WORK / "noreward", WORK / "noreward", "models.eval_noreward", "--tasks", "2")
    rc, _, err = run(cmd)
    last = err.strip().splitlines()[-1]
    check(rc == 3 and "no progress: no task got more good tries than in an earlier start "
          "(Unscored x2); rerun by hand if the cause was temporary" in last,
          f"a taskset that never scores exits 3, no progress ({last[:90]!r})")
    _, rows, _ = outputs(WORK / "noreward")
    check([(r["status"], r["error"]) for r in rows] == [("error", "Unscored")] * 2,
          "its tries are error rows, error 'Unscored'")
    n = len(stub.requests())
    rc, _, _ = run(cmd)
    check(rc == 3 and len(stub.requests()) == n + 2, "a rerun by hand still runs them, and stops again")

    sib = MODELS / "eval_sib"
    shutil.copytree(HERE / "models" / "eval_toy", sib, ignore=shutil.ignore_patterns("__pycache__"))
    (sib / "rewards.py").write_text("BONUS = 0.0\n")
    cmd = runner_cmd(WORK / "sib", None, "models.eval_sib", "--tasks", "2")
    rc, _, _ = run(cmd)
    check(rc == 0, f"an installed taskset runs without --overlay (rc={rc})")
    (sib / "rewards.py").write_text("BONUS = 0.5\n")                   # a rebuilt image
    n = len(stub.requests())
    rc, _, err = run(cmd)
    check(rc == 2 and "taskset code changed" in err and len(stub.requests()) == n,
          "a sibling module edited under an existing --out is refused")
    stub.stop()


def scenario_flaky_tail():
    print("== a flaky task needing three starts is progress, not a stop", flush=True)
    stub = Stub("tail", "--flaky-failures", "9")    # 3 failed tries of 3 requests each
    source = TOY_SOURCE()
    rows_src = source[source.index("        rows = ["):source.index("        return [")]
    two = source.replace(rows_src, '        rows = [("add-4-11", "", 4, 11), ("fault-FLAKY", "FLAKY ", 7, 8)]\n')
    check(two != source, "the two-task taskset is built")
    pkg = WORK / "tail" / "models" / "eval_tail"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(two)
    cmd = runner_cmd(WORK / "tail-out", WORK / "tail", "models.eval_tail", "--tries", "2",
                     "--concurrency", "1")
    codes = []
    for _ in range(3):
        rc, _, err = run(cmd)
        codes.append(rc)
        check("no progress" not in err, f"start {len(codes)} reports no 'no progress' (rc={rc})")
    _, rows, head = outputs(WORK / "tail-out")
    check(codes == [1, 1, 0] and head["complete"] is True,
          f"start 2 scores one of the flaky task's two tries and exits 1; start 3 completes ({codes})")
    stub.stop()


def scenario_half_fails_every_start():
    print("== a task that half-fails every start stops with 3, not 1 forever", flush=True)
    # A failed try sends 3 requests (the client retries twice), a good one 1: a cycle of 4
    # alternates failed and good tries at --concurrency 1, 4 good of 8 every start.
    stub = Stub("half", "--flaky-failures", "0", "--fail-cycle", "4")
    source = TOY_SOURCE()
    rows_src = source[source.index("        rows = ["):source.index("        return [")]
    one = source.replace(rows_src, '        rows = [("fault-FLAKY", "FLAKY ", 7, 8)]\n')
    pkg = WORK / "half" / "models" / "eval_half"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(one)
    cmd = runner_cmd(WORK / "half-out", WORK / "half", "models.eval_half", "--tries", "8",
                     "--concurrency", "1")
    codes, err = [], ""
    while not codes or codes[-1] == 1 and len(codes) < 4:
        rc, _, err = run(cmd)
        codes.append(rc)
    _, rows, _ = outputs(WORK / "half-out")
    check(codes == [1, 3] and sum(r["status"] == "scored" for r in rows) == 4
          and "no progress: no task got more good tries than in an earlier start" in err,
          f"4 good tries of 8 again on start 2 is no progress ({codes}, "
          f"{[r['status'] for r in rows]})")
    stub.stop()


def main():
    scenario_overlay_interrupt_resume()
    toy_cmd = scenario_statuses_and_redo()
    scenario_refusals(toy_cmd)
    scenario_no_progress_and_installed_code()
    scenario_flaky_tail()
    scenario_half_fails_every_start()
    print("ALL CHECKS PASSED", flush=True)


if __name__ == "__main__":
    main()
