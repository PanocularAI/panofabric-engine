"""The eval runner's bookkeeping (panoengine.eval.core): pure functions over vf-run's
traces.jsonl, no Verifiers needed. The vf-run path itself is checked in the engine
image by scripts/eval_offline_check.sh."""
import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from panoengine.eval import core


def trace(rewards=None, *, finish="stop", stop="agent_completed", is_timeout=False,
          errors=(), times=((10.0, 10.5),)):
    rewards = {"correct": (1.0, 1.0)} if rewards is None else rewards
    return {
        "rewards": {name: {"score": s, "weight": w} for name, (s, w) in rewards.items()},
        "calls": [{"finish_reason": finish, "time": {"start": a, "end": b}} for a, b in times],
        "stop_condition": stop, "is_timeout": is_timeout, "errors": list(errors),
        "ok": not errors,
    }


def episode(key="k0", h=None, *, ok=True, traces=None, is_timeout=False, errors=()):
    return {
        "id": "e", "task": {"key": key, "hash": h or f"h-{key}", "data": {"idx": 0}},
        "ok": ok, "is_timeout": is_timeout, "errors": list(errors),
        "traces": [trace()] if traces is None else traces,
        "num_input_tokens": 9, "num_output_tokens": 4,
    }


def failed(key="k0", status=500):
    err = {"type": "ProviderError", "message": "upstream said: The answer is 42",
           "status_code": status}
    return episode(key, ok=False, traces=[trace({}, finish=None, stop="provider_error",
                                                 errors=[err], times=())])


def plan(keys=("k0", "k1", "k2"), tries=2, **kw):
    return make_plan("models.x.tasks", [(k, f"h-{k}") for k in keys], tries, CONFIG, **kw)


def make_plan(taskset, tasks, tries, config, code_digest="c0", verifiers_version="0.4.1"):
    return core.make_plan(taskset, tasks, tries, config, code_digest=code_digest,
                          verifiers_version=verifiers_version)


CONFIG = {"model": "m", "base_url": "http://127.0.0.1:9/v1", "max_tokens": None,
          "temperature": 0.0, "timeout_s": None}


# ------------------------------------------------------------------ traces.jsonl

def line(ep):
    return json.dumps(ep, ensure_ascii=False).encode()   # raw UTF-8, as Verifiers writes


def test_a_torn_last_line_is_skipped_and_counted():
    good = line(episode())
    assert core.read_episodes(good + b"\n" + good + b"\n") == ([episode(), episode()], 0)
    assert core.read_episodes(good + b"\n\n" + good[:40]) == ([episode()], 1)


def test_a_last_line_torn_inside_a_utf8_character_is_torn_not_a_crash():
    ep = episode("k1")
    ep["task"]["data"]["prompt"] = "a reply \u2014 with an em dash"
    torn = line(ep)
    cut = torn.index("\u2014".encode()) + 1                     # mid-character
    assert core.read_episodes(line(episode()) + b"\n" + torn[:cut]) == ([episode()], 1)


@pytest.mark.parametrize("ch", ["\u2028", "\u2029", "\x85"])
def test_line_and_paragraph_separators_inside_a_line_do_not_split_it(ch):
    """str.splitlines splits on these too; a prompt or reply holding one is copied
    into every line of its episode."""
    odd = episode("k1")
    odd["task"]["data"]["prompt"] = f"line one{ch}line two"
    data = b"\n".join([line(episode("k0")), line(odd), line(episode("k2"))]) + b"\n"
    assert core.read_episodes(data) == ([episode("k0"), odd, episode("k2")], 0)
    assert core.read_episodes(b"\n".join([line(episode("k0")), line(odd)])) == \
        ([episode("k0"), odd], 0)


def test_an_unparseable_line_before_the_last_is_an_error():
    with pytest.raises(ValueError, match="line 1"):
        core.read_episodes(b"{oops\n" + line(episode()) + b"\n")


# ------------------------------------------------------------------ classification

@pytest.mark.parametrize("ep, status", [
    (episode(), "scored"),
    (failed(), "error"),
    (episode(traces=[]), "error"),                                  # ok but nothing ran
    (episode(traces=[trace(stop="agent_timeout", is_timeout=True)]), "timeout"),
    (episode(traces=[trace(finish="length")]), "truncated"),
    (episode(traces=[trace(times=((0, 1), (1, 2)))] ), "scored"),
    (episode(traces=[trace(stop="max_turns")]), "truncated"),      # a framework limit
    (episode(ok=False, traces=[trace(finish="length", is_timeout=True)]), "error"),
    (episode(traces=[trace(finish="length", is_timeout=True)]), "timeout"),
])
def test_each_try_status(ep, status):
    assert core.classify(ep) == status


@pytest.mark.parametrize("change", [
    {"rewards": {}},                                               # nothing recorded
    {"rewards": {"rubric": None}},                                 # no reward signal
    {"dropped": "rubric: unsure"},
    {"info": {"scoring_skipped": "my_stop"}},
])
def test_an_unscored_try_is_an_error_not_a_zero(change):
    """Counted as 0.0 it would lower the mean and count as done; as an error it drops
    out of the means and is retried on the next start."""
    t = trace()
    t.update(change)
    ep = episode(traces=[t])
    row = core.try_row(ep, 0)
    assert (row["status"], row["score"], row["error"]) == ("error", None, "Unscored")
    assert core.done_keys([row], 1) == set()


def test_truncated_counts_any_call_cut_at_its_length_limit():
    t = trace(times=((0, 1), (1, 2)))
    t["calls"][0]["finish_reason"] = "length"
    assert core.classify(episode(traces=[t])) == "truncated"


def test_a_row_scores_like_verifiers_trace_reward():
    """Trace.reward is the weighted sum of its rewards; the row's score is the mean over
    the episode's traces, and `scores` holds each reward function's weighted value."""
    ep = episode(traces=[trace({"a": (1.0, 0.5), "b": (-0.25, 1.0)}),
                         trace({"a": (0.0, 0.5), "b": (0.0, 1.0)}, times=((0, 2), (3, 4)))])
    row = core.try_row(ep, 3)
    assert row == {
        "task_key": "k0", "task_hash": "h-k0", "try": 3, "status": "scored",
        "score": pytest.approx(0.125), "scores": {"a": 0.25, "b": -0.125},
        "input_tokens": 9, "output_tokens": 4, "latency_s": 3.5, "error": None,
    }


def test_the_score_sums_per_trace_first_as_verifiers_does():
    """(0.1 + 0.2 + 0.3 + 0.6) / 2 is 0.6000000000000001; Verifiers' per-trace sums
    ((0.1 + 0.2) + (0.3 + 0.6)) / 2 give 0.6."""
    ep = episode(traces=[trace({"a": (0.1, 1.0), "b": (0.2, 1.0)}),
                         trace({"a": (0.3, 1.0), "b": (0.6, 1.0)})])
    assert core.try_row(ep, 0)["score"] == (sum([0.1, 0.2]) + sum([0.3, 0.6])) / 2 == 0.6


def test_a_timeout_keeps_the_score_verifiers_gave_it():
    row = core.try_row(episode(traces=[trace({"correct": (0.0, 1.0)}, is_timeout=True,
                                             times=())]), 0)
    assert (row["status"], row["score"], row["latency_s"]) == ("timeout", 0.0, None)


def test_an_error_row_has_no_score_and_never_the_error_message():
    row = core.try_row(failed(status=500), 0)
    assert (row["status"], row["score"], row["scores"]) == ("error", None, {})
    assert row["error"] == "ProviderError (HTTP 500)"   # the message quoted the reply
    assert core.try_row(episode(ok=False, traces=[]), 0)["error"] == "NoTrace"
    long = episode(ok=False, errors=[{"type": "E" * 400}])
    assert len(core.try_row(long, 0)["error"]) == core.ERROR_CHARS


# ------------------------------------------------------------------ merge + resume

def test_tries_are_numbered_per_task_in_the_order_they_finished():
    p = plan(("k0", "k1"))
    rows = core.merge(p, [[episode("k1"), episode("k0"), failed("k1")]])
    assert [(r["task_key"], r["try"], r["status"]) for r in rows] == [
        ("k0", 0, "scored"), ("k1", 0, "scored"), ("k1", 1, "error")]


def test_a_task_short_of_good_tries_is_redone_whole():
    """Attempt 1 got one good try of k1 (of 2): attempt 2 reran it whole, so attempt 1's
    rows for k1 are dropped and attempt 2's renumbered from 0; k0 stays from attempt 1."""
    p = plan(("k0", "k1"))
    first = [episode("k0"), episode("k0"), episode("k1"), failed("k1")]
    assert core.done_keys(core.merge(p, [first]), 2) == {"k0"}
    second = [episode("k1", traces=[trace({"correct": (0.5, 1.0)})])] * 2
    rows = core.merge(p, [first, second])
    assert [(r["task_key"], r["try"], r["score"]) for r in rows] == [
        ("k0", 0, 1.0), ("k0", 1, 1.0), ("k1", 0, 0.5), ("k1", 1, 0.5)]
    assert core.done_keys(rows, 2) == {"k0", "k1"}


def test_an_interrupted_attempt_keeps_only_what_it_finished():
    p = plan(("k0", "k1", "k2"))
    first = [episode("k0"), episode("k0"), episode("k1")]          # k1 cut short, k2 never
    rows = core.merge(p, [first])
    assert core.done_keys(rows, 2) == {"k0"}
    assert core.progress(p, rows) == "1/3 tasks done, 0 errors"


def test_errors_are_retried_but_timeouts_and_truncations_are_results():
    rows = core.merge(plan(("k0", "k1", "k2"), tries=1), [[
        failed("k0"),
        episode("k1", traces=[trace(is_timeout=True)]),
        episode("k2", traces=[trace(finish="length")]),
    ]])
    assert core.done_keys(rows, 1) == {"k1", "k2"}


@pytest.mark.parametrize("ep, why", [
    (episode("k9"), "unplanned task key"),
    (episode("k1", "h-other"), "now hashes to"),
])
def test_a_trace_off_the_plan_means_the_taskset_changed(ep, why):
    with pytest.raises(core.Refusal, match=f"taskset changed: .*{why}"):
        core.merge(plan(), [[episode("k0")], [ep]])


def test_each_attempt_pins_the_plan_and_drops_the_done_tasks():
    text = core.vf_config(out_dir="/o/attempts", run_dir="002", model="Org/M:x",
                          base_url="http://h/v1", key_env="PF_EVAL_API_KEY", tries=2,
                          concurrency=8, include=["k0", "k1", "k2"], exclude=["k0"])
    cfg = tomllib.loads(text)
    assert cfg["select"] == {"include": {"keys": ["k0", "k1", "k2"]}, "exclude": {"keys": ["k0"]}}
    assert not {"limit", "skip", "shuffle"} & set(cfg["select"])
    assert (cfg["num_rollouts"], cfg["max_concurrent"], cfg["model"]) == (2, 8, "Org/M:x")
    assert cfg["run"] == {"dir": "002"} and cfg["output_dir"] == "/o/attempts"
    assert cfg["client"] == {"base_url": "http://h/v1", "api_key_var": "PF_EVAL_API_KEY",
                             "headers": {"X-PanoFabric-Capture": "off"},
                             "timeout": {"read": core.READ_TIMEOUT_S}}
    assert cfg["env"] == {"agent": {"runtime": {"type": "subprocess"},
                                    "retries": {"max_retries": 0}},
                          "retries": {"max_retries": 0}}
    assert "sampling" not in cfg


def test_sampling_and_the_deadline_reach_vf_run_only_when_set():
    cfg = tomllib.loads(core.vf_config(
        out_dir="/o", run_dir="001", model="m", base_url="http://h/v1", key_env="X_API_KEY",
        tries=1, concurrency=1, include=["k"], exclude=[], max_tokens=64, temperature=0.0,
        timeout_s=30.0))
    assert cfg["sampling"] == {"max_tokens": 64, "temperature": 0.0}
    assert cfg["env"]["agent"]["timeout"] == {"rollout": 30.0}
    assert cfg["client"]["timeout"] == {"read": 30.0}


# ------------------------------------------------------------------ plan + header

def test_the_plan_is_fixed_and_any_change_is_refused():
    p = plan()
    assert p == {"taskset": "models.x.tasks", "tries": 2, "config": CONFIG,
                 "tasks": [["k0", "h-k0"], ["k1", "h-k1"], ["k2", "h-k2"]],
                 "code_digest": "c0", "verifiers_version": "0.4.1"}
    assert core.plan_change(p, plan()) is None
    assert "--tries changed" in core.plan_change(p, plan(tries=3))
    moved = make_plan("models.x.tasks", [("k0", "h-k0"), ("k1", "h-new"), ("k2", "h-k2")],
                      2, CONFIG)
    assert core.plan_change(p, moved) == (
        "planned tasks changed (--tasks or the taskset): 1 no longer planned, "
        "1 new or changed; 3 planned before, 3 now")
    other = make_plan("models.y", [(k, h) for k, h in p["tasks"]], 2, CONFIG)
    assert "taskset changed" in core.plan_change(p, other)
    hotter = make_plan("models.x.tasks", p["tasks"], 2, {**CONFIG, "temperature": 0.7})
    assert core.plan_change(p, hotter) == "config changed: temperature 0.0 -> 0.7"


def test_fewer_tasks_or_another_order_is_named_as_such():
    p = plan()
    assert core.plan_change(p, plan(("k0", "k1"))) == (
        "planned tasks changed (--tasks or the taskset): 1 no longer planned, "
        "0 new or changed; 3 planned before, 2 now")
    assert core.plan_change(p, plan(("k2", "k1", "k0"))) == \
        "taskset changed: the planned tasks come in another order"


def test_changed_taskset_code_or_verifiers_is_refused():
    """task.hash covers the task data, not the reward, harness or tool code: an edited
    reward function would otherwise mix two scorers in one eval."""
    assert "taskset code changed" in core.plan_change(plan(), plan(code_digest="c1"))
    assert core.plan_change(plan(), plan(verifiers_version="0.5.0")) == \
        "Verifiers version changed: 0.4.1 -> 0.5.0"


def test_concurrency_is_not_part_of_the_plan():
    assert make_plan("t", [("k", "h")], 1, {**CONFIG, "concurrency": 2}) == \
        make_plan("t", [("k", "h")], 1, {**CONFIG, "concurrency": 64})


def test_a_taskset_with_duplicate_keys_or_no_tasks_is_refused():
    with pytest.raises(core.Refusal, match="duplicate"):
        make_plan("t", [("k", "h1"), ("k", "h2")], 1, CONFIG)
    with pytest.raises(core.Refusal, match="no tasks"):
        make_plan("t", [], 1, CONFIG)


@pytest.mark.parametrize("vf_status, wrote, complete, progressed, code", [
    (None, False, True, False, 0),     # nothing left to run
    (0, True, True, True, 0),
    (1, True, False, True, 1),         # some tries errored, others finished: rerun
    (None, False, False, False, 1),    # cannot happen today; a rerun is the safe answer
    (130, True, False, False, 130),
    (130, False, False, False, 130),
    (130, True, True, True, 0),        # interrupted after the last try was written
    (1, False, False, False, 3),       # crashed before writing anything
    ("bad config", False, False, False, 3),
    (0, False, False, False, 2),       # ran, matched none of the planned keys
    (1, True, False, False, 3),        # no progress
    (0, True, False, False, 3),        # e.g. every try unscored, which vf-run calls ok
])
def test_exit_status(vf_status, wrote, complete, progressed, code):
    assert core.exit_status(vf_status, wrote, complete, progressed) == code


def test_progress_is_a_task_done_or_more_good_tries_than_any_earlier_start():
    """A flaky task can score one of its tries without finishing: progress, once. The
    same count again is not, as the task's tries are redone whole every start."""
    one, two = [episode("k1"), failed("k1"), failed("k1")], [episode("k1")] * 2 + [failed("k1")]
    assert core.made_progress({"k0"}, {"k0"}, [], one)
    assert core.made_progress({"k0"}, {"k0"}, [one], two)
    assert not core.made_progress({"k0"}, {"k0"}, [two, one], two)       # the best of all earlier
    assert not core.made_progress({"k0"}, {"k0"}, [], [failed("k1")] * 3)
    assert not core.made_progress(set(), set(), [], [episode("k1", traces=[trace({})])])  # unscored
    assert core.made_progress({"k0"}, {"k0", "k1"}, [two], two)           # done grew


def starts(monkeypatch, out, tries, writes, *, crash=False, limit=20):
    """Exit statuses of the runner, start after start while they are 1, with vf-run faked:
    it writes ``writes(pending_keys, start_number)`` as its traces, then raises or exits 1."""
    import panoengine.eval.__main__ as runner

    def vf_run(config, taskset_id):
        select = tomllib.loads(config.read_text())["select"]
        pending = [k for k in select["include"]["keys"] if k not in select["exclude"]["keys"]]
        (config.parent / "traces.jsonl").write_bytes(
            b"".join(line(ep) + b"\n" for ep in writes(pending, int(config.parent.name))))
        if crash:
            raise RuntimeError("interception server died")
        return 1

    monkeypatch.setenv("PF_EVAL_API_KEY", "sk-test")
    monkeypatch.setattr(runner, "_prepare", lambda args: ("models.x.tasks", plan(tries=tries)))
    monkeypatch.setattr(runner, "_vf_run", vf_run)
    argv = ["--taskset", "models.x.tasks", "--base-url", CONFIG["base_url"], "--model", "m",
            "--out", str(out)]
    codes = []
    while not codes or codes[-1] == 1 and len(codes) < limit:
        codes.append(runner.main(argv))
    return codes


def test_a_vf_run_crash_is_resumable_only_if_it_wrote_a_good_try(tmp_path, monkeypatch, capsys):
    """vf-run raising (not exiting) after it wrote some episodes, start after start."""
    for name, writes, codes in [
        ("good", lambda pending, n: [episode(pending[0])], [1, 1, 0]),
        ("errors", lambda pending, n: [failed(k) for k in pending], [3]),
        ("nothing", lambda pending, n: [], [3]),
    ]:
        assert starts(monkeypatch, tmp_path / name, 1, writes, crash=True) == codes, name
    err = capsys.readouterr().err
    assert "no progress: no task got more good tries than in an earlier start (ProviderError " \
           "(HTTP 500) x3); rerun by hand if the cause was temporary" in err
    assert "not retryable: RuntimeError: interception server died" in err


def test_a_task_that_half_fails_every_start_stops_and_one_that_improves_finishes(
        tmp_path, monkeypatch, capsys):
    """--tries 8: four good tries every start is progress once, then no progress (3),
    not an exit 1 forever. One more good try each start is progress up to done: at most
    ``tries`` starts."""
    half = lambda pending, n: [episode(k) for k in pending] * 4 + [failed(k) for k in pending] * 4
    assert starts(monkeypatch, tmp_path / "half", 8, half) == [1, 3]
    assert "no progress: no task got more good tries than in an earlier start" \
        in capsys.readouterr().err
    better = lambda pending, n: [episode(k) for k in pending] * n + [failed(k) for k in pending] * (8 - n)
    assert starts(monkeypatch, tmp_path / "better", 8, better) == [1] * 7 + [0]


def test_error_classes_name_the_commonest_errors():
    rows = core.merge(plan(("k0", "k1", "k2"), tries=1), [[
        failed("k0"), failed("k1", 503), episode("k2", traces=[trace({})])]])
    assert core.error_classes(rows) == \
        "ProviderError (HTTP 500) x1, ProviderError (HTTP 503) x1, Unscored x1"
    assert core.error_classes([]) == "none"


def test_the_header():
    p = plan(("k1", "k0"))
    head = core.header(p, verifiers_version="0.4.1", concurrency=4,
                       started_at="2026-01-01T00:00:00+00:00", finished_at=None, complete=False)
    assert head == {
        "taskset": "models.x.tasks",
        "taskset_fingerprint": core.fingerprint(["h-k0", "h-k1"]),
        "verifiers_version": "0.4.1", "model": "m", "base_url": "http://127.0.0.1:9/v1",
        "tasks": 2, "tries": 2,
        "config": {"max_tokens": None, "temperature": 0.0, "timeout_s": None, "concurrency": 4},
        "started_at": "2026-01-01T00:00:00+00:00", "finished_at": None, "complete": False,
    }


def test_the_fingerprint_is_sha256_of_the_sorted_hashes():
    import hashlib

    assert core.fingerprint(["b", "a"]) == core.fingerprint(["a", "b"]) == \
        hashlib.sha256(b"a\nb").hexdigest()


# ------------------------------------------------------------------ refusals

@pytest.mark.parametrize("name, env, why", [
    ("PF_EVAL_TOKEN", {"PF_EVAL_TOKEN": "k"}, "must contain API_KEY"),
    ("PF_EVAL_API_KEY", {}, "unset or empty"),
    ("PF_EVAL_API_KEY", {"PF_EVAL_API_KEY": ""}, "unset or empty"),
])
def test_the_key_var_must_be_set_and_named_api_key(name, env, why):
    with pytest.raises(core.Refusal, match=why):
        core.check_key_env(name, env)


def test_a_set_api_key_var_passes_and_is_never_echoed():
    core.check_key_env("my_api_key", {"my_api_key": "sk-secret"})
    with pytest.raises(core.Refusal) as e:
        core.check_key_env("PF_EVAL_API_KEY", {"OTHER_API_KEY": "sk-secret"})
    assert "sk-secret" not in str(e.value)


@pytest.mark.parametrize("url", ["https://u:p@host/v1", "https://u@host/v1", "ftp://h/v1",
                                 "host/v1", "https://h/v1?api-key=x", "https://h/v1#x",
                                 "https://h/v1?"])
def test_a_base_url_with_credentials_a_query_or_no_http_scheme_is_refused(url):
    with pytest.raises(core.Refusal):
        core.check_base_url(url)


def _overlay(root, files):
    for rel, text in files.items():
        path = root / "models" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


def test_an_overlay_is_copied_into_the_image_venv_only(tmp_path, monkeypatch):
    overlay = _overlay(tmp_path / "ov", {"pkg/__init__.py": "x = 1\n", "pkg/sub/m.py": "y = 2\n"})
    host = tmp_path / "host-venv" / "models"
    host.mkdir(parents=True)
    with pytest.raises(core.Refusal, match="outside the engine image's venv"):
        core.install_overlay(overlay, host, allow_install=False)
    assert not (host / "pkg").exists()

    monkeypatch.setattr(core, "IMAGE_VENV", tmp_path / "venv")
    models = tmp_path / "venv" / "lib" / "models"
    models.mkdir(parents=True)
    assert core.install_overlay(overlay, models, allow_install=False) == [models / "pkg"]
    assert (models / "pkg" / "sub" / "m.py").read_text() == "y = 2\n"
    assert core.install_overlay(overlay, host, allow_install=True) == [host / "pkg"]


def test_reinstalling_the_same_overlay_is_a_no_op_despite_bytecode(tmp_path):
    overlay = _overlay(tmp_path / "ov", {"pkg/__init__.py": "x = 1\n"})
    models = tmp_path / "models"
    models.mkdir()
    core.install_overlay(overlay, models, allow_install=True)
    (models / "pkg" / "__pycache__").mkdir()      # the first start imported it
    (models / "pkg" / "__pycache__" / "__init__.cpython-312.pyc").write_bytes(b"\0")
    assert core.install_overlay(overlay, models, allow_install=True) == []   # nothing new


def test_a_package_another_runner_claims_meanwhile_is_never_removed(tmp_path, monkeypatch):
    """Between the existence check and the copy a second runner in the same container
    may create the package: the claim fails and only this call's own copies go."""
    overlay = _overlay(tmp_path / "ov", {"a/__init__.py": "", "pkg/__init__.py": "x = 1\n"})
    models = tmp_path / "models"
    models.mkdir()
    real_mkdir = Path.mkdir

    def racing_mkdir(self, *args, **kwargs):
        if self == models / "pkg":
            real_mkdir(self)
            (self / "theirs.py").write_text("")
        return real_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", racing_mkdir)
    with pytest.raises(FileExistsError):
        core.install_overlay(overlay, models, allow_install=True)
    assert sorted(p.name for p in models.iterdir()) == ["pkg"]
    assert [p.name for p in (models / "pkg").iterdir()] == ["theirs.py"]


def test_a_copy_that_fails_midway_is_removed(tmp_path):
    overlay = _overlay(tmp_path / "ov", {"good/__init__.py": "", "pkg/__init__.py": "x = 1\n"})
    (overlay / "models" / "pkg" / "data.json").symlink_to(tmp_path / "missing.json")
    models = tmp_path / "models"
    models.mkdir()
    (models / "kept").mkdir()                                       # not ours: untouched
    with pytest.raises(OSError):
        core.install_overlay(overlay, models, allow_install=True)
    assert sorted(p.name for p in models.iterdir()) == ["kept"]


@pytest.mark.parametrize("module, file, root", [
    ("models.pkg.tasks", "models/pkg/tasks.py", "models/pkg"),
    ("models.pkg", "models/pkg/__init__.py", "models/pkg"),
    ("models.pkg.sub.tasks", "models/pkg/sub/tasks.py", "models/pkg"),
    ("lib.rl.tasks", "lib/rl/tasks.py", "lib"),
    ("toy", "toy/__init__.py", "toy"),
    ("toy_tasks", "toy_tasks.py", "toy_tasks.py"),
])
def test_an_installed_tasksets_code_is_its_top_level_package(module, file, root):
    site = Path("/site")
    assert core.taskset_root(module, site / file) == site / root


def test_the_installed_taskset_digest_covers_sibling_modules(tmp_path):
    """A reward helper next to the taskset module, edited in a rebuilt image, must
    change the digest; an installed one-package overlay digests as the overlay did."""
    overlay = _overlay(tmp_path / "ov", {"pkg/__init__.py": "", "pkg/tasks.py": "T = 1\n",
                                         "pkg/rewards.py": "R = 1\n"})
    pkg = overlay / "models" / "pkg"
    before = core.taskset_digest("models.pkg.tasks", pkg / "tasks.py")
    assert before == core.overlay_digest(overlay)
    (pkg / "rewards.py").write_text("R = 2\n")
    assert core.taskset_digest("models.pkg.tasks", pkg / "tasks.py") != before
    single = tmp_path / "toy_tasks.py"
    single.write_text("T = 1\n")
    assert core.taskset_digest("toy_tasks", single) == core.code_digest({"toy_tasks.py": b"T = 1\n"})


def test_the_overlay_digest_follows_its_files_not_its_bytecode(tmp_path):
    overlay = _overlay(tmp_path / "ov", {"pkg/__init__.py": "x = 1\n", "pkg/r.py": "R = 1\n"})
    before = core.overlay_digest(overlay)
    (overlay / "models" / "pkg" / "__pycache__").mkdir()
    (overlay / "models" / "pkg" / "__pycache__" / "r.cpython-312.pyc").write_bytes(b"\0")
    assert core.overlay_digest(overlay) == before
    (overlay / "models" / "pkg" / "r.py").write_text("R = 2\n")    # a reward edited
    assert core.overlay_digest(overlay) != before


def test_a_differing_installed_package_is_refused_and_nothing_is_copied(tmp_path):
    models = tmp_path / "models"
    _overlay(tmp_path, {"pkg/__init__.py": "x = 1\n"})            # tmp_path/models/pkg
    overlay = _overlay(tmp_path / "ov", {"new/__init__.py": "", "pkg/__init__.py": "x = 2\n"})
    with pytest.raises(core.Refusal, match="differs"):
        core.install_overlay(overlay, models, allow_install=True)
    assert (models / "pkg" / "__init__.py").read_text() == "x = 1\n"
    assert not (models / "new").exists()


def test_an_overlay_without_a_models_package_is_refused(tmp_path):
    (tmp_path / "ov").mkdir()
    with pytest.raises(core.Refusal, match="holds no models/<pkg>/"):
        core.install_overlay(tmp_path / "ov", tmp_path, allow_install=True)


def test_output_files_are_readable_by_everyone(tmp_path):
    """The runner may run as root in its container; the user uploads the files."""
    path = tmp_path / "eval.json"
    core.write_atomic(path, "{}\n")
    core.write_atomic(path, "{}\n")
    assert (path.stat().st_mode & 0o777, path.read_text()) == (0o644, "{}\n")
    assert [p.name for p in tmp_path.iterdir()] == ["eval.json"]


def test_the_bookkeeping_imports_neither_verifiers_nor_torchtitan():
    code = ("import sys, panoengine.eval.core; "
            "print(sorted({m.split('.')[0] for m in sys.modules} & {'verifiers', 'torchtitan', 'torch'}))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


# ------------------------------------------------------------------ task checks

def checked(gold="valid", noop="valid", reward=0.0, error_type=None):
    """One vf-validate row of mode ``all``."""
    return {"gold": {"reason": gold, "error_type": error_type},
            "noop": {"reason": noop, "reward": reward, "error_type": error_type}}


@pytest.mark.parametrize(("runs", "status", "why"), [
    ([checked()] * 3, "ok", None),
    ([checked(gold="invalid")] * 3, "broken", "the reference answer does not pass"),
    ([checked(noop="invalid", reward=1.0)] * 3, "broken", "an empty answer passes (reward 1)"),
    ([checked(gold="error", error_type="KeyError")] * 2, "broken",
     "the reference answer: the check raised KeyError"),
    ([checked(noop="timeout", reward=None)] * 2, "broken", "an empty answer: the check timed out"),
    ([checked(), checked(gold="invalid"), checked()], "flaky",
     "the reference answer: valid x2, invalid x1"),
    ([checked(reward=0.0), checked(reward=0.5)], "flaky",
     "an empty answer: valid (reward 0) x1, valid (reward 0.5) x1"),
    ([checked(reward=0.0), checked(reward=-0.0)], "ok", None),
    ([checked(gold="unchecked")] * 3, "unchecked",
     "no reference answer (the task has no validate())"),
    ([checked(gold="unchecked", noop="invalid", reward=1.0)] * 3, "broken",
     "an empty answer passes (reward 1)"),
    ([checked(gold="invalid"), checked(gold="invalid", reward=0.5)], "broken",
     "the reference answer does not pass"),
    # A check that never passes is broken, even when it fails in different ways.
    ([checked(gold="invalid"), checked(gold="error", error_type="KeyError")], "broken",
     "the reference answer: no run passes the check (invalid x1, error x1)"),
    ([checked(noop="invalid", reward=1.0), checked(noop="timeout", reward=None)], "broken",
     "an empty answer: no run passes the check (invalid (reward 1) x1, timeout x1)"),
])
def test_a_tasks_check_status_comes_from_all_its_runs(runs, status, why):
    assert core.check_status(runs) == (status, why)


# ------------------------------------------------------------------ difficulty filter

def scored(key, scores, errors=0):
    return ([{"task_key": key, "task_hash": f"h-{key}", "status": "scored", "score": s}
             for s in scores]
            + [{"task_key": key, "task_hash": f"h-{key}", "status": "error", "score": None}]
            * errors)


def test_tasks_solved_only_some_of_the_time_are_kept():
    rows = (scored("easy", [1.0] * 8) + scored("seven", [1.0] * 7 + [0.2])
            + scored("six", [1.0] * 6 + [0.0, 0.5], errors=3) + scored("one", [1.0] + [0.0] * 7)
            + scored("never", [0.9] * 8) + scored("partial", [0.5] * 6 + [0.0] * 2))
    kept, counts = core.by_difficulty(rows, solved_score=1.0, max_rate=0.75, min_solves=1)
    # "partial" is never solved, but its scores differ: its group still teaches something.
    assert [k["task_key"] for k in kept] == ["six", "one", "partial"]
    assert kept[0] == {"task_key": "six", "task_hash": "h-six", "solves": 6, "tries": 8,
                       "mean_score": 6.5 / 8}
    assert counts == {"kept": 3, "too_easy": 2, "too_hard": 1}
    kept, counts = core.by_difficulty(rows, solved_score=0.9, max_rate=1.0, min_solves=0)
    assert len(kept) == 6 and counts["kept"] == 6


def test_the_filter_runs_the_eval_with_8_tries_then_writes_the_kept_tasks(tmp_path, monkeypatch):
    import panoengine.eval.__main__ as runner
    from panoengine.eval import filter as difficulty

    solved = {"k0": 8, "k1": 3, "k2": 0}   # tries out of 8 that score 1

    def vf_run(config, taskset_id):
        tries = tomllib.loads(config.read_text())["num_rollouts"]
        (config.parent / "traces.jsonl").write_bytes(b"".join(
            line(episode(key, traces=[trace({"correct": (float(n < solved[key]), 1.0)})])) + b"\n"
            for key in solved for n in range(tries)))
        return 0

    monkeypatch.setenv("PF_EVAL_API_KEY", "sk-test")
    monkeypatch.setattr(runner, "_prepare",
                        lambda args: ("models.x.tasks", plan(tries=args.tries)))
    monkeypatch.setattr(runner, "_vf_run", vf_run)
    argv = ["--taskset", "models.x.tasks", "--base-url", CONFIG["base_url"], "--model", "m",
            "--out", str(tmp_path)]
    assert difficulty.main(argv) == 0
    kept = [json.loads(x) for x in (tmp_path / "kept.jsonl").read_text().splitlines()]
    assert [(k["task_key"], k["solves"], k["tries"]) for k in kept] == [("k1", 3, 8)]
    # A finished eval is only filtered again.
    monkeypatch.setattr(runner, "_vf_run", lambda *a: pytest.fail("ran the eval again"))
    assert difficulty.main([*argv, "--min-solves", "0"]) == 0
    assert len((tmp_path / "kept.jsonl").read_text().splitlines()) == 2


def test_the_filter_refuses_more_min_solves_than_tries(tmp_path, capsys):
    from panoengine.eval import filter as difficulty

    argv = ["--taskset", "models.x.tasks", "--base-url", CONFIG["base_url"], "--model", "m",
            "--out", str(tmp_path), "--tries", "2", "--min-solves", "3"]
    assert difficulty.main(argv) == 2
    assert "no task could be kept" in capsys.readouterr().err
    assert not any(tmp_path.iterdir())


_CHECKED = '''
import verifiers.v1 as vf
from panoengine.train.rl.harness import AgentHarness

CALLS = {}

class CheckedTask(vf.Task[vf.TaskData]):
    @vf.reward(weight=1.0)
    async def correct(self, trace: vf.Trace) -> float:
        return float(self.data.idx == 1 or bool(trace.info.get("answer")))  # 1: empty passes

    async def validate(self, trace: vf.Trace) -> bool | None:
        idx = self.data.idx
        CALLS[idx] = CALLS.get(idx, 0) + 1
        if idx == 4:
            return None                        # no reference answer
        if idx == 3 and CALLS[idx] > 1:
            return False                       # passes on the first run only
        trace.info["answer"] = idx != 2        # 2: a reference answer the grader fails
        await self.score(trace)
        return trace.reward >= 1.0

class CheckedTaskset(vf.Taskset[CheckedTask, vf.TasksetConfig]):
    def load(self):
        return [CheckedTask(vf.TaskData(prompt=f"task {i}"), self.config.task) for i in range(5)]

class CheckedHarness(AgentHarness):
    pass

__all__ = ["CheckedTaskset", "CheckedHarness"]
'''


def test_validate_finds_broken_and_flaky_graders_and_exits_1(tmp_path, monkeypatch, capsys):
    pytest.importorskip("verifiers")
    from panoengine.eval import validate

    (tmp_path / "pf_checked_tasks.py").write_text(_CHECKED)
    monkeypatch.syspath_prepend(str(tmp_path))
    out = tmp_path / "out"
    assert validate.main(["--taskset", "pf_checked_tasks", "--out", str(out)]) == 1
    checks = [json.loads(x) for x in (out / "checks.jsonl").read_text().splitlines()]
    assert [(c["index"], c["status"]) for c in checks] == [
        (0, "ok"), (1, "broken"), (2, "broken"), (3, "flaky"), (4, "unchecked")]
    assert checks[1]["why"] == "an empty answer passes (reward 1)"
    assert checks[2]["why"] == "the reference answer does not pass"
    printed = capsys.readouterr().out
    assert "5 tasks, each check run 3 times: 1 ok, 2 broken, 1 flaky, 1 unchecked" in printed
    assert sorted(p.name for p in out.iterdir()) == ["checks.jsonl", "run-1", "run-2", "run-3"]
    # --tasks takes the first N, which all pass.
    assert validate.main(["--taskset", "pf_checked_tasks", "--out", str(out), "--tasks", "1",
                          "--tries", "1"]) == 0


def test_validate_refuses_a_taskset_that_changes_between_runs(tmp_path, monkeypatch, capsys):
    pytest.importorskip("verifiers")
    from panoengine.eval import validate
    from panoengine.train.rl import harness

    def rows(key):
        return [{"task_position": 0, "task_key": key, "index": 0, "name": None,
                 "gold": {"reason": "valid"}, "noop": {"reason": "valid", "reward": 0.0}}]

    monkeypatch.setattr(harness, "local_taskset_id", lambda module: module)
    monkeypatch.setattr(validate, "_check", lambda taskset_id, args: [rows("a"), rows("b")])
    assert validate.main(["--taskset", "x", "--out", str(tmp_path)]) == 2
    assert "task 0 changed between runs" in capsys.readouterr().err
    assert not (tmp_path / "checks.jsonl").exists()


_ENDLESS = """
import itertools
import verifiers.v1 as vf
from panoengine.train.rl.harness import AgentHarness

class EndlessTaskset(vf.Taskset[vf.Task[vf.TaskData], vf.TasksetConfig]):
    INFINITE = True

    def load(self):
        return (vf.Task(vf.TaskData(prompt=f"task {i}")) for i in itertools.count())

class EndlessHarness(AgentHarness):
    pass

__all__ = ["EndlessTaskset", "EndlessHarness"]
"""

_BOXED = """
import verifiers.v1 as vf
from panoengine.train.rl.harness import AgentHarness

class BoxedTask(vf.Task[vf.TaskData]):
    NEEDS_CONTAINER = True

class BoxedTaskset(vf.Taskset[BoxedTask, vf.TasksetConfig]):
    def load(self):
        return [BoxedTask(vf.TaskData(prompt="task"), self.config.task)]

class BoxedHarness(AgentHarness):
    pass

__all__ = ["BoxedTaskset", "BoxedHarness"]
"""


@pytest.mark.parametrize(("module", "source", "refusal"), [
    ("pf_endless_tasks", _ENDLESS, "never runs out of tasks: pass --tasks N"),
    ("pf_boxed_tasks", _BOXED, "needs a container; validate runs tasks only as local"),
])
def test_validate_refuses_in_its_own_words(tmp_path, monkeypatch, capsys, module, source, refusal):
    pytest.importorskip("verifiers")
    from panoengine.eval import validate

    (tmp_path / f"{module}.py").write_text(source)
    monkeypatch.syspath_prepend(str(tmp_path))
    assert validate.main(["--taskset", module, "--out", str(tmp_path / "out")]) == 2
    err = capsys.readouterr().err
    assert refusal in err and "--runtime.type" not in err and " -n" not in err
