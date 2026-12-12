"""The eval runner's bookkeeping (panoengine.eval.core): pure functions over vf-run's
traces.jsonl, no Verifiers needed. The vf-run path itself is checked in the engine
image by scripts/eval_offline_check.sh."""
import json
import subprocess
import sys
import tomllib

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


def plan(keys=("k0", "k1", "k2"), tries=2):
    return core.make_plan("models.x.tasks", [(k, f"h-{k}") for k in keys], tries, CONFIG)


CONFIG = {"model": "m", "base_url": "http://127.0.0.1:9/v1", "max_tokens": None,
          "temperature": 0.0, "timeout_s": None}


# ------------------------------------------------------------------ traces.jsonl

def test_a_torn_last_line_is_skipped_and_counted():
    good = json.dumps(episode())
    assert core.read_episodes(f"{good}\n{good}\n") == ([episode(), episode()], 0)
    assert core.read_episodes(f"{good}\n\n{good[:40]}") == ([episode()], 1)


def test_an_unparseable_line_before_the_last_is_an_error():
    with pytest.raises(ValueError, match="line 1"):
        core.read_episodes(f"{{oops\n{json.dumps(episode())}\n")


# ------------------------------------------------------------------ classification

@pytest.mark.parametrize("ep, status", [
    (episode(), "scored"),
    (failed(), "error"),
    (episode(traces=[]), "error"),                                  # ok but nothing ran
    (episode(traces=[trace(stop="agent_timeout", is_timeout=True)]), "timeout"),
    (episode(is_timeout=True), "timeout"),                         # the env's own deadline
    (episode(traces=[trace(finish="length")]), "truncated"),
    (episode(traces=[trace(times=((0, 1), (1, 2)))] ), "scored"),
    (episode(traces=[trace(stop="max_turns")]), "truncated"),      # a framework limit
    (episode(ok=False, traces=[trace(finish="length", is_timeout=True)]), "error"),
    (episode(traces=[trace(finish="length", is_timeout=True)]), "timeout"),
])
def test_each_try_status(ep, status):
    assert core.classify(ep) == status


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
                             "headers": {"X-PanoFabric-Capture": "off"}}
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


# ------------------------------------------------------------------ plan + header

def test_the_plan_is_fixed_and_any_change_is_refused():
    p = plan()
    assert p == {"taskset": "models.x.tasks", "tries": 2, "config": CONFIG,
                 "tasks": [["k0", "h-k0"], ["k1", "h-k1"], ["k2", "h-k2"]]}
    assert core.plan_change(p, plan()) is None
    assert "--tries changed" in core.plan_change(p, plan(tries=3))
    assert "taskset changed" in core.plan_change(p, plan(("k0", "k1")))
    moved = core.make_plan("models.x.tasks", [("k0", "h-k0"), ("k1", "h-new"), ("k2", "h-k2")],
                           2, CONFIG)
    assert "taskset changed: 1 planned task" in core.plan_change(p, moved)
    other = core.make_plan("models.y", [(k, h) for k, h in p["tasks"]], 2, CONFIG)
    assert "taskset changed" in core.plan_change(p, other)
    hotter = core.make_plan("models.x.tasks", p["tasks"], 2, {**CONFIG, "temperature": 0.7})
    assert core.plan_change(p, hotter) == "config changed: temperature 0.0 -> 0.7"


def test_concurrency_is_not_part_of_the_plan():
    assert core.make_plan("t", [("k", "h")], 1, {**CONFIG, "concurrency": 2}) == \
        core.make_plan("t", [("k", "h")], 1, {**CONFIG, "concurrency": 64})


def test_a_taskset_with_duplicate_keys_or_no_tasks_is_refused():
    with pytest.raises(core.Refusal, match="duplicate"):
        core.make_plan("t", [("k", "h1"), ("k", "h2")], 1, CONFIG)
    with pytest.raises(core.Refusal, match="no tasks"):
        core.make_plan("t", [], 1, CONFIG)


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


@pytest.mark.parametrize("url", ["https://u:p@host/v1", "https://u@host/v1", "ftp://h/v1", "host/v1"])
def test_a_base_url_with_credentials_or_no_http_scheme_is_refused(url):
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
    assert core.install_overlay(overlay, models, allow_install=False) == ["pkg"]
    assert (models / "pkg" / "sub" / "m.py").read_text() == "y = 2\n"
    assert core.install_overlay(overlay, host, allow_install=True) == ["pkg"]


def test_reinstalling_the_same_overlay_is_a_no_op_despite_bytecode(tmp_path):
    overlay = _overlay(tmp_path / "ov", {"pkg/__init__.py": "x = 1\n"})
    models = tmp_path / "models"
    models.mkdir()
    core.install_overlay(overlay, models, allow_install=True)
    (models / "pkg" / "__pycache__").mkdir()      # the first start imported it
    (models / "pkg" / "__pycache__" / "__init__.cpython-312.pyc").write_bytes(b"\0")
    assert core.install_overlay(overlay, models, allow_install=True) == ["pkg"]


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


def test_the_bookkeeping_imports_neither_verifiers_nor_torchtitan():
    code = ("import sys, panoengine.eval.core; "
            "print(sorted({m.split('.')[0] for m in sys.modules} & {'verifiers', 'torchtitan', 'torch'}))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
