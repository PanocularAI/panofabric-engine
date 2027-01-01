# RL for a tool-calling agent — your agent loop, our trainer

This is the template for `kind: rl` when the agent loop must stay **your** code:
a harness that talks to an OpenAI-compatible endpoint, calls tools across several
turns, and is scored afterwards. The package is uploaded as a workspace **code
overlay**, like any custom model.

The task itself is a toy: each episode names 3-10 parcels, the agent looks up
their weights (in mixed units) with one tool and submits the total in kilograms
with another, and the reward is how close the total is, minus a penalty per
malformed tool call.

```
models/rl_tool_agent/
  __init__.py           what the overlay is                       (required member)
  config_registry.py    the presets: engine Qwen3.5 presets + this task  (required member)
  parcels.py            the task, its rewards, and the agent loop
spec.yaml               the run (Qwen3.5-9B, one H100:8 island, rl_solo)
```

## How the episode runs

```
your agent loop ── openai.AsyncOpenAI(base_url=<interception>) ──┐
   (ParcelHarness.run_agent)                                     │  every turn recorded
                                                                 ▼  token-exact
                         Verifiers interception server ──► the live policy (vLLM, current weights)
                                                                 │
finished trace ──► @vf.reward methods (Reward, tool errors) ──► GRPO update ──► new weights
```

- The loop is ordinary OpenAI-client code. It never sees a URL of yours: the
  `client` it is handed already points at the interception server, which records
  each request/response as tokens and forwards it to the generator. A call made
  through any other client is invisible to training.
- Tool calls in the replies are parsed by the Qwen3.5 renderer (its XML
  `<function=…><parameter=…>` format), so `reply.tool_calls` is populated the same
  way a `--tool-call-parser qwen3_coder` server would populate it. No vLLM parser
  is involved in training.
- Rewards are `@vf.reward` methods on the task. They read what the loop stored in
  `trace.info` (here: the submitted total and the number of malformed calls). The
  episode's reward is their weighted sum.

## Adapting it

1. Replace `ParcelTaskset.load()` with your tasks (one `TaskData` per episode; put
   anything your loop or rewards need on it as fields).
2. Replace `ParcelHarness.run_agent` with your loop. Keep using the `client` and
   `model` it is given. Tools run wherever your loop runs them — calls out to your
   own services work as long as the island can reach them.
3. Replace the `@vf.reward` methods. They run after the loop, on the same trace.
4. Keep `__all__ = [<Taskset>, <Harness>]` in that module: Verifiers loads the
   harness from the taskset's module, and the engine refuses a taskset module
   that exports none (Verifiers would otherwise fall back to a shell harness).

Budget: `SEQ_LEN` bounds the whole conversation (prompt, tool schemas, every turn
and tool result). Raise it with the turn count, and the generator's
`sampling.max_tokens` with the length of one reply.

## How your rewards run

Reward code (`@vf.reward` and `@vf.metric` methods, or the `RewardFn`s of a `Rubric`)
runs in a process of its own beside each rollout worker. A reward that raises, never
returns, eats memory or crashes costs its rollout the reward; the run goes on. Each
window's log line says how many rollouts had no computed reward. If no reward can be
computed for 10 minutes, the run ends and says why.

What such a rollout gets instead, when the rubric sets no `error_reward`:

- **The reward raised, or its process crashed:** the mean of its group. Its advantage is 0,
  so it teaches nothing. (A Verifiers reward that raises scores 0.)
- **The reward took too long or too much memory:** 0. The answer may well be the cause.

| Setting | Default | |
|---|---|---|
| `rewards.timeout_s` | 120 | Longest one reward may take. The log shows where a stopped one was. A Verifiers task that sets a scoring limit is held to that one. |
| `rewards.memory_gb` | 16 | Most memory for all rewards of one rollout worker and the programs they start. |
| `rewards.env` | none | Environment variables your rewards need. |
| `rewards.in_process` | off | Run rewards inside the rollout worker, without limits, as earlier versions did. |

Set them as flags (`--rewards.timeout_s=30`) or in your preset (`cfg.rewards.timeout_s = 30`).

- **Secrets.** Rewards do not get the run's environment variables, only ordinary ones such
  as `PATH`. Name what a judge needs: `cfg.rewards.env = ["JUDGE_API_KEY"]`. Code that
  reads a variable with a default (`os.environ.get("X", "...")`) gets the default, without
  an error.
- **Waiting.** Time a reward waits in a queue of its own counts against its limit: for a
  semaphore, or for a free thread of `asyncio.to_thread`.
- **GPU.** Rewards see none. For a reward model, name one that neither the trainer nor a
  generator uses: `cfg.rewards.env = ["CUDA_VISIBLE_DEVICES=7"]`.
- **State.** What a reward keeps between calls stays, until the process is replaced: after a
  crash, a limit that it cannot be freed from, or three rewards in a row that took too long.
  A reward must be able to start again, and may run twice for one rollout.
- **Changes to the rollout.** A reward can add log entries and metrics (`Mean`, `Max`,
  `Min`, `Sum`, `Std`, `SummaryStats`, `NoReduce`); a Verifiers reward `trace.info`,
  metrics and `trace.drop`. Other changes, and objects shared with your agent
  loop through a module, stay on their side.
- **What is not contained.** Your agent loop, tools, environments and datasets run in the
  run's own processes. So do Verifiers rewards that take the episode's `runtime` when that
  is Docker or another sandbox (the log says so once). Rewards run as the same user: they
  can use the network and read that user's files, so keep credentials files off the machine
  if a reward runs code the model wrote. `sudo`, and a sandbox that mounts file systems
  (bubblewrap), need `rewards.in_process`. If the rollout worker itself is killed, programs
  that a reward had started can go on running.

## Before a run: check the grader, keep the tasks worth training on

Both commands run in the engine image with the overlay mounted, like the eval runner
(`python -m panoengine.eval`). Like it, they import the taskset and run its code and
graders with your rights and your environment (all but variables whose names contain
`API_KEY`, so an `HF_TOKEN` or `AWS_*` reaches the task's code). Run them only on a taskset
you trust, in a container; validate needs no network, so give it `--network none`.

**Check the grader.** With no model, `python -m panoengine.eval.validate` scores each
task's reference answer (the task's `validate()` method; `ParcelTask.validate` submits the
exact total) and an empty answer, three times each (`--tries`). The reference answer must
pass and the empty one must not reach a reward of 1. It counts and lists the tasks that are
broken (a check fails every time), flaky (the grader answers differently on the same answer)
and unchecked (no `validate()`), writes `checks.jsonl`, and exits 1 when a task is broken.

```bash
docker run --rm --network none -v "$PWD:/overlay:ro" -v "$PWD/validate-out:/out" \
  --entrypoint python <engine image> -m panoengine.eval.validate \
  --overlay /overlay --taskset models.rl_tool_agent.parcels --out /out
# 512 tasks, each check run 3 times: 512 ok, 0 broken, 0 flaky, 0 unchecked (11 s)
```

**Keep the tasks worth training on.** A group of answers that all score the same teaches
nothing, and training drops it. `python -m panoengine.eval.filter` takes the eval runner's
flags, scores every task 8 times (`--tries`) against an endpoint serving the model you start
from, and writes `kept.jsonl`: the tasks solved in at most 75% of their tries
(`--max-solve-rate`) and at least once (`--min-solves`); a task never solved is kept too
when its scores differ between tries (partial credit). A try counts as solved when it
scores at least 1 (`--solved-score`; for a graded reward, set the score that means solved).
Sample as the run does: `--temperature 0.8 --max-tokens 512` for these presets. Copy
`kept.jsonl` into `models/rl_tool_agent/` and train on those tasks only; validation still
uses every task. The filter scores the taskset with its default settings, and a task's key
covers all of the task, its system prompt too, so train with the config at its defaults
(`ParcelTasksetConfig()`, as these presets do); for other settings, make them the defaults
before you filter:

```python
cfg.rollouter = verifiers_rollouter(
    ParcelTasksetConfig(), max_rollout_tokens=SEQ_LEN,
    tasks_file=Path(__file__).with_name("kept.jsonl"),
)
```

## Strategies

`config_registry.py` defines the single-island (`rl_solo_*`), colocated multi-island
(`rl_heloco_*`) and decoupled (`rl_async_inference_*` / `rl_heloco_async_inference_*`,
each + `_worker_`) variants. controld derives the strategy segment from the spec:
`sync: {method: none}` on one island runs `rl_solo_*` (what `spec.yaml` uses — no
sync hub; at 9B it measured ~46 GB of host RAM against heloco's ~400-500 GB, with
5-10x shorter windows), `method: heloco` runs `rl_heloco_*`, and adding `role:
generator` islands runs the decoupled pair (`rl_async_inference_*` under `method:
none`, all from the same `preset:` value.

## Run it

```bash
panofabric run submit spec.yaml --code models/rl_tool_agent
```

The 0.8B presets (`rl_solo_tool_agent_qwen3_5_0_8b`, `hf_model:
Qwen/Qwen3.5-0.8B`, `accelerators: "H100:2"`) are the cheap end-to-end check.
