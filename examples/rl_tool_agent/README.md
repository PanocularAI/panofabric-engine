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
  run's own processes (the commands your tools run go into boxes, below). So do Verifiers
  rewards that take the episode's `runtime` when that is a box, Docker or another sandbox
  (the log says so once): they run on your agent loop's event loop, with `rewards.timeout_s`
  but no memory limit, and the commands they run stay in the box. Rewards run as the same user: they
  can use the network and read that user's files, so keep credentials files off the machine
  if a reward runs code the model wrote. `sudo`, and a sandbox that mounts file systems
  (bubblewrap), need `rewards.in_process`. If the rollout worker itself is killed, programs
  that a reward had started can go on running.

## How the commands of an episode run

When a tool runs a command the model asked for, run it through the episode's runtime: give
`run_agent` a `runtime` parameter, then `result = await runtime.run(["sh", "-c", command],
{})`. The result has `exit_code`, `stdout` and `stderr`. Each such command runs in a box of
its own, made with Linux user namespaces (no root, no Docker):

- **Files.** It sees the file system read only. It can write to the episode's work folder,
  where it starts and which the episode's commands share, to its own `/tmp`, and to a
  `/dev/shm` of 64 MB. The home folder, `/run` and `/var/tmp` are empty. It runs as the
  job's user, or as `nobody` when the job runs as root, without any privileges.
- **Processes and devices.** It has a `/proc` of its own, read only, so it can't see the
  run's other processes, and a `/dev` with only `null`, `zero`, `full`, `random` and
  `urandom`: no GPU. It can't make user namespaces of its own.
- **Environment.** It gets the run's ordinary variables, such as `PATH`, as rewards do; no
  secrets. The box sets them only once it is made. From a command's own variables it drops
  those that make a program load code: `LD_*`, `GCONV_PATH`, `BASH_ENV`, `ENV`,
  `BASH_FUNC_*`, `PYTHONSTARTUP`, `PYTHONPATH`, `PYTHONHOME`, `PYTHONUSERBASE`,
  `PYTHONBREAKPOINT`, `PERL5LIB`, `PERLLIB`, `PERL5OPT`, `RUBYLIB`, `RUBYOPT`,
  `NODE_OPTIONS`, `NODE_PATH`, `JAVA_TOOL_OPTIONS`, `JAVA_OPTIONS` and `_JAVA_OPTIONS` (the
  log names them). A command can still set them for itself, in its shell.
- **Network.** None. It can reach the hosts in `sandbox.allow` over HTTPS, through a proxy,
  with programs that use `HTTPS_PROXY`: curl, pip, uv, git, and Python's urllib, requests
  and httpx. Only port 443, unless the host in `sandbox.allow` names another
  (`example.org:8443`), and only at public addresses: the proxy refuses a host that has a
  loopback, private or link-local address (where a cloud machine's metadata is). Plain HTTP
  (`http://` addresses) is refused. Others reach nothing. The proxy checks the host a
  program names when it opens its encrypted tunnel, not what it sends inside: a host behind
  a CDN can still serve it another site of the same CDN (domain fronting). A box holds at
  most 32 connections to the proxy at once, fewer when its share of processes is small.
- **Limits.** The box stops a command, and every process it started, after 10 minutes, at
  8 GB of memory for all of them, at its share of processes, or when the drive of the work
  folder has less than 5% or 10 GB free, whichever is less. Then the command exits with 137
  and `stderr` says why; the episode goes on. One process can't reserve more than the 8 GB,
  use more than 10 minutes of CPU time, or have more than 4096 files open. The runtime keeps
  16 MB of a command's output. When a command ends, what it left running ends with it.
- **Memory the kernel holds.** Files in `/dev/shm` and the data waiting in the box's TCP and
  UDP connections count toward the 8 GB. Memory that no process holds as its own
  (`memfd_create`, SysV shared memory and message queues) can't be made in a box: those
  calls fail as on an old kernel. What the kernel holds for a command's pipes and local
  (unix) sockets is not counted: the 4096 open files bound it, to about 0.5 GB per process.
  If the machine runs out of memory anyway, the kernel ends the box's processes first; a
  command can't lower their place in that order.
- **Shares.** Of what all the job's processes count against together, the boxes get half,
  split between the run's episodes in flight (its training rollouts and one validation's);
  the trainer keeps the other half. That is the processes the job may start (its cgroup's
  `pids.max`, or its user's process limit less what it runs already), at most 1024 per box,
  and its user's file watches and namespaces. A box needs room for at least 32 processes
  (a shell, the program it runs and a few helpers or threads; the kernel counts each thread
  as a process); where its share is smaller, the run fails at start and says so. The rollout
  worker reads what the job may start again at its first box, once the trainer runs. If
  that leaves less, fewer boxes run at once, each with 32 processes or more, and the other
  episodes' commands wait for one to end; the worker's log says so. Have fewer
  episodes in flight, or raise the job's process limit. Validations that pile up
  (`validation.defer_new_if_not_finished: false`) come on top.

The box does not protect against a bug in the Linux kernel, nor stop a command from reading
other folders (datasets, checkpoints: read only). The work folder has no size limit of its
own, only the drive's free space. A command started another way, for example with
`subprocess`, gets no box, and neither do the commands of `panoengine.eval` runs yet.

In a container that hides parts of `/proc`, as Docker does by default, the box keeps the
machine's `/proc`, read only. There, commands see every process of the container: their
command lines (a secret passed as an argument, such as `--api-key=...`, can be read), mounts
and network connections, other episodes' commands too; not their environment or memory.
There is no cheap way to hide them, so keep secrets out of command lines on such machines.
The box can't lower its share of file watches and namespaces there either: it refuses to
make file watches, and its namespaces count against the job's user. The run's log says so
at start.

Your agent loop runs in the rollout worker, on an event loop of its own that the worker's
episodes share. An episode fails after 30 minutes unless its task sets `timeout.agent`.
Code that holds the loop for a minute without awaiting (`time.sleep`, a busy loop, a request
without a timeout) gets an exception, which fails its episode. If the loop is still held a
minute later, as by a call that blocks in C, the episodes on it fail and the next ones run on
a new loop. Code that holds Python's GIL in C, such as a slow regular expression, stops the
whole rollout worker, this watch too, until it returns: the engine can't stop it.

| Setting | Default | |
|---|---|---|
| `sandbox.allow` | none | Hosts commands may reach over HTTPS, e.g. `pypi.org,*.pythonhosted.org`. Port 443 unless one names another (`example.org:8443`). |
| `sandbox.mode` | `box` | `none` runs commands without a box, as the run's user: they can read its files and secrets, write where it can, reach any host and outlive their episode. |

Set them in the spec's `overrides` (`sandbox.allow: "pypi.org,*.pythonhosted.org"`) or in
your preset (`cfg.sandbox.allow = ["pypi.org"]`). A run checks at start that its machine can
make a box. Where it can't (some clusters turn unprivileged user namespaces off; Ubuntu 23.10
and newer restrict them), the run fails and says what the machine's admin must allow, unless
it sets `sandbox.mode: none`.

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
