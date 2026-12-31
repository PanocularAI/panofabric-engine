# RL on a public environment: name it, don't upload it

Open Verifiers environments are Python packages, on PyPI and on the Prime Environments
Hub. A run can name one, at an exact version, instead of uploading code. This example
trains Qwen3-0.6B on `gsm8k` (grade-school math word problems) from the Hub.

```
spec.yaml    the run: one island, the engine's rl_solo preset, the environment by name
```

## Run it

```bash
panofabric run submit spec.yaml
```

No `--code`: nothing of yours is uploaded.

## What happens

1. At submit, the control plane looks the package up in its index (PyPI for `name`, the
   owner's index on the Hub for `owner/name`). It takes the version's wheel that installs
   on any machine (`py3-none-any`) and pins its link and SHA-256 in the run's spec. A name
   or version the index does not have is refused right there.
2. Before training, each island installs that file into the engine's Python
   environment. Only wheels are installed, the hash is checked, and every package already
   installed keeps its version.
3. The engine gets `--environment.name` and `--environment.args`.
   `panoengine/train/rl/environment.py` loads the taskset through Verifiers' own loader
   and puts it in place of the preset's task, the way a code overlay's taskset runs
   (`verifiers_rollouter` in `panoengine/train/rl/harness.py`).

## Which harness runs the episodes

- If the package exports a harness of its own, that one.
- If not, `ChatHarness` (`panoengine/train/rl/chat_harness.py`): one reply to the task's
  prompt, with no tools. Verifiers would otherwise run its bash harness, which gives the
  model a shell. The engine never does that.

`gsm8k` exports none, so each episode is one answer. Its `correct` reward checks the
answer with math-verify, which it runs through the episode's runtime.

## What installing a public environment means

A public environment is code someone else wrote. It runs on your machines, inside the
run, with the run's rights: it can read the files the run can read, use the network the
run can use and see the run's environment variables. Its rewards run in the reward
process, with the limits rewards get (see `examples/rl_tool_agent/README.md`, "How your
rewards run"). Commands that its tasks and rewards run go through the episode's runtime.
Name only environments you trust, at a version you have read.

## Picking an environment

- It must be a Verifiers taskset: a package that exports a `vf.Taskset` subclass in
  `__all__`. Packages written for the older API (a `load_environment()` function) do not
  load.
- What it needs must fit the engine's own packages. One that asks for another version of
  a package the engine has (a newer `verifiers`, say) fails the install, and the run says
  so.
- `args` are the fields of its taskset config. A field it does not have fails the run at
  start, naming the field.
- Some download things while they run: `gsm8k` fetches its dataset from Hugging Face,
  and its reward fetches math-verify from PyPI on first use. Their islands need internet.

Without the control plane, install the package yourself and pass the same flags:
`--environment.name=primeintellect/gsm8k --environment.args='{"split": "train"}'`.
