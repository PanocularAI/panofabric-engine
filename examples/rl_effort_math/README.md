# Effort levels: one model, short or long answers on request

One RL run teaches a model to answer at several lengths. Each prompt asks for an
effort level, and each level has a token budget. The model is rewarded for a right
answer and loses part of that reward for every token past the budget. After training,
the same model answers briefly when a prompt asks for low effort and takes its time
when it asks for high effort.

The task here is the engine's math task (DAPO-Math-17k to train on, AIME 2025 to
validate on, a right/wrong Math-Verify reward). Nothing of the task changes: the
preset `rl_<strategy>_dapo_math_effort_qwen3_<size>` is `..._dapo_math_...` with
effort levels on top.

```
spec.yaml    the run: Qwen3-4B, one H200:2 island, rl_solo
```

Submit it with `panofabric run submit spec.yaml`.

## What the model sees

Each prompt gets a level, and the level is stated at the end of the question:

```
Solve the following math problem step by step. ...

Reasoning effort: low. Keep your response under about 512 tokens.
```

Every run of as many prompts as there are levels has each level once, in a random
order, so the levels share every training step about equally. All answers to one
prompt share its level, so each answer is compared with others at the same level.

To use the trained model, end your prompt with the same line.

## The reward

```
reward = task_reward - length_penalty * clip((length - budget) / budget, 0, 1)
```

- `task_reward` is the task's own reward: 1 for a right answer, 0 for a wrong one.
- `length` counts every token of the response, thinking included.
- Nothing is taken off up to the budget. The penalty grows with the tokens past it and
  is whole at twice the budget. DAPO's overlong reward shaping
  ([arXiv:2503.14476](https://arxiv.org/abs/2503.14476)) counts only the tokens past a
  limit the same way.
- Wrong answers pay the penalty too, as in Kimi k1.5
  ([arXiv:2501.12599](https://arxiv.org/abs/2501.12599)). So a prompt the model gets
  wrong every time still teaches it to stay inside the budget.
- `length_penalty` must be below 1. A right answer then scores at least
  `1 - length_penalty`, above 0, and a wrong one at most 0: a short wrong answer never
  beats a right one, however long.

With the default `length_penalty` of 0.5 and a budget of 512 tokens:

| Answer | 400 tokens | 768 tokens | 1024 tokens or more |
|---|---|---|---|
| right | 1.0 | 0.75 | 0.5 |
| wrong | 0.0 | -0.25 | -0.5 |

## Setting the levels and budgets

The preset's levels are low (512 tokens), medium (2048) and high (8192, the longest
response the math preset generates). Set your own in the spec's `overrides`, one budget
per level, in the same order. Training and validation each have their own:

```yaml
overrides:
  rollouter.training_dataloader.dataset.levels: "low,high"
  rollouter.training_dataloader.dataset.budgets: "256,4096"
  rollouter.validation_dataset.levels: "low,high"
  rollouter.validation_dataset.budgets: "256,4096"
  rollouter.worker.rubric.length_penalty: 0.3
```

Keep the highest budget at or below `generator.sampling.max_tokens` (8192 here): an
answer cut off there is not finished, and scores as wrong.

Give each level a budget the model can reach. Every answer of twice its budget or more
pays the same penalty, so a level whose budget is far below what the model writes today
learns its length only from the answers that happen to come in shorter. It learns
slowly at first.

## What the logs show

Each window's metrics line (`PFMETRICS {...}`, which PanoFabric stores with the run's
metrics) carries, for each level, over the window's training answers:

| Key | |
|---|---|
| `effort/<level>/length/mean` | mean response tokens |
| `effort/<level>/accuracy/mean` | mean task reward: the share answered right |

The same line carries the window's validation pass (greedy, on a fixed set of prompts)
per level, as `validation_effort/<level>/length/mean` and
`validation_effort/<level>/accuracy/mean`. The log's last line, `pre={...} -> post={...}`,
has them from before and after training.

A working run shows the levels' lengths pulling apart, low falling toward its budget,
while accuracy at each level holds or rises. `reward_mean` is the reward above, so it
rises as answers fit their budgets.

## Effort levels on your own task

A code overlay turns them on for its own task with `apply_effort`, in the function it
passes to `register_task`:

```python
from panoengine.train.rl.config_registry import register_task
from panoengine.train.rl.effort import apply_effort


def with_effort(cfg):
    cfg.rollouter = my_rollouter()  # your dataset, environment and Rubric
    apply_effort(cfg.rollouter)
    return cfg


register_task(globals(), "my_task_effort", with_effort, model="qwen3")
```

The task must run on a message environment whose opening prompt ends with a text user
message (the level is stated there) and be scored by a plain `Rubric`. The penalty keeps
a right answer above a wrong one when the task's reward is right/wrong (1 or 0); with a
partial-credit reward, `length_penalty` is the most length can cost an answer.

## What a short run shows, and what it does not

A few dozen steps are enough to see the low level's answers get shorter than the high
level's, since the penalty acts from the first step. They do not show whether accuracy at
low effort holds up: that takes a full run, judged on the validation set.
