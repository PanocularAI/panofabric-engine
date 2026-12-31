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
reward = task_reward - length_penalty * clip((length - budget) / (max_tokens - budget), 0, 1)
```

- `task_reward` is the task's own reward: 1 for a right answer, 0 for a wrong one.
- `length` counts every token of the response, thinking included.
- `max_tokens` is the longest response the generator writes
  (`generator.sampling.max_tokens`, 8192 here). The run reads it when it starts, so
  changing it moves the penalty with it.
- Nothing is taken off up to the budget. Past it the penalty grows with every token,
  and is whole at `max_tokens`. DAPO's overlong reward shaping
  ([arXiv:2503.14476](https://arxiv.org/abs/2503.14476)) ramps its penalty up to the
  longest response the same way. So any two answers past the budget score differently,
  however long they are, and the model always has a reason to write a little less.
- Wrong answers pay the penalty too, as in Kimi k1.5
  ([arXiv:2501.12599](https://arxiv.org/abs/2501.12599)). So a prompt the model gets
  wrong every time still teaches it to stay inside the budget.
- `length_penalty` must be below 1 (with the rubric's `truncation_penalty`, if the task
  sets one). A right answer then scores above 0 and a wrong one at most 0: a short wrong
  answer never beats a right one, however long.

With the default `length_penalty` of 0.5, a budget of 512 tokens and `max_tokens` 8192:

| Answer | 400 tokens | 1024 tokens | 4352 tokens | 8192 tokens |
|---|---|---|---|---|
| right | 1.0 | 0.97 | 0.75 | 0.5 |
| wrong | 0.0 | -0.03 | -0.25 | -0.5 |

## Setting the levels and budgets

The preset's levels are low (512 tokens), medium (2048) and high (6144). Set your own in
the spec's `overrides`, one budget per level, in the same order. Training and validation
each have their own. Validation asks every problem at every level, so its number of
prompts is the number of problems times the number of levels (90: 30 AIME problems at 3
levels). Change it with the number of levels:

```yaml
overrides:
  rollouter.training_dataloader.dataset.levels: "low,high"
  rollouter.training_dataloader.dataset.budgets: "256,4096"
  rollouter.validation_dataset.levels: "low,high"
  rollouter.validation_dataset.budgets: "256,4096"
  async_loop.validation.steps: 60
  rollouter.worker.rubric.length_penalty: 0.3
```

Keep every budget below `generator.sampling.max_tokens`. A response stops there, so a
level whose budget is at or above it is never penalized for length: it learns from the
task's reward alone. An answer cut off at `max_tokens` is not finished, and scores as
wrong.

## What the logs show

Each window's metrics line (`PFMETRICS {...}`, which PanoFabric stores with the run's
metrics) carries, for each level, over the window's training answers:

| Key | |
|---|---|
| `effort/<level>/length/mean` | mean response tokens |
| `effort/<level>/accuracy/mean` | the share answered right (the task's reward before any penalty) |

The same line carries the window's validation pass (greedy, every problem at every
level) as `validation_effort/<level>/length/mean` and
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
    apply_effort(cfg)
    return cfg


register_task(globals(), "my_task_effort", with_effort, model="qwen3")
```

The task must run on a message environment whose opening prompt ends with a text user
message (the level is stated there), and be scored by a plain `Rubric` with one reward
function. With more than one (say, one for the answer and one for its format), a short
wrong answer could score above a long right one, so `apply_effort` refuses it. The
penalty keeps a right answer above a wrong one when that reward is right/wrong (1 or 0);
with a partial-credit reward, `length_penalty` is the most length can cost an answer.

## What a short run shows, and what it does not

We ran Qwen3-0.6B for 40 steps (about 35 minutes on one GPU): 4 prompts a step with 16
answers each, a learning rate of 3e-6, responses capped at 4096 tokens, and budgets of
1024, 2048 and 3072 tokens. On the 30 validation problems, each asked at every level:

| Level | Mean length before | after | Right before | after |
|---|---|---|---|---|
| low | 4095 | 3374 | 0 of 30 | 2 of 30 |
| medium | 3868 | 3691 | 2 of 30 | 3 of 30 |
| high | 3979 | 3566 | 2 of 30 | 4 of 30 |

Every level got shorter: the share of answers cut off at 4096 tokens fell from 92% to
64%. Low fell the most. But the levels did not pull apart. Medium ended longer than high,
and on the training answers the three levels stayed within 50 tokens of each other.

So a run this short shows the reward at work: answers get shorter and finish more often.
It does not show the model keeping to the level it is asked for, or whether accuracy at
low effort holds up. That takes a longer run, judged on the validation set.
