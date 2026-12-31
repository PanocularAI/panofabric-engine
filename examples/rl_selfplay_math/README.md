# Self-play: one model writes problems and solves them

One RL run trains one model in two roles. As the **proposer** it writes arithmetic
problems on a seed topic. As the **solver** it answers them. A checker works out every
problem itself, so no role is graded on the other's word. No dataset is needed: the
problems come from the model.

The preset is `rl_<strategy>_selfplay_math_qwen3_<size>`, for every strategy (solo,
DiLoCo, HeLoCo, decoupled generation) and for Qwen3 0.6B, 1.7B and 4B.

```
spec.yaml    the run: Qwen3-0.6B, one A100:2 island, rl_solo
```

Submit it with `panofabric run submit spec.yaml`.

## One step

Each training sample is a seed topic, such as "fractions". For each topic:

1. The proposer is asked for a problem on the topic, 8 times (`num_samples_per_prompt`).
   It may work first, and ends with one line:

   ```
   Problem: (17 * 23) - 45 = 346
   ```

2. The checker reads the problem (whole numbers, `+ - * /` and parentheses, up to 120
   characters, numbers up to 6 digits) and works out its value. The problem is **valid**
   only if that value is the proposer's. A problem it cannot read, or whose value is
   wrong, is invalid. The checker never runs the text: it reads it as arithmetic and
   nothing else.

3. The solver gets each valid problem, without the value, 8 times
   (`rollouter.worker.solver_attempts`):

   ```
   Compute the exact value of (17 * 23) - 45
   Give it as a whole number or a fraction (numerator/denominator), on the last line of
   your reply, after "Answer:".
   ```

## What each role learns

| Role     | Reward                                                                |
|----------|-----------------------------------------------------------------------|
| solver   | 1 for the checker's value, else 0                                     |
| proposer | 0 for an invalid problem. Else 1 - s, where s is the share of the 8 answers that are right, and 0 when all or none are right |

The solver learns to compute. The proposer learns to write problems that are correct
and that the solver gets right only some of the time: a problem always solved teaches
nothing, and so does one never solved. This is the learnability reward of Absolute Zero
(Zhao et al., 2025).

The answer counts as right when its number equals the value: `9/2`, `4.5` and
`\frac{9}{2}` all count, and so does the last value of a line such as
`Answer: 60/36 = 5/3`. A reply without an `Answer:` line is read from its last
`\boxed{}`.

## Credit per role

Each role is compared only with itself. The 8 proposals of one topic are centered on
their own mean reward, and the 8 answers to one problem on theirs. A proposal's reward
never moves an answer's advantage, and the other way round. A proposal whose answers
all failed to run (the generator was down) is not trained on: nothing says how hard its
problem was.

## What the logs show

Each window's metrics line (`PFMETRICS`) has, next to the usual reward and loss:

| Key                                  | What it is                                   |
|--------------------------------------|----------------------------------------------|
| `selfplay/proposer/reward/mean`      | the proposer's learnability reward            |
| `selfplay/proposer/valid_rate/mean`  | the share of proposals that are valid         |
| `selfplay/solver/reward/mean`        | the solver's reward                           |
| `selfplay/solver/solve_rate/mean`    | the share of answers to the proposer's problems that are right |
| `val_reward`                         | the solver's accuracy on 64 fixed problems it never trains on |

`reward_mean` mixes both roles: read the per-role keys instead. The run's reward
breakdown splits them too (`learnability` for the proposer, `Solved` for the solver).

The fixed problems are three two-digit numbers with two operators, such as
`(47 * 18) - 23`, the same in every run. They are answered once each, without sampling
(temperature 0), before training, after every window and at the end.

## Changing the seed topics or the checker

The topics are a flag. In a spec:

```yaml
overrides:
  rollouter.training_dataloader.dataset.topics: "fractions,negative numbers"
```

The checker is `ArithmeticChecker` in `panoengine/train/rl/selfplay.py`. To check
another kind of problem, write a class like it in your own code (`--code`) with two
methods: `prompt(topic)`, what the proposer is asked, and `problem(reply)`, the checked
problem or None. A problem is an object like `Problem`, with two methods of its own:
`prompt()`, what the solver is asked, and `solved(reply)`, whether an answer is right. Then make a preset with
`register_task` (`panoengine/train/rl/config_registry.py`) whose function sets
`cfg.rollouter.worker.checker` to your checker's config and
`cfg.rollouter.validation_dataset` to fixed problems of your own.

## A short run

Qwen3-0.6B on one GPU shared by the trainer and the generator, 100 steps of 5 topics
(180 to 340 rollouts a step), windows of 10 steps, the preset's defaults otherwise.
Training took 8 minutes.

| Per window                                   | Steps 1 to 10 | Steps 91 to 100 |
|----------------------------------------------|:-------------:|:---------------:|
| valid-problem rate                           | 0.27          | 0.60            |
| solver accuracy on the proposer's problems   | 0.82          | 0.98            |
| proposer's learnability reward               | 0.048         | 0.011           |

In steps 41 to 90 the valid-problem rate held at 0.77 to 0.81 and the learnability
reward at 0.005 to 0.006.

On the 64 fixed problems the solver got 33 right before training (0.52) and 52 after
(0.81). Answers that are whole numbers: 19 right before, 31 after. Fractions: 14 before,
21 after. Answers the grader could not read: 1 before, 3 after. So the gain is in the
arithmetic, not in the answer's form.

What it shows: the pieces work together on a real model. Proposals are checked, the
solver is graded against the checker, each role is rewarded and centered on its own,
the metrics line reports each role, and the solver gets better at problems it never
trained on.

What it does not show:

- A curriculum. The proposer's reward fell as the solver improved. It learned to write
  problems it can work out itself, and the solver, the same model with 8 tries, then
  almost always solves those. Harder problems would need the proposer to get their
  value right first.
- That self-play beats plain RL on generated problems: no such comparison was run.
- A general math result. The fixed problems are arithmetic like the training's, not a
  math benchmark. It is one short run with one seed, and 64 problems move in steps of
  1.6 points.

## Not built here

Self-play with one proposer and one solver on arithmetic is the one pattern here.
Other multi-agent patterns are not: a judge model that grades open answers, a simulated
user in a conversation, two different models in the two roles, and problems that only
running code can check.
