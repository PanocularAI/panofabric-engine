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
   It may work first, and ends with one line, the problem and the value it expects:

   ```
   Problem: (17 * 23) - 45 = 346
   ```

2. The checker reads the problem (whole numbers, `+ - * /` and parentheses, up to 120
   characters, numbers up to 6 digits) and works out its value. The problem is **valid**
   if the checker can read it and it has no division by zero. The proposer's own value
   does not count, so a hard problem it gets wrong itself is still valid. Absolute Zero
   does the same: it runs the proposed program to get the answer. The checker never
   runs the text: it reads it as arithmetic and nothing else.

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

The solver learns to compute. The proposer learns to write problems that are valid
and that the solver gets right only some of the time: a problem always solved teaches
nothing, and so does one never solved. This is the learnability reward of Absolute Zero
(Zhao et al., 2025).

The answer counts as right when its number equals the value: `9/2`, `4.5` and
`\frac{9}{2}` all count, and so does the last value of a line such as
`Answer: 60/36 = 5/3`. A reply without an `Answer:` line is read from its last
`\boxed{}`.

## Credit per role

Each role is compared only with itself. The 8 proposals of one topic are centered on
their own mean reward and divided by their own spread, and so are the 8 answers to one
problem. A proposal's reward never moves an answer's advantage, and the other way round.
Dividing by the spread gives both roles the same weight: the proposer's rewards are
small (1 - s is often near 0) and would otherwise count far less than the solver's.

Some sets are not trained on:

- 8 answers that all score the same (a problem always or never solved), and 8
  proposals that all score the same. They have no signal, and would only add tokens to
  the loss. Their metrics still count.
- A proposal whose answers all failed to run (the generator was down): nothing says how
  hard its problem was.

## What the logs show

Each window's metrics line (`PFMETRICS`) has, next to the usual reward and loss:

| Key                                  | What it is                                   |
|--------------------------------------|----------------------------------------------|
| `selfplay/proposer/reward/mean`      | the proposer's learnability reward            |
| `selfplay/proposer/valid_rate/mean`  | the share of proposals that are valid         |
| `selfplay/proposer/claim_matches/mean` | the share of valid problems whose value the proposer got right itself |
| `selfplay/solver/reward/mean`        | the solver's reward: the share of answers to the proposer's problems that are right |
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
`prompt()`, what the solver is asked, and `solved(reply)`, whether an answer is right;
and two values, `answer`, the checker's, and `claimed`, the proposer's or None, which
only feed `claim_matches`. Then make a preset with `register_task`
(`panoengine/train/rl/config_registry.py`) whose function sets
`cfg.rollouter.worker.checker` to your checker's config and
`cfg.rollouter.validation_dataset` to fixed problems of your own.

## A short run

Qwen3-0.6B on one GPU shared by the trainer and the generator, 100 steps of 5 topics
(290 to 350 rollouts a step), windows of 10 steps, the preset's defaults otherwise.
Training took 18 minutes. The last column is the same run on an earlier version, in
which a problem was valid only if the proposer's own value was right, and advantages
were only centered.

| Per window                                   | Steps 1 to 10 | Steps 91 to 100 | Earlier version, 1 to 10 / 91 to 100 |
|----------------------------------------------|:-------------:|:---------------:|:------------------------------------:|
| valid-problem rate                           | 0.92          | 0.92            | 0.27 / 0.60                          |
| proposer's learnability reward               | 0.23          | 0.24            | 0.048 / 0.011                        |
| solver accuracy on the proposer's problems   | 0.68          | 0.52            | 0.82 / 0.98                          |
| proposer's own value right (`claim_matches`) | 0.22          | 0.10            | (the validity rule)                  |

In steps 11 to 90 the learnability reward held at 0.12 to 0.23, and the solver got 0.40
to 0.84 of the proposer's problems right. Meanwhile the problems grew: the proposals in
the run's samples had 4 operators and 22 characters on average in steps 1 to 20, and 21
operators and 102 characters in steps 81 to 100.

On the 64 fixed problems the solver got 33 right before training (0.52) and 61 after
(0.95). The earlier version went from 33 to 52 (0.81).

What it shows: the proposer keeps its problems in the band where the solver is right
only some of the time, and makes them harder as the solver improves. That is the start
of a curriculum. In the earlier version the proposer wrote problems it could work out
itself, the solver solved almost all of them, and the proposer's reward faded.

What it does not show:

- Skill from the solver's accuracy on the proposer's problems. The proposer picks those
  problems and changes them every step, so that number moves with its choices. The
  fixed problems are the evidence.
- A curriculum that goes on. Here harder mostly means longer: by the end the problems
  are near the 120-character limit, and a longer run may stall there. The proposer also
  stopped getting its own values right, which no reward asks of it.
- That self-play beats plain RL on generated problems: no such comparison was run.
- A general math result. The fixed problems are arithmetic like the training's, not a
  math benchmark. It is one short run with one seed, and 64 problems move in steps of
  1.6 points.

Steps got slower as the problems and answers got longer: 54 seconds a window at the
start, 148 at the end.

## Not built here

Self-play with one proposer and one solver on arithmetic is the one pattern here.
Other multi-agent patterns are not: a judge model that grades open answers, a simulated
user in a conversation, two different models in the two roles, and problems that only
running code can check.
