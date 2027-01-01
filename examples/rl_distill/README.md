# Distill a bigger model into a smaller one, on the small one's own answers

On-policy distillation: Qwen3-0.6B (the student) answers GSM8K math problems, and
Qwen3-1.7B (the teacher, served as an OpenAI-compatible endpoint) scores every token of
those answers. Each token is pushed toward what the teacher would have said:

    advantage of token t = log p_teacher(t) - log p_student(t)
                           + reward_weight x (the answer's reward advantage, as in GRPO)

The first term is the per-token reverse KL to the teacher (Agarwal et al. 2024; Thinking
Machines, "On-Policy Distillation", 2025). With `reward_weight: 0` (the default) the run is
distillation alone; the task's Math-Verify reward is still computed and logged. The policy
loss is the preset's own. Code: `panoengine/train/rl/teacher.py`.

| file | what it is |
|---|---|
| `teacher.yaml` | the teacher endpoint: Qwen3-1.7B on one GPU |
| `spec.yaml` | the student run: `rl_solo_distill_math_qwen3_0_6b`, naming that endpoint |

```bash
panofabric run submit teacher.yaml   # wait until it answers
panofabric run submit spec.yaml
```

The preset exists for every strategy (`rl_heloco_distill_math_qwen3_0_6b`, ...) and for
Qwen3 0.6B, 1.7B and 4B students. Any RL preset can distill, as long as its student samples
at temperature 1 over the whole vocabulary (the run refuses otherwise).

## What the teacher must be

- An OpenAI-compatible server whose `/v1/completions` takes a prompt as token ids and
  echoes it with log-probabilities (`echo: true`, `max_tokens: 0`, `logprobs: 0`). vLLM's
  server does. Most hosted APIs do not.
- A model with the student's tokenizer: a bigger one of the same family. On its first
  answer the run compares the token texts the teacher echoes with the student's own, and
  stops at once when they differ: a teacher of another tokenizer (Qwen3.5 for a Qwen3
  student) takes the same token ids but scores other tokens.
- Not split into prefill and decode servers: the prompt's scores come from computing it.

Run without the control plane, the engine takes it as flags, and its key from the
environment (never a flag, so no command line shows it):

```bash
PANOFABRIC_TEACHER_API_KEY=... python -m panoengine.train.rl.train \
  --module panoengine.train.rl --config rl_solo_distill_math_qwen3_0_6b \
  --teacher.url=http://teacher-host:8000/v1 --teacher.model=Qwen/Qwen3-1.7B
```

## What it costs

The teacher reads each training prompt and answer once: one completions call per answer,
generating nothing. On this preset (5 prompts x 8 answers a step, a ~150-token prompt and a
~200 to 300-token answer) that is 11,000 to 19,000 tokens a step, 14,600 on average in the
run below. Validation answers are not sent to it.

## What the logs show

Each window's `PFMETRICS` line (of its last step) adds:

| key | meaning |
|---|---|
| `teacher_kl` | the student's mean reverse KL to the teacher per answer token; falls as it learns |
| `teacher_s` | mean seconds the teacher took per answer |
| `teacher_tokens` | tokens the teacher read in the step |
| `teacher_unscored` | answers the teacher did not score |

A teacher call has a bounded time and three tries. An answer the teacher could not score
is not trained on (the log says why: `no teacher score for rollout ...`). A teacher that
scores nothing for 10 minutes ends the run, quoting its last error.

## A short run

One GPU shared by everything: the teacher (vLLM, Qwen3-1.7B), the student's trainer and
its generator. 25 windows of 4 steps at the preset's learning rate (2e-6),
`reward_weight: 0`.

| | before | after 100 steps |
|---|---|---|
| `teacher_kl`, mean of 3 windows | 0.50 (first) | 0.25 (last) |
| held-out accuracy (200 GSM8K test problems, greedy) | 0.555 | 0.63 (0.635 to 0.695 from step 20 on) |

The teacher itself scores 0.805 on the same problems. Each step took about 3 s, the
teacher about 0.11 s per answer, and it scored every one of the 4,040 answers it was sent.
At learning rate 5e-6 the run went the same way in 60 steps (0.44 to 0.30, 0.555 to 0.645);
at 1e-5 the student did not improve (0.55 to 0.54 in 100 steps), so keep it low.

Not tried: a teacher on another site, bigger models, several islands, the decoupled
strategies, `reward_weight` above 0.
