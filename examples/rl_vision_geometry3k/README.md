# RL on images: geometry diagrams with Qwen3.5-0.8B

A built-in preset, not a code overlay. Qwen3.5-0.8B, with its vision tower, learns to
solve geometry problems from their diagrams. The reward is 1 when the model's last
`\boxed{}` answer equals the expected one (Math-Verify decides), else 0.

```
spec.yaml   the run: one island with two GPUs (one trains, one generates), nothing synced
```

The presets are `rl_<strategy>_geometry3k_qwen3_5_0_8b`, one per strategy, like the
model's text presets: `rl_solo`, `rl_diloco`, `rl_heloco`, `rl_async_inference` and
`rl_heloco_async_inference`, each decoupled one with its `_worker_` preset. The task, the
environment and the reward are torchtitan's Geometry3K example
(`torchtitan/rl/examples/geometry3k`); the engine adds the preset.

## The dataset

[`hiyouga/geometry3k`](https://huggingface.co/datasets/hiyouga/geometry3k) on the Hugging
Face Hub: 2,101 training problems and 601 test problems, one diagram each. Each row has
three columns:

| Column | What it holds |
|---|---|
| `images` | the problem's images, in order |
| `problem` | the text, with one `<image>` where each image goes |
| `answer` | the expected final answer, in LaTeX |

The run downloads it on first use. Each machine that loads the dataset writes its images
to a folder of its own under `./assets/datasets/geometry3k/images` once and reads them from
there, so two datasets never mix up their images. From then on the prompt carries the image
file's bytes: the generator, the rollouts sent between machines and the trainer all use
those bytes, never a path. So no image has to be copied between machines.

A diagram takes 64 to 700 tokens (96 for most). With the problem and an answer of up to
1024 tokens, it fits the preset's 2048-token context. A larger image, such as a camera
photo, is scaled down to at most 802,816 pixels, the area of 896 x 896 (784 tokens). Set
`vision_processor.resize.max_pixels` to change that limit.

## Run it

```bash
panofabric run submit spec.yaml
```

Or straight on a machine with two GPUs and the engine installed:

```bash
python -m panoengine.train.rl.train --module panoengine.train.rl \
  --config rl_solo_geometry3k_qwen3_5_0_8b \
  --hf_assets_path=<a download of Qwen/Qwen3.5-0.8B> \
  --num_outer_steps=6 --sync_every=10 --train_seconds=0
```

## Your own images

Make a dataset with the same three columns. Keep it on the Hugging Face Hub, or as a
folder with `data/*.parquet` files on every machine of the run: the trainer loads it at the
start too, also when other machines generate the answers. Then point the run at it in
`spec.yaml`:

```yaml
overrides:
  rollouter.training_dataloader.dataset.path: your-org/your-dataset
  rollouter.validation_dataset.path: your-org/your-dataset
```

`rollouter.validation_dataset.split` names the split to validate on (`test` by default).
PanoFabric gives these settings, and any `vision_processor.*` one, to every machine of the
run, so the trainer and the machines that generate read the same images the same way.

The reward compares math answers. For other answers, such as a defect class or a yes or
no, write a reward of your own in a code overlay (see `examples/rl_tool_agent`): start
from this preset in your `config_registry.py` and set
`cfg.rollouter.worker.rubric` to a `Rubric` of your `RewardFn`s. The model is asked to
put its final answer in `\boxed{}`, and your reward gets the row's `answer` as
`env_input.ground_truth`.

## What the logs show

One line per window, every `metrics.log_freq` steps:

```
[replica 0] window  4 | loss -0.0404 | reward +0.336 | val +0.600 | rollouts 48 | ...
```

- `reward`: the share of right answers in the window's training rollouts (0 to 1).
- `val`: the share of right answers on 20 fixed test problems, answered greedily.
- `N prompts too long`: problems whose prompt alone filled the context, so the model never
  answered them and nothing was trained on them. A warning says so once a window. Shorten
  the problems, or lower `vision_processor.resize.max_pixels`.
- `PFMETRICS {...}`: the same numbers as JSON. The run page charts them.

`outputs/rl/rollout_samples.jsonl` keeps rollouts, one JSON object each. A turn's
`prompt_delta_images` names its diagram: the hash of the image file, where that machine
read it, its patch grid and where its tokens sit in the prompt. `completion_message` is
the model's answer, and `reward` its score.

## What was tried

`rl_solo` on one GPU shared by the trainer and the generator, 60 steps of 5 problems x 8
answers, 13 minutes from start to end:

| | before | after |
|---|---|---|
| right answers on the 20 test problems (greedy) | 6 | 10 |
| answers cut off at 1024 tokens | 10 | 1 |
| training reward, first and last window of 10 steps | 0.18 | 0.34 |

Part of the gain is shorter answers that now end in time. Every training batch held 40
images (one per answer), and one diagram was followed from its file on disk through the
generator's prompt into the trainer's batch by its hash.

Not tried: bigger models, several GPUs per role, and the strategies that sync several
islands or generate on other machines.
