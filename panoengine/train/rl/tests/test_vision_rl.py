# Copyright (c) Panocular AI.
"""RL on images: the Geometry3K presets on Qwen3.5-0.8B with its vision tower. The
image an environment shows reaches the reward, and travels between machines as its
own bytes."""

import asyncio
import dataclasses
import io
import os

import numpy as np
import pytest

pytest.importorskip("math_verify")  # the task's reward

import datasets
from PIL import Image
from renderers import PlaceholderRange
from torchtitan.components.renderer import hash_image_file
from torchtitan.rl.examples.geometry3k import Geometry3kEnv
from torchtitan.rl.rollout.types import (
    PromptImage,
    Rollout,
    RolloutGroup,
    RolloutStatus,
    RolloutTurn,
    RolloutTurnID,
)

from models.qwen3_5 import FaultTolerantQwen35MultimodalModel
from panoengine.train.rl import config_registry as reg
from panoengine.train.rl.rollout_format import decode, encode
from panoengine.train.rl.worker import AsyncInferenceWorker


def _png(size: tuple[int, int], color: tuple[int, int, int] = (255, 0, 0)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color=color).save(buffer, format="PNG")
    return buffer.getvalue()


def _release(root, image: bytes, answer: str) -> str:
    """A one-problem dataset in the release's layout (``data/*.parquet``)."""
    os.makedirs(root / "data")
    features = datasets.Features(
        {
            "images": datasets.Sequence(datasets.Image()),
            "problem": datasets.Value("string"),
            "answer": datasets.Value("string"),
        }
    )
    row = {"images": [{"bytes": image, "path": None}], "problem": "<image>Find x.",
           "answer": answer}
    datasets.Dataset.from_list([row], features=features).to_parquet(
        str(root / "data" / "train-00000-of-00001.parquet")
    )
    return str(root)


def _turn(completion: str = "", images: tuple = ()) -> RolloutTurn:
    return RolloutTurn(
        rollout_id=RolloutTurnID(1, 0, 0),
        prompt_prefix_len=0,
        prompt_delta_token_ids=np.arange(4, dtype=np.int32),
        prompt_delta_images=images,
        prompt_delta_image_placeholders=tuple(PlaceholderRange(1, 2) for _ in images),
        completion_token_ids=np.array([7], np.int32),
        completion_logprobs=np.zeros(1, np.float32),
        completion_message={"role": "assistant", "content": completion},
    )


def test_every_strategy_has_the_vision_preset():
    """One preset per strategy, as for every task: the control plane derives the
    worker's name from the trainer's. Each side builds the model with its vision tower,
    and the renderer, the generator and the trainer read images the same way."""
    trainer = reg.rl_heloco_async_inference_geometry3k_qwen3_5_0_8b()
    for strategy in reg._STRATEGIES:
        cfg = getattr(reg, f"{strategy}_geometry3k_qwen3_5_0_8b")()
        worker = isinstance(cfg, AsyncInferenceWorker.Config)
        models = [cfg.generator.model] if worker else [cfg.trainer.model, cfg.generator.model]
        processor = cfg.vision_processor
        for model in models:
            assert isinstance(model, FaultTolerantQwen35MultimodalModel.Config)
            encoder = model.vision_encoder
            assert processor.patch_size == encoder.patch_size
            assert processor.spatial_merge_size == encoder.spatial_merge_size
        assert cfg.renderer.renderers_config.import_path.endswith(".Qwen35ImageRefRenderer")
        assert isinstance(cfg.rollouter.worker.message_env, Geometry3kEnv.Config)
        # The text model's checkpoint: the published one holds the vision tower.
        assert cfg.hf_assets_path == reg._DEFAULT_HF_ASSETS_PATH[("qwen3_5", "0.8B")]
        if worker:
            assert cfg.group_size == trainer.async_loop.num_samples_per_prompt
    # The text preset of the same model stays text only.
    text = reg.rl_solo_qwen3_5_0_8b()
    assert text.vision_processor is None
    assert not hasattr(text.trainer.model, "vision_encoder")


def test_an_image_arrives_byte_for_byte():
    """A prompt carries its image's file, not a path: what a worker sends is the image."""
    data = _png((40, 30))
    image = PromptImage(
        hash_value=hash_image_file(data), source_path="x.png", grid_thw=(1, 2, 2), data=data
    )
    group = RolloutGroup(
        group_id=1,
        rollouts=[
            Rollout(group_id=1, rollout_id=0, turns=[_turn(images=(image,))],
                    status=RolloutStatus.COMPLETED)
        ],
    )

    [received] = decode(encode([group]))

    [got] = received.rollouts[0].turns[0].prompt_delta_images
    assert got.data == data
    assert hash_image_file(got.data) == got.hash_value == image.hash_value
    assert Image.open(io.BytesIO(got.data)).size == (40, 30)


def test_the_preset_rewards_an_answer_about_a_tiny_diagram(tmp_path):
    """The preset's own task on a one-problem copy of the dataset: the environment shows
    the diagram, and the reward grades the boxed answer."""
    cfg = reg.rl_solo_geometry3k_qwen3_5_0_8b()
    task = cfg.rollouter.worker
    dataset = dataclasses.replace(
        cfg.rollouter.training_dataloader.dataset,
        path=_release(tmp_path / "release", _png((8, 8)), "3"),
        image_dir=str(tmp_path / "images"),
    ).build()
    sample = next(iter(dataset))

    init = asyncio.run(task.message_env.build(env_input=sample).init())
    [message] = init.init_prompt_messages
    [image_part] = [p for p in message["content"] if p["type"] == "image"]
    with open(image_part["path"], "rb") as f:
        assert f.read() == _png((8, 8))

    rollouts = [
        Rollout(group_id=1, rollout_id=i, turns=[_turn(answer)], status=RolloutStatus.COMPLETED)
        for i, answer in enumerate([r"so x = \boxed{3}", r"\boxed{4}"])
    ]
    scores = asyncio.run(task.rubric.build().score_group(rollouts, sample))
    assert [s.reward for s in scores] == [1.0, 0.0]


def test_two_datasets_in_one_image_folder_show_their_own_images(tmp_path):
    """A working folder reused for a second dataset: its problem shows its own image, not
    the first dataset's image of the same problem number."""
    config = reg.rl_solo_geometry3k_qwen3_5_0_8b().rollouter.training_dataloader.dataset
    shown = []
    for name, color in [("first", (255, 0, 0)), ("second", (0, 0, 255))]:
        dataset = dataclasses.replace(
            config,
            path=_release(tmp_path / name, _png((8, 8), color), "3"),
            image_dir=str(tmp_path / "images"),
        ).build()
        [path] = next(iter(dataset)).image_paths
        shown.append(Image.open(path).convert("RGB").getpixel((0, 0)))
    assert shown == [(255, 0, 0), (0, 0, 255)]


@pytest.mark.parametrize("size", [(640, 480), (1280, 720), (1280, 960), (1920, 1080), (4032, 3024)])
def test_a_camera_photo_leaves_room_for_the_problem_and_the_answer(size):
    """A large image is scaled down to at most 784 image tokens. Unscaled, a 1080p photo
    took more than the whole 2048-token context, so no problem about it was ever asked."""
    cfg = reg.rl_solo_geometry3k_qwen3_5_0_8b()
    processor = cfg.vision_processor.build()
    width, height = size
    tokens = processor.num_placeholder_tokens(processor.grid_thw(height, width))
    assert tokens <= 784
    answer = cfg.generator.sampling.max_tokens
    assert cfg.trainer.model.max_context_length - answer - tokens >= 200  # the problem
