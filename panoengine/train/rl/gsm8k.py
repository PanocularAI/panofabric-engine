# Copyright (c) Panocular AI.
#
# GSM8K (grade-school math word problems) as an RL task: the distillation presets' task.
# Its problems reach the model in the DAPO-Math prompt and its answers are scored by
# DAPO-Math's Math-Verify reward, so only the dataset is new here.

from __future__ import annotations

from dataclasses import dataclass

from datasets import load_dataset
from torchtitan.rl.examples.dapo_math.data import (
    _MATH_PROMPT_TEMPLATE,
    DapoMathSample,
    _CyclingDataset,
)
from torchtitan.rl.rollout.data import RLDataset


class Gsm8kDataset(_CyclingDataset):
    """GSM8K problems, each with the number after its solution's ``####`` as the answer."""

    @dataclass(kw_only=True, slots=True)
    class Config(RLDataset.Config):
        repo_id: str = "openai/gsm8k"
        split: str = "train"
        """A split of the dataset, sliced as Hugging Face datasets slices one
        (``test[:200]``)."""
        seed: int = 42
        shuffle: bool = True

    def __init__(self, config: Config) -> None:
        rows = load_dataset(config.repo_id, "main", split=config.split)
        samples = [
            DapoMathSample(
                prompt=_MATH_PROMPT_TEMPLATE.format(problem=row["question"]),
                ground_truth=row["answer"].rsplit("####", 1)[1].strip().replace(",", ""),
            )
            for row in rows
        ]
        super().__init__(samples, seed=config.seed, shuffle=config.shuffle)
