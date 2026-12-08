"""``StdoutJsonLogger``: every metric as one ``PFMETRICS {json}`` line on stdout.

The console prints a fixed handful of fields (loss, tps, mfu). Without wandb or
TensorBoard every other metric -- the whole RL set: rewards, rollout counts, the
timing breakdown -- would be computed and dropped. One JSON line per log step
makes captured stdout a complete metrics sink: no credentials, no egress, no
per-node files to fetch. The control plane parses these lines.

ponytail: prefix-tagged JSON lines, parsed with a regex and json.loads. A real
sink (wandb/TB) is still the answer for long or many-actor runs.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

from torchtitan.observability.metrics import BaseLogger

__all__ = ["StdoutJsonLogger"]

logger = logging.getLogger(__name__)


class StdoutJsonLogger(BaseLogger):
    PREFIX = "PFMETRICS "

    @dataclass(kw_only=True, slots=True)
    class Config(BaseLogger.Config):
        pass

    def __init__(
        self,
        config: Config,
        *,
        log_dir: str | None = None,
        config_dict: dict[str, Any] | None = None,
        tag: str | None = None,
    ):
        # Keys stay untagged: the control plane's parser keys on the bare names.
        pass

    def log(self, metrics: dict[str, Any], step: int) -> None:
        logger.info(
            "%s%s",
            self.PREFIX,
            json.dumps({"step": step, **metrics}, default=str, sort_keys=True),
        )
