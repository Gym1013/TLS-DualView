"""Small utilities for TLS record post-training."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import torch

from pre_training.utils import AverageMeter, ProgressBar, set_seed


def move_batch_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


__all__ = ["AverageMeter", "ProgressBar", "move_batch_to_device", "set_seed", "write_json"]

