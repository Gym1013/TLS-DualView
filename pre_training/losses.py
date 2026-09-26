"""Loss helpers for TLS record pre-training."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def safe_cross_entropy(logits: torch.Tensor, labels: torch.Tensor, ignore_index: int = -100) -> torch.Tensor:
    valid = labels.ne(ignore_index)
    if valid.sum().item() == 0:
        return logits.sum() * 0.0
    return F.cross_entropy(logits, labels, ignore_index=ignore_index)
