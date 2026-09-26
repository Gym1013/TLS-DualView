"""Small training utilities for TLS record pre-training."""

from __future__ import annotations

import random
import sys
import importlib
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
from tqdm.auto import tqdm


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class AverageMeter:
    def __init__(self) -> None:
        self.total = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1) -> None:
        self.total += value * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.total / max(1, self.count)


class ProgressBar:
    def __init__(
        self,
        label: str,
        total: Optional[int] = None,
        width: int = 30,
        min_interval: float = 0.2,
        unit: str = "",
    ) -> None:
        self.total = total if total is None else max(1, int(total))
        self.current = 0
        self.finished = False
        self._bar = tqdm(
            total=self.total,
            desc=label,
            mininterval=min_interval,
            ncols=120,
            unit=unit.strip() or "it",
            leave=True,
            dynamic_ncols=True,
        )

    def update(
        self,
        current: int,
        total: Optional[int] = None,
        force: bool = False,
        status: Optional[str] = None,
    ) -> None:
        if self.finished:
            return
        if total is not None and self.total != max(1, int(total)):
            self.total = max(1, int(total))
            self._bar.total = self.total
            self._bar.refresh()
        next_current = max(0, int(current))
        self._bar.update(next_current - self.current)
        self.current = next_current
        if status is not None:
            self._bar.set_postfix_str(status, refresh=force)
        elif force:
            self._bar.refresh()

    def render(self, force: bool = False) -> None:
        if force and not self.finished:
            self._bar.refresh()

    def finish(self, current: Optional[int] = None) -> None:
        if current is not None:
            self.update(current, force=True)
        elif self.total is not None:
            self.update(self.total, force=True)
        self._bar.close()
        self.finished = True


def move_batch_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


def install_numpy_pickle_compat() -> None:
    """Allow NumPy 1.x to load object NPY files pickled by NumPy 2.x."""
    try:
        import numpy.core as numpy_core

        sys.modules.setdefault("numpy._core", numpy_core)
        for name in ("multiarray", "numeric", "fromnumeric", "_multiarray_umath", "umath"):
            try:
                module = __import__(f"numpy.core.{name}", fromlist=[name])
            except Exception:
                continue
            sys.modules.setdefault(f"numpy._core.{name}", module)
    except Exception:
        pass


def install_legacy_checkpoint_compat() -> None:
    """Allow checkpoints saved before the package rename to be loaded."""
    aliases = {
        "tls_record_pre_training": "pre_training",
        "tls_record_pre_training.config": "pre_training.config",
        "tls_record_pre_training.dataset": "pre_training.dataset",
        "tls_record_pre_training.collator": "pre_training.collator",
        "tls_record_pre_training.losses": "pre_training.losses",
        "tls_record_pre_training.model": "pre_training.model",
        "tls_record_pre_training.train": "pre_training.train",
        "tls_record_pre_training.utils": "pre_training.utils",
    }
    for old_name, new_name in aliases.items():
        if old_name not in sys.modules:
            sys.modules[old_name] = importlib.import_module(new_name)


def save_checkpoint(path: Path, model, optimizer, scheduler, epoch: int, config) -> None:
    base = model.module if hasattr(model, "module") else model
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": base.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "epoch": epoch,
            "config": config,
        },
        path,
    )


def load_state_dict_compatible(module, state_dict: Dict[str, torch.Tensor]) -> Tuple[list, list, list]:
    current = module.state_dict()
    compatible = {}
    skipped = []
    for key, value in state_dict.items():
        if key in current and current[key].shape != value.shape:
            skipped.append(key)
            continue
        compatible[key] = value
    result = module.load_state_dict(compatible, strict=False)
    return list(result.missing_keys), list(result.unexpected_keys), skipped


def load_checkpoint(path: str, model, optimizer=None, scheduler=None) -> int:
    install_legacy_checkpoint_compat()
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    base = model.module if hasattr(model, "module") else model
    state_dict = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    load_state_dict_compatible(base, state_dict)
    if isinstance(checkpoint, dict):
        if optimizer is not None and checkpoint.get("optimizer") is not None:
            try:
                optimizer.load_state_dict(checkpoint["optimizer"])
            except ValueError:
                pass
        if scheduler is not None and checkpoint.get("scheduler") is not None:
            try:
                scheduler.load_state_dict(checkpoint["scheduler"])
            except ValueError:
                pass
        return int(checkpoint.get("epoch", 0))
    return 0
