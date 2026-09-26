"""Shared runtime helpers for post-training train/eval entry points."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict

import torch

from pre_training.model import TlsRecordBertModel
from pre_training.utils import install_legacy_checkpoint_compat, load_state_dict_compatible

RECORD_FEATURE_MODES = ("both", "length-only", "direction-only")


def apply_max_records(encoder_config, max_records: int) -> None:
    encoder_config.data.max_packets = int(max_records)
    encoder_config.model.max_position_embeddings = max(
        encoder_config.model.max_position_embeddings,
        encoder_config.data.max_packets + 1,
    )
    encoder_config.validate()


def apply_record_feature_mode(encoder_config, mode: str) -> None:
    if mode == "both":
        encoder_config.model.use_length_features = True
        encoder_config.model.use_direction_features = True
    elif mode == "length-only":
        encoder_config.model.use_length_features = True
        encoder_config.model.use_direction_features = False
    elif mode == "direction-only":
        encoder_config.model.use_length_features = False
        encoder_config.model.use_direction_features = True
    else:
        raise ValueError(f"record_feature_mode must be one of {RECORD_FEATURE_MODES}: {mode}")
    encoder_config.validate()


def resolve_device(device_name: str) -> torch.device:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        return torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
    if device_name == "cpu":
        return torch.device("cpu")
    if device_name.startswith("cuda") and torch.cuda.is_available():
        return torch.device(device_name)
    print(f"Warning: requested device '{device_name}' is unavailable; falling back to CPU.")
    return torch.device("cpu")


def load_label_map(path: Path) -> Dict[str, int]:
    with path.open("r", encoding="utf-8") as handle:
        label_map = json.load(handle)
    if not isinstance(label_map, dict) or not label_map:
        raise ValueError(f"Invalid label_map.json: {path}")
    return {str(name): int(label) for name, label in label_map.items()}


def load_encoder_checkpoint(path: str, encoder: TlsRecordBertModel, device: torch.device) -> None:
    checkpoint_path = Path(path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Pre-training checkpoint not found: {checkpoint_path}")
    install_legacy_checkpoint_compat()
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    load_state_dict_compatible(encoder, state_dict)
