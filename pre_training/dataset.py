"""NPY dataset for TLS record length+direction pre-training."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
from torch.utils.data import Dataset

from pre_training.config import (
    RECORD_LENGTH_MAX_TOKEN,
    RECORD_LENGTH_MIN_TOKEN,
)
from pre_training.utils import install_numpy_pickle_compat


class TlsRecordPretrainDataset(Dataset):
    def __init__(self, npy_path: str):
        self.npy_path = Path(npy_path)
        self.samples = self._load_npy(self.npy_path)

    def _load_npy(self, path: Path) -> List[Dict[str, object]]:
        if path.suffix.lower() != ".npy":
            raise ValueError(f"TLS record pre-training expects a .npy dataset, got: {path}")
        if not path.exists():
            raise FileNotFoundError(f"NPY dataset not found: {path}")

        install_numpy_pickle_compat()
        payload = np.load(path, allow_pickle=True)
        if isinstance(payload, np.ndarray) and payload.shape == ():
            payload = payload.item()
        if not isinstance(payload, dict):
            raise ValueError(f"Unsupported NPY structure in {path}; expected a dict payload")

        required = {"record_length_seq", "direction_seq"}
        if not required.issubset(payload.keys()):
            raise ValueError(f"NPY dataset missing required keys: {required - set(payload.keys())}")

        length_seqs = payload["record_length_seq"]
        direction_seqs = payload["direction_seq"]
        session_ids = payload.get("session_id", [""] * len(length_seqs))
        if not (len(length_seqs) == len(direction_seqs) == len(session_ids)):
            raise ValueError(f"NPY dataset arrays have inconsistent lengths: {path}")

        samples: List[Dict[str, object]] = []
        for idx in range(len(length_seqs)):
            length_seq = [self._normalize_length(int(value)) for value in length_seqs[idx]]
            direction_seq = [int(value) for value in direction_seqs[idx]]
            if len(length_seq) != len(direction_seq):
                raise ValueError(
                    f"Sequence length mismatch at sample {idx}: "
                    f"record_length={len(length_seq)}, direction={len(direction_seq)}"
                )
            samples.append(
                {
                    "session_id": str(session_ids[idx]),
                    "record_length_seq": length_seq,
                    "direction_seq": direction_seq,
                }
            )
        return samples

    @staticmethod
    def _normalize_length(value: int) -> int:
        if value < RECORD_LENGTH_MIN_TOKEN:
            return RECORD_LENGTH_MIN_TOKEN
        if value > RECORD_LENGTH_MAX_TOKEN:
            return RECORD_LENGTH_MAX_TOKEN
        return value

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        return self.samples[idx]

