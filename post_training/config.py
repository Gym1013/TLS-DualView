"""Configuration for TLS record post-training classification."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from pre_training.config import RECORD_MAX_PACKETS


@dataclass
class DataConfig:
    dataset_dir: str = "data/processed/dataset_npz/CSTNET-TLS1.3"
    train_file: str = "train.npz"
    val_file: str = "val.npz"
    test_file: str = "test.npz"
    label_map_file: str = "label_map.json"
    max_records: int = RECORD_MAX_PACKETS

    def split_path(self, split: str) -> Path:
        if split == "train":
            return Path(self.dataset_dir) / self.train_file
        if split == "val":
            return Path(self.dataset_dir) / self.val_file
        if split == "test":
            return Path(self.dataset_dir) / self.test_file
        raise ValueError(f"Unknown split: {split}")


@dataclass
class ClassifierConfig:
    bert_dim: int = 768
    hidden_dims: List[int] = field(default_factory=lambda: [768, 256])
    dropout: float = 0.1
    enable_record_branch: bool = True
    enable_handshake_branch: bool = False
    handshake_embedding_dim: int = 256
    dual_modal_fusion: str = "gate"
    gate_hidden_dims: List[int] = field(default_factory=lambda: [256])
    initial_gate: float = 0.2
    lambda_byte: float = 0.3
    lambda_record: float = 0.3

    @property
    def input_dim(self) -> int:
        input_dim = self.bert_dim if self.enable_record_branch else 0
        if self.enable_handshake_branch:
            input_dim += self.handshake_embedding_dim
        return input_dim


@dataclass
class TrainConfig:
    output_dir: str = "outputs/post_training/default"
    batch_size: int = 128
    num_epochs: int = 10
    learning_rate: float = 1e-4
    encoder_learning_rate: float = 2e-5
    weight_decay: float = 1e-2
    max_grad_norm: float = 1.0
    log_every: int = 1
    num_workers: int = 0
    seed: int = 42
    device: str = "cuda"
    freeze_encoder: bool = False


@dataclass
class PostTrainingConfig:
    data: DataConfig = field(default_factory=DataConfig)
    classifier: ClassifierConfig = field(default_factory=ClassifierConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    pretrained_checkpoint: str = "outputs/pre_training/default/checkpoint_epoch_3.pt"
    random_init_encoder: bool = False

    def validate(self) -> None:
        if self.data.max_records <= 0:
            raise ValueError("max_records must be positive")
        if self.train.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.train.num_epochs <= 0:
            raise ValueError("num_epochs must be positive")
        if self.classifier.bert_dim <= 0:
            raise ValueError("bert_dim must be positive")
        if self.classifier.handshake_embedding_dim <= 0:
            raise ValueError("handshake_embedding_dim must be positive")
        if self.classifier.dual_modal_fusion not in {"gate", "concat"}:
            raise ValueError("dual_modal_fusion must be 'gate' or 'concat'")
        if not 0.0 < self.classifier.initial_gate < 1.0:
            raise ValueError("initial_gate must be in (0, 1)")
        if self.classifier.lambda_byte < 0.0 or self.classifier.lambda_record < 0.0:
            raise ValueError("lambda_byte and lambda_record must be non-negative")
        if not self.classifier.enable_record_branch and not self.classifier.enable_handshake_branch:
            raise ValueError("at least one of record branch or handshake branch must be enabled")
        if self.random_init_encoder and self.train.freeze_encoder:
            raise ValueError("--random-init-encoder and --freeze-encoder cannot be used together")
        if self.classifier.enable_record_branch and not self.random_init_encoder and not self.pretrained_checkpoint:
            raise ValueError("pretrained_checkpoint is required unless random_init_encoder is enabled")


def default_config() -> PostTrainingConfig:
    config = PostTrainingConfig()
    config.validate()
    return config
