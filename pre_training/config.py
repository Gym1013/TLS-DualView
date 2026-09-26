"""Configuration for TLS record BERT pre-training."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from pre_training.vocab import (
    RECORD_DIRECTION_VOCAB_PATH,
    RECORD_LENGTH_VOCAB_PATH,
    load_vocab,
    numeric_token_ids,
    token_to_id,
)


RECORD_MAX_PACKETS = 127
RECORD_SEQUENCE_LENGTH = RECORD_MAX_PACKETS + 1

RECORD_LENGTH_VOCAB = load_vocab(RECORD_LENGTH_VOCAB_PATH)
RECORD_LENGTH_TOKEN_TO_ID = token_to_id(RECORD_LENGTH_VOCAB)
RECORD_LENGTH_NUMERIC_TOKENS = numeric_token_ids(RECORD_LENGTH_VOCAB)
RECORD_LENGTH_MIN_TOKEN = min(RECORD_LENGTH_NUMERIC_TOKENS)
RECORD_LENGTH_MAX_TOKEN = max(RECORD_LENGTH_NUMERIC_TOKENS)
RECORD_LENGTH_PAD = RECORD_LENGTH_TOKEN_TO_ID["[PAD]"]
RECORD_LENGTH_CLS = RECORD_LENGTH_TOKEN_TO_ID["[CLS]"]
RECORD_LENGTH_MASK = RECORD_LENGTH_TOKEN_TO_ID["[MASK]"]
RECORD_LENGTH_VOCAB_SIZE = len(RECORD_LENGTH_VOCAB)
RECORD_LENGTH_LABEL_SIZE = RECORD_LENGTH_MAX_TOKEN + 1

RECORD_DIRECTION_VOCAB = load_vocab(RECORD_DIRECTION_VOCAB_PATH)
RECORD_DIRECTION_TOKEN_TO_ID = token_to_id(RECORD_DIRECTION_VOCAB)
RECORD_DIRECTION_NUMERIC_TOKENS = numeric_token_ids(RECORD_DIRECTION_VOCAB)
RECORD_DIRECTION_LABELS = len(RECORD_DIRECTION_NUMERIC_TOKENS)
RECORD_DIRECTION_CLS = RECORD_DIRECTION_TOKEN_TO_ID["[CLS]"]
RECORD_DIRECTION_PAD = RECORD_DIRECTION_TOKEN_TO_ID["[PAD]"]
RECORD_DIRECTION_MASK = RECORD_DIRECTION_TOKEN_TO_ID["[MASK]"]
RECORD_DIRECTION_VOCAB_SIZE = len(RECORD_DIRECTION_VOCAB)


@dataclass
class DataConfig:
    data_path: str = "data/processed/rolling_tls_records/tls_record_pretrain.npy"
    train_split_ratio: float = 0.9
    max_packets: int = RECORD_MAX_PACKETS
    length_vocab_size: int = RECORD_LENGTH_VOCAB_SIZE
    length_label_size: int = RECORD_LENGTH_LABEL_SIZE
    direction_vocab_size: int = RECORD_DIRECTION_VOCAB_SIZE
    direction_label_size: int = RECORD_DIRECTION_LABELS
    mlm_probability: float = 0.15
    mlm_length_only_prob: float = 0.6
    mlm_direction_only_prob: float = 0.2
    mlm_both_prob: float = 0.2
    random_replace_prob: float = 0.1
    keep_original_prob: float = 0.1
    pad_to_multiple_of: int = 1


@dataclass
class ModelConfig:
    hidden_size: int = 768
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    intermediate_size: int = 3072
    hidden_dropout_prob: float = 0.1
    attention_probs_dropout_prob: float = 0.1
    max_position_embeddings: int = RECORD_SEQUENCE_LENGTH
    layer_norm_eps: float = 1e-5
    use_length_features: bool = True
    use_direction_features: bool = True


@dataclass
class LossConfig:
    lambda_direction: float = 0.2


@dataclass
class TrainConfig:
    output_dir: str = "outputs/pre_training/default"
    batch_size: int = 128
    num_epochs: int = 3
    learning_rate: float = 1e-4
    weight_decay: float = 1e-2
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    log_every: int = 1
    num_workers: int = 0
    seed: int = 42
    device: str = "cuda"
    resume_from: str = ""
    intermediate_checkpoints_per_epoch: int = 0


@dataclass
class TlsRecordBertConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @property
    def special_token_ids(self) -> dict:
        return {
            "pad_length": RECORD_LENGTH_PAD,
            "cls_length": RECORD_LENGTH_CLS,
            "mask_length": RECORD_LENGTH_MASK,
            "cls_direction": RECORD_DIRECTION_CLS,
            "pad_direction": RECORD_DIRECTION_PAD,
            "mask_direction": RECORD_DIRECTION_MASK,
        }

    def validate(self) -> None:
        if self.data.max_packets <= 0:
            raise ValueError("max_packets must be positive")
        if self.model.max_position_embeddings < self.data.max_packets + 1:
            raise ValueError("max_position_embeddings must cover [CLS] + max_packets")
        if self.model.hidden_size % self.model.num_attention_heads != 0:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if self.data.length_vocab_size <= RECORD_LENGTH_MASK:
            raise ValueError("length_vocab_size must cover length special tokens")
        if self.data.direction_vocab_size < RECORD_DIRECTION_VOCAB_SIZE:
            raise ValueError("direction_vocab_size must cover 0/1 plus CLS/PAD/MASK")
        if self.data.direction_label_size != RECORD_DIRECTION_LABELS:
            raise ValueError("direction_label_size must match ordinary direction labels")
        if not 0.0 < self.data.train_split_ratio < 1.0:
            raise ValueError("train_split_ratio must be in (0, 1)")
        if not 0.0 <= self.data.mlm_probability <= 1.0:
            raise ValueError("mlm_probability must be in [0, 1]")
        task_prob_sum = (
            self.data.mlm_length_only_prob
            + self.data.mlm_direction_only_prob
            + self.data.mlm_both_prob
        )
        if any(
            value < 0.0
            for value in [
                self.data.mlm_length_only_prob,
                self.data.mlm_direction_only_prob,
                self.data.mlm_both_prob,
            ]
        ):
            raise ValueError("MLM task probabilities must be non-negative")
        if abs(task_prob_sum - 1.0) > 1e-6:
            raise ValueError("mlm_length_only_prob + mlm_direction_only_prob + mlm_both_prob must equal 1")
        if self.data.random_replace_prob + self.data.keep_original_prob > 1.0:
            raise ValueError("random_replace_prob + keep_original_prob must be <= 1")
        if self.train.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.train.num_epochs <= 0:
            raise ValueError("num_epochs must be positive")
        if self.train.intermediate_checkpoints_per_epoch < 0:
            raise ValueError("intermediate_checkpoints_per_epoch must be non-negative")


def default_config() -> TlsRecordBertConfig:
    config = TlsRecordBertConfig()
    config.validate()
    return config


def ensure_output_dir(path: str) -> Path:
    output_dir = Path(path)
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def metric_names() -> List[str]:
    return ["total_loss", "length_loss", "direction_loss"]
