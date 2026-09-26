"""Batch builder for TLS record length+direction MLM pre-training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import torch

from pre_training.config import (
    RECORD_DIRECTION_LABELS,
    RECORD_LENGTH_MAX_TOKEN,
    RECORD_LENGTH_MIN_TOKEN,
    TlsRecordBertConfig,
)


@dataclass
class TlsRecordPretrainCollator:
    config: TlsRecordBertConfig

    def __post_init__(self) -> None:
        self.special = self.config.special_token_ids

    def _truncate(self, seq: List[int]) -> List[int]:
        return seq[: self.config.data.max_packets]

    def _validate_length_token(self, token_id: int) -> int:
        if token_id < RECORD_LENGTH_MIN_TOKEN or token_id > RECORD_LENGTH_MAX_TOKEN:
            raise ValueError(f"length token id {token_id} is out of range [1, {RECORD_LENGTH_MAX_TOKEN}]")
        return token_id

    def _validate_direction_token(self, token_id: int) -> int:
        if token_id < 0 or token_id >= RECORD_DIRECTION_LABELS:
            raise ValueError(f"direction token id {token_id} is out of range [0, {RECORD_DIRECTION_LABELS - 1}]")
        return token_id

    def _pad_length(self, batch_max_packets: int) -> int:
        return self.config.data.max_packets

    def _apply_801010(
        self,
        inputs: torch.Tensor,
        selected_mask: torch.Tensor,
        mask_token_id: int,
        valid_min_token: int,
        valid_token_high: int,
    ) -> None:
        if selected_mask.sum().item() == 0:
            return

        rand = torch.rand_like(inputs.float())
        keep_threshold = self.config.data.keep_original_prob
        random_threshold = keep_threshold + self.config.data.random_replace_prob

        keep_original = selected_mask & (rand < keep_threshold)
        random_replace = selected_mask & (rand >= keep_threshold) & (rand < random_threshold)
        mask_replace = selected_mask & ~(keep_original | random_replace)

        inputs[mask_replace] = mask_token_id
        if random_replace.sum().item() > 0:
            inputs[random_replace] = torch.randint(
                low=valid_min_token,
                high=valid_token_high,
                size=(int(random_replace.sum().item()),),
                dtype=torch.long,
            )

    def __call__(self, features: List[Dict[str, object]]) -> Dict[str, torch.Tensor]:
        truncated = []
        max_packets = 0
        for item in features:
            length_seq = self._truncate(item["record_length_seq"])
            direction_seq = self._truncate(item["direction_seq"])
            truncated.append(
                {
                    "record_length_seq": length_seq,
                    "direction_seq": direction_seq,
                }
            )
            max_packets = max(max_packets, len(length_seq))

        padded_packets = self._pad_length(max_packets)
        seq_len = padded_packets + 1
        batch_size = len(truncated)

        length_ids = torch.full((batch_size, seq_len), self.special["pad_length"], dtype=torch.long)
        direction_ids = torch.full((batch_size, seq_len), self.special["pad_direction"], dtype=torch.long)
        attention_mask = torch.zeros((batch_size, seq_len), dtype=torch.long)
        packet_mask = torch.zeros((batch_size, seq_len), dtype=torch.bool)
        length_labels = torch.full((batch_size, seq_len), -100, dtype=torch.long)
        direction_labels = torch.full((batch_size, seq_len), -100, dtype=torch.long)

        length_ids[:, 0] = self.special["cls_length"]
        direction_ids[:, 0] = self.special["cls_direction"]
        attention_mask[:, 0] = 1

        for row, item in enumerate(truncated):
            packet_count = len(item["record_length_seq"])
            if packet_count == 0:
                continue
            if len(item["record_length_seq"]) != len(item["direction_seq"]):
                raise ValueError("record_length_seq and direction_seq must have equal length")

            lengths = torch.tensor(
                [self._validate_length_token(int(token)) for token in item["record_length_seq"]],
                dtype=torch.long,
            )
            directions = torch.tensor(
                [self._validate_direction_token(int(token)) for token in item["direction_seq"]],
                dtype=torch.long,
            )

            start, end = 1, packet_count + 1
            length_ids[row, start:end] = lengths
            direction_ids[row, start:end] = directions
            attention_mask[row, start:end] = 1
            packet_mask[row, start:end] = True

            candidate_positions = torch.nonzero(packet_mask[row], as_tuple=False).flatten()
            if candidate_positions.numel() == 0:
                continue
            selected_count = max(1, int(round(candidate_positions.numel() * self.config.data.mlm_probability)))
            selected_positions = candidate_positions[torch.randperm(candidate_positions.numel())[:selected_count]]

            length_selected = torch.zeros(seq_len, dtype=torch.bool)
            direction_selected = torch.zeros(seq_len, dtype=torch.bool)
            task_rand = torch.rand(selected_positions.numel())
            length_only_cutoff = self.config.data.mlm_length_only_prob
            direction_only_cutoff = length_only_cutoff + self.config.data.mlm_direction_only_prob
            length_only_positions = selected_positions[task_rand < length_only_cutoff]
            direction_only_positions = selected_positions[
                (task_rand >= length_only_cutoff) & (task_rand < direction_only_cutoff)
            ]
            both_positions = selected_positions[task_rand >= direction_only_cutoff]
            length_selected[length_only_positions] = True
            length_selected[both_positions] = True
            direction_selected[direction_only_positions] = True
            direction_selected[both_positions] = True

            if self.config.model.use_length_features:
                length_label_positions = torch.nonzero(length_selected, as_tuple=False).flatten()
                if length_label_positions.numel() > 0:
                    length_labels[row, length_label_positions] = lengths[length_label_positions - 1]
                self._apply_801010(
                    length_ids[row],
                    length_selected,
                    self.special["mask_length"],
                    valid_min_token=RECORD_LENGTH_MIN_TOKEN,
                    valid_token_high=RECORD_LENGTH_MAX_TOKEN + 1,
                )
            if self.config.model.use_direction_features:
                direction_label_positions = torch.nonzero(direction_selected, as_tuple=False).flatten()
                if direction_label_positions.numel() > 0:
                    direction_labels[row, direction_label_positions] = directions[direction_label_positions - 1]
                self._apply_801010(
                    direction_ids[row],
                    direction_selected,
                    self.special["mask_direction"],
                    valid_min_token=0,
                    valid_token_high=RECORD_DIRECTION_LABELS,
                )

        return {
            "length_ids": length_ids,
            "direction_ids": direction_ids,
            "attention_mask": attention_mask,
            "packet_mask": packet_mask,
            "length_labels": length_labels,
            "direction_labels": direction_labels,
        }

