"""TLS record BERT encoder with length and direction MLM heads."""

from __future__ import annotations

import inspect
from typing import Dict

import torch
import torch.nn as nn

from pre_training.config import TlsRecordBertConfig
from pre_training.losses import safe_cross_entropy


class TlsRecordBertEmbeddings(nn.Module):
    def __init__(self, config: TlsRecordBertConfig):
        super().__init__()
        self.config = config
        self.length_embeddings = nn.Embedding(config.data.length_vocab_size, config.model.hidden_size)
        self.direction_embeddings = nn.Embedding(config.data.direction_vocab_size, config.model.hidden_size)
        self.position_embeddings = nn.Embedding(config.model.max_position_embeddings, config.model.hidden_size)
        self.cls_embedding = nn.Parameter(torch.zeros(config.model.hidden_size))
        self.layer_norm = nn.LayerNorm(config.model.hidden_size, eps=config.model.layer_norm_eps)
        self.dropout = nn.Dropout(config.model.hidden_dropout_prob)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for embedding in [
            self.length_embeddings,
            self.direction_embeddings,
            self.position_embeddings,
        ]:
            nn.init.normal_(embedding.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.cls_embedding, mean=0.0, std=0.02)
        nn.init.ones_(self.layer_norm.weight)
        nn.init.zeros_(self.layer_norm.bias)

    def forward(
        self,
        length_ids: torch.Tensor,
        direction_ids: torch.Tensor,
    ) -> torch.Tensor:
        if length_ids.shape != direction_ids.shape:
            raise ValueError(f"length_ids and direction_ids shape mismatch: {length_ids.shape} vs {direction_ids.shape}")
        if direction_ids.numel() > 0:
            min_id = int(direction_ids.min().item())
            max_id = int(direction_ids.max().item())
            if min_id < 0 or max_id >= self.config.data.direction_vocab_size:
                raise ValueError(
                    f"direction_ids out of range [0, {self.config.data.direction_vocab_size - 1}]: "
                    f"min={min_id}, max={max_id}"
                )
        batch_size, seq_len = length_ids.shape
        position_ids = torch.arange(seq_len, device=length_ids.device).unsqueeze(0).expand(batch_size, seq_len)
        hidden = self.position_embeddings(position_ids)
        if self.config.model.use_length_features:
            hidden = hidden + self.length_embeddings(length_ids)
        if self.config.model.use_direction_features:
            hidden = hidden + self.direction_embeddings(direction_ids)
        hidden[:, 0, :] = self.cls_embedding.unsqueeze(0) + self.position_embeddings(position_ids[:, 0])
        hidden = self.layer_norm(hidden)
        return self.dropout(hidden)


class TlsRecordBertModel(nn.Module):
    def __init__(self, config: TlsRecordBertConfig):
        super().__init__()
        self.config = config
        self.embeddings = TlsRecordBertEmbeddings(config)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.model.hidden_size,
            nhead=config.model.num_attention_heads,
            dim_feedforward=config.model.intermediate_size,
            dropout=config.model.hidden_dropout_prob,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        encoder_kwargs = {"num_layers": config.model.num_hidden_layers}
        if "enable_nested_tensor" in inspect.signature(nn.TransformerEncoder.__init__).parameters:
            encoder_kwargs["enable_nested_tensor"] = False
        self.encoder = nn.TransformerEncoder(encoder_layer, **encoder_kwargs)
        self.length_head = nn.Linear(config.model.hidden_size, config.data.length_label_size)
        self.direction_head = nn.Linear(config.model.hidden_size, config.data.direction_label_size)
        self._reset_heads()
        self._freeze_disabled_feature_parameters()

    def _reset_heads(self) -> None:
        for module in [self.length_head, self.direction_head]:
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            nn.init.zeros_(module.bias)

    def _freeze_disabled_feature_parameters(self) -> None:
        if not self.config.model.use_length_features:
            for module in [self.embeddings.length_embeddings, self.length_head]:
                for parameter in module.parameters():
                    parameter.requires_grad = False
        if not self.config.model.use_direction_features:
            for module in [self.embeddings.direction_embeddings, self.direction_head]:
                for parameter in module.parameters():
                    parameter.requires_grad = False
    def _encode(
        self,
        length_ids: torch.Tensor,
        direction_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        if length_ids.shape != direction_ids.shape or length_ids.shape != attention_mask.shape:
            raise ValueError(
                "length_ids, direction_ids, and attention_mask must have the same shape: "
                f"length={length_ids.shape}, direction={direction_ids.shape}, attention={attention_mask.shape}"
            )
        hidden_states = self.embeddings(
            length_ids=length_ids,
            direction_ids=direction_ids,
        )
        return self.encoder(hidden_states, src_key_padding_mask=attention_mask.eq(0))

    def forward(
        self,
        length_ids: torch.Tensor,
        direction_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        packet_mask: torch.Tensor = None,
        length_labels: torch.Tensor = None,
        direction_labels: torch.Tensor = None,
    ) -> Dict[str, torch.Tensor]:
        hidden_states = self._encode(
            length_ids=length_ids,
            direction_ids=direction_ids,
            attention_mask=attention_mask,
        )
        length_logits = self.length_head(hidden_states)
        if self.config.model.use_direction_features:
            direction_logits = self.direction_head(hidden_states)
        else:
            direction_logits = hidden_states.new_zeros(
                (*hidden_states.shape[:2], self.config.data.direction_label_size)
            )
        outputs = {
            "hidden_states": hidden_states,
            "cls_embedding": hidden_states[:, 0],
            "length_logits": length_logits,
            "direction_logits": direction_logits,
        }

        if length_labels is not None and self.config.model.use_length_features:
            outputs["length_loss"] = safe_cross_entropy(
                length_logits.view(-1, length_logits.size(-1)),
                length_labels.view(-1),
            )
        else:
            outputs["length_loss"] = hidden_states.new_zeros(())

        if direction_labels is not None and self.config.model.use_direction_features:
            outputs["direction_loss"] = safe_cross_entropy(
                direction_logits.view(-1, direction_logits.size(-1)),
                direction_labels.view(-1),
            )
        else:
            outputs["direction_loss"] = hidden_states.new_zeros(())

        outputs["total_loss"] = outputs["length_loss"] + self.config.loss.lambda_direction * outputs["direction_loss"]
        return outputs

