"""TLS record post-training classifier model."""

from __future__ import annotations

import math
from typing import Dict, List

import torch
import torch.nn as nn

from post_training.dataset import HANDSHAKE_SEGMENT_VOCAB_SIZE, HANDSHAKE_SEQUENCE_LENGTH, HANDSHAKE_VOCAB_SIZE
from pre_training.model import TlsRecordBertModel


class MlpClassifier(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: List[int], num_labels: int, dropout: float):
        super().__init__()
        layers: List[nn.Module] = []
        previous_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(previous_dim, hidden_dim),
                    nn.GELU(),
                    nn.LayerNorm(hidden_dim),
                    nn.Dropout(dropout),
                ]
            )
            previous_dim = hidden_dim
        layers.append(nn.Linear(previous_dim, num_labels))
        self.net = nn.Sequential(*layers)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                nn.init.zeros_(module.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


class FusionGate(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: List[int], dropout: float, initial_gate: float = 0.2):
        super().__init__()
        if not 0.0 < initial_gate < 1.0:
            raise ValueError("initial_gate must be in (0, 1)")
        self.initial_gate = float(initial_gate)
        layers: List[nn.Module] = []
        previous_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(previous_dim, hidden_dim),
                    nn.GELU(),
                    nn.LayerNorm(hidden_dim),
                    nn.Dropout(dropout),
                ]
            )
            previous_dim = hidden_dim
        layers.append(nn.Linear(previous_dim, 1))
        self.net = nn.Sequential(*layers)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        linear_modules = [module for module in self.modules() if isinstance(module, nn.Linear)]
        for module in linear_modules:
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            nn.init.zeros_(module.bias)
        if linear_modules:
            initial_logit = math.log(self.initial_gate / (1.0 - self.initial_gate))
            nn.init.constant_(linear_modules[-1].bias, initial_logit)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(features))


class HandshakeCnnEncoder(nn.Module):
    """Lightweight CNN encoder for fixed ClientHello/ServerHello byte tokens."""

    def __init__(
        self,
        vocab_size: int = HANDSHAKE_VOCAB_SIZE,
        sequence_length: int = HANDSHAKE_SEQUENCE_LENGTH,
        token_dim: int = 128,
        segment_vocab_size: int = HANDSHAKE_SEGMENT_VOCAB_SIZE,
        kernel_sizes: List[int] = None,
        output_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        kernel_sizes = kernel_sizes or [3, 5, 7, 9]
        if output_dim % len(kernel_sizes) != 0:
            raise ValueError("output_dim must be divisible by the number of CNN kernel sizes")
        channels_per_kernel = output_dim // len(kernel_sizes)
        self.output_dim = output_dim
        self.token_embeddings = nn.Embedding(vocab_size, token_dim)
        self.segment_embeddings = nn.Embedding(segment_vocab_size, token_dim)
        self.input_norm = nn.LayerNorm(token_dim)
        self.dropout = nn.Dropout(dropout)
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(
                    in_channels=token_dim,
                    out_channels=channels_per_kernel,
                    kernel_size=kernel_size,
                    padding=kernel_size // 2,
                )
                for kernel_size in kernel_sizes
            ]
        )
        self.activation = nn.GELU()
        self.output_norm = nn.LayerNorm(output_dim)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.Conv1d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="linear")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(
        self,
        handshake_ids: torch.Tensor,
        handshake_segment_ids: torch.Tensor,
        handshake_attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        _batch_size, seq_len = handshake_ids.shape
        hidden = (
            self.token_embeddings(handshake_ids)
            + self.segment_embeddings(handshake_segment_ids)
        )
        hidden = self.dropout(self.input_norm(hidden))
        conv_input = hidden.transpose(1, 2)
        mask = handshake_attention_mask.bool().unsqueeze(1)
        pooled_outputs = []
        for conv in self.convs:
            values = self.activation(conv(conv_input))
            if values.size(-1) != seq_len:
                values = values[:, :, :seq_len]
            values = values.masked_fill(~mask, torch.finfo(values.dtype).min)
            pooled = values.max(dim=-1).values
            has_tokens = handshake_attention_mask.bool().any(dim=-1, keepdim=True)
            pooled = torch.where(has_tokens, pooled, torch.zeros_like(pooled))
            pooled_outputs.append(pooled)
        return self.output_norm(torch.cat(pooled_outputs, dim=-1))


class TlsRecordBertClassifier(nn.Module):
    """Uses the BERT `[CLS]` embedding for classification."""

    def __init__(
        self,
        encoder: TlsRecordBertModel = None,
        classifier: MlpClassifier = None,
        freeze_encoder: bool = False,
        handshake_encoder: HandshakeCnnEncoder = None,
        enable_record_branch: bool = True,
        record_classifier: MlpClassifier = None,
        byte_classifier: MlpClassifier = None,
        fusion_gate: FusionGate = None,
        dual_modal_fusion: str = "gate",
    ):
        super().__init__()
        if not enable_record_branch and handshake_encoder is None:
            raise ValueError("at least one model branch must be enabled")
        if enable_record_branch and encoder is None:
            raise ValueError("encoder is required when record branch is enabled")
        self.encoder = encoder
        self.classifier = classifier
        self.freeze_encoder = freeze_encoder
        self.enable_record_branch = bool(enable_record_branch)
        self.handshake_encoder = handshake_encoder
        self.enable_handshake_branch = handshake_encoder is not None
        if dual_modal_fusion not in {"gate", "concat"}:
            raise ValueError("dual_modal_fusion must be 'gate' or 'concat'")
        self.dual_modal_fusion = dual_modal_fusion
        self.use_dual_modal = self.enable_record_branch and self.enable_handshake_branch
        self.use_late_fusion = self.use_dual_modal and self.dual_modal_fusion == "gate"
        if self.use_late_fusion:
            if record_classifier is None or byte_classifier is None or fusion_gate is None:
                raise ValueError("record_classifier, byte_classifier, and fusion_gate are required for late fusion")
        elif self.use_dual_modal and classifier is None:
            raise ValueError("classifier is required for concat fusion")
        elif classifier is None:
            raise ValueError("classifier is required")
        self.record_classifier = record_classifier
        self.byte_classifier = byte_classifier
        self.fusion_gate = fusion_gate
        self.record_feature_norm = (
            nn.LayerNorm(encoder.config.model.hidden_size)
            if self.enable_record_branch and self.enable_handshake_branch
            else None
        )
        self.handshake_feature_norm = (
            nn.LayerNorm(handshake_encoder.output_dim) if self.enable_handshake_branch else None
        )
        if self.enable_record_branch:
            self._freeze_pretraining_heads()
        if self.enable_record_branch and freeze_encoder:
            for parameter in self.encoder.parameters():
                parameter.requires_grad = False

    def _freeze_pretraining_heads(self) -> None:
        if self.encoder is None:
            return
        for module in [self.encoder.length_head, self.encoder.direction_head]:
            for parameter in module.parameters():
                parameter.requires_grad = False

    def forward(
        self,
        length_ids: torch.Tensor = None,
        direction_ids: torch.Tensor = None,
        attention_mask: torch.Tensor = None,
        handshake_ids: torch.Tensor = None,
        handshake_segment_ids: torch.Tensor = None,
        handshake_attention_mask: torch.Tensor = None,
    ) -> Dict[str, torch.Tensor]:
        cls_embedding = None
        if self.enable_record_branch and self.freeze_encoder:
            if length_ids is None or direction_ids is None or attention_mask is None:
                raise ValueError("record tensors are required when record branch is enabled")
            self.encoder.eval()
            with torch.no_grad():
                cls_embedding = self._encode_cls(length_ids, direction_ids, attention_mask)
        elif self.enable_record_branch:
            if length_ids is None or direction_ids is None or attention_mask is None:
                raise ValueError("record tensors are required when record branch is enabled")
            cls_embedding = self._encode_cls(length_ids, direction_ids, attention_mask)
        handshake_embedding = None
        features_list = []
        if self.enable_record_branch:
            if self.enable_handshake_branch:
                features_list.append(self.record_feature_norm(cls_embedding))
            else:
                features_list.append(cls_embedding)
        if self.enable_handshake_branch:
            if handshake_ids is None or handshake_segment_ids is None or handshake_attention_mask is None:
                raise ValueError("handshake tensors are required when handshake branch is enabled")
            handshake_embedding = self.handshake_encoder(
                handshake_ids=handshake_ids,
                handshake_segment_ids=handshake_segment_ids,
                handshake_attention_mask=handshake_attention_mask,
            )
            features_list.append(self.handshake_feature_norm(handshake_embedding))
        if self.use_late_fusion:
            record_features = features_list[0]
            byte_features = features_list[1]
            record_logits = self.record_classifier(record_features)
            byte_logits = self.byte_classifier(byte_features)
            gate = self.fusion_gate(torch.cat([byte_features, record_features], dim=-1))
            logits = gate * byte_logits + (1.0 - gate) * record_logits
            return {
                "logits": logits,
                "byte_logits": byte_logits,
                "record_logits": record_logits,
                "fusion_gate": gate,
                "cls_embedding": cls_embedding,
                "handshake_embedding": handshake_embedding,
                "features": torch.cat([byte_features, record_features], dim=-1),
            }
        if len(features_list) == 1:
            features = features_list[0]
        else:
            features = torch.cat(features_list, dim=-1)
        logits = self.classifier(features)
        return {
            "logits": logits,
            "cls_embedding": cls_embedding,
            "handshake_embedding": handshake_embedding,
            "features": features,
        }

    def _encode_cls(
        self,
        length_ids: torch.Tensor,
        direction_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = self.encoder._encode(
            length_ids=length_ids,
            direction_ids=direction_ids,
            attention_mask=attention_mask,
        )
        return hidden_states[:, 0]
