#!/usr/bin/env python3
"""Evaluate a saved post-training classifier on a dataset split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from post_training.dataset import PostTrainingCollator, PostTrainingSessionDataset
from post_training.metrics import compute_classification_metrics
from post_training.model import FusionGate, HandshakeCnnEncoder, MlpClassifier, TlsRecordBertClassifier
from post_training.runtime import apply_max_records, apply_record_feature_mode, load_encoder_checkpoint, resolve_device
from post_training.utils import move_batch_to_device, write_json
from pre_training.config import default_config as default_encoder_config
from pre_training.model import TlsRecordBertModel
from pre_training.utils import install_legacy_checkpoint_compat, load_state_dict_compatible


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate post-training best_classifier.pt.")
    parser.add_argument("result_dir", help="Post-training output directory containing run_config.json and best_classifier.pt.")
    parser.add_argument("--output", default=None, help="Output metrics JSON path. Default: result_dir/test_eval_metrics.json.")
    parser.add_argument("--num-workers", type=int, default=None, help="Override DataLoader workers.")
    parser.add_argument("--device", default=None, help="Override device, e.g. cuda or cpu.")
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_torch(path: Path, device: torch.device):
    install_legacy_checkpoint_compat()
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def resolve_checkpoint(result_dir: Path, checkpoint_arg: str) -> Path:
    checkpoint = Path(checkpoint_arg)
    candidates = [checkpoint] if checkpoint.is_absolute() else [checkpoint, result_dir / checkpoint]
    if not checkpoint.is_absolute() and checkpoint.name != str(checkpoint):
        candidates.append(result_dir / checkpoint.name)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"classifier checkpoint not found: {checkpoint_arg}")


def load_encoder_config(
    pretrained_checkpoint: str | None,
    classifier_payload: dict,
    classifier_config: dict,
    max_records: int | None = None,
    record_feature_mode: str = "both",
):
    if not bool(classifier_config.get("enable_record_branch", True)):
        return None
    payload_config = classifier_payload.get("encoder_config") if isinstance(classifier_payload, dict) else None
    if payload_config is not None:
        config = payload_config
        if max_records is not None:
            apply_max_records(config, max_records)
        apply_record_feature_mode(config, record_feature_mode)
        return config

    if pretrained_checkpoint:
        checkpoint_path = Path(pretrained_checkpoint)
        if checkpoint_path.is_file():
            checkpoint = load_torch(checkpoint_path, torch.device("cpu"))
            if isinstance(checkpoint, dict) and checkpoint.get("config") is not None:
                config = checkpoint["config"]
                if max_records is not None:
                    apply_max_records(config, max_records)
                apply_record_feature_mode(config, record_feature_mode)
                return config

    config = default_encoder_config()
    bert_dim = int(classifier_config.get("bert_dim", config.model.hidden_size))
    if bert_dim != config.model.hidden_size:
        config.model.hidden_size = bert_dim
        if config.model.intermediate_size == 3072:
            config.model.intermediate_size = bert_dim * 4
    if max_records is not None:
        apply_max_records(config, max_records)
    apply_record_feature_mode(config, record_feature_mode)
    return config


def classifier_config_from(run_config: dict, checkpoint_payload: dict) -> SimpleNamespace:
    payload_config = checkpoint_payload.get("classifier_config") if isinstance(checkpoint_payload, dict) else None
    source = payload_config if isinstance(payload_config, dict) else run_config
    return SimpleNamespace(
        bert_dim=int(source.get("bert_dim", run_config.get("bert_dim", 768))),
        hidden_dims=[int(value) for value in source.get("hidden_dims", run_config.get("hidden_dims", [768, 256]))],
        dropout=float(source.get("dropout", run_config.get("dropout", 0.1))),
        enable_record_branch=bool(
            source.get(
                "enable_record_branch",
                source.get("use_record_branch", run_config.get("use_record_branch", run_config.get("enable_record_branch", True))),
            )
        ),
        enable_handshake_branch=bool(
            source.get(
                "enable_handshake_branch",
                source.get(
                    "use_handshake_branch",
                    run_config.get("use_handshake_branch", run_config.get("enable_handshake_branch", False)),
                ),
            )
        ),
        handshake_embedding_dim=int(
            source.get("handshake_embedding_dim", run_config.get("handshake_embedding_dim", 256))
        ),
        dual_modal_fusion=str(source.get("dual_modal_fusion", run_config.get("dual_modal_fusion", "gate"))),
        gate_hidden_dims=[
            int(value) for value in source.get("gate_hidden_dims", run_config.get("gate_hidden_dims", [256]))
        ],
        initial_gate=float(source.get("initial_gate", run_config.get("initial_gate", 0.2))),
    )


def classifier_input_dim(config: SimpleNamespace) -> int:
    input_dim = config.bert_dim if config.enable_record_branch else 0
    if config.enable_handshake_branch:
        input_dim += config.handshake_embedding_dim
    return input_dim


def build_model(
    payload: dict,
    run_config: dict,
    device: torch.device,
    num_labels: int,
    max_records: int | None = None,
) -> TlsRecordBertClassifier:
    classifier_config = classifier_config_from(run_config, payload)
    pretrained_checkpoint = run_config.get("pretrained_checkpoint")
    random_init_encoder = bool(run_config.get("random_init_encoder", False))
    freeze_encoder = bool(run_config.get("freeze_encoder", False))

    encoder_config = load_encoder_config(
        pretrained_checkpoint,
        payload,
        vars(classifier_config),
        max_records=max_records if max_records is not None else run_config.get("max_records"),
        record_feature_mode=str(run_config.get("record_feature_mode", "both")),
    )
    encoder = None
    if classifier_config.enable_record_branch:
        encoder = TlsRecordBertModel(encoder_config).to(device)
        if isinstance(payload, dict) and payload.get("encoder") is not None:
            load_state_dict_compatible(encoder, payload["encoder"])
        elif not random_init_encoder:
            load_encoder_checkpoint(pretrained_checkpoint, encoder, device)
        else:
            raise ValueError("best checkpoint has no encoder state for random-init encoder run")

    handshake_encoder = None
    if classifier_config.enable_handshake_branch:
        handshake_encoder = HandshakeCnnEncoder(
            output_dim=classifier_config.handshake_embedding_dim,
            dropout=classifier_config.dropout,
        ).to(device)
        if payload.get("handshake_encoder") is None:
            raise ValueError("checkpoint missing handshake_encoder state")
        handshake_encoder.load_state_dict(payload["handshake_encoder"])

    use_late_fusion = (
        classifier_config.enable_record_branch
        and classifier_config.enable_handshake_branch
        and classifier_config.dual_modal_fusion == "gate"
    )
    classifier = None
    record_classifier = None
    byte_classifier = None
    fusion_gate = None
    if use_late_fusion and payload.get("record_classifier") is not None:
        record_classifier = MlpClassifier(
            input_dim=classifier_config.bert_dim,
            hidden_dims=classifier_config.hidden_dims,
            num_labels=num_labels,
            dropout=classifier_config.dropout,
        )
        byte_classifier = MlpClassifier(
            input_dim=classifier_config.handshake_embedding_dim,
            hidden_dims=classifier_config.hidden_dims,
            num_labels=num_labels,
            dropout=classifier_config.dropout,
        )
        fusion_gate = FusionGate(
            input_dim=classifier_config.bert_dim + classifier_config.handshake_embedding_dim,
            hidden_dims=classifier_config.gate_hidden_dims,
            dropout=classifier_config.dropout,
            initial_gate=classifier_config.initial_gate,
        )
        record_classifier.load_state_dict(payload["record_classifier"])
        byte_classifier.load_state_dict(payload["byte_classifier"])
        fusion_gate.load_state_dict(payload["fusion_gate"])
    else:
        classifier = MlpClassifier(
            input_dim=classifier_input_dim(classifier_config),
            hidden_dims=classifier_config.hidden_dims,
            num_labels=num_labels,
            dropout=classifier_config.dropout,
        )
        classifier.load_state_dict(payload["classifier"])
    model = TlsRecordBertClassifier(
        encoder=encoder,
        classifier=classifier,
        freeze_encoder=freeze_encoder,
        handshake_encoder=handshake_encoder,
        enable_record_branch=classifier_config.enable_record_branch,
        record_classifier=record_classifier,
        byte_classifier=byte_classifier,
        fusion_gate=fusion_gate,
        dual_modal_fusion=classifier_config.dual_modal_fusion,
    )
    if classifier_config.enable_handshake_branch:
        if classifier_config.enable_record_branch and payload.get("record_feature_norm") is not None:
            model.record_feature_norm.load_state_dict(payload["record_feature_norm"])
        if payload.get("handshake_feature_norm") is not None:
            model.handshake_feature_norm.load_state_dict(payload["handshake_feature_norm"])
    return model.to(device)


def invert_label_map(label_map: Dict[str, int]) -> Dict[int, str]:
    return {int(value): str(key) for key, value in label_map.items()}


def compute_metrics(
    labels: List[int],
    predictions: List[int],
    losses: List[tuple[float, int]],
    label_names: Dict[int, str],
) -> dict:
    return compute_classification_metrics(labels, predictions, losses, label_names)


def evaluate(model, dataloader: DataLoader, device: torch.device) -> tuple[List[int], List[int], List[tuple[float, int]]]:
    model.eval()
    labels_all: List[int] = []
    predictions_all: List[int] = []
    losses: List[tuple[float, int]] = []
    with torch.no_grad():
        for batch in dataloader:
            labels = batch.pop("labels").to(device)
            batch = move_batch_to_device(batch, device)
            outputs = model(**batch)
            logits = outputs["logits"]
            loss = F.cross_entropy(logits, labels)
            losses.append((float(loss.detach().cpu().item()), int(labels.size(0))))
            labels_all.extend(int(value) for value in labels.detach().cpu().tolist())
            predictions_all.extend(int(value) for value in logits.argmax(dim=-1).detach().cpu().tolist())
    return labels_all, predictions_all, losses


def main() -> int:
    args = parse_args()
    result_dir = Path(args.result_dir).expanduser().resolve()
    if not result_dir.is_dir():
        raise NotADirectoryError(f"result_dir not found: {result_dir}")

    run_config_path = result_dir / "run_config.json"
    if not run_config_path.is_file():
        raise FileNotFoundError(f"run_config.json not found: {run_config_path}")
    run_config = load_json(run_config_path)

    checkpoint_arg = run_config.get("test_checkpoint") or "best_classifier.pt"
    checkpoint_path = resolve_checkpoint(result_dir, str(checkpoint_arg))
    print(f"[checkpoint] {checkpoint_path}")
    device = resolve_device(args.device or run_config.get("device", "cuda"))
    payload = load_torch(checkpoint_path, device)
    if not isinstance(payload, dict) or "classifier" not in payload:
        raise ValueError(f"Invalid classifier checkpoint: {checkpoint_path}")

    label_map = payload.get("label_map") or run_config.get("label_map")
    if not isinstance(label_map, dict) or not label_map:
        raise ValueError("label_map missing from checkpoint and run_config")
    label_map = {str(key): int(value) for key, value in label_map.items()}
    label_names = invert_label_map(label_map)

    split_name = "test"
    dataset_dir = Path(run_config["dataset_dir"])
    split_path = dataset_dir / f"{split_name}.npz"
    if not split_path.is_file():
        raise FileNotFoundError(f"{split_name}.npz not found: {split_path}")

    classifier_config = classifier_config_from(run_config, payload)
    max_records = int(run_config.get("max_records", 127))
    encoder_config = load_encoder_config(
        run_config.get("pretrained_checkpoint"),
        payload,
        vars(classifier_config),
        max_records=max_records,
        record_feature_mode=str(run_config.get("record_feature_mode", "both")),
    )
    collator = PostTrainingCollator(
        encoder_config,
        enable_handshake_branch=classifier_config.enable_handshake_branch,
        enable_record_branch=classifier_config.enable_record_branch,
    )
    dataset = PostTrainingSessionDataset(str(split_path))
    dataloader = DataLoader(
        dataset,
        batch_size=int(run_config.get("batch_size", 128)),
        shuffle=False,
        num_workers=int(args.num_workers if args.num_workers is not None else 0),
        collate_fn=collator,
        pin_memory=device.type == "cuda",
    )

    model = build_model(payload, run_config, device, len(label_map), max_records=max_records)
    labels, predictions, losses = evaluate(model, dataloader, device)
    metrics = compute_metrics(labels, predictions, losses, label_names)
    output = {
        "result_dir": str(result_dir),
        "checkpoint": str(checkpoint_path),
        "run_config": str(run_config_path),
        "dataset_split": split_name,
        "dataset_path": str(split_path),
        "max_records": max_records,
        "num_classes": len(label_map),
        "label_map": label_map,
        "metrics": metrics,
    }

    output_path = Path(args.output).expanduser().resolve() if args.output else result_dir / f"{split_name}_eval_metrics.json"
    write_json(output_path, output)
    print(f"[{split_name}] accuracy={metrics['accuracy']:.6f} loss={metrics['loss']:.6f} samples={metrics['total']}")
    print(f"[DONE] metrics saved to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



