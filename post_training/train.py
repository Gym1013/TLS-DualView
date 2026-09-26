"""Train a classifier on TLS record BERT embeddings."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import os
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.utils.data import DataLoader, DistributedSampler

from post_training.config import default_config
from post_training.dataset import PostTrainingCollator, PostTrainingSessionDataset
from post_training.metrics import compute_classification_metrics
from post_training.model import FusionGate, HandshakeCnnEncoder, MlpClassifier, TlsRecordBertClassifier
from post_training.runtime import (
    RECORD_FEATURE_MODES,
    apply_max_records,
    apply_record_feature_mode,
    load_encoder_checkpoint,
    load_label_map,
    resolve_device,
)
from post_training.utils import AverageMeter, ProgressBar, move_batch_to_device, set_seed, write_json
from pre_training.config import default_config as default_encoder_config
from pre_training.model import TlsRecordBertModel
from pre_training.utils import install_legacy_checkpoint_compat, load_state_dict_compatible


def is_distributed() -> bool:
    return "RANK" in os.environ and "WORLD_SIZE" in os.environ


def setup_distributed() -> Dict[str, int]:
    if not is_distributed():
        return {"rank": 0, "local_rank": 0, "world_size": 1}
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    return {"rank": rank, "local_rank": local_rank, "world_size": world_size}


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(rank: int) -> bool:
    return rank == 0


def unwrap_model(model):
    return model.module if hasattr(model, "module") else model


def classifier_config_payload(config) -> Dict:
    payload = asdict(config.classifier)
    payload["use_record_branch"] = payload.pop("enable_record_branch")
    payload["use_handshake_branch"] = payload.pop("enable_handshake_branch")
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train TLS record post-training classifier.")
    parser.add_argument("--dataset-dir", required=True, help="Prepared dataset directory with train/val/test NPZ files.")
    parser.add_argument("--output-dir", default=None, help="Output directory for checkpoints and metrics.")
    parser.add_argument("--pretrained-checkpoint", default=None, help="TLS record BERT checkpoint.")
    parser.add_argument("--max-records", type=int, default=None, help="Maximum input records before [CLS]. Default: 127.")
    parser.add_argument(
        "--record-feature-mode",
        choices=RECORD_FEATURE_MODES,
        default="both",
        help="Record-BERT input features: both length+direction, length-only, or direction-only. Default: both.",
    )
    parser.add_argument("--batch-size", type=int, default=None, help="Local batch size per process.")
    parser.add_argument("--epochs", type=int, default=None, help="Number of epochs.")
    parser.add_argument("--device", default=None, help="Device, e.g. cuda or cpu.")
    parser.add_argument("--learning-rate", type=float, default=None, help="Classifier/MLP learning rate.")
    parser.add_argument("--encoder-learning-rate", type=float, default=None, help="BERT encoder learning rate.")
    parser.add_argument("--weight-decay", type=float, default=None, help="AdamW weight decay.")
    parser.add_argument("--max-grad-norm", type=float, default=None, help="Gradient clipping norm.")
    parser.add_argument("--num-workers", type=int, default=None, help="DataLoader workers.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed.")
    parser.add_argument("--freeze-encoder", action="store_true", help="Freeze pretrained BERT and train classifier only.")
    parser.add_argument("--random-init-encoder", action="store_true", help="Use randomly initialized BERT and train it.")
    parser.add_argument(
        "--use-record-branch",
        type=int,
        choices=[0, 1],
        default=None,
        help="Use the record-BERT branch: 1 or 0. Default: 1.",
    )
    parser.add_argument(
        "--use-handshake-branch",
        type=int,
        choices=[0, 1],
        default=None,
        help="Use the handshake byte-CNN branch: 1 or 0. Default: 0.",
    )
    parser.add_argument("--disable-record-branch", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--enable-handshake-branch", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--dual-modal-fusion",
        choices=["gate", "concat"],
        default=None,
        help="Fusion mode when both record and handshake branches are enabled. Default: gate.",
    )
    parser.add_argument(
        "--initial-gate",
        type=float,
        default=None,
        help="Initial byte gate value for logit fusion. Default: 0.2, meaning 20%% byte / 80%% record.",
    )
    parser.add_argument(
        "--lambda-byte",
        type=float,
        default=None,
        help="Auxiliary byte-branch CE loss weight for dual-modal fusion. Default: 0.3.",
    )
    parser.add_argument(
        "--lambda-record",
        type=float,
        default=None,
        help="Auxiliary record-branch CE loss weight for dual-modal fusion. Default: 0.3.",
    )
    return parser.parse_args()


def build_model(
    num_labels: int,
    device: torch.device,
    freeze_encoder: bool,
    encoder_config,
    pretrained_checkpoint: str,
    random_init_encoder: bool,
    classifier_config,
) -> TlsRecordBertClassifier:
    encoder = None
    if classifier_config.enable_record_branch:
        encoder = TlsRecordBertModel(encoder_config).to(device)
    if classifier_config.enable_record_branch and not random_init_encoder:
        load_encoder_checkpoint(pretrained_checkpoint, encoder, device)
    handshake_encoder = None
    if classifier_config.enable_handshake_branch:
        handshake_encoder = HandshakeCnnEncoder(
            output_dim=classifier_config.handshake_embedding_dim,
            dropout=classifier_config.dropout,
        )
    use_dual_modal = classifier_config.enable_record_branch and classifier_config.enable_handshake_branch
    use_late_fusion = use_dual_modal and classifier_config.dual_modal_fusion == "gate"
    classifier = None
    record_classifier = None
    byte_classifier = None
    fusion_gate = None
    if use_late_fusion:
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
    else:
        classifier = MlpClassifier(
            input_dim=classifier_config.input_dim,
            hidden_dims=classifier_config.hidden_dims,
            num_labels=num_labels,
            dropout=classifier_config.dropout,
        )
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
    return model.to(device)


def compute_training_loss(outputs: Dict[str, torch.Tensor], labels: torch.Tensor, classifier_config) -> torch.Tensor:
    loss = F.cross_entropy(outputs["logits"], labels)
    if "byte_logits" in outputs and classifier_config.lambda_byte > 0.0:
        loss = loss + classifier_config.lambda_byte * F.cross_entropy(outputs["byte_logits"], labels)
    if "record_logits" in outputs and classifier_config.lambda_record > 0.0:
        loss = loss + classifier_config.lambda_record * F.cross_entropy(outputs["record_logits"], labels)
    return loss


def run_epoch(
    model,
    dataloader: DataLoader,
    optimizer: AdamW,
    device: torch.device,
    train: bool,
    max_grad_norm: float,
    rank: int = 0,
    sampler: DistributedSampler = None,
    epoch: int = 0,
    classifier_config = None,
) -> Dict[str, float]:
    model.train(train)
    base_model = unwrap_model(model)
    if train and sampler is not None:
        sampler.set_epoch(epoch)
    if base_model.enable_record_branch and base_model.freeze_encoder:
        base_model.encoder.eval()
    phase = "train" if train else "eval"
    progress = None
    if is_main_process(rank):
        progress = ProgressBar(f"{phase} epoch {epoch + 1}", total=len(dataloader), min_interval=0.2)
        progress.render(force=True)

    loss_meter = AverageMeter()
    correct_total = 0.0
    sample_total = 0.0
    for step, batch in enumerate(dataloader, start=1):
        labels = batch.pop("labels").to(device)
        batch = move_batch_to_device(batch, device)

        with torch.set_grad_enabled(train):
            outputs = model(**batch)
            if classifier_config is None:
                loss = F.cross_entropy(outputs["logits"], labels)
            else:
                loss = compute_training_loss(outputs, labels, classifier_config)

        if train:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            clip_grad_norm_((parameter for parameter in model.parameters() if parameter.requires_grad), max_grad_norm)
            optimizer.step()

        batch_size = labels.size(0)
        loss_meter.update(float(loss.detach().cpu().item()), batch_size)
        predictions = outputs["logits"].argmax(dim=-1)
        correct_total += float((predictions == labels).sum().detach().cpu().item())
        sample_total += float(batch_size)

        if progress is not None:
            acc = correct_total / max(1.0, sample_total)
            progress.update(step, status=f"loss={loss_meter.avg:.3f} acc={acc:.3f}")
    if progress is not None:
        progress.finish(len(dataloader))

    packed = torch.tensor(
        [float(loss_meter.total), float(loss_meter.count), correct_total, sample_total],
        dtype=torch.float64,
        device=device,
    )
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(packed, op=dist.ReduceOp.SUM)
    loss_sum, count_sum, correct_sum, sample_sum = packed.tolist()
    return {
        "loss": loss_sum / max(1.0, count_sum),
        "accuracy": correct_sum / max(1.0, sample_sum),
    }


def invert_label_map(label_map: Dict[str, int]) -> Dict[int, str]:
    return {int(value): str(key) for key, value in label_map.items()}


def compute_detailed_metrics(
    labels: List[int],
    predictions: List[int],
    losses: List[Tuple[float, int]],
    label_names: Dict[int, str],
) -> dict:
    return compute_classification_metrics(labels, predictions, losses, label_names)


def run_detailed_eval(
    model,
    dataloader: DataLoader,
    device: torch.device,
    label_map: Dict[str, int],
) -> dict:
    model.eval()
    labels_all: List[int] = []
    predictions_all: List[int] = []
    losses: List[Tuple[float, int]] = []
    gate_samples: List[Dict[str, object]] = []
    gate_values: List[float] = []
    dataset_samples = getattr(dataloader.dataset, "samples", [])
    sample_offset = 0
    progress = ProgressBar("test detailed eval", total=len(dataloader), min_interval=0.2)
    progress.render(force=True)

    with torch.no_grad():
        for step, batch in enumerate(dataloader, start=1):
            labels = batch.pop("labels").to(device)
            batch = move_batch_to_device(batch, device)
            outputs = model(**batch)
            logits = outputs["logits"]
            loss = F.cross_entropy(logits, labels)
            predictions = logits.argmax(dim=-1)
            losses.append((float(loss.detach().cpu().item()), int(labels.size(0))))
            labels_all.extend(int(value) for value in labels.detach().cpu().tolist())
            predictions_all.extend(int(value) for value in predictions.detach().cpu().tolist())
            if "fusion_gate" in outputs:
                batch_gate_values = outputs["fusion_gate"].detach().cpu().view(-1).tolist()
                batch_labels = [int(value) for value in labels.detach().cpu().tolist()]
                batch_predictions = [int(value) for value in predictions.detach().cpu().tolist()]
                for local_idx, gate_value in enumerate(batch_gate_values):
                    sample_idx = sample_offset + local_idx
                    sample = dataset_samples[sample_idx] if sample_idx < len(dataset_samples) else {}
                    gate_float = float(gate_value)
                    gate_values.append(gate_float)
                    gate_samples.append(
                        {
                            "index": sample_idx,
                            "session_id": str(sample.get("session_id", "")),
                            "label": batch_labels[local_idx],
                            "label_name": str(sample.get("label_name", "")),
                            "prediction": batch_predictions[local_idx],
                            "g": gate_float,
                        }
                    )
            sample_offset += int(labels.size(0))
            progress.update(step)
    progress.finish(len(dataloader))

    metrics = compute_detailed_metrics(labels_all, predictions_all, losses, invert_label_map(label_map))
    if gate_values:
        gate_tensor = torch.tensor(gate_values, dtype=torch.float32)
        metrics["fusion_gate_summary"] = {
            "count": len(gate_values),
            "mean": float(gate_tensor.mean().item()),
            "std": float(gate_tensor.std(unbiased=False).item()),
            "min": float(gate_tensor.min().item()),
            "max": float(gate_tensor.max().item()),
        }
        metrics["fusion_gate_samples"] = gate_samples
    return metrics


def save_history(output_dir: Path, history: List[Dict]) -> None:
    write_json(output_dir / "history.json", history)
    with (output_dir / "history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy"])
        for item in history:
            writer.writerow(
                [
                    item["epoch"],
                    item["train"]["loss"],
                    item["train"]["accuracy"],
                    item["val"]["loss"],
                    item["val"]["accuracy"],
                ]
            )


def save_checkpoint(
    path: Path,
    model,
    label_map: Dict[str, int],
    epoch: int,
    metrics: Dict,
    save_encoder_state: bool,
    config,
) -> None:
    base = unwrap_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "label_map": label_map,
        "epoch": epoch,
        "metrics": metrics,
        "classifier_config": classifier_config_payload(config),
        "encoder_config": base.encoder.config if base.enable_record_branch else None,
        "max_records": config.data.max_records,
        "record_feature_mode": (
            "both"
            if not base.enable_record_branch
            else (
                "both"
                if base.encoder.config.model.use_length_features and base.encoder.config.model.use_direction_features
                else "length-only"
                if base.encoder.config.model.use_length_features
                else "direction-only"
            )
        ),
    }
    if base.classifier is not None:
        payload["classifier"] = base.classifier.state_dict()
    if base.record_classifier is not None:
        payload["record_classifier"] = base.record_classifier.state_dict()
    if base.byte_classifier is not None:
        payload["byte_classifier"] = base.byte_classifier.state_dict()
    if base.fusion_gate is not None:
        payload["fusion_gate"] = base.fusion_gate.state_dict()
    if base.enable_handshake_branch:
        payload["handshake_encoder"] = base.handshake_encoder.state_dict()
        if base.record_feature_norm is not None:
            payload["record_feature_norm"] = base.record_feature_norm.state_dict()
        payload["handshake_feature_norm"] = base.handshake_feature_norm.state_dict()
    if save_encoder_state and base.enable_record_branch:
        payload["encoder"] = base.encoder.state_dict()
    torch.save(payload, path)


def load_classifier_checkpoint(path: Path, model, device: torch.device) -> None:
    base = unwrap_model(model)
    install_legacy_checkpoint_compat()
    try:
        payload = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location=device)
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid classifier checkpoint: {path}")

    if base.classifier is not None:
        if "classifier" not in payload:
            raise ValueError(f"Checkpoint missing classifier state: {path}")
        base.classifier.load_state_dict(payload["classifier"])
    if base.record_classifier is not None:
        if payload.get("record_classifier") is None:
            raise ValueError(f"Checkpoint missing record_classifier state: {path}")
        base.record_classifier.load_state_dict(payload["record_classifier"])
    if base.byte_classifier is not None:
        if payload.get("byte_classifier") is None:
            raise ValueError(f"Checkpoint missing byte_classifier state: {path}")
        base.byte_classifier.load_state_dict(payload["byte_classifier"])
    if base.fusion_gate is not None:
        if payload.get("fusion_gate") is None:
            raise ValueError(f"Checkpoint missing fusion_gate state: {path}")
        base.fusion_gate.load_state_dict(payload["fusion_gate"])
    if base.enable_record_branch and payload.get("encoder") is not None:
        load_state_dict_compatible(base.encoder, payload["encoder"])
    if base.enable_handshake_branch:
        if payload.get("handshake_encoder") is None:
            raise ValueError(f"Checkpoint missing handshake_encoder state: {path}")
        base.handshake_encoder.load_state_dict(payload["handshake_encoder"])
        if base.record_feature_norm is not None and payload.get("record_feature_norm") is not None:
            base.record_feature_norm.load_state_dict(payload["record_feature_norm"])
        if payload.get("handshake_feature_norm") is not None:
            base.handshake_feature_norm.load_state_dict(payload["handshake_feature_norm"])


def build_optimizer(model: TlsRecordBertClassifier, config) -> AdamW:
    classifier_modules = []
    if model.classifier is not None:
        classifier_modules.append(model.classifier)
    if model.record_classifier is not None:
        classifier_modules.append(model.record_classifier)
    if model.byte_classifier is not None:
        classifier_modules.append(model.byte_classifier)
    if model.fusion_gate is not None:
        classifier_modules.append(model.fusion_gate)
    classifier_parameters = [
        parameter
        for module in classifier_modules
        for parameter in module.parameters()
        if parameter.requires_grad
    ]
    parameter_groups = [{"params": classifier_parameters, "lr": config.train.learning_rate, "name": "classifier"}]
    if model.enable_handshake_branch:
        handshake_parameters = [
            parameter
            for module in [model.handshake_encoder, model.record_feature_norm, model.handshake_feature_norm]
            if module is not None
            for parameter in module.parameters()
            if parameter.requires_grad
        ]
        parameter_groups.append({"params": handshake_parameters, "lr": config.train.learning_rate, "name": "handshake"})
    if model.enable_record_branch and not model.freeze_encoder:
        encoder_parameters = [parameter for parameter in model.encoder.parameters() if parameter.requires_grad]
        parameter_groups.insert(0, {"params": encoder_parameters, "lr": config.train.encoder_learning_rate, "name": "encoder"})
    return AdamW(parameter_groups, weight_decay=config.train.weight_decay)


def build_run_config_payload(
    config,
    encoder_config,
    collator,
    label_map: Dict[str, int],
    train_dataset,
    world_size: int,
    record_feature_mode: str,
    best_checkpoint_path: Path,
) -> Dict:
    return {
        "dataset_dir": config.data.dataset_dir,
        "pretrained_checkpoint": None if config.random_init_encoder else config.pretrained_checkpoint,
        "random_init_encoder": config.random_init_encoder,
        "freeze_encoder": config.train.freeze_encoder,
        "use_record_branch": config.classifier.enable_record_branch,
        "batch_size": config.train.batch_size,
        "global_batch_size": config.train.batch_size * world_size,
        "max_records": config.data.max_records,
        "record_feature_mode": record_feature_mode,
        "use_length_features": encoder_config.model.use_length_features,
        "use_direction_features": encoder_config.model.use_direction_features,
        "train_samples": len(train_dataset),
        "num_epochs": config.train.num_epochs,
        "learning_rate": config.train.learning_rate,
        "encoder_learning_rate": (
            None
            if config.train.freeze_encoder or not config.classifier.enable_record_branch
            else config.train.encoder_learning_rate
        ),
        "weight_decay": config.train.weight_decay,
        "device": config.train.device,
        "bert_dim": config.classifier.bert_dim,
        "use_handshake_branch": config.classifier.enable_handshake_branch,
        "dual_modal_fusion": config.classifier.dual_modal_fusion,
        "logit_late_fusion": config.classifier.enable_record_branch
        and config.classifier.enable_handshake_branch
        and config.classifier.dual_modal_fusion == "gate",
        "gate_hidden_dims": config.classifier.gate_hidden_dims,
        "initial_gate": config.classifier.initial_gate,
        "lambda_byte": config.classifier.lambda_byte,
        "lambda_record": config.classifier.lambda_record,
        "test_checkpoint": str(best_checkpoint_path),
        "byte_branch_input_length": collator.handshake_sequence_length,
        "handshake_embedding_dim": config.classifier.handshake_embedding_dim,
        "classifier_input_dim": config.classifier.input_dim,
        "hidden_dims": config.classifier.hidden_dims,
        "dropout": config.classifier.dropout,
        "label_map": label_map,
    }

def main() -> int:
    args = parse_args()
    ddp = setup_distributed()
    rank = ddp["rank"]
    world_size = ddp["world_size"]
    config = default_config()
    config.data.dataset_dir = args.dataset_dir
    if args.output_dir is not None:
        config.train.output_dir = args.output_dir
    config.pretrained_checkpoint = args.pretrained_checkpoint or ""
    if args.max_records is not None:
        config.data.max_records = args.max_records
    if args.batch_size is not None:
        config.train.batch_size = args.batch_size
    if args.epochs is not None:
        config.train.num_epochs = args.epochs
    if args.device is not None:
        config.train.device = args.device
    if args.learning_rate is not None:
        config.train.learning_rate = args.learning_rate
    if args.encoder_learning_rate is not None:
        config.train.encoder_learning_rate = args.encoder_learning_rate
    if args.weight_decay is not None:
        config.train.weight_decay = args.weight_decay
    if args.max_grad_norm is not None:
        config.train.max_grad_norm = args.max_grad_norm
    if args.num_workers is not None:
        config.train.num_workers = args.num_workers
    if args.seed is not None:
        config.train.seed = args.seed
    if args.freeze_encoder:
        config.train.freeze_encoder = True
    if args.random_init_encoder:
        config.random_init_encoder = True
        if args.encoder_learning_rate is None:
            config.train.encoder_learning_rate = 1e-5
    if args.use_record_branch is not None:
        config.classifier.enable_record_branch = bool(args.use_record_branch)
    if args.use_handshake_branch is not None:
        config.classifier.enable_handshake_branch = bool(args.use_handshake_branch)
    if args.disable_record_branch:
        config.classifier.enable_record_branch = False
    if args.enable_handshake_branch:
        config.classifier.enable_handshake_branch = True
    if args.dual_modal_fusion is not None:
        config.classifier.dual_modal_fusion = args.dual_modal_fusion
    if args.initial_gate is not None:
        config.classifier.initial_gate = args.initial_gate
    if args.lambda_byte is not None:
        config.classifier.lambda_byte = args.lambda_byte
    if args.lambda_record is not None:
        config.classifier.lambda_record = args.lambda_record
    if config.classifier.enable_record_branch and not config.pretrained_checkpoint:
        config.random_init_encoder = True
        if args.encoder_learning_rate is None:
            config.train.encoder_learning_rate = 1e-5
    config.validate()

    set_seed(config.train.seed)
    output_dir = Path(config.train.output_dir)
    if is_main_process(rank):
        output_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(config.train.device)

    label_map = load_label_map(Path(config.data.dataset_dir) / config.data.label_map_file)
    encoder_config = default_encoder_config()
    apply_max_records(encoder_config, config.data.max_records)
    apply_record_feature_mode(encoder_config, args.record_feature_mode)
    collator = PostTrainingCollator(
        encoder_config,
        enable_handshake_branch=config.classifier.enable_handshake_branch,
        enable_record_branch=config.classifier.enable_record_branch,
    )
    train_dataset = PostTrainingSessionDataset(str(config.data.split_path("train")))
    val_dataset = PostTrainingSessionDataset(str(config.data.split_path("val")))
    test_dataset = PostTrainingSessionDataset(str(config.data.split_path("test")))

    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True) if world_size > 1 else None
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False) if world_size > 1 else None
    test_sampler = DistributedSampler(test_dataset, num_replicas=world_size, rank=rank, shuffle=False) if world_size > 1 else None

    loader_kwargs = {
        "batch_size": config.train.batch_size,
        "num_workers": config.train.num_workers,
        "collate_fn": collator,
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(train_dataset, shuffle=train_sampler is None, sampler=train_sampler, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, sampler=val_sampler, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, sampler=test_sampler, **loader_kwargs)

    if is_main_process(rank):
        print(
            f"Loaded post-training dataset: train={len(train_dataset)} "
            f"val={len(val_dataset)}, test={len(test_dataset)}"
        )
        print(f"Labels: {label_map}")
        if config.classifier.enable_handshake_branch:
            print(
                "Handshake sequence missing samples: "
                f"train={train_dataset.missing_handshake_count}, "
                f"val={val_dataset.missing_handshake_count}, "
                f"test={test_dataset.missing_handshake_count}"
            )
            print(
                "TCP options missing samples: "
                f"train_c2s={sum(not item.get('c2s_tcp_options', []) for item in train_dataset.samples)}, "
                f"train_s2c={sum(not item.get('s2c_tcp_options', []) for item in train_dataset.samples)}, "
                f"val_c2s={sum(not item.get('c2s_tcp_options', []) for item in val_dataset.samples)}, "
                f"val_s2c={sum(not item.get('s2c_tcp_options', []) for item in val_dataset.samples)}, "
                f"test_c2s={sum(not item.get('c2s_tcp_options', []) for item in test_dataset.samples)}, "
                f"test_s2c={sum(not item.get('s2c_tcp_options', []) for item in test_dataset.samples)}"
            )
        print(
            f"Mode: {'random' if config.random_init_encoder else 'freeze' if config.train.freeze_encoder else 'default'}; "
            f"device={device}; distributed={world_size > 1}; world_size={world_size}; "
            f"local_batch_size={config.train.batch_size}; global_batch_size={config.train.batch_size * world_size}; "
            f"max_records={config.data.max_records}; "
            f"record_feature_mode={args.record_feature_mode}; "
            f"use_length_features={encoder_config.model.use_length_features}; "
            f"use_direction_features={encoder_config.model.use_direction_features}; "
            f"use_record_branch={config.classifier.enable_record_branch}; "
            f"use_handshake_branch={config.classifier.enable_handshake_branch}; "
            f"dual_modal_fusion={config.classifier.dual_modal_fusion}; "
            f"logit_late_fusion={config.classifier.enable_record_branch and config.classifier.enable_handshake_branch and config.classifier.dual_modal_fusion == 'gate'}; "
            f"initial_gate={config.classifier.initial_gate}; "
            f"lambda_byte={config.classifier.lambda_byte}; "
            f"lambda_record={config.classifier.lambda_record}; "
            f"byte_branch_input_length={collator.handshake_sequence_length}; "
            f"handshake_embedding_dim={config.classifier.handshake_embedding_dim}; "
            f"classifier_input_dim={config.classifier.input_dim}"
        )
        if not config.random_init_encoder:
            if config.classifier.enable_record_branch:
                print(f"Using pre-training checkpoint: {config.pretrained_checkpoint}")
        elif not config.classifier.enable_record_branch:
            pass

    best_checkpoint_path = output_dir / "best_classifier.pt"
    if is_main_process(rank):
        write_json(
            output_dir / "run_config.json",
            build_run_config_payload(
                config,
                encoder_config,
                collator,
                label_map,
                train_dataset,
                world_size,
                args.record_feature_mode,
                best_checkpoint_path,
            ),
        )
    model = build_model(
        num_labels=len(label_map),
        device=device,
        freeze_encoder=config.train.freeze_encoder,
        encoder_config=encoder_config,
        pretrained_checkpoint=config.pretrained_checkpoint,
        random_init_encoder=config.random_init_encoder,
        classifier_config=config.classifier,
    )
    optimizer = build_optimizer(model, config)
    if world_size > 1:
        model = DistributedDataParallel(model, device_ids=[ddp["local_rank"]], output_device=ddp["local_rank"])

    history: List[Dict] = []
    best_val_accuracy = -1.0
    for epoch in range(config.train.num_epochs):
        if is_main_process(rank):
            print(f"Epoch {epoch + 1}/{config.train.num_epochs}")
        train_metrics = run_epoch(
            model,
            train_loader,
            optimizer,
            device,
            True,
            config.train.max_grad_norm,
            rank,
            train_sampler,
            epoch,
            config.classifier,
        )
        val_metrics = run_epoch(
            model,
            val_loader,
            optimizer,
            device,
            False,
            config.train.max_grad_norm,
            rank,
            epoch=epoch,
            classifier_config=config.classifier,
        )
        if is_main_process(rank):
            item = {"epoch": epoch + 1, "train": train_metrics, "val": val_metrics}
            history.append(item)
            save_history(output_dir, history)
            save_encoder_state = config.classifier.enable_record_branch and (
                config.random_init_encoder or not config.train.freeze_encoder
            )
            save_checkpoint(output_dir / f"checkpoint_epoch_{epoch + 1}.pt", model, label_map, epoch + 1, item, save_encoder_state, config)
            if val_metrics["accuracy"] > best_val_accuracy:
                best_val_accuracy = val_metrics["accuracy"]
                save_checkpoint(output_dir / "best_classifier.pt", model, label_map, epoch + 1, item, save_encoder_state, config)
            print(
                f"[epoch {epoch + 1}] "
                f"train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['accuracy']:.4f} "
                f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f}"
            )

    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    if is_main_process(rank):
        print(f"Loading best checkpoint for final test: {best_checkpoint_path}")
    load_classifier_checkpoint(best_checkpoint_path, model, device)
    test_metrics = {}
    if is_main_process(rank):
        final_test_loader = DataLoader(test_dataset, shuffle=False, sampler=None, **loader_kwargs)
        test_metrics = run_detailed_eval(unwrap_model(model), final_test_loader, device, label_map)
    if is_main_process(rank):
        write_json(
            output_dir / "test_eval_metrics.json",
            {
                "result_dir": str(output_dir.resolve()),
                "checkpoint": str(best_checkpoint_path),
                "run_config": str((output_dir / "run_config.json").resolve()),
                "dataset_split": "test",
                "dataset_path": str(config.data.split_path("test")),
                "max_records": config.data.max_records,
                "record_feature_mode": args.record_feature_mode,
                "use_length_features": encoder_config.model.use_length_features,
                "use_direction_features": encoder_config.model.use_direction_features,
                "train_samples": len(train_dataset),
                "num_classes": len(label_map),
                "label_map": label_map,
                "metrics": test_metrics,
            },
        )
        write_json(
            output_dir / "test_metrics.json",
            {
                "loss": test_metrics["loss"],
                "accuracy": test_metrics["accuracy"],
                "fusion_gate_summary": test_metrics.get("fusion_gate_summary"),
            },
        )
        if "fusion_gate_samples" in test_metrics:
            write_json(
                output_dir / "test_fusion_gates.json",
                {
                    "summary": test_metrics.get("fusion_gate_summary", {}),
                    "samples": test_metrics["fusion_gate_samples"],
                },
            )
        write_json(
            output_dir / "run_config.json",
            build_run_config_payload(
                config,
                encoder_config,
                collator,
                label_map,
                train_dataset,
                world_size,
                args.record_feature_mode,
                best_checkpoint_path,
            ),
        )
        print(f"[test] loss={test_metrics['loss']:.4f} acc={test_metrics['accuracy']:.4f}")
        print(f"[test] detailed metrics saved to: {(output_dir / 'test_eval_metrics.json').resolve()}")
        print(f"[DONE] post-training outputs saved to: {output_dir.resolve()}")
    cleanup_distributed()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())





