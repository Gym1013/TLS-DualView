#!/usr/bin/env python3
"""Train TLS record length+direction BERT with MLM."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, DistributedSampler, random_split

from pre_training.collator import TlsRecordPretrainCollator
from pre_training.config import default_config, ensure_output_dir, metric_names
from pre_training.dataset import TlsRecordPretrainDataset
from pre_training.model import TlsRecordBertModel
from pre_training.utils import (
    AverageMeter,
    ProgressBar,
    load_checkpoint,
    move_batch_to_device,
    save_checkpoint,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run TLS record BERT length+direction MLM pre-training.")
    parser.add_argument("--data-path", default=None, help="Input rolling NPY dataset path.")
    parser.add_argument("--output-dir", default=None, help="Output directory.")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--resume-from", default=None)
    parser.add_argument(
        "--intermediate-checkpoints-per-epoch",
        type=int,
        default=None,
        help="Save N evenly spaced intermediate checkpoints during each training epoch.",
    )
    parser.add_argument("--no-length-features", action="store_false", dest="use_length_features", default=None)
    parser.add_argument("--no-direction-features", action="store_false", dest="use_direction_features", default=None)
    parser.add_argument(
        "--no-direction-pretraining",
        action="store_false",
        dest="use_direction_features",
        help="Disable direction MLM and remove direction embeddings from the BERT input.",
    )
    return parser.parse_args()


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


def is_main(rank: int) -> bool:
    return rank == 0


def resolve_device(name: str) -> torch.device:
    if is_distributed():
        return torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
    if name == "cpu":
        return torch.device("cpu")
    if name.startswith("cuda") and torch.cuda.is_available():
        return torch.device(name)
    print(f"Warning: requested device '{name}' is unavailable; falling back to CPU.")
    return torch.device("cpu")


def build_scheduler(optimizer: AdamW, total_steps: int, warmup_ratio: float) -> LambdaLR:
    warmup_steps = int(total_steps * warmup_ratio)

    def lr_lambda(current_step: int) -> float:
        if total_steps <= 0:
            return 1.0
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        return max(0.0, float(total_steps - current_step) / float(max(1, total_steps - warmup_steps)))

    return LambdaLR(optimizer, lr_lambda)


def write_history(output_dir: Path, history: List[Dict[str, object]]) -> None:
    json_path = output_dir / "loss_history.json"
    csv_path = output_dir / "loss_history.csv"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(history, handle, ensure_ascii=False, indent=2)

    metrics = metric_names()
    with csv_path.open("w", encoding="utf-8") as handle:
        header = ["epoch"]
        for phase in ["train", "valid"]:
            header.extend([f"{phase}_{name}" for name in metrics])
        handle.write(",".join(header) + "\n")
        for item in history:
            row = [str(item["epoch"])]
            for phase in ["train", "valid"]:
                row.extend([f"{item[phase][name]:.8f}" for name in metrics])
            handle.write(",".join(row) + "\n")


def write_run_config(output_dir: Path, config, world_size: int, device: torch.device) -> None:
    payload = {
        "data_path": config.data.data_path,
        "max_packets": config.data.max_packets,
        "train_split_ratio": config.data.train_split_ratio,
        "local_batch_size": config.train.batch_size,
        "global_batch_size": config.train.batch_size * world_size,
        "num_epochs": config.train.num_epochs,
        "learning_rate": config.train.learning_rate,
        "weight_decay": config.train.weight_decay,
        "warmup_ratio": config.train.warmup_ratio,
        "max_grad_norm": config.train.max_grad_norm,
        "mlm_probability": config.data.mlm_probability,
        "mlm_length_only_prob": config.data.mlm_length_only_prob,
        "mlm_direction_only_prob": config.data.mlm_direction_only_prob,
        "mlm_both_prob": config.data.mlm_both_prob,
        "random_replace_prob": config.data.random_replace_prob,
        "keep_original_prob": config.data.keep_original_prob,
        "mask_replace_prob": 1.0 - config.data.random_replace_prob - config.data.keep_original_prob,
        "lambda_direction": config.loss.lambda_direction,
        "use_length_features": config.model.use_length_features,
        "use_direction_features": config.model.use_direction_features,
        "resume_from": config.train.resume_from,
        "intermediate_checkpoints_per_epoch": config.train.intermediate_checkpoints_per_epoch,
        "seed": config.train.seed,
        "device": str(device),
        "distributed_world_size": world_size,
    }
    with (output_dir / "run_config.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def run_epoch(
    model,
    loader: DataLoader,
    optimizer: AdamW,
    scheduler: LambdaLR,
    device: torch.device,
    train: bool,
    max_grad_norm: float,
    rank: int,
    epoch: int,
    output_dir: Path = None,
    config = None,
    intermediate_checkpoints_per_epoch: int = 0,
) -> Dict[str, float]:
    meters = {name: AverageMeter() for name in metric_names()}
    model.train(train)
    phase = "train" if train else "valid"
    progress = ProgressBar(f"{phase} epoch {epoch + 1}", total=len(loader), min_interval=0.2) if is_main(rank) else None
    if progress is not None:
        progress.render(force=True)

    save_steps = set()
    if train and output_dir is not None and config is not None and intermediate_checkpoints_per_epoch > 0:
        total_steps = len(loader)
        save_steps = {
            max(1, min(total_steps, round(index * total_steps / (intermediate_checkpoints_per_epoch + 1))))
            for index in range(1, intermediate_checkpoints_per_epoch + 1)
        }

    for step, batch in enumerate(loader, start=1):
        batch = move_batch_to_device(batch, device)
        with torch.set_grad_enabled(train):
            outputs = model(**batch)
            loss = outputs["total_loss"]
        if train:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            scheduler.step()
            if step in save_steps and is_main(rank):
                epoch_dir = output_dir / f"checkpoint_epoch_{epoch + 1}"
                save_checkpoint(epoch_dir / f"step_{step}.pt", model, optimizer, scheduler, epoch + 1, config)

        batch_size = batch["length_ids"].size(0)
        for name in metric_names():
            meters[name].update(float(outputs[name].detach().cpu().item()), batch_size)
        if progress is not None:
            progress.update(
                step,
                status=(
                    f"L={meters['total_loss'].avg:.4f} "
                    f"len={meters['length_loss'].avg:.4f} "
                    f"dir={meters['direction_loss'].avg:.4f}"
                ),
            )
    if progress is not None:
        progress.finish(len(loader))
    return {name: meters[name].avg for name in metric_names()}


def main() -> int:
    args = parse_args()
    ddp = setup_distributed()
    rank, world_size = ddp["rank"], ddp["world_size"]

    config = default_config()
    if args.data_path is not None:
        config.data.data_path = args.data_path
    if args.output_dir is not None:
        config.train.output_dir = args.output_dir
    if args.batch_size is not None:
        config.train.batch_size = args.batch_size
    if args.epochs is not None:
        config.train.num_epochs = args.epochs
    if args.learning_rate is not None:
        config.train.learning_rate = args.learning_rate
    if args.device is not None:
        config.train.device = args.device
    if args.num_workers is not None:
        config.train.num_workers = args.num_workers
    if args.resume_from is not None:
        config.train.resume_from = args.resume_from
    if args.intermediate_checkpoints_per_epoch is not None:
        config.train.intermediate_checkpoints_per_epoch = args.intermediate_checkpoints_per_epoch
    if args.use_length_features is not None:
        config.model.use_length_features = args.use_length_features
    if args.use_direction_features is not None:
        config.model.use_direction_features = args.use_direction_features
    config.validate()

    set_seed(config.train.seed + rank)
    output_dir = ensure_output_dir(config.train.output_dir) if is_main(rank) else Path(config.train.output_dir)
    device = resolve_device(config.train.device)

    dataset = TlsRecordPretrainDataset(config.data.data_path)
    train_size = int(len(dataset) * config.data.train_split_ratio)
    val_size = len(dataset) - train_size
    if train_size == 0 or val_size == 0:
        raise ValueError(f"Dataset too small: total={len(dataset)} train={train_size} val={val_size}")
    generator = torch.Generator().manual_seed(config.train.seed)
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size], generator=generator)
    if is_main(rank):
        print(f"Loaded TLS record dataset: total={len(dataset)}, train={len(train_dataset)}, val={len(val_dataset)}")
        write_run_config(output_dir, config, world_size, device)

    collator = TlsRecordPretrainCollator(config)
    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True) if world_size > 1 else None
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False) if world_size > 1 else None
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.train.batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=config.train.num_workers,
        collate_fn=collator,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.train.batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=config.train.num_workers,
        collate_fn=collator,
        pin_memory=device.type == "cuda",
    )

    model = TlsRecordBertModel(config).to(device)
    if world_size > 1:
        model = DistributedDataParallel(model, device_ids=[ddp["local_rank"]], output_device=ddp["local_rank"])
    optimizer = AdamW(model.parameters(), lr=config.train.learning_rate, weight_decay=config.train.weight_decay)
    scheduler = build_scheduler(optimizer, max(1, len(train_loader) * config.train.num_epochs), config.train.warmup_ratio)

    history: List[Dict[str, object]] = []
    start_epoch = 0
    if config.train.resume_from:
        start_epoch = load_checkpoint(config.train.resume_from, model, optimizer, scheduler)
        if is_main(rank):
            print(f"Resumed checkpoint: {config.train.resume_from} (last_epoch={start_epoch})")

    for epoch in range(start_epoch, config.train.num_epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        train_metrics = run_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            device,
            True,
            config.train.max_grad_norm,
            rank,
            epoch,
            output_dir=output_dir,
            config=config,
            intermediate_checkpoints_per_epoch=config.train.intermediate_checkpoints_per_epoch,
        )
        valid_metrics = run_epoch(model, val_loader, optimizer, scheduler, device, False, config.train.max_grad_norm, rank, epoch)
        if is_main(rank):
            item = {"epoch": epoch + 1, "train": train_metrics, "valid": valid_metrics}
            history.append(item)
            write_history(output_dir, history)
            save_checkpoint(output_dir / f"checkpoint_epoch_{epoch + 1}.pt", model, optimizer, scheduler, epoch + 1, config)
            print(
                f"[epoch {epoch + 1}] "
                f"train_total={train_metrics['total_loss']:.4f} valid_total={valid_metrics['total_loss']:.4f} "
                f"train_length={train_metrics['length_loss']:.4f} valid_length={valid_metrics['length_loss']:.4f} "
                f"train_direction={train_metrics['direction_loss']:.4f} "
                f"valid_direction={valid_metrics['direction_loss']:.4f}"
            )

    cleanup_distributed()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

