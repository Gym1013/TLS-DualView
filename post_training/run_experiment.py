#!/usr/bin/env python3
"""Run one post-training experiment configuration over one dataset."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class ExperimentDefaults:
    output_subdir: str
    use_record_branch: int
    use_handshake_branch: int
    needs_pretrained: bool
    dual_modal_fusion: str | None = None


EXPERIMENTS = {
    "main_gate": ExperimentDefaults("main_gate", 1, 1, True, "gate"),
    "record_only": ExperimentDefaults("record_only", 1, 0, True),
    "byte_only": ExperimentDefaults("handshake_only", 0, 1, False),
}
EXPERIMENT_ORDER = ("main_gate", "record_only", "byte_only")


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run post-training experiments.")
    parser.add_argument(
        "--experiment",
        choices=["all", *EXPERIMENT_ORDER],
        default=os.environ.get("EXPERIMENT", "main_gate"),
        help="Experiment preset. Default: main_gate. Use all to run every preset. Can also be set with EXPERIMENT.",
    )
    parser.add_argument("--dataset-dir", required=True, help="Prepared dataset directory with train/val/test NPZ files.")
    parser.add_argument("--output-dir", required=True, help="Output directory for checkpoints and metrics.")
    parser.add_argument("--pretrained", default=os.environ.get("PRETRAINED"))
    parser.add_argument("--nproc-per-node", type=int, default=None)
    parser.add_argument("--master-port", type=int, default=env_int("MASTER_PORT", 29533))
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--encoder-learning-rate", type=float, default=None)
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument("--record-feature-mode", default=os.environ.get("RECORD_FEATURE_MODE"))
    parser.add_argument("--device", default=os.environ.get("DEVICE"))
    parser.add_argument("--num-workers", type=int, default=None)
    return parser.parse_args()


def require_file(path: Path, message: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{message}: {path}")


def check_dataset(dataset_dir: Path) -> None:
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset dir does not exist: {dataset_dir}")
    require_file(dataset_dir / "train.npz", "Missing train.npz")
    require_file(dataset_dir / "val.npz", "Missing val.npz")
    require_file(dataset_dir / "test.npz", "Missing test.npz")
    require_file(dataset_dir / "label_map.json", "Missing label_map.json")


def prepend_pythonpath(env: dict[str, str], root: Path) -> None:
    current = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(root) if not current else f"{root}{os.pathsep}{current}"


def build_command(
    *,
    config: ExperimentDefaults,
    dataset_dir: Path,
    output_dir: Path,
    pretrained: Optional[Path],
    nproc_per_node: int,
    master_port: int,
    batch_size: int,
    epochs: int,
    learning_rate: float,
    encoder_learning_rate: float,
    max_records: int,
    record_feature_mode: str,
    device: str,
    num_workers: int,
) -> list[str]:
    command = [
        "torchrun",
        "--nproc_per_node",
        str(nproc_per_node),
        "--master_port",
        str(master_port),
        "-m",
        "post_training.train",
        "--dataset-dir",
        str(dataset_dir),
        "--output-dir",
        str(output_dir),
        "--batch-size",
        str(batch_size),
        "--epochs",
        str(epochs),
        "--learning-rate",
        str(learning_rate),
        "--max-records",
        str(max_records),
        "--device",
        device,
        "--num-workers",
        str(num_workers),
        "--use-record-branch",
        str(config.use_record_branch),
        "--use-handshake-branch",
        str(config.use_handshake_branch),
    ]
    if config.needs_pretrained:
        if pretrained is not None:
            command.extend(["--pretrained-checkpoint", str(pretrained)])
        else:
            command.append("--random-init-encoder")
        command.extend(
            [
                "--encoder-learning-rate",
                str(encoder_learning_rate),
                "--record-feature-mode",
                record_feature_mode,
            ]
        )
    if config.dual_modal_fusion:
        command.extend(["--dual-modal-fusion", config.dual_modal_fusion])
    return command


def selected_experiments(name: str) -> list[str]:
    if name == "all":
        return list(EXPERIMENT_ORDER)
    return [name]


def resolve_output_dir(output_dir_arg: str, experiment_count: int, config: ExperimentDefaults) -> Path:
    base = Path(output_dir_arg).expanduser()
    return base / config.output_subdir if experiment_count > 1 else base


def main() -> None:
    args = parse_args()
    root = project_root()
    experiment_names = selected_experiments(args.experiment)

    dataset_dir = Path(args.dataset_dir).expanduser()
    check_dataset(dataset_dir)
    pretrained = Path(args.pretrained).expanduser() if args.pretrained else None

    nproc_per_node = args.nproc_per_node if args.nproc_per_node is not None else env_int("NPROC_PER_NODE", 2)
    batch_size = args.batch_size if args.batch_size is not None else env_int("BATCH_SIZE_PER_GPU", 128)
    epochs = args.epochs if args.epochs is not None else env_int("EPOCHS", 10)
    learning_rate = args.learning_rate if args.learning_rate is not None else env_float("LEARNING_RATE", 1e-4)
    encoder_learning_rate = (
        args.encoder_learning_rate if args.encoder_learning_rate is not None else env_float("ENCODER_LEARNING_RATE", 2e-5)
    )
    max_records = args.max_records if args.max_records is not None else env_int("MAX_RECORDS", 127)
    record_feature_mode = args.record_feature_mode or "both"
    device = args.device or "cuda"
    num_workers = args.num_workers if args.num_workers is not None else env_int("NUM_WORKERS", 0)

    if pretrained is not None and any(EXPERIMENTS[name].needs_pretrained for name in experiment_names):
        require_file(pretrained, "Pretrained checkpoint file does not exist")

    env = os.environ.copy()
    prepend_pythonpath(env, root)

    print(f"[INFO] Experiment={args.experiment}, selected={','.join(experiment_names)}")
    print(f"[INFO] DATASET_DIR={dataset_dir}")
    if any(EXPERIMENTS[name].needs_pretrained for name in experiment_names):
        if pretrained is None:
            print("[INFO] PRETRAINED=<empty>; record encoder will be randomly initialized")
        else:
            print(f"[INFO] PRETRAINED={pretrained}")

    for experiment_index, experiment_name in enumerate(experiment_names, start=1):
        config = EXPERIMENTS[experiment_name]
        output_dir = resolve_output_dir(args.output_dir, len(experiment_names), config)
        master_port = args.master_port
        print(f"[INFO] Start experiment {experiment_index}/{len(experiment_names)}: {experiment_name}")
        output_dir.mkdir(parents=True, exist_ok=True)

        command = build_command(
            config=config,
            dataset_dir=dataset_dir,
            output_dir=output_dir,
            pretrained=pretrained,
            nproc_per_node=nproc_per_node,
            master_port=master_port,
            batch_size=batch_size,
            epochs=epochs,
            learning_rate=learning_rate,
            encoder_learning_rate=encoder_learning_rate,
            max_records=max_records,
            record_feature_mode=record_feature_mode,
            device=device,
            num_workers=num_workers,
        )

        print(f"[INFO] output={output_dir}")
        print("[INFO] command=" + " ".join(command))
        subprocess.run(command, check=True, env=env)
        print(f"[INFO] Finished experiment: {experiment_name}")

    print(f"[INFO] Post-training experiment finished: {args.experiment}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


