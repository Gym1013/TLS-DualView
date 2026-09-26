#!/usr/bin/env python3
"""Thin Python wrapper for post-training evaluation."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    root = project_root()
    parser = argparse.ArgumentParser(description="Evaluate a post-training result directory.")
    parser.add_argument(
        "result_dir",
        nargs="?",
        default=os.environ.get(
            "RESULT_DIR",
            str(root / "outputs" / "final_small" / "original" / "Main" / "post_training" / "CSTNET-TLS1.3"),
        ),
        help="Directory containing run_config.json and best_classifier.pt. Can also be set with RESULT_DIR.",
    )
    parser.add_argument("--split", default=os.environ.get("SPLIT", "test"), choices=["train", "val", "test"])
    parser.add_argument("--device", default=os.environ.get("DEVICE", "cuda"))
    parser.add_argument("--batch-size", type=int, default=int(os.environ.get("BATCH_SIZE", 256)))
    parser.add_argument("--num-workers", type=int, default=int(os.environ.get("NUM_WORKERS", 0)))
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument("--checkpoint", default=os.environ.get("CHECKPOINT", "best_classifier.pt"))
    parser.add_argument("--output", default=os.environ.get("OUTPUT"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    max_records = args.max_records
    if max_records is None and os.environ.get("MAX_RECORDS"):
        max_records = int(os.environ["MAX_RECORDS"])

    command = [
        sys.executable,
        "-m",
        "post_training.test",
        str(Path(args.result_dir).expanduser()),
        "--split",
        args.split,
        "--device",
        args.device,
        "--batch-size",
        str(args.batch_size),
        "--num-workers",
        str(args.num_workers),
        "--checkpoint",
        args.checkpoint,
    ]
    if args.output:
        command.extend(["--output", args.output])
    if max_records is not None:
        command.extend(["--max-records", str(max_records)])

    subprocess.run(command, check=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
