#!/usr/bin/env python3
"""Create train/val/test class directories from an unsplit labeled dataset."""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path
from typing import Dict, List


SPLITS = ("train", "val", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Split an input class/file dataset into train/val/test directories. "
            "Input layout: input_root/<class>/<files>."
        )
    )
    parser.add_argument("--input-root", required=True, help="Input root containing one directory per class.")
    parser.add_argument("--output-root", required=True, help="Output root to create train/val/test/class files.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed used independently for every class.")
    parser.add_argument("--train-ratio", type=float, default=0.8, help="Initial train-pool ratio before test split.")
    parser.add_argument("--val-ratio-from-train", type=float, default=0.1, help="Validation ratio sampled from the train pool.")
    parser.add_argument(
        "--mode",
        choices=("copy", "hardlink", "symlink"),
        default="copy",
        help="How files are placed into the split tree. Default: copy.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Delete output-root before writing.")
    return parser.parse_args()


def validate_ratio(name: str, value: float) -> None:
    if not 0.0 < value < 1.0:
        raise ValueError(f"{name} must be in (0, 1): {value}")


def discover_class_files(input_root: Path) -> Dict[str, List[Path]]:
    if not input_root.is_dir():
        raise FileNotFoundError(f"input root does not exist: {input_root}")
    classes: Dict[str, List[Path]] = {}
    for class_dir in sorted(path for path in input_root.iterdir() if path.is_dir()):
        files = sorted(path for path in class_dir.rglob("*") if path.is_file())
        if files:
            classes[class_dir.name] = files
    if not classes:
        raise FileNotFoundError(f"no class files found under: {input_root}")
    return classes


def bounded_count(total: int, ratio: float, *, keep_source_nonempty: bool) -> int:
    if total <= 1:
        return 0
    count = int(round(total * ratio))
    if keep_source_nonempty:
        count = min(count, total - 1)
    return max(1, count)


def split_one_class(
    files: List[Path],
    seed: int,
    class_name: str,
    train_ratio: float,
    val_ratio_from_train: float,
) -> Dict[str, List[Path]]:
    shuffled = list(files)
    rng = random.Random(f"{seed}:{class_name}")
    rng.shuffle(shuffled)

    test_count = bounded_count(len(shuffled), 1.0 - train_ratio, keep_source_nonempty=True)
    test_files = shuffled[:test_count]
    train_pool = shuffled[test_count:]

    val_count = bounded_count(len(train_pool), val_ratio_from_train, keep_source_nonempty=True)
    val_files = train_pool[:val_count]
    train_files = train_pool[val_count:]

    return {
        "train": sorted(train_files),
        "val": sorted(val_files),
        "test": sorted(test_files),
    }

def prepare_output_root(output_root: Path, overwrite: bool) -> None:
    if output_root.exists():
        if not overwrite:
            raise FileExistsError(f"output root already exists; pass --overwrite to replace it: {output_root}")
        shutil.rmtree(output_root)
    for split in SPLITS:
        (output_root / split).mkdir(parents=True, exist_ok=True)


def place_file(source: Path, destination: Path, mode: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if mode == "copy":
        shutil.copy2(source, destination)
    elif mode == "hardlink":
        destination.hardlink_to(source)
    elif mode == "symlink":
        destination.symlink_to(source.resolve())
    else:
        raise ValueError(f"unknown placement mode: {mode}")


def write_split_tree(
    input_root: Path,
    output_root: Path,
    split_map: Dict[str, Dict[str, List[Path]]],
    mode: str,
) -> Dict[str, Dict[str, int]]:
    counts: Dict[str, Dict[str, int]] = {split: {} for split in SPLITS}
    for class_name, class_splits in split_map.items():
        for split in SPLITS:
            (output_root / split / class_name).mkdir(parents=True, exist_ok=True)
            for source in class_splits[split]:
                relative = source.relative_to(input_root / class_name)
                destination = output_root / split / class_name / relative
                place_file(source, destination, mode)
            counts[split][class_name] = len(class_splits[split])
    return counts


def write_summary(
    output_root: Path,
    input_root: Path,
    seed: int,
    train_ratio: float,
    val_ratio_from_train: float,
    mode: str,
    counts: Dict[str, Dict[str, int]],
) -> None:
    totals = {split: sum(class_counts.values()) for split, class_counts in counts.items()}
    summary = {
        "input_root": str(input_root.resolve()),
        "output_root": str(output_root.resolve()),
        "seed": seed,
        "mode": mode,
        "policy": {
            "initial_train_pool_ratio": train_ratio,
            "test_ratio": 1.0 - train_ratio,
            "val_ratio_from_train_pool": val_ratio_from_train,
            "internal_split": True,
        },
        "split_class_counts": counts,
        "split_counts": totals,
    }
    (output_root / "split_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    args = parse_args()
    validate_ratio("train-ratio", args.train_ratio)
    validate_ratio("val-ratio-from-train", args.val_ratio_from_train)

    input_root = Path(args.input_root).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()
    classes = discover_class_files(input_root)
    prepare_output_root(output_root, args.overwrite)

    split_map = {
        class_name: split_one_class(files, args.seed, class_name, args.train_ratio, args.val_ratio_from_train)
        for class_name, files in classes.items()
    }
    counts = write_split_tree(input_root, output_root, split_map, args.mode)
    write_summary(output_root, input_root, args.seed, args.train_ratio, args.val_ratio_from_train, args.mode, counts)

    print(json.dumps({"split_counts": {split: sum(values.values()) for split, values in counts.items()}}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

