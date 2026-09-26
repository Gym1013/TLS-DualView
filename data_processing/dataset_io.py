"""Shared filesystem helpers for structured capture datasets."""

from __future__ import annotations

from pathlib import Path


CAPTURE_SUFFIXES = {".pcap", ".pcapng", ".cap"}
SPLIT_DIR_NAMES = ("train", "val", "test")


def discover_labeled_capture_tasks(input_root: Path, suffixes: set[str] | None = None) -> list[dict]:
    """Return tasks from a train/val/test split/class/capture-file tree."""
    capture_suffixes = suffixes or CAPTURE_SUFFIXES
    tasks: list[dict] = []
    for split in SPLIT_DIR_NAMES:
        split_dir = input_root / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Expected split directory not found: {split_dir}")
        for class_dir in sorted(path for path in split_dir.iterdir() if path.is_dir()):
            label = class_dir.name
            for capture_file in sorted(class_dir.rglob("*")):
                if capture_file.is_file() and capture_file.suffix.lower() in capture_suffixes:
                    tasks.append({"path": capture_file, "split": split, "label": label})
    return tasks
