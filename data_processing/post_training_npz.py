"""Utilities for writing supervised post-training NPZ splits."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np


REQUIRED_FIELDS = ("record_length_seq", "record_type_seq", "direction_seq")
SPLIT_DIR_NAMES = ("train", "val", "test")


def build_label_map(labels: list[str]) -> Dict[str, int]:
    if not labels:
        raise ValueError("No class labels found in dataset")
    return {name: idx for idx, name in enumerate(sorted(set(labels)))}


def sample_from_record(obj: Dict, source: str, label: int, label_name: str) -> Dict:
    missing = [field for field in REQUIRED_FIELDS if field not in obj]
    if missing:
        raise ValueError(f"Missing fields {missing}: {source}")

    record_length_seq = obj["record_length_seq"]
    record_type_seq = obj["record_type_seq"]
    direction_seq = obj["direction_seq"]
    if not isinstance(record_length_seq, list) or not isinstance(record_type_seq, list) or not isinstance(direction_seq, list):
        raise ValueError(f"record_length_seq/record_type_seq/direction_seq must be lists: {source}")
    if not (len(record_length_seq) == len(record_type_seq) == len(direction_seq)):
        raise ValueError(
            f"Sequence length mismatch at {source}: "
            f"record_length={len(record_length_seq)}, record_type={len(record_type_seq)}, "
            f"direction={len(direction_seq)}"
        )

    sample = {
        "source_id": str(obj.get("source_id", obj.get("pcap_path", ""))),
        "session_id": str(obj.get("session_id", obj.get("pcap_path", ""))),
        "first_pcap": str(obj.get("first_pcap", obj.get("pcap_path", ""))),
        "last_pcap": str(obj.get("last_pcap", obj.get("pcap_path", ""))),
        "tcp_stream": int(obj.get("tcp_stream", -1)),
        "direction_rule": str(obj.get("direction_rule", "")),
        "protocol": str(obj.get("protocol", "")),
        "record_length_seq": [int(value) for value in record_length_seq],
        "record_type_seq": [int(value) for value in record_type_seq],
        "direction_seq": [int(value) for value in direction_seq],
        "label": label,
        "label_name": label_name,
    }

    has_byte_branch = any(
        key in obj
        for key in ("tls_client_hello", "tls_server_hello", "handshake_sequence", "c2s_tcp_options", "s2c_tcp_options")
    )
    if has_byte_branch:
        tls_client_hello = obj.get("tls_client_hello") or []
        tls_server_hello = obj.get("tls_server_hello") or []
        if not isinstance(tls_client_hello, list) or not isinstance(tls_server_hello, list):
            raise ValueError(f"tls_client_hello/tls_server_hello must be lists: {source}")
        sample["tls_client_hello"] = [int(value) for value in tls_client_hello]
        sample["tls_server_hello"] = [int(value) for value in tls_server_hello]

        c2s_tcp_options = obj.get("c2s_tcp_options", [])
        s2c_tcp_options = obj.get("s2c_tcp_options", [])
        if not isinstance(c2s_tcp_options, list) or not isinstance(s2c_tcp_options, list):
            raise ValueError(f"tcp options must be lists when present: {source}")
        sample["c2s_tcp_options"] = [int(value) for value in c2s_tcp_options]
        sample["s2c_tcp_options"] = [int(value) for value in s2c_tcp_options]
    return sample


def sample_sort_key(sample: Dict) -> tuple:
    return (
        int(sample["label"]),
        str(sample.get("source_id", "")),
        int(sample.get("tcp_stream", -1)),
        str(sample.get("session_id", "")),
    )


def object_array(values: List[np.ndarray]) -> np.ndarray:
    array = np.empty(len(values), dtype=object)
    array[:] = values
    return array


def split_payload(samples: List[Dict]) -> dict:
    payload = {
        "format": "tls_record_post_training_npz_v1",
        "source_id": np.asarray([sample["source_id"] for sample in samples], dtype=object),
        "session_id": np.asarray([sample["session_id"] for sample in samples], dtype=object),
        "first_pcap": np.asarray([sample["first_pcap"] for sample in samples], dtype=object),
        "last_pcap": np.asarray([sample["last_pcap"] for sample in samples], dtype=object),
        "tcp_stream": np.asarray([sample["tcp_stream"] for sample in samples], dtype=np.int64),
        "direction_rule": np.asarray([sample["direction_rule"] for sample in samples], dtype=object),
        "protocol": np.asarray([sample["protocol"] for sample in samples], dtype=object),
        "record_length_seq": object_array([np.asarray(sample["record_length_seq"], dtype=np.int64) for sample in samples]),
        "record_type_seq": object_array([np.asarray(sample["record_type_seq"], dtype=np.int64) for sample in samples]),
        "direction_seq": object_array([np.asarray(sample["direction_seq"], dtype=np.int64) for sample in samples]),
        "label": np.asarray([sample["label"] for sample in samples], dtype=np.int64),
        "label_name": np.asarray([sample["label_name"] for sample in samples], dtype=object),
    }
    if any("tls_client_hello" in sample or "tls_server_hello" in sample for sample in samples):
        payload["tls_client_hello"] = object_array(
            [np.asarray(sample.get("tls_client_hello", []), dtype=np.int64) for sample in samples]
        )
        payload["tls_server_hello"] = object_array(
            [np.asarray(sample.get("tls_server_hello", []), dtype=np.int64) for sample in samples]
        )
        payload["c2s_tcp_options"] = object_array(
            [np.asarray(sample.get("c2s_tcp_options", []), dtype=np.int64) for sample in samples]
        )
        payload["s2c_tcp_options"] = object_array(
            [np.asarray(sample.get("s2c_tcp_options", []), dtype=np.int64) for sample in samples]
        )
    return payload


def save_split_npz(samples: List[Dict], output_path: Path) -> Dict[str, int]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    samples = sorted(samples, key=sample_sort_key)
    np.savez(output_path, **split_payload(samples))
    return {
        "records": len(samples),
        "record_tokens": int(sum(len(sample["record_length_seq"]) for sample in samples)),
        "tls_client_hello_tokens": int(sum(len(sample.get("tls_client_hello", [])) for sample in samples)),
        "tls_server_hello_tokens": int(sum(len(sample.get("tls_server_hello", [])) for sample in samples)),
        "c2s_tcp_options_empty": int(sum(not sample.get("c2s_tcp_options", []) for sample in samples)),
        "s2c_tcp_options_empty": int(sum(not sample.get("s2c_tcp_options", []) for sample in samples)),
        "byte_branch_present": any("tls_client_hello" in sample or "tls_server_hello" in sample for sample in samples),
        "output_bytes": output_path.stat().st_size,
    }


def write_json(path: Path, obj: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def save_post_training_npz_dataset(
    samples_by_split: dict[str, list[Dict]],
    output_dir: Path,
    label_map: Dict[str, int],
) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    split_stats = {}
    split_class_counts = {}
    for split_name in SPLIT_DIR_NAMES:
        samples = samples_by_split.get(split_name, [])
        if not samples:
            raise ValueError(f"No samples collected for split: {split_name}")
        split_stats[split_name] = save_split_npz(samples, output_dir / f"{split_name}.npz")
        split_class_counts[split_name] = dict(Counter(sample["label_name"] for sample in samples))

    class_counts = {
        label_name: sum(split_class_counts[split].get(label_name, 0) for split in SPLIT_DIR_NAMES)
        for label_name in label_map
    }
    summary = {
        "output_dir": str(output_dir.resolve()),
        "label_map": label_map,
        "class_counts": class_counts,
        "source_split_class_counts": split_class_counts,
        "split_policy": {
            "train_source": "train",
            "val_source": "val",
            "test_source": "test",
            "internal_split": False,
        },
        "split_counts": {name: stats["records"] for name, stats in split_stats.items()},
        "split_stats": split_stats,
    }
    write_json(output_dir / "label_map.json", label_map)
    write_json(output_dir / "split_summary.json", summary)
    return summary
