#!/usr/bin/env python3
"""Extract TLS record-level and handshake byte features from pcaps.

In dataset mode, each tcp.stream is converted into one supervised sample and
written directly into split-level NPZ files. The three core sequences are flat
lists and aligned by TLS record index:

- direction_seq: 0 for client to server, 1 for server to client
- record_type_seq: TLS record content type
- record_length_seq: TLS record header length
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path

from tqdm.auto import tqdm
from data_processing.dataset_io import (
    CAPTURE_SUFFIXES,
    discover_labeled_capture_tasks,
)
from data_processing.post_training_npz import (
    SPLIT_DIR_NAMES,
    build_label_map,
    sample_from_record,
    save_post_training_npz_dataset,
)
from data_processing.handshake_sequence import (
    CLIENT_SERVER_SEP,
    DEFAULT_CLIENT_MAX_LENGTH,
    DEFAULT_SERVER_MAX_LENGTH,
    collect_tcp_streams,
    extract_tcp_options_pair,
    extract_tls_handshake_sequence_from_segments,
)
from data_processing.tls_record_features import build_stream_record, direction_rule_from_segments

_PROGRESS_BAR = None
DEFAULT_MAX_RECORDS = 127


@dataclass
class ExtractFileResult:
    records: list[dict]
    warning: str | None = None
    sni_masked: int = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract TLS record-level direction/type/length sequences by tcp.stream."
    )
    parser.add_argument("--input-root", required=True, help="Structured input root: train|val|test/class/*.pcap.")
    parser.add_argument("--output-dir", required=True, help="Output directory for train/val/test NPZ files.")
    parser.add_argument("--max-records", type=int, default=DEFAULT_MAX_RECORDS, help="Maximum TLS records per emitted flow.")
    parser.add_argument(
        "--remove-sni-ts",
        type=int,
        choices=(0, 1),
        default=0,
        help="Set to 1 to zero SNI host_name and TCP timestamp option values when extracting byte tokens. Default: 0.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(32, os.cpu_count() or 1)),
        help="Number of pcap files to parse in parallel.",
    )
    return parser.parse_args()


def discover_tasks(input_root: Path) -> list[dict]:
    return discover_labeled_capture_tasks(input_root, CAPTURE_SUFFIXES)


def extract_file(
    capture_file: Path,
    *,
    split: str | None = None,
    label: str | None = None,
    source_id: str | None = None,
    max_records: int = DEFAULT_MAX_RECORDS,
    remove_sni: bool = False,
    handshake_max_length: int | None = None,
    handshake_client_max_length: int | None = DEFAULT_CLIENT_MAX_LENGTH,
    handshake_server_max_length: int | None = DEFAULT_SERVER_MAX_LENGTH,
    handshake_truncate: bool = True,
) -> ExtractFileResult:
    try:
        streams = collect_tcp_streams(capture_file, mask_tcp_timestamps=remove_sni)
    except Exception as exc:  # noqa: BLE001
        return ExtractFileResult([], warning=f"failed to parse {capture_file}: {exc}")

    records: list[dict] = []
    handshake_metadata_rows: list[dict] = []
    for stream, (_key, segments) in enumerate(streams):
        try:
            record = build_stream_record(capture_file, stream, segments, max_records)
        except ValueError as exc:
            return ExtractFileResult(records, warning=str(exc))
        if record is not None:
            if split is not None:
                record["split"] = split
            if label is not None:
                record["label"] = label
            if source_id is not None:
                record["source_id"] = source_id
            handshake_sequence, _handshake_metadata = extract_tls_handshake_sequence_from_segments(
                segments,
                remove_sni=remove_sni,
                max_length=handshake_max_length,
                truncate=handshake_truncate,
                client_max_length=handshake_client_max_length,
                server_max_length=handshake_server_max_length,
            )
            handshake_metadata_rows.append(_handshake_metadata)
            client_hello, server_hello = split_tls_handshake_sequence(handshake_sequence or [])
            record["tls_client_hello"] = client_hello
            record["tls_server_hello"] = server_hello
            client, server, _rule = direction_rule_from_segments(segments)
            c2s_options, s2c_options, _options_metadata = extract_tcp_options_pair(segments, client, server)
            record["c2s_tcp_options"] = c2s_options
            record["s2c_tcp_options"] = s2c_options
            records.append(record)
    return ExtractFileResult(records, sni_masked=count_sni_masked_from_metadata(handshake_metadata_rows))


def split_tls_handshake_sequence(sequence: list[int]) -> tuple[list[int], list[int]]:
    if CLIENT_SERVER_SEP not in sequence:
        return list(sequence), []
    sep_index = sequence.index(CLIENT_SERVER_SEP)
    return list(sequence[:sep_index]), list(sequence[sep_index + 1 :])



def print_progress(
    done: int,
    total: int,
    ok: int,
    warn: int,
    sni_masked: int,
    started_at: float,
    *,
    final: bool = False,
) -> None:
    global _PROGRESS_BAR
    if _PROGRESS_BAR is None:
        _PROGRESS_BAR = tqdm(total=total, desc="extract features", dynamic_ncols=True)
    _PROGRESS_BAR.update(max(0, done - _PROGRESS_BAR.n))
    _PROGRESS_BAR.set_postfix(ok=ok, warn=warn, sni_masked=sni_masked)
    if final:
        _PROGRESS_BAR.close()
        _PROGRESS_BAR = None


def count_sni_masked_from_metadata(metadata_list: list[dict]) -> int:
    return sum(int(metadata.get("sni_removed_count", 0) or 0) for metadata in metadata_list)


def run_batch_mode(
    input_root: Path,
    output_dir: Path,
    workers: int,
    max_records: int,
    remove_sni: bool,
    handshake_max_length: int | None,
    handshake_client_max_length: int | None,
    handshake_server_max_length: int | None,
    handshake_truncate: bool,
) -> int:
    tasks = discover_tasks(input_root)
    print(f"found {len(tasks)} capture file(s)")
    label_map = build_label_map([str(task["label"]) for task in tasks])

    samples_by_split: dict[str, list[dict]] = {split: [] for split in SPLIT_DIR_NAMES}
    warnings: list[str] = []
    ok = 0
    sni_masked = 0
    started_at = time.monotonic()

    def submit_task(executor: ProcessPoolExecutor, task: dict):
        return executor.submit(
            extract_file,
            task["path"],
            split=task["split"],
            label=task["label"],
            source_id=task["path"].relative_to(input_root).as_posix(),
            max_records=max_records,
            remove_sni=remove_sni,
            handshake_max_length=handshake_max_length,
            handshake_client_max_length=handshake_client_max_length,
            handshake_server_max_length=handshake_server_max_length,
            handshake_truncate=handshake_truncate,
        )

    print_progress(0, len(tasks), ok, 0, sni_masked, started_at)
    done_count = 0
    max_in_flight = max(1, workers * 4)
    task_iter = iter(tasks)
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {}
        for _ in range(min(max_in_flight, len(tasks))):
            task = next(task_iter)
            futures[submit_task(executor, task)] = task

        while futures:
            completed, _pending = wait(futures, return_when=FIRST_COMPLETED)
            for future in completed:
                task = futures.pop(future)
                try:
                    result = future.result()
                except Exception as exc:  # noqa: BLE001 - keep processing other pcaps.
                    result = ExtractFileResult([], warning=f"failed to parse {task['path']}: {exc}")
                label_name = str(task["label"])
                label = label_map[label_name]
                for row_index, record in enumerate(result.records):
                    try:
                        samples_by_split[task["split"]].append(
                            sample_from_record(record, f"{task['path']}#{row_index}", label, label_name)
                        )
                    except Exception as exc:  # noqa: BLE001 - keep processing other pcaps.
                        warnings.append(f"failed to convert {task['path']} sample {row_index}: {exc}")
                sni_masked += result.sni_masked
                if result.warning:
                    warnings.append(result.warning)
                else:
                    ok += 1
                done_count += 1
                print_progress(done_count, len(tasks), ok, len(warnings), sni_masked, started_at)

                try:
                    next_task = next(task_iter)
                except StopIteration:
                    continue
                futures[submit_task(executor, next_task)] = next_task

    print_progress(len(tasks), len(tasks), ok, len(warnings), sni_masked, started_at, final=True)

    print(f"writing NPZ dataset under: {output_dir}")
    summary = save_post_training_npz_dataset(samples_by_split, output_dir, label_map)

    print(f"done: NPZ split counts {summary['split_counts']}; sni_masked={sni_masked}")
    if warnings:
        print(f"warnings: {len(warnings)} file(s) had issues", file=sys.stderr)
        for warning in warnings[:20]:
            print(f"warning: {warning}", file=sys.stderr)
        if len(warnings) > 20:
            print(f"warning: ... {len(warnings) - 20} more warning(s) omitted", file=sys.stderr)
    return 0


def main() -> int:
    args = parse_args()
    if args.workers < 1:
        print("error: --workers must be >= 1", file=sys.stderr)
        return 2

    input_root = Path(args.input_root).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    if not input_root.is_dir():
        print(f"error: input root does not exist: {input_root}", file=sys.stderr)
        return 2
    return run_batch_mode(
        input_root,
        output_dir,
        args.workers,
        args.max_records,
        bool(args.remove_sni_ts),
        None,
        DEFAULT_CLIENT_MAX_LENGTH,
        DEFAULT_SERVER_MAX_LENGTH,
        True,
    )


if __name__ == "__main__":
    raise SystemExit(main())
