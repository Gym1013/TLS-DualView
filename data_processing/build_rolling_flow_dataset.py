#!/usr/bin/env python3
"""Build a rolling TLS record dataset without intermediate flow pcaps.

This version uses a two-process producer/consumer pipeline:

1. The reader process (main process) walks time-ordered pcaps, filters TCP
   segments, and maintains active sessions by canonical endpoint tuple.
2. The writer process receives closed sessions, reassembles TLS records, writes
   JSONL rows, and saves the final NPY payload.

No split pcaps or merged pcaps are created, so the pipeline avoids the small-file
metadata storm caused by the previous split/merge implementation.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import queue
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from tqdm.auto import tqdm

from data_processing.capture_reader import iter_tcp_segments
from data_processing.rolling_session import (
    ActiveSession,
    JsonlWriter,
    PacketRecord,
    SuppressedSession,
    bidirectional_key,
    build_session_sample,
    inactive_timeout,
    is_strong_session_start,
    is_tcp_termination,
    save_npy,
)
from data_processing.handshake_sequence import tcp_segment_from_capture

PCAP_SUFFIXES = {".pcap", ".pcapng", ".cap"}
_PROGRESS_BAR = None


@dataclass
class ActiveState:
    session: ActiveSession
    packet_count: int = 0
    payload_bytes: int = 0
    first_timestamp: float = 0.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stream time-sharded pcaps into rolling TLS record JSONL/NPY without intermediate pcaps."
    )
    parser.add_argument("--input", required=True, help="Input pcap file or directory of time-ordered pcaps.")
    parser.add_argument("--output-dir", required=True, help="Output directory for JSONL shards, NPY, and summary.")
    parser.add_argument("--tcp-inactive-timeout", type=float, default=60.0)
    parser.add_argument("--udp-inactive-timeout", type=float, default=30.0, help="Kept for CLI compatibility.")
    parser.add_argument("--min-records", type=int, default=1)
    parser.add_argument("--max-records", type=int, default=127)
    parser.add_argument("--jsonl-lines-per-file", type=int, default=10000)
    parser.add_argument("--npy-name", default="tls_record_dataset.npy")
    parser.add_argument("--queue-size", type=int, default=256, help="Closed-session queue bound.")
    parser.add_argument("--max-session-packets", type=int, default=20000)
    parser.add_argument("--max-session-bytes", type=int, default=8 * 1024 * 1024)
    parser.add_argument("--max-active-sessions", type=int, default=200000)
    parser.add_argument("--progress-interval", type=float, default=1.0)
    return parser.parse_args()


def discover_pcaps(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path] if input_path.suffix.lower() in PCAP_SUFFIXES else []
    return sorted(path for path in input_path.rglob("*") if path.is_file() and path.suffix.lower() in PCAP_SUFFIXES)


def make_packet_record(pcap_path: Path, frame_number: int, timestamp: float, segment) -> PacketRecord:
    return PacketRecord(
        pcap_path=str(pcap_path),
        frame_number=frame_number,
        timestamp=timestamp,
        protocol="TCP",
        src=segment.src,
        dst=segment.dst,
        tcp_flags=segment.tcp_flags,
        syn=segment.syn,
        ack=segment.ack,
        record_types=[],
        record_lengths=[],
        segment=segment,
    )


def output_base_name(input_path: Path) -> str:
    return input_path.stem if input_path.is_dir() else input_path.with_suffix("").name



def render_progress(
    *,
    pcap_done: int,
    pcap_total: int,
    rows: int,
    queued_sessions: int,
    active_sessions: int,
    parsed_packets: int,
    warnings: int,
    started_at: float,
    final: bool = False,
) -> None:
    global _PROGRESS_BAR
    if _PROGRESS_BAR is None:
        _PROGRESS_BAR = tqdm(total=pcap_total, desc="rolling dataset", dynamic_ncols=True)
    _PROGRESS_BAR.update(max(0, pcap_done - _PROGRESS_BAR.n))
    _PROGRESS_BAR.set_postfix(rows=rows, q=queued_sessions, act=active_sessions, tcp=parsed_packets, warn=warnings)
    if final:
        _PROGRESS_BAR.close()
        _PROGRESS_BAR = None


def safe_put(session_queue: mp.Queue, item: dict) -> None:
    while True:
        try:
            session_queue.put(item, timeout=1.0)
            return
        except queue.Full:
            continue


def drain_progress(progress_queue: mp.Queue, current: dict) -> None:
    while True:
        try:
            update = progress_queue.get_nowait()
        except queue.Empty:
            return
        current.update(update)


def writer_process(
    session_queue: mp.Queue,
    progress_queue: mp.Queue,
    result_queue: mp.Queue,
    output_dir_text: str,
    base_name: str,
    jsonl_lines_per_file: int,
    npy_name: str,
    min_records: int,
    max_records: int,
) -> None:
    output_dir = Path(output_dir_text)
    jsonl_dir = output_dir / "jsonl"
    samples: list[dict] = []
    warnings: list[str] = []
    stats = {
        "candidate_sessions": 0,
        "valid_sessions": 0,
        "dropped_non_tls_sessions": 0,
        "dropped_short_sessions": 0,
        "parse_warning_sessions": 0,
        "output_jsonl_files": 0,
        "output_jsonl_rows": 0,
    }
    session_index = 0

    try:
        with JsonlWriter(jsonl_dir, base_name, jsonl_lines_per_file) as writer:
            while True:
                item = session_queue.get()
                if item is None:
                    break
                session = item["session"]
                reason = item["reason"]
                truncated_end = bool(item["truncated_end"])
                stats["candidate_sessions"] += 1
                try:
                    sample = build_session_sample(
                        session,
                        session_index,
                        reason,
                        truncated_end,
                        min_records,
                        max_records,
                    )
                except Exception as exc:  # noqa: BLE001 - keep consuming sessions.
                    warnings.append(f"{session.key}: {exc}")
                    stats["parse_warning_sessions"] += 1
                    continue
                if sample is None:
                    stats["dropped_non_tls_sessions"] += 1
                    continue
                session_index += 1
                stats["valid_sessions"] += 1
                stats[f"{reason}_sessions"] = stats.get(f"{reason}_sessions", 0) + 1
                samples.append(sample)
                writer.write(sample)
                stats["output_jsonl_rows"] = writer.total_line_count
                stats["output_jsonl_files"] = writer.files_written
                progress_queue.put({"jsonl_rows": writer.total_line_count})

            stats["output_jsonl_files"] = writer.files_written
            stats["output_jsonl_rows"] = writer.total_line_count

        npy_stats = save_npy(samples, output_dir / npy_name)
        stats.update({f"npy_{key}": value for key, value in npy_stats.items()})
        stats["warnings"] = warnings[:100]
        result_queue.put({"ok": True, "stats": stats})
    except Exception as exc:  # noqa: BLE001
        result_queue.put({"ok": False, "error": str(exc), "stats": stats, "warnings": warnings[:100]})


def should_flush_for_size(state: ActiveState, args: argparse.Namespace) -> tuple[bool, str]:
    if args.max_session_packets > 0 and state.packet_count >= args.max_session_packets:
        return True, "max_session_packets"
    if args.max_session_bytes > 0 and state.payload_bytes >= args.max_session_bytes:
        return True, "max_session_bytes"
    return False, ""


def flush_state(
    active: dict[tuple, ActiveState],
    key: tuple,
    reason: str,
    truncated_end: bool,
    session_queue: mp.Queue,
    stats: dict,
) -> None:
    state = active.pop(key, None)
    if state is None:
        return
    safe_put(
        session_queue,
        {
            "session": state.session,
            "reason": reason,
            "truncated_end": truncated_end,
        },
    )
    stats["queued_sessions"] += 1
    stats[f"{reason}_queued_sessions"] = stats.get(f"{reason}_queued_sessions", 0) + 1


def expire_inactive(
    active: dict[tuple, ActiveState],
    now_timestamp: float,
    args: argparse.Namespace,
    session_queue: mp.Queue,
    stats: dict,
) -> None:
    expired = []
    for key, state in active.items():
        timeout = inactive_timeout(state.session.packets[-1], args.tcp_inactive_timeout, args.udp_inactive_timeout)
        if now_timestamp - state.session.last_timestamp > timeout:
            expired.append(key)
    for key in expired:
        flush_state(active, key, "inactive_timeout", False, session_queue, stats)


def enforce_active_limit(
    active: dict[tuple, ActiveState],
    args: argparse.Namespace,
    session_queue: mp.Queue,
    stats: dict,
) -> None:
    if args.max_active_sessions <= 0 or len(active) <= args.max_active_sessions:
        return
    overflow = len(active) - args.max_active_sessions
    oldest = sorted(active.items(), key=lambda item: item[1].session.last_timestamp)[:overflow]
    for key, _state in oldest:
        flush_state(active, key, "max_active_sessions", True, session_queue, stats)


def run_reader(
    args: argparse.Namespace,
    pcap_files: list[Path],
    session_queue: mp.Queue,
    progress_queue: mp.Queue,
    started_at: float,
) -> dict:
    active: dict[tuple, ActiveState] = {}
    suppressed: dict[tuple, SuppressedSession] = {}
    stats: dict[str, int] = {
        "input_pcap_files": len(pcap_files),
        "parsed_packets": 0,
        "skipped_non_tcp_packets": 0,
        "skipped_weak_start_packets": 0,
        "suppressed_packets": 0,
        "queued_sessions": 0,
        "parse_warning_pcaps": 0,
    }
    progress_state = {"jsonl_rows": 0}
    last_render = 0.0
    expire_every_packets = 1000

    render_progress(
        pcap_done=0,
        pcap_total=len(pcap_files),
        rows=0,
        queued_sessions=0,
        active_sessions=0,
        parsed_packets=0,
        warnings=0,
        started_at=started_at,
    )

    for pcap_index, pcap_path in enumerate(pcap_files, start=1):
        try:
            for parsed in iter_tcp_segments(pcap_path):
                segment = tcp_segment_from_capture(parsed)
                packet = make_packet_record(pcap_path, parsed.frame_number, parsed.timestamp, segment)
                stats["parsed_packets"] += 1
                key = bidirectional_key(packet)

                suppressed_session = suppressed.get(key)
                if suppressed_session is not None:
                    timeout = inactive_timeout(packet, args.tcp_inactive_timeout, args.udp_inactive_timeout)
                    if packet.timestamp - suppressed_session.last_timestamp > timeout:
                        suppressed.pop(key, None)
                    else:
                        stats["suppressed_packets"] += 1
                        suppressed_session.last_timestamp = packet.timestamp
                        suppressed_session.protocol = packet.protocol
                        if is_tcp_termination(packet):
                            suppressed.pop(key, None)
                        continue

                if stats["parsed_packets"] % expire_every_packets == 0:
                    expire_inactive(active, packet.timestamp, args, session_queue, stats)
                    enforce_active_limit(active, args, session_queue, stats)

                state = active.get(key)
                if state is not None:
                    timeout = inactive_timeout(packet, args.tcp_inactive_timeout, args.udp_inactive_timeout)
                    if packet.timestamp - state.session.last_timestamp > timeout:
                        flush_state(active, key, "inactive_timeout", False, session_queue, stats)
                        state = None

                if state is None:
                    if not is_strong_session_start(packet):
                        stats["skipped_weak_start_packets"] += 1
                        continue
                    session = ActiveSession(key=key, first_pcap=str(pcap_path))
                    state = ActiveState(session=session, first_timestamp=packet.timestamp)
                    active[key] = state

                state.session.packets.append(packet)
                state.session.segments.append(segment)
                state.session.last_pcap = str(pcap_path)
                state.packet_count += 1
                state.payload_bytes += len(segment.payload)

                flush_by_size, size_reason = should_flush_for_size(state, args)
                if flush_by_size:
                    flush_state(active, key, size_reason, True, session_queue, stats)
                    suppressed[key] = SuppressedSession(last_timestamp=packet.timestamp, protocol=packet.protocol)
                elif is_tcp_termination(packet):
                    flush_state(active, key, "tcp_terminated", False, session_queue, stats)

                now = time.monotonic()
                if now - last_render >= args.progress_interval:
                    drain_progress(progress_queue, progress_state)
                    render_progress(
                        pcap_done=pcap_index - 1,
                        pcap_total=len(pcap_files),
                        rows=int(progress_state.get("jsonl_rows", 0)),
                        queued_sessions=stats["queued_sessions"],
                        active_sessions=len(active),
                        parsed_packets=stats["parsed_packets"],
                        warnings=stats["parse_warning_pcaps"],
                        started_at=started_at,
                    )
                    last_render = now
        except Exception as exc:  # noqa: BLE001
            stats["parse_warning_pcaps"] += 1
            stats.setdefault("warnings", [])
            stats["warnings"].append(f"failed to parse {pcap_path}: {exc}")

        if active:
            last_ts = max(state.session.last_timestamp for state in active.values())
            expire_inactive(active, last_ts, args, session_queue, stats)
            enforce_active_limit(active, args, session_queue, stats)

        drain_progress(progress_queue, progress_state)
        render_progress(
            pcap_done=pcap_index,
            pcap_total=len(pcap_files),
            rows=int(progress_state.get("jsonl_rows", 0)),
            queued_sessions=stats["queued_sessions"],
            active_sessions=len(active),
            parsed_packets=stats["parsed_packets"],
            warnings=stats["parse_warning_pcaps"],
            started_at=started_at,
        )

    for key in list(active):
        flush_state(active, key, "end_of_input", True, session_queue, stats)
    active.clear()
    suppressed.clear()
    return stats


def run(args: argparse.Namespace) -> dict:
    input_path = Path(args.input).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"input does not exist: {input_path}")
    if args.queue_size < 1:
        raise ValueError("--queue-size must be >= 1")

    pcap_files = discover_pcaps(input_path)
    if not pcap_files:
        raise FileNotFoundError(f"no pcap files found under: {input_path}")

    if (output_dir / "jsonl").exists():
        shutil.rmtree(output_dir / "jsonl")
    output_dir.mkdir(parents=True, exist_ok=True)
    base_name = output_base_name(input_path)
    started_at = time.monotonic()

    session_queue: mp.Queue = mp.Queue(maxsize=args.queue_size)
    progress_queue: mp.Queue = mp.Queue()
    result_queue: mp.Queue = mp.Queue(maxsize=1)
    writer = mp.Process(
        target=writer_process,
        args=(
            session_queue,
            progress_queue,
            result_queue,
            str(output_dir),
            base_name,
            args.jsonl_lines_per_file,
            args.npy_name,
            args.min_records,
            args.max_records,
        ),
        daemon=False,
    )
    writer.start()

    reader_stats = run_reader(args, pcap_files, session_queue, progress_queue, started_at)
    safe_put(session_queue, None)
    writer.join()

    if result_queue.empty():
        raise RuntimeError(f"writer process exited without result, exitcode={writer.exitcode}")
    result = result_queue.get()
    if not result.get("ok"):
        raise RuntimeError(f"writer failed: {result.get('error')}")

    writer_stats = result["stats"]
    final_progress = {"jsonl_rows": writer_stats.get("output_jsonl_rows", 0)}
    drain_progress(progress_queue, final_progress)
    render_progress(
        pcap_done=len(pcap_files),
        pcap_total=len(pcap_files),
        rows=int(writer_stats.get("output_jsonl_rows", final_progress.get("jsonl_rows", 0))),
        queued_sessions=reader_stats["queued_sessions"],
        active_sessions=0,
        parsed_packets=reader_stats["parsed_packets"],
        warnings=reader_stats["parse_warning_pcaps"],
        started_at=started_at,
        final=True,
    )

    summary = {
        "format": "streaming_rolling_flow_dataset_v1",
        "input": str(input_path),
        "output_dir": str(output_dir),
        "mode": "single_reader_single_writer_no_intermediate_pcaps",
        "tcp_inactive_timeout": args.tcp_inactive_timeout,
        "min_records": args.min_records,
        "max_records": args.max_records,
        "queue_size": args.queue_size,
        "max_session_packets": args.max_session_packets,
        "max_session_bytes": args.max_session_bytes,
        "max_active_sessions": args.max_active_sessions,
        "reader": reader_stats,
        "writer": writer_stats,
        "elapsed_seconds": round(time.monotonic() - started_at, 3),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> int:
    args = parse_args()
    try:
        summary = run(args)
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"[DONE] output_dir={Path(args.output_dir).expanduser().resolve()}")
    print(
        "[INFO] "
        f"pcaps={summary['reader']['input_pcap_files']} "
        f"tcp_packets={summary['reader']['parsed_packets']} "
        f"jsonl_rows={summary['writer']['output_jsonl_rows']} "
        f"elapsed={summary['elapsed_seconds']}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

