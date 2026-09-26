"""Shared rolling-session data structures and writers.

This module is deliberately CLI-free. It contains the objects used by rolling
dataset builders after TCP packets have been grouped into sessions:

- `PacketRecord`, `ActiveSession`, `SuppressedSession`
- session-to-record-sequence conversion
- chunked JSONL writing
- rolling pre-training NPY saving
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from data_processing.handshake_sequence import TcpSegment
from data_processing.tls_record_features import parse_tls_records_from_stream, reassemble_endpoint_stream_with_spans

SERVICE_PORTS = {"443", "8443"}
TCP_TERMINATION_FLAGS = 0x01 | 0x04


@dataclass
class PacketRecord:
    pcap_path: str
    frame_number: int
    timestamp: float
    protocol: str
    src: tuple[str, str]
    dst: tuple[str, str]
    tcp_flags: int
    syn: bool
    ack: bool
    record_types: list[int]
    record_lengths: list[int]
    ignored_unknown_record: bool = False
    segment: TcpSegment | None = None


@dataclass
class ActiveSession:
    key: tuple
    packets: list[PacketRecord] = field(default_factory=list)
    segments: list[TcpSegment] = field(default_factory=list)
    first_pcap: str = ""
    last_pcap: str = ""
    record_count: int = 0

    @property
    def last_timestamp(self) -> float:
        return self.packets[-1].timestamp

    @property
    def protocol(self) -> str:
        return self.packets[-1].protocol


@dataclass
class SuppressedSession:
    last_timestamp: float
    protocol: str


class ChunkedJsonlWriter:
    def __init__(self, output_dir: Path, base_name: str, lines_per_file: int):
        self.output_dir = output_dir
        self.base_name = base_name
        self.lines_per_file = lines_per_file
        self.file_index = 0
        self.current_line_count = 0
        self.total_line_count = 0
        self.handle = None
        self.output_files: list[Path] = []
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def write(self, sample: dict) -> None:
        self.write_line(json.dumps(sample, ensure_ascii=False, separators=(",", ":")))

    def write_line(self, line: str) -> None:
        if self.handle is None or self.current_line_count >= self.lines_per_file:
            self._open_next()
        self.handle.write(line.rstrip("\n") + "\n")
        self.current_line_count += 1
        self.total_line_count += 1

    def _open_next(self) -> None:
        self.close()
        self.file_index += 1
        self.current_line_count = 0
        output_file = self.output_dir / f"{self.base_name}_{self.file_index:06d}.jsonl"
        self.handle = output_file.open("w", encoding="utf-8")
        self.output_files.append(output_file)

    def close(self) -> None:
        if self.handle is not None and not self.handle.closed:
            self.handle.close()
        self.handle = None

    def __enter__(self) -> "ChunkedJsonlWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class JsonlWriter:
    def __init__(self, output_dir: Path, base_name: str, lines_per_file: int):
        self.writer = ChunkedJsonlWriter(output_dir, base_name, lines_per_file)

    def __enter__(self) -> "JsonlWriter":
        self.writer.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.writer.__exit__(exc_type, exc, tb)

    def write(self, sample: dict) -> None:
        self.writer.write(sample)

    def write_line(self, line: str) -> None:
        self.writer.write_line(line)

    @property
    def output_files(self) -> list[Path]:
        return self.writer.output_files

    @property
    def files_written(self) -> int:
        return self.writer.file_index

    @property
    def total_line_count(self) -> int:
        return self.writer.total_line_count


def bidirectional_key(packet: PacketRecord) -> tuple:
    endpoints = tuple(sorted((packet.src, packet.dst)))
    return endpoints[0], endpoints[1], packet.protocol


def inactive_timeout(packet: PacketRecord, tcp_timeout: float, udp_timeout: float) -> float:
    return tcp_timeout if packet.protocol == "TCP" else udp_timeout


def is_tcp_termination(packet: PacketRecord) -> bool:
    return packet.protocol == "TCP" and bool(packet.tcp_flags & TCP_TERMINATION_FLAGS)


def is_strong_session_start(packet: PacketRecord) -> bool:
    return packet.protocol == "TCP" and packet.syn and not packet.ack


def infer_direction(packets: list[PacketRecord]) -> tuple[tuple[str, str], tuple[str, str], str]:
    ordered = sorted(packets, key=lambda item: (item.timestamp, item.frame_number))
    for packet in ordered:
        if packet.syn and not packet.ack:
            return packet.src, packet.dst, "tcp_syn"
    for packet in ordered:
        if packet.src[1] in SERVICE_PORTS:
            return packet.dst, packet.src, "service_port"
        if packet.dst[1] in SERVICE_PORTS:
            return packet.src, packet.dst, "service_port"
    first = ordered[0]
    return first.src, first.dst, "first_packet"


def build_session_sample(
    session: ActiveSession,
    session_index: int,
    end_reason: str,
    truncated_end: bool,
    min_records: int,
    max_records: int,
) -> dict | None:
    packets = sorted(session.packets, key=lambda item: (item.timestamp, item.frame_number))
    parsed_records = build_session_record_features(session.segments)
    if not parsed_records:
        return None

    _client, _server, direction_rule = infer_direction(packets)
    full_record_count = len(parsed_records)
    truncated_by_max_records = max_records > 0 and full_record_count > max_records
    if max_records > 0:
        parsed_records = parsed_records[:max_records]

    direction_seq = [record.direction for record in parsed_records]
    record_type_seq = [record.record_type for record in parsed_records]
    record_length_seq = [record.record_length for record in parsed_records]
    if len(direction_seq) < min_records:
        return None
    if not (len(direction_seq) == len(record_type_seq) == len(record_length_seq)):
        raise ValueError(f"sequence length mismatch for session {session.key}")

    first_packet = packets[0]
    session_id = f"{Path(session.first_pcap).stem}_{session_index:08d}"
    return {
        "session_id": session_id,
        "first_pcap": session.first_pcap,
        "last_pcap": session.last_pcap,
        "end_reason": end_reason,
        "truncated_end": truncated_end,
        "direction_rule": direction_rule,
        "protocol": first_packet.protocol,
        "direction_seq": direction_seq,
        "record_type_seq": record_type_seq,
        "record_length_seq": record_length_seq,
        "full_record_count": full_record_count,
        "max_records_truncated": truncated_by_max_records,
    }


def build_session_record_features(segments: list[TcpSegment]):
    if not segments:
        return []
    packets = [
        PacketRecord(
            pcap_path="",
            frame_number=segment.frame_number,
            timestamp=segment.timestamp,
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
        for segment in segments
    ]
    client, server, _rule = infer_direction(packets)
    parsed_records = []
    for endpoint in (client, server):
        direction = 0 if endpoint == client else 1
        stream_bytes, spans = reassemble_endpoint_stream_with_spans(
            [segment for segment in segments if segment.src == endpoint]
        )
        parsed_records.extend(parse_tls_records_from_stream(stream_bytes, spans, direction, 0))
    parsed_records.sort(key=lambda item: (item.timestamp, item.frame_number, item.ordinal, item.direction))
    return parsed_records


def session_full_record_count(session: ActiveSession) -> int:
    return len(build_session_record_features(session.segments))


def object_array(values: list[np.ndarray]) -> np.ndarray:
    array = np.empty(len(values), dtype=object)
    array[:] = values
    return array


def save_npy(samples: list[dict], output_path: Path) -> dict[str, int]:
    session_ids = [sample["session_id"] for sample in samples]
    payload = {
        "format": "tls_record_rolling_npy_v1",
        "session_id": np.asarray(session_ids, dtype=object),
        "direction_seq": object_array([np.asarray(s["direction_seq"], dtype=np.int64) for s in samples]),
        "record_type_seq": object_array([np.asarray(s["record_type_seq"], dtype=np.int64) for s in samples]),
        "record_length_seq": object_array([np.asarray(s["record_length_seq"], dtype=np.int64) for s in samples]),
        "end_reason": np.asarray([s["end_reason"] for s in samples], dtype=object),
        "truncated_end": np.asarray([bool(s["truncated_end"]) for s in samples], dtype=bool),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, payload, allow_pickle=True)
    return {"records": len(samples), "output_bytes": output_path.stat().st_size}
