"""TLS record feature parsing shared by supervised and rolling pipelines."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from data_processing.capture_reader import (
    TLS_RECORD_TYPES,
    TLS_VERSION_MAX,
    TLS_VERSION_MIN,
    normalize_record_length,
)
from data_processing.handshake_sequence import TcpSegment

SERVICE_PORTS = {"443", "8443"}


@dataclass
class StreamSpan:
    start: int
    end: int
    frame_number: int
    timestamp: float


@dataclass
class TlsRecordFeature:
    direction: int
    record_type: int
    record_length: int
    frame_number: int
    timestamp: float
    ordinal: int


def direction_rule_from_segments(segments: list[TcpSegment]) -> tuple[tuple[str, str], tuple[str, str], str]:
    ordered = sorted(segments, key=lambda item: (item.timestamp, item.frame_number))
    for segment in ordered:
        if segment.syn and not segment.ack:
            return segment.src, segment.dst, "tcp_syn"

    for segment in ordered:
        if segment.src[1] in SERVICE_PORTS:
            return segment.dst, segment.src, "service_port"
        if segment.dst[1] in SERVICE_PORTS:
            return segment.src, segment.dst, "service_port"

    first = ordered[0]
    return first.src, first.dst, "first_packet"


def endpoint_direction(endpoint: tuple[str, str], client: tuple[str, str], server: tuple[str, str]) -> int | None:
    if endpoint == client:
        return 0
    if endpoint == server:
        return 1
    return None


def reassemble_endpoint_stream_with_spans(segments: list[TcpSegment]) -> tuple[bytes, list[StreamSpan]]:
    chunks: dict[int, TcpSegment] = {}
    for segment in segments:
        if not segment.payload:
            continue
        seq = segment.seq + (1 if segment.syn else 0)
        existing = chunks.get(seq)
        if existing is None or len(segment.payload) > len(existing.payload):
            chunks[seq] = segment
    if not chunks:
        return b"", []

    output = bytearray()
    spans: list[StreamSpan] = []
    next_seq: int | None = None
    for seq in sorted(chunks):
        segment = chunks[seq]
        chunk = segment.payload
        if next_seq is None:
            start = len(output)
            output.extend(chunk)
            spans.append(StreamSpan(start, len(output), segment.frame_number, segment.timestamp))
            next_seq = seq + len(chunk)
            continue
        if seq < next_seq:
            overlap = next_seq - seq
            if overlap < len(chunk):
                start = len(output)
                output.extend(chunk[overlap:])
                spans.append(StreamSpan(start, len(output), segment.frame_number, segment.timestamp))
                next_seq += len(chunk) - overlap
        elif seq == next_seq:
            start = len(output)
            output.extend(chunk)
            spans.append(StreamSpan(start, len(output), segment.frame_number, segment.timestamp))
            next_seq += len(chunk)
        else:
            start = len(output)
            output.extend(chunk)
            spans.append(StreamSpan(start, len(output), segment.frame_number, segment.timestamp))
            next_seq = seq + len(chunk)
    return bytes(output), spans


def span_for_offset(spans: list[StreamSpan], offset: int) -> StreamSpan | None:
    for span in spans:
        if span.start <= offset < span.end:
            return span
    return None


def parse_tls_records_from_stream(
    stream: bytes,
    spans: list[StreamSpan],
    direction: int,
    max_records: int = 0,
) -> list[TlsRecordFeature]:
    records: list[TlsRecordFeature] = []
    offset = 0
    ordinal = 0
    while offset + 5 <= len(stream):
        content_type = stream[offset]
        version = int.from_bytes(stream[offset + 1 : offset + 3], "big")
        length = int.from_bytes(stream[offset + 3 : offset + 5], "big")
        if content_type not in TLS_RECORD_TYPES or version < TLS_VERSION_MIN or version > TLS_VERSION_MAX:
            offset += 1
            continue
        record_end = offset + 5 + length
        if record_end > len(stream):
            break
        span = span_for_offset(spans, offset)
        records.append(
            TlsRecordFeature(
                direction=direction,
                record_type=int(content_type),
                record_length=normalize_record_length(length),
                frame_number=span.frame_number if span is not None else 0,
                timestamp=span.timestamp if span is not None else 0.0,
                ordinal=ordinal,
            )
        )
        ordinal += 1
        if max_records > 0 and len(records) >= max_records:
            break
        offset = record_end
    return records


def build_stream_record(capture_file: Path, stream: int, segments: list[TcpSegment], max_records: int) -> dict | None:
    segments = sorted(segments, key=lambda item: (item.timestamp, item.frame_number))
    client, server, rule = direction_rule_from_segments(segments)

    parsed_records: list[TlsRecordFeature] = []
    for endpoint in (client, server):
        direction = endpoint_direction(endpoint, client, server)
        if direction is None:
            continue
        stream_bytes, spans = reassemble_endpoint_stream_with_spans(
            [segment for segment in segments if segment.src == endpoint]
        )
        parsed_records.extend(parse_tls_records_from_stream(stream_bytes, spans, direction, max_records))

    parsed_records.sort(key=lambda item: (item.timestamp, item.frame_number, item.ordinal, item.direction))
    if max_records > 0:
        parsed_records = parsed_records[:max_records]

    if not parsed_records:
        return None
    direction_seq = [record.direction for record in parsed_records]
    record_type_seq = [record.record_type for record in parsed_records]
    record_length_seq = [record.record_length for record in parsed_records]
    if not (len(direction_seq) == len(record_type_seq) == len(record_length_seq)):
        raise ValueError(f"sequence length mismatch in {capture_file} tcp.stream {stream}")

    return {
        "pcap_path": str(capture_file),
        "tcp_stream": stream,
        "direction_rule": rule,
        "direction_seq": direction_seq,
        "record_type_seq": record_type_seq,
        "record_length_seq": record_length_seq,
    }
