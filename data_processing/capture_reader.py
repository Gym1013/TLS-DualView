"""Read PCAP/PCAPNG files and expose TLS record-level packet summaries."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from scapy.all import IP, IPv6, TCP, PcapReader



PCAP_SUFFIXES = {".pcap", ".pcapng", ".cap"}
TLS_RECORD_TYPES = {20, 21, 22, 23}
TLS_VERSION_MIN = 0x0300
TLS_VERSION_MAX = 0x0304
RECORD_LENGTH_OVERFLOW_THRESHOLD = 18432
RECORD_LENGTH_OVERFLOW_VALUE = RECORD_LENGTH_OVERFLOW_THRESHOLD + 1
TCP_TERMINATION_FLAGS = 0x01 | 0x04


@dataclass
class ParsedPacket:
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


@dataclass
class ParsedTcpSegment:
    frame_number: int
    timestamp: float
    src: tuple[str, str]
    dst: tuple[str, str]
    seq: int
    syn: bool
    ack: bool
    tcp_options: bytes
    payload: bytes
    fin: bool = False
    rst: bool = False
    tcp_flags: int = 0


def normalize_record_length(length: int) -> int:
    return RECORD_LENGTH_OVERFLOW_VALUE if length > RECORD_LENGTH_OVERFLOW_THRESHOLD else length


def discover_pcaps(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path] if input_path.suffix.lower() in PCAP_SUFFIXES else []
    return sorted(path for path in input_path.rglob("*") if path.is_file() and path.suffix.lower() in PCAP_SUFFIXES)




def packet_timestamp(packet) -> float:
    return float(getattr(packet, "time", 0.0) or 0.0)


def iter_capture_packets(path: Path) -> Iterable[tuple[int, float, int, bytes]]:
    """Yield raw packets using Scapy's pcap/pcapng reader.

    This compatibility iterator is kept for tooling that still wants raw frame
    bytes. New data-processing paths should use `iter_tcp_segments`.
    """
    with PcapReader(str(path)) as reader:
        linktype = int(getattr(reader, "linktype", 1) or 1)
        for frame_number, packet in enumerate(reader, start=1):
            yield frame_number, packet_timestamp(packet), linktype, bytes(packet)


def iter_tcp_segments(path: Path, *, include_empty_ack: bool = False) -> Iterable[ParsedTcpSegment]:
    """Yield parsed TCP segments from a capture.

    Scapy owns the pcap/pcapng, link-layer, IP, and TCP decoding. The returned
    fields intentionally match the old hand-written parser so downstream
    feature construction stays stable.
    """
    with PcapReader(str(path)) as reader:
        for frame_number, packet in enumerate(reader, start=1):
            segment = tcp_segment_from_packet(frame_number, packet_timestamp(packet), packet)
            if segment is None:
                continue
            if not include_empty_ack and not segment.payload and not (segment.syn or segment.fin or segment.rst):
                continue
            yield segment


def tcp_segment_from_packet(frame_number: int, timestamp: float, packet) -> ParsedTcpSegment | None:
    if TCP not in packet:
        return None
    if IP in packet:
        ip_layer = packet[IP]
    elif IPv6 in packet:
        ip_layer = packet[IPv6]
    else:
        return None

    tcp_layer = packet[TCP]
    tcp_bytes = bytes(tcp_layer)
    if len(tcp_bytes) < 20:
        return None
    data_offset = int(getattr(tcp_layer, "dataofs", 0) or 0) * 4
    if data_offset < 20 or len(tcp_bytes) < data_offset:
        return None

    flags = int(tcp_layer.flags)
    return ParsedTcpSegment(
        frame_number=frame_number,
        timestamp=timestamp,
        src=(str(ip_layer.src), str(int(tcp_layer.sport))),
        dst=(str(ip_layer.dst), str(int(tcp_layer.dport))),
        seq=int(tcp_layer.seq),
        syn=bool(flags & 0x02),
        ack=bool(flags & 0x10),
        tcp_options=tcp_bytes[20:data_offset],
        payload=bytes(tcp_layer.payload),
        fin=bool(flags & 0x01),
        rst=bool(flags & 0x04),
        tcp_flags=flags,
    )


def extract_tls_packets(path: Path, max_records_per_flow: int = 127) -> tuple[list[ParsedPacket], str | None]:
    packets: list[ParsedPacket] = []
    record_counts: dict[tuple, int] = {}
    try:
        for segment in iter_tcp_segments(path, include_empty_ack=True):
            parsed = parse_tcp_segment(path, segment)
            if parsed is None:
                continue
            key = bidirectional_key(parsed)
            if max_records_per_flow > 0 and record_counts.get(key, 0) >= max_records_per_flow:
                continue
            if parsed.record_types:
                remaining = max_records_per_flow - record_counts.get(key, 0) if max_records_per_flow > 0 else len(parsed.record_types)
                parsed.record_types = parsed.record_types[:remaining]
                parsed.record_lengths = parsed.record_lengths[:remaining]
                record_counts[key] = record_counts.get(key, 0) + len(parsed.record_types)
            packets.append(parsed)
    except Exception as exc:  # noqa: BLE001
        return [], f"failed to parse {path}: {exc}"
    return packets, None


def parse_tcp_segment(path: Path, segment: ParsedTcpSegment) -> ParsedPacket | None:
    record_types, record_lengths = parse_tls_records(segment.payload)
    if not record_types and not (segment.tcp_flags & TCP_TERMINATION_FLAGS):
        return None
    return ParsedPacket(
        pcap_path=str(path),
        frame_number=segment.frame_number,
        timestamp=segment.timestamp,
        protocol="TCP",
        src=segment.src,
        dst=segment.dst,
        tcp_flags=segment.tcp_flags,
        syn=segment.syn,
        ack=segment.ack,
        record_types=record_types,
        record_lengths=record_lengths,
    )


def parse_tls_records(payload: bytes) -> tuple[list[int], list[int]]:
    record_types: list[int] = []
    record_lengths: list[int] = []
    offset = 0
    while offset + 5 <= len(payload):
        content_type = payload[offset]
        version = int.from_bytes(payload[offset + 1 : offset + 3], "big")
        length = int.from_bytes(payload[offset + 3 : offset + 5], "big")
        if content_type not in TLS_RECORD_TYPES or version < TLS_VERSION_MIN or version > TLS_VERSION_MAX:
            offset += 1
            continue
        record_end = offset + 5 + length
        if record_end > len(payload):
            break
        record_types.append(int(content_type))
        record_lengths.append(normalize_record_length(length))
        offset = record_end
    return record_types, record_lengths


def bidirectional_key(packet: ParsedPacket) -> tuple:
    endpoints = tuple(sorted((packet.src, packet.dst)))
    return endpoints[0], endpoints[1], packet.protocol
