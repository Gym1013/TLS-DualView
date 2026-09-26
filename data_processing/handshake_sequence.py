#!/usr/bin/env python3
"""Build normalized byte-token sequences from TLS ClientHello/ServerHello.

Raw byte values keep their original 0-255 ids. Special markers use ids above
the byte range so downstream models can share one flat token sequence.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from data_processing.capture_reader import ParsedTcpSegment, iter_tcp_segments
from pre_training.vocab import HANDSHAKE_BYTE_VOCAB_PATH, load_vocab, token_to_id


CLIENT_HELLO = 1
SERVER_HELLO = 2
TLS_HANDSHAKE_RECORD = 22
TLS_VERSION_MIN = 0x0300
TLS_VERSION_MAX = 0x0304

HANDSHAKE_BYTE_VOCAB = load_vocab(HANDSHAKE_BYTE_VOCAB_PATH)
HANDSHAKE_BYTE_TOKEN_TO_ID = token_to_id(HANDSHAKE_BYTE_VOCAB)
CLIENT_SERVER_SEP = HANDSHAKE_BYTE_TOKEN_TO_ID["[CLIENT_SERVER_SEP]"]
MASK = HANDSHAKE_BYTE_TOKEN_TO_ID["[MASK]"]
PAD = HANDSHAKE_BYTE_TOKEN_TO_ID["[PAD]"]
TCP_OPTION_SEP = HANDSHAKE_BYTE_TOKEN_TO_ID["[TCP_OPTION_SEP]"]
TCP_TLS_SEP = HANDSHAKE_BYTE_TOKEN_TO_ID["[TCP_TLS_SEP]"]
DEFAULT_CLIENT_MAX_LENGTH = 512
DEFAULT_SERVER_MAX_LENGTH = 128
TCP_OPTIONS_MAX_LENGTH = 40
TCP_OPTION_TIMESTAMP = 8

SPECIAL_TOKENS = {
    "CLIENT_SERVER_SEP": CLIENT_SERVER_SEP,
    "MASK": MASK,
    "PAD": PAD,
    "TCP_OPTION_SEP": TCP_OPTION_SEP,
    "TCP_TLS_SEP": TCP_TLS_SEP,
}

SERVER_NAME = 0
SESSION_TICKET = 35
PRE_SHARED_KEY = 41
COOKIE = 44
KEY_SHARE = 51
ENCRYPTED_CLIENT_HELLO = 0xFE0D

KNOWN_RAW_EXTENSIONS = {
    5,  # status_request
    10,  # supported_groups
    11,  # ec_point_formats
    13,  # signature_algorithms
    16,  # application_layer_protocol_negotiation
    18,  # signed_certificate_timestamp
    21,  # padding
    22,  # encrypt_then_mac
    23,  # extended_master_secret
    27,  # compress_certificate
    28,  # record_size_limit
    35,  # session_ticket, handled separately
    43,  # supported_versions
    45,  # psk_key_exchange_modes
    49,  # post_handshake_auth
    50,  # signature_algorithms_cert
    51,  # key_share, handled separately
    65281,  # renegotiation_info
}


@dataclass
class TcpSegment:
    frame_number: int
    timestamp: float
    src: tuple[str, str]
    dst: tuple[str, str]
    seq: int
    syn: bool
    ack: bool
    tcp_options: list[int]
    payload: bytes
    fin: bool = False
    rst: bool = False
    tcp_flags: int = 0


@dataclass
class HandshakeMessage:
    msg_type: int
    body: bytes
    direction: str

    @property
    def raw_header(self) -> bytes:
        return bytes([self.msg_type]) + len(self.body).to_bytes(3, "big")


class ParseError(ValueError):
    """Raised when a TLS structure is malformed or incomplete."""


def extract_tls_handshake_sequence(
    pcap_path,
    remove_sni: bool = False,
    max_length: int | None = None,
    truncate: bool = True,
    client_max_length: int | None = DEFAULT_CLIENT_MAX_LENGTH,
    server_max_length: int | None = DEFAULT_SERVER_MAX_LENGTH,
) -> tuple[list[int], dict]:
    """Return `ClientHello + SEP + ServerHello` tokens and parse metadata."""
    metadata = {
        "pcap_path": str(pcap_path),
        "sni_removed": bool(remove_sni),
        "client_hello_found": False,
        "server_hello_found": False,
        "truncated": False,
        "parse_errors": [],
        "special_tokens": SPECIAL_TOKENS,
    }
    try:
        messages = extract_handshake_messages(Path(pcap_path))
        return build_handshake_sequence_from_messages(
            messages,
            metadata=metadata,
            remove_sni=remove_sni,
            max_length=max_length,
            truncate=truncate,
            client_max_length=client_max_length,
            server_max_length=server_max_length,
        )
    except Exception as exc:  # noqa: BLE001 - metadata should explain failures to callers.
        metadata["parse_errors"].append(str(exc))
        metadata["original_length"] = 0
        metadata["final_length"] = 0
        return [], metadata


def extract_tls_handshake_sequence_from_segments(
    segments: list[TcpSegment],
    *,
    remove_sni: bool = False,
    max_length: int | None = None,
    truncate: bool = True,
    client_max_length: int | None = DEFAULT_CLIENT_MAX_LENGTH,
    server_max_length: int | None = DEFAULT_SERVER_MAX_LENGTH,
) -> tuple[list[int], dict]:
    """Return normalized handshake tokens for one already grouped TCP stream."""
    metadata = {
        "sni_removed": bool(remove_sni),
        "client_hello_found": False,
        "server_hello_found": False,
        "truncated": False,
        "parse_errors": [],
        "special_tokens": SPECIAL_TOKENS,
    }
    try:
        messages = extract_handshake_messages_from_segments(segments)
        return build_handshake_sequence_from_messages(
            messages,
            metadata=metadata,
            remove_sni=remove_sni,
            max_length=max_length,
            truncate=truncate,
            client_max_length=client_max_length,
            server_max_length=server_max_length,
        )
    except Exception as exc:  # noqa: BLE001
        metadata["parse_errors"].append(str(exc))
        metadata["original_length"] = 0
        metadata["final_length"] = 0
        return [], metadata


def build_handshake_sequence_from_messages(
    messages: list[HandshakeMessage],
    *,
    metadata: dict,
    remove_sni: bool,
    max_length: int | None,
    truncate: bool,
    client_max_length: int | None,
    server_max_length: int | None,
) -> tuple[list[int], dict]:
    client = next((msg for msg in messages if msg.msg_type == CLIENT_HELLO), None)
    server = next((msg for msg in messages if msg.msg_type == SERVER_HELLO), None)

    metadata["client_hello_found"] = client is not None
    metadata["server_hello_found"] = server is not None
    if client is None and server is None:
        raise ParseError("ClientHello/ServerHello not found")

    metadata["client_hello_length"] = len(client.body) + 4 if client is not None else 0
    metadata["server_hello_length"] = len(server.body) + 4 if server is not None else 0

    client_sequence: list[int] = []
    server_sequence: list[int] = []
    parts: list[str] = []
    if client is not None:
        client_sequence = normalize_handshake_message(client, remove_sni=remove_sni, metadata=metadata)
        metadata["client_sequence_length"] = len(client_sequence)
        client_sequence, client_truncated = truncate_side_sequence(
            client_sequence,
            client_max_length,
            truncate,
            "ClientHello",
        )
        metadata["client_truncated"] = client_truncated
        parts.append("client_hello")
    else:
        metadata["client_sequence_length"] = 0
        metadata["client_truncated"] = False
    if server is not None:
        server_sequence = normalize_handshake_message(server, remove_sni=remove_sni, metadata=metadata)
        metadata["server_sequence_length"] = len(server_sequence)
        server_sequence, server_truncated = truncate_side_sequence(
            server_sequence,
            server_max_length,
            truncate,
            "ServerHello",
        )
        metadata["server_truncated"] = server_truncated
        parts.append("server_hello")
    else:
        metadata["server_sequence_length"] = 0
        metadata["server_truncated"] = False

    sequence: list[int] = []
    sequence.extend(client_sequence)
    sequence.append(CLIENT_SERVER_SEP)
    sequence.extend(server_sequence)
    metadata["sequence_parts"] = parts

    metadata["original_length"] = len(sequence)
    if max_length is not None and len(sequence) > max_length:
        if not truncate:
            raise ParseError(f"handshake sequence length {len(sequence)} exceeds max_length={max_length}")
        sequence = truncate_sequence(sequence, int(max_length))
        metadata["truncated"] = True
    metadata["final_length"] = len(sequence)
    return sequence, metadata


def truncate_sequence(sequence: list[int], max_length: int) -> list[int]:
    if max_length <= 0:
        return []
    return sequence[:max_length]


def truncate_side_sequence(
    sequence: list[int],
    max_length: int | None,
    truncate: bool,
    label: str,
) -> tuple[list[int], bool]:
    if max_length is None or len(sequence) <= max_length:
        return sequence, False
    if not truncate:
        raise ParseError(f"{label} sequence length {len(sequence)} exceeds max_length={max_length}")
    return truncate_sequence(sequence, int(max_length)), True


def extract_handshake_messages(path: Path) -> list[HandshakeMessage]:
    streams = collect_tcp_streams(path)
    messages: list[HandshakeMessage] = []
    errors: list[str] = []
    for _key, segments in streams:
        try:
            messages.extend(extract_handshake_messages_from_segments(segments))
        except ParseError as exc:
            errors.append(str(exc))
    if not messages and errors:
        raise ParseError("; ".join(errors))
    return messages


def extract_handshake_messages_from_segments(segments: list[TcpSegment]) -> list[HandshakeMessage]:
    messages: list[HandshakeMessage] = []
    errors: list[str] = []
    client, server = infer_client_server(segments)
    for endpoint, direction in ((client, "client"), (server, "server")):
        stream = reassemble_endpoint_stream([seg for seg in segments if seg.src == endpoint])
        try:
            for msg in iter_tls_handshake_messages(stream, direction):
                if msg.msg_type in (CLIENT_HELLO, SERVER_HELLO):
                    messages.append(msg)
        except ParseError as exc:
            errors.append(f"{direction}: {exc}")
    if not messages and errors:
        raise ParseError("; ".join(errors))
    return messages


def collect_tcp_streams(path: Path, *, mask_tcp_timestamps: bool = False) -> list[tuple[tuple, list[TcpSegment]]]:
    streams: dict[tuple, list[TcpSegment]] = {}
    for parsed in iter_tcp_segments(path):
        segment = tcp_segment_from_capture(parsed, mask_tcp_timestamps=mask_tcp_timestamps)
        endpoints = tuple(sorted((segment.src, segment.dst)))
        streams.setdefault((endpoints[0], endpoints[1]), []).append(segment)
    return sorted(streams.items(), key=lambda item: min(seg.frame_number for seg in item[1]))


def tcp_segment_from_capture(parsed: ParsedTcpSegment, *, mask_tcp_timestamps: bool = False) -> TcpSegment:
    return TcpSegment(
        frame_number=parsed.frame_number,
        timestamp=parsed.timestamp,
        src=parsed.src,
        dst=parsed.dst,
        seq=parsed.seq,
        syn=parsed.syn,
        ack=parsed.ack,
        tcp_options=normalize_tcp_options(parsed.tcp_options, mask_timestamps=mask_tcp_timestamps),
        payload=parsed.payload,
        fin=parsed.fin,
        rst=parsed.rst,
        tcp_flags=parsed.tcp_flags,
    )


def normalize_tcp_options(options: bytes, *, mask_timestamps: bool = False) -> list[int]:
    out: list[int] = []
    cursor = 0
    while cursor < len(options):
        kind = options[cursor]
        if kind == 0:
            out.append(kind)
            break
        if kind == 1:
            out.append(kind)
            cursor += 1
            continue
        if cursor + 2 > len(options):
            break
        length = options[cursor + 1]
        if length < 2 or cursor + length > len(options):
            break
        if mask_timestamps and kind == TCP_OPTION_TIMESTAMP and length == 10:
            out.extend([kind, length])
            out.extend([0] * (length - 2))
        else:
            out.extend(options[cursor : cursor + length])
        cursor += length
    return out[:TCP_OPTIONS_MAX_LENGTH]


def extract_tcp_options_pair(segments: list[TcpSegment], client: tuple[str, str], server: tuple[str, str]) -> tuple[list[int], list[int], dict]:
    metadata = {
        "c2s_tcp_options_missing": True,
        "s2c_tcp_options_missing": True,
    }
    c2s: list[int] = []
    s2c: list[int] = []
    for segment in sorted(segments, key=lambda item: (item.timestamp, item.frame_number)):
        if segment.src == client and segment.dst == server and segment.syn and not segment.ack:
            if not c2s:
                c2s = list(segment.tcp_options)
                metadata["c2s_tcp_options_missing"] = False
        elif segment.src == server and segment.dst == client and segment.syn and segment.ack:
            if not s2c:
                s2c = list(segment.tcp_options)
                metadata["s2c_tcp_options_missing"] = False
        if not metadata["c2s_tcp_options_missing"] and not metadata["s2c_tcp_options_missing"]:
            break
    metadata["c2s_tcp_options_length"] = len(c2s)
    metadata["s2c_tcp_options_length"] = len(s2c)
    return c2s, s2c, metadata


def infer_client_server(segments: list[TcpSegment]) -> tuple[tuple[str, str], tuple[str, str]]:
    ordered = sorted(segments, key=lambda seg: (seg.timestamp, seg.frame_number))
    for seg in ordered:
        if seg.syn and not seg.ack:
            return seg.src, seg.dst
    for seg in ordered:
        if seg.dst[1] in {"443", "8443"}:
            return seg.src, seg.dst
        if seg.src[1] in {"443", "8443"}:
            return seg.dst, seg.src
    first = ordered[0]
    return first.src, first.dst


def reassemble_endpoint_stream(segments: list[TcpSegment]) -> bytes:
    chunks: dict[int, bytes] = {}
    for seg in segments:
        if not seg.payload:
            continue
        seq = seg.seq + (1 if seg.syn else 0)
        existing = chunks.get(seq)
        if existing is None or len(seg.payload) > len(existing):
            chunks[seq] = seg.payload
    if not chunks:
        return b""

    output = bytearray()
    next_seq: int | None = None
    for seq in sorted(chunks):
        chunk = chunks[seq]
        if next_seq is None:
            output.extend(chunk)
            next_seq = seq + len(chunk)
            continue
        if seq < next_seq:
            overlap = next_seq - seq
            if overlap < len(chunk):
                output.extend(chunk[overlap:])
                next_seq += len(chunk) - overlap
        elif seq == next_seq:
            output.extend(chunk)
            next_seq += len(chunk)
        else:
            output.extend(chunk)
            next_seq = seq + len(chunk)
    return bytes(output)


def iter_tls_handshake_messages(stream: bytes, direction: str) -> Iterable[HandshakeMessage]:
    record_payloads: list[bytes] = []
    offset = 0
    while offset + 5 <= len(stream):
        content_type = stream[offset]
        version = int.from_bytes(stream[offset + 1 : offset + 3], "big")
        length = int.from_bytes(stream[offset + 3 : offset + 5], "big")
        if content_type not in {20, 21, 22, 23} or not TLS_VERSION_MIN <= version <= TLS_VERSION_MAX:
            offset += 1
            continue
        record_end = offset + 5 + length
        if record_end > len(stream):
            raise ParseError("incomplete TLS record")
        if content_type == TLS_HANDSHAKE_RECORD:
            record_payloads.append(stream[offset + 5 : record_end])
        offset = record_end

    handshake_stream = b"".join(record_payloads)
    cursor = 0
    while cursor + 4 <= len(handshake_stream):
        msg_type = handshake_stream[cursor]
        msg_len = int.from_bytes(handshake_stream[cursor + 1 : cursor + 4], "big")
        msg_end = cursor + 4 + msg_len
        if msg_end > len(handshake_stream):
            raise ParseError("incomplete TLS handshake message")
        yield HandshakeMessage(msg_type=msg_type, body=handshake_stream[cursor + 4 : msg_end], direction=direction)
        cursor = msg_end


def normalize_handshake_message(
    message: HandshakeMessage,
    *,
    remove_sni: bool,
    metadata: dict,
) -> list[int]:
    tokens = list(message.raw_header)
    if message.msg_type == CLIENT_HELLO:
        tokens.extend(normalize_client_hello_body(message.body, remove_sni=remove_sni, metadata=metadata))
    elif message.msg_type == SERVER_HELLO:
        tokens.extend(normalize_server_hello_body(message.body, metadata=metadata))
    else:
        tokens.extend(message.body)
    return tokens


def normalize_client_hello_body(body: bytes, *, remove_sni: bool, metadata: dict) -> list[int]:
    cursor = 0
    out: list[int] = []
    out.extend(take(body, cursor, 2, "client legacy_version"))
    cursor += 2
    ensure_available(body, cursor, 32, "client random")
    out.append(MASK)
    cursor += 32

    session_len = read_u8(body, cursor, "client session_id length")
    out.append(session_len)
    cursor += 1
    ensure_available(body, cursor, session_len, "client session_id")
    if session_len:
        out.append(MASK)
    cursor += session_len

    cipher_len = read_u16(body, cursor, "cipher_suites length")
    out.extend(body[cursor : cursor + 2])
    cursor += 2
    out.extend(take(body, cursor, cipher_len, "cipher_suites"))
    cursor += cipher_len

    compression_len = read_u8(body, cursor, "compression_methods length")
    out.append(compression_len)
    cursor += 1
    out.extend(take(body, cursor, compression_len, "compression_methods"))
    cursor += compression_len

    if cursor == len(body):
        return out
    ext_len = read_u16(body, cursor, "client extensions length")
    out.extend(body[cursor : cursor + 2])
    cursor += 2
    ext_end = cursor + ext_len
    ensure_available(body, cursor, ext_len, "client extensions")
    out.extend(normalize_extensions(body[cursor:ext_end], is_client=True, remove_sni=remove_sni, metadata=metadata))
    return out


def normalize_server_hello_body(body: bytes, *, metadata: dict) -> list[int]:
    cursor = 0
    out: list[int] = []
    out.extend(take(body, cursor, 2, "server legacy_version"))
    cursor += 2
    ensure_available(body, cursor, 32, "server random")
    out.append(MASK)
    cursor += 32

    session_len = read_u8(body, cursor, "server session_id_echo length")
    out.append(session_len)
    cursor += 1
    ensure_available(body, cursor, session_len, "server session_id_echo")
    if session_len:
        out.append(MASK)
    cursor += session_len

    out.extend(take(body, cursor, 2, "server cipher_suite"))
    cursor += 2
    out.extend(take(body, cursor, 1, "server compression_method"))
    cursor += 1
    if cursor == len(body):
        return out
    ext_len = read_u16(body, cursor, "server extensions length")
    out.extend(body[cursor : cursor + 2])
    cursor += 2
    ext_end = cursor + ext_len
    ensure_available(body, cursor, ext_len, "server extensions")
    out.extend(normalize_extensions(body[cursor:ext_end], is_client=False, remove_sni=False, metadata=metadata))
    return out


def normalize_extensions(data: bytes, *, is_client: bool, remove_sni: bool, metadata: dict) -> list[int]:
    out: list[int] = []
    cursor = 0
    while cursor + 4 <= len(data):
        ext_type = read_u16(data, cursor, "extension type")
        ext_len = read_u16(data, cursor + 2, "extension length")
        out.extend(data[cursor : cursor + 4])
        cursor += 4
        ext_data = take(data, cursor, ext_len, f"extension {ext_type} data")
        cursor += ext_len
        if ext_type == SERVER_NAME:
            out.extend(normalize_server_name_extension(ext_data, remove_sni=remove_sni, metadata=metadata))
        elif ext_type == KEY_SHARE:
            out.extend(normalize_key_share_extension(ext_data, is_client=is_client))
        elif ext_type == PRE_SHARED_KEY:
            out.extend(normalize_pre_shared_key_extension(ext_data, is_client=is_client))
        elif ext_type in {SESSION_TICKET, COOKIE, ENCRYPTED_CLIENT_HELLO}:
            if ext_data:
                out.append(MASK)
        elif ext_type in KNOWN_RAW_EXTENSIONS:
            out.extend(ext_data)
        else:
            metadata.setdefault("preserved_unknown_extensions", []).append(ext_type)
            out.extend(ext_data)
    if cursor != len(data):
        raise ParseError("trailing malformed extension bytes")
    return out


def normalize_server_name_extension(data: bytes, *, remove_sni: bool, metadata: dict) -> list[int]:
    if not remove_sni:
        return list(data)
    out: list[int] = []
    cursor = 0
    list_len = read_u16(data, cursor, "server_name list length")
    out.extend(data[cursor : cursor + 2])
    cursor += 2
    list_end = cursor + list_len
    ensure_available(data, cursor, list_len, "server_name list")
    removed = 0
    while cursor + 3 <= list_end:
        name_type = data[cursor]
        name_len = read_u16(data, cursor + 1, "server_name length")
        out.append(name_type)
        out.extend(data[cursor + 1 : cursor + 3])
        cursor += 3
        ensure_available(data, cursor, name_len, "server_name value")
        if name_type == 0 and name_len:
            out.extend([0] * name_len)
            removed += 1
        else:
            out.extend(data[cursor : cursor + name_len])
        cursor += name_len
    if cursor != list_end:
        raise ParseError("malformed server_name extension")
    metadata["sni_removed"] = True
    metadata["sni_removed_count"] = metadata.get("sni_removed_count", 0) + removed
    return out


def normalize_key_share_extension(data: bytes, *, is_client: bool) -> list[int]:
    out: list[int] = []
    if is_client:
        cursor = 0
        vector_len = read_u16(data, cursor, "client key_share vector length")
        out.extend(data[cursor : cursor + 2])
        cursor += 2
        end = cursor + vector_len
        ensure_available(data, cursor, vector_len, "client key_share vector")
        while cursor + 4 <= end:
            out.extend(data[cursor : cursor + 2])
            key_len = read_u16(data, cursor + 2, "client key_exchange length")
            out.extend(data[cursor + 2 : cursor + 4])
            cursor += 4
            ensure_available(data, cursor, key_len, "client key_exchange")
            if key_len:
                out.append(MASK)
            cursor += key_len
        if cursor != end:
            raise ParseError("malformed client key_share")
        return out

    cursor = 0
    if len(data) == 2:
        return list(take(data, cursor, 2, "server key_share selected_group"))
    out.extend(take(data, cursor, 2, "server key_share group"))
    cursor += 2
    key_len = read_u16(data, cursor, "server key_exchange length")
    out.extend(data[cursor : cursor + 2])
    cursor += 2
    ensure_available(data, cursor, key_len, "server key_exchange")
    if key_len:
        out.append(MASK)
    return out


def normalize_pre_shared_key_extension(data: bytes, *, is_client: bool) -> list[int]:
    if not is_client:
        return list(data)
    out: list[int] = []
    cursor = 0
    identities_len = read_u16(data, cursor, "psk identities length")
    out.extend(data[cursor : cursor + 2])
    cursor += 2
    identities_end = cursor + identities_len
    ensure_available(data, cursor, identities_len, "psk identities")
    while cursor + 6 <= identities_end:
        identity_len = read_u16(data, cursor, "psk identity length")
        out.extend(data[cursor : cursor + 2])
        cursor += 2
        ensure_available(data, cursor, identity_len, "psk identity")
        if identity_len:
            out.append(MASK)
        cursor += identity_len
        out.extend(take(data, cursor, 4, "psk obfuscated_ticket_age"))
        cursor += 4
    if cursor != identities_end:
        raise ParseError("malformed psk identities")

    binders_len = read_u16(data, cursor, "psk binders length")
    out.extend(data[cursor : cursor + 2])
    cursor += 2
    binders_end = cursor + binders_len
    ensure_available(data, cursor, binders_len, "psk binders")
    while cursor < binders_end:
        binder_len = read_u8(data, cursor, "psk binder length")
        out.append(binder_len)
        cursor += 1
        ensure_available(data, cursor, binder_len, "psk binder")
        if binder_len:
            out.append(MASK)
        cursor += binder_len
    return out


def ensure_available(data: bytes, cursor: int, length: int, context: str) -> None:
    if length < 0 or cursor + length > len(data):
        raise ParseError(f"incomplete {context}")


def take(data: bytes, cursor: int, length: int, context: str) -> bytes:
    ensure_available(data, cursor, length, context)
    return data[cursor : cursor + length]


def read_u8(data: bytes, cursor: int, context: str) -> int:
    ensure_available(data, cursor, 1, context)
    return data[cursor]


def read_u16(data: bytes, cursor: int, context: str) -> int:
    ensure_available(data, cursor, 2, context)
    return int.from_bytes(data[cursor : cursor + 2], "big")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract normalized TLS ClientHello/ServerHello byte tokens.")
    parser.add_argument("pcap", help="Single TLS session pcap/pcapng/cap file.")
    parser.add_argument("--remove-sni-ts", dest="remove_sni_ts", action="store_true")
    parser.add_argument("--remove-sni", dest="remove_sni_ts", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--max-length", type=int)
    parser.add_argument("--client-max-length", type=int, default=DEFAULT_CLIENT_MAX_LENGTH)
    parser.add_argument("--server-max-length", type=int, default=DEFAULT_SERVER_MAX_LENGTH)
    parser.add_argument("--no-truncate", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sequence, metadata = extract_tls_handshake_sequence(
        args.pcap,
        remove_sni=args.remove_sni_ts,
        max_length=args.max_length,
        truncate=not args.no_truncate,
        client_max_length=args.client_max_length,
        server_max_length=args.server_max_length,
    )
    print(json.dumps({"handshake_sequence": sequence, "metadata": metadata}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

