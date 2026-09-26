#!/usr/bin/env python3
"""Filter pcap datasets and keep captures containing TLS-like protocols.

The input root is scanned recursively for pcap-like files. Output keeps the
same relative paths under output_root.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from tqdm.auto import tqdm


DEFAULT_SUFFIXES = ".pcap,.pcapng,.cap"
DEFAULT_DISPLAY_FILTER = "tls.record || dtls.record"
_PROGRESS_BAR = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Recursively keep pcaps containing TLS/DTLS data while preserving relative layout."
    )
    parser.add_argument("--input-root", required=True, help="Input root recursively scanned for pcaps.")
    parser.add_argument("--output-root", required=True, help="Output root preserving relative paths.")
    parser.add_argument("--tshark", default="tshark", help="tshark executable path.")
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(32, os.cpu_count() or 1)),
        help="Parallel worker count.",
    )
    parser.add_argument("--timeout", type=int, default=60, help="Per-pcap tshark timeout seconds.")
    return parser.parse_args()


def resolve_tshark(tshark: str) -> str:
    if Path(tshark).exists():
        return tshark
    resolved = shutil.which(tshark)
    if not resolved:
        raise FileNotFoundError(f"tshark not found: {tshark}")
    return resolved


def discover_pcaps(input_root: Path, suffixes: set[str]) -> list[Path]:
    return sorted(
        path
        for path in input_root.rglob("*")
        if path.is_file() and path.suffix.lower() in suffixes
    )


def pcap_matches(tshark: str, pcap: Path, display_filter: str, timeout: int) -> tuple[bool, str | None]:
    args = [
        tshark,
        "-r",
        str(pcap),
        "-Y",
        display_filter,
        "-T",
        "fields",
        "-e",
        "frame.number",
    ]
    try:
        result = subprocess.run(
            args,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return False, f"tshark timeout after {timeout}s: {pcap}"

    if result.returncode != 0:
        detail = result.stderr.strip().splitlines()
        suffix = f": {detail[-1]}" if detail else ""
        return False, f"failed to parse {pcap}{suffix}"

    return bool(result.stdout.strip()), None


def copy_preserving_layout(input_root: Path, output_root: Path, pcap: Path) -> Path:
    relative = pcap.relative_to(input_root)
    output_file = output_root / relative
    output_file.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(pcap, output_file)
    return output_file


def process_one(
    tshark: str,
    input_root: Path,
    output_root: Path,
    pcap: Path,
    display_filter: str,
    timeout: int,
) -> dict:
    keep, warning = pcap_matches(tshark, pcap, display_filter, timeout)
    copied_to = None
    if keep:
        copied_to = copy_preserving_layout(input_root, output_root, pcap)
    return {
        "pcap": str(pcap),
        "keep": keep,
        "copied_to": str(copied_to) if copied_to else "",
        "warning": warning,
    }



def print_progress(
    done: int,
    total: int,
    kept: int,
    dropped: int,
    warn: int,
    started_at: float,
    *,
    final: bool = False,
) -> None:
    global _PROGRESS_BAR
    if _PROGRESS_BAR is None:
        _PROGRESS_BAR = tqdm(total=total, desc="filter tls", dynamic_ncols=True)
    _PROGRESS_BAR.update(max(0, done - _PROGRESS_BAR.n))
    _PROGRESS_BAR.set_postfix(keep=kept, drop=dropped, warn=warn)
    if final:
        _PROGRESS_BAR.close()
        _PROGRESS_BAR = None


def main() -> int:
    args = parse_args()
    input_root = Path(args.input_root).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()
    suffixes = {item.strip().lower() for item in DEFAULT_SUFFIXES.split(",") if item.strip()}

    if not input_root.is_dir():
        print(f"error: input root does not exist: {input_root}", file=sys.stderr)
        return 2
    if args.workers < 1:
        print("error: --workers must be >= 1", file=sys.stderr)
        return 2
    if args.timeout < 1:
        print("error: --timeout must be >= 1", file=sys.stderr)
        return 2

    try:
        tshark = resolve_tshark(args.tshark)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    pcaps = discover_pcaps(input_root, suffixes)
    print(f"found {len(pcaps)} pcap file(s) under {input_root}")
    print(f"using tshark: {tshark}")
    print(f"display filter: {DEFAULT_DISPLAY_FILTER}")
    print(f"output root: {output_root}")

    kept = 0
    dropped = 0
    warnings: list[str] = []
    started_at = time.monotonic()

    def submit_task(executor: ThreadPoolExecutor, pcap: Path):
        return executor.submit(
            process_one,
            tshark,
            input_root,
            output_root,
            pcap,
            DEFAULT_DISPLAY_FILTER,
            args.timeout,
        )

    print_progress(0, len(pcaps), kept, dropped, 0, started_at)
    done_count = 0
    max_in_flight = max(1, args.workers * 4)
    pcap_iter = iter(pcaps)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {}
        for _ in range(min(max_in_flight, len(pcaps))):
            pcap = next(pcap_iter)
            futures[submit_task(executor, pcap)] = pcap

        while futures:
            completed, _pending = wait(futures, return_when=FIRST_COMPLETED)
            for future in completed:
                pcap = futures.pop(future)
                try:
                    result = future.result()
                except Exception as exc:  # noqa: BLE001 - keep filtering other files.
                    result = {"keep": False, "warning": f"failed to process {pcap}: {exc}"}

                if result["keep"]:
                    kept += 1
                else:
                    dropped += 1
                if result.get("warning"):
                    warnings.append(result["warning"])
                done_count += 1
                print_progress(done_count, len(pcaps), kept, dropped, len(warnings), started_at)

                try:
                    next_pcap = next(pcap_iter)
                except StopIteration:
                    continue
                futures[submit_task(executor, next_pcap)] = next_pcap
    print_progress(len(pcaps), len(pcaps), kept, dropped, len(warnings), started_at, final=True)

    if warnings:
        print(f"warnings: {len(warnings)} file(s) had issues", file=sys.stderr)
        for warning in warnings[:30]:
            print(f"warning: {warning}", file=sys.stderr)
        if len(warnings) > 30:
            print(f"warning: ... {len(warnings) - 30} more warning(s) omitted", file=sys.stderr)

    print(f"done: kept {kept}/{len(pcaps)} pcap file(s) in {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

