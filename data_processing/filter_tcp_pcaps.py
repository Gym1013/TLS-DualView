#!/usr/bin/env python3
"""Filter pcap datasets and keep only TCP packets.

The input root is scanned recursively for pcap-like files. Output keeps the
same relative paths under output_root, and empty directories are mirrored too.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm.auto import tqdm


DEFAULT_SUFFIXES = ".pcap,.pcapng,.cap"
DEFAULT_BPF_FILTER = "tcp or (vlan and tcp) or (vlan and vlan and tcp)"
DEFAULT_DISPLAY_FILTER = "tcp"
DEFAULT_TCPDUMP = "tcpdump"
DEFAULT_TSHARK = "tshark"
_PROGRESS_BAR = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Recursively keep only TCP packets from pcaps while preserving relative layout."
    )
    parser.add_argument("--input-root", required=True, help="Input root recursively scanned for pcaps.")
    parser.add_argument("--output-root", required=True, help="Output root preserving relative paths.")
    parser.add_argument(
        "--tool",
        choices=("auto", "tcpdump", "tshark"),
        default="auto",
        help="Filtering tool. auto prefers tcpdump and falls back to tshark. Default: auto.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Parallel worker count. Default 0 chooses a dynamic value from CPU count and file count.",
    )
    parser.add_argument("--timeout", type=int, default=300, help="Per-pcap filter command timeout seconds.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files. By default existing outputs are skipped.",
    )
    return parser.parse_args()


def resolve_executable(executable: str, tool: str) -> str:
    if Path(executable).exists():
        return executable
    resolved = shutil.which(executable)
    if not resolved:
        raise FileNotFoundError(f"{tool} not found: {executable}")
    return resolved


def resolve_filter_backend(tool: str) -> tuple[str, str]:
    if tool == "tcpdump":
        return "tcpdump", resolve_executable(DEFAULT_TCPDUMP, "tcpdump")
    if tool == "tshark":
        return "tshark", resolve_executable(DEFAULT_TSHARK, "tshark")

    tcpdump = shutil.which(DEFAULT_TCPDUMP)
    if tcpdump:
        return "tcpdump", tcpdump
    tshark = shutil.which(DEFAULT_TSHARK)
    if tshark:
        return "tshark", tshark
    raise FileNotFoundError("Neither tcpdump nor tshark was found. Install at least tshark to run the preprocessing pipeline.")


def normalize_suffixes(value: str) -> set[str]:
    suffixes: set[str] = set()
    for item in value.split(","):
        suffix = item.strip().lower()
        if not suffix:
            continue
        suffixes.add(suffix if suffix.startswith(".") else f".{suffix}")
    return suffixes


def discover_pcaps(input_root: Path, suffixes: set[str]) -> list[Path]:
    return sorted(path for path in input_root.rglob("*") if path.is_file() and path.suffix.lower() in suffixes)


def mirror_directories(input_root: Path, output_root: Path) -> int:
    count = 0
    for directory in sorted(path for path in input_root.rglob("*") if path.is_dir()):
        (output_root / directory.relative_to(input_root)).mkdir(parents=True, exist_ok=True)
        count += 1
    output_root.mkdir(parents=True, exist_ok=True)
    return count


def choose_workers(requested_workers: int, task_count: int) -> int:
    if task_count <= 0:
        return 1
    if requested_workers > 0:
        return min(requested_workers, task_count)
    cpu_count = os.cpu_count() or 1
    return max(1, min(32, cpu_count, task_count))



def print_progress(
    done: int,
    total: int,
    ok: int,
    skipped: int,
    failed: int,
    started_at: float,
    *,
    final: bool = False,
) -> None:
    global _PROGRESS_BAR
    if _PROGRESS_BAR is None:
        _PROGRESS_BAR = tqdm(total=total, desc="filter tcp", dynamic_ncols=True)
    _PROGRESS_BAR.update(max(0, done - _PROGRESS_BAR.n))
    _PROGRESS_BAR.set_postfix(ok=ok, skip=skipped, fail=failed)
    if final:
        _PROGRESS_BAR.close()
        _PROGRESS_BAR = None


def output_path_for(input_root: Path, output_root: Path, pcap: Path) -> Path:
    return output_root / pcap.relative_to(input_root)


def build_filter_command(
    tool: str,
    executable: str,
    pcap: Path,
    output_file: str,
    bpf_filter: str,
    display_filter: str,
) -> list[str]:
    if tool == "tcpdump":
        return [executable, "-n", "-r", str(pcap), "-w", output_file, bpf_filter]
    if tool == "tshark":
        return [executable, "-n", "-r", str(pcap), "-Y", display_filter, "-F", "pcap", "-w", output_file]
    raise ValueError(f"unsupported tool: {tool}")


def filter_one_capture(
    tool: str,
    executable: str,
    input_root: Path,
    output_root: Path,
    pcap: Path,
    timeout: int,
    overwrite: bool,
    bpf_filter: str,
    display_filter: str,
) -> dict:
    output_file = output_path_for(input_root, output_root, pcap)
    if output_file.exists() and not overwrite:
        return {"status": "skipped", "pcap": str(pcap), "output": str(output_file), "warning": None}

    output_file.parent.mkdir(parents=True, exist_ok=True)
    temp_name = ""
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{output_file.name}.",
            suffix=".tmp",
            dir=output_file.parent,
            delete=False,
        ) as temp_file:
            temp_name = temp_file.name

        command = build_filter_command(tool, executable, pcap, temp_name, bpf_filter, display_filter)
        result = subprocess.run(
            command,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            text=True,
            timeout=timeout,
        )
        if result.returncode != 0:
            detail = result.stderr.strip().splitlines()
            suffix = f": {detail[-1]}" if detail else ""
            return {
                "status": "failed",
                "pcap": str(pcap),
                "output": str(output_file),
                "warning": f"{tool} failed for {pcap}{suffix}",
            }

        Path(temp_name).replace(output_file)
        temp_name = ""
        return {"status": "ok", "pcap": str(pcap), "output": str(output_file), "warning": None}
    except subprocess.TimeoutExpired:
        return {
            "status": "failed",
            "pcap": str(pcap),
            "output": str(output_file),
            "warning": f"{tool} timeout after {timeout}s: {pcap}",
        }
    finally:
        if temp_name:
            try:
                Path(temp_name).unlink(missing_ok=True)
            except OSError:
                pass


def main() -> int:
    args = parse_args()
    input_root = Path(args.input_root).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()
    suffixes = normalize_suffixes(DEFAULT_SUFFIXES)

    if not input_root.is_dir():
        print(f"error: input root does not exist: {input_root}", file=sys.stderr)
        return 2
    if args.workers < 0:
        print("error: --workers must be >= 0", file=sys.stderr)
        return 2
    if args.timeout < 1:
        print("error: --timeout must be >= 1", file=sys.stderr)
        return 2

    try:
        tool, executable = resolve_filter_backend(args.tool)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    pcaps = discover_pcaps(input_root, suffixes)
    workers = choose_workers(args.workers, len(pcaps))

    mirrored_dirs = mirror_directories(input_root, output_root)

    print(f"found {len(pcaps)} pcap file(s) under {input_root}")
    print(f"tool: {tool} ({'auto' if args.tool == 'auto' else 'requested'})")
    print(f"using {tool}: {executable}")
    if tool == "tcpdump":
        print(f"bpf filter: {DEFAULT_BPF_FILTER}")
    else:
        print(f"display filter: {DEFAULT_DISPLAY_FILTER}")
        print("output format: pcap")
    print(f"suffixes: {','.join(sorted(suffixes))}")
    print(f"workers: {workers} ({'auto' if args.workers == 0 else 'requested'})")
    print(f"output root: {output_root}")
    print(f"mirrored {mirrored_dirs} directories")

    ok = 0
    skipped = 0
    failed = 0
    warnings: list[str] = []
    started_at = time.monotonic()

    print_progress(0, len(pcaps), ok, skipped, failed, started_at)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                filter_one_capture,
                tool,
                executable,
                input_root,
                output_root,
                pcap,
                args.timeout,
                args.overwrite,
                DEFAULT_BPF_FILTER,
                DEFAULT_DISPLAY_FILTER,
            ): pcap
            for pcap in pcaps
        }
        for done, future in enumerate(as_completed(futures), start=1):
            pcap = futures[future]
            try:
                result = future.result()
            except Exception as exc:  # noqa: BLE001 - keep filtering other files.
                result = {"status": "failed", "warning": f"failed to process {pcap}: {exc}"}

            status = result["status"]
            if status == "ok":
                ok += 1
            elif status == "skipped":
                skipped += 1
            else:
                failed += 1
            if result.get("warning"):
                warnings.append(result["warning"])
            print_progress(done, len(pcaps), ok, skipped, failed, started_at)

    print_progress(len(pcaps), len(pcaps), ok, skipped, failed, started_at, final=True)

    if warnings:
        print(f"warnings: {len(warnings)} file(s) had issues", file=sys.stderr)
        for warning in warnings[:30]:
            print(f"warning: {warning}", file=sys.stderr)
        if len(warnings) > 30:
            print(f"warning: ... {len(warnings) - 30} more warning(s) omitted", file=sys.stderr)

    print(f"done: wrote {ok} tcp-only capture(s), skipped {skipped}, failed {failed}; output={output_root}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
