#!/usr/bin/env python3
"""Recursively split pcap datasets into five-tuple pcaps with SplitCap.

Each input pcap is processed by one SplitCap command. Output mirrors the
input parent directory layout, then stores split pcaps in a directory named
after the source pcap stem.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm.auto import tqdm


DEFAULT_SUFFIXES = ".pcap,.pcapng,.cap"
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPLITTER = str(REPO_ROOT / "tools" / "bin" / "splitcap")
DEFAULT_SPLIT_MODE = "session"
DEFAULT_MAX_OPEN_FILES = 256
DEFAULT_TSHARK = "tshark"
_PROGRESS_BAR = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Recursively split pcap-like files by five-tuple using SplitCap "
            "while preserving the input directory structure."
        )
    )
    parser.add_argument("--input-root", required=True, help="Input root recursively scanned for pcaps.")
    parser.add_argument("--output-root", required=True, help="Output root preserving relative directories.")
    parser.add_argument(
        "--tool",
        choices=("auto", "splitcap", "tshark"),
        default="auto",
        help="Splitting tool. auto prefers SplitCap and falls back to tshark. Default: auto.",
    )
    parser.add_argument(
        "--splitter",
        default="",
        help="Optional SplitCap executable path. Empty means auto-detect.",
    )
    parser.add_argument(
        "--splitter-runtime",
        default="",
        help="Optional runtime for the splitter, for example mono when running SplitCap.exe on Linux.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Parallel source-pcap worker count. Default 0 chooses from CPU count and file count.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete each source pcap's output directory before splitting.",
    )
    return parser.parse_args()


def resolve_executable(path: str) -> str:
    candidate = Path(path).expanduser()
    if candidate.exists():
        return str(candidate.resolve())
    resolved = shutil.which(path)
    if resolved:
        return resolved
    raise FileNotFoundError(f"SplitCap executable not found: {path}")


def resolve_tool(path: str, tool_name: str) -> str:
    candidate = Path(path).expanduser()
    if candidate.exists():
        return str(candidate.resolve())
    resolved = shutil.which(path)
    if resolved:
        return resolved
    raise FileNotFoundError(f"{tool_name} executable not found: {path}")


def first_existing_file(paths: list[Path]) -> Path | None:
    for path in paths:
        if path.is_file():
            return path
    return None


def running_on_windows() -> bool:
    return os.name == "nt"


def resolve_splitcap_backend(splitter_path: str = "", splitter_runtime: str = "") -> tuple[str, str]:
    if splitter_path:
        splitter = resolve_executable(splitter_path)
        runtime = resolve_tool(splitter_runtime, "splitter runtime") if splitter_runtime else ""
        return splitter, runtime

    native_candidate = REPO_ROOT / "tools" / "bin" / "splitcap"
    if native_candidate.is_file() and os.access(native_candidate, os.X_OK):
        return str(native_candidate.resolve()), ""

    path_splitcap = shutil.which("splitcap")
    if path_splitcap:
        return path_splitcap, ""

    exe_candidate = first_existing_file(
        [
            REPO_ROOT / "SplitCap.exe",
            REPO_ROOT / "tools" / "bin" / "SplitCap.exe",
        ]
    )
    if exe_candidate is not None:
        if running_on_windows():
            return str(exe_candidate.resolve()), ""
        mono = shutil.which(splitter_runtime or "mono")
        if mono:
            return str(exe_candidate.resolve()), mono
        raise FileNotFoundError(
            "SplitCap.exe was found, but Mono is required to run it on Linux. "
            "Install mono-runtime or use the tshark fallback."
        )

    raise FileNotFoundError("No SplitCap-compatible executable found.")


def resolve_split_backend(tool: str, splitter_path: str = "", splitter_runtime: str = "") -> tuple[str, str, str, str]:
    if tool == "splitcap":
        splitter, runtime = resolve_splitcap_backend(splitter_path, splitter_runtime)
        return "splitcap", splitter, runtime, ""
    if tool == "tshark":
        return "tshark", "", "", resolve_tool(DEFAULT_TSHARK, "tshark")

    try:
        splitter, runtime = resolve_splitcap_backend(splitter_path, splitter_runtime)
        return "splitcap", splitter, runtime, ""
    except FileNotFoundError as splitcap_error:
        try:
            return "tshark", "", "", resolve_tool(DEFAULT_TSHARK, "tshark")
        except FileNotFoundError as tshark_error:
            raise FileNotFoundError(
                f"{splitcap_error} Also failed to find tshark fallback: {tshark_error}"
            ) from tshark_error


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


def count_pcaps_by_parent(input_root: Path, pcaps: list[Path]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for pcap in pcaps:
        try:
            parent = pcap.parent.relative_to(input_root)
        except ValueError:
            parent = pcap.parent
        counts[str(parent) if str(parent) != "." else "."] += 1
    return counts


def print_parent_counts(input_root: Path, pcaps: list[Path]) -> None:
    counts = count_pcaps_by_parent(input_root, pcaps)
    print("pcap counts by parent directory:")
    for parent, count in sorted(counts.items()):
        print(f"  {parent}: {count}")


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
    split_pcaps: int,
    started_at: float,
    *,
    final: bool = False,
) -> None:
    global _PROGRESS_BAR
    if _PROGRESS_BAR is None:
        _PROGRESS_BAR = tqdm(total=total, desc="split pcaps", dynamic_ncols=True)
    _PROGRESS_BAR.update(max(0, done - _PROGRESS_BAR.n))
    _PROGRESS_BAR.set_postfix(ok=ok, skip=skipped, fail=failed, split=split_pcaps)
    if final:
        _PROGRESS_BAR.close()
        _PROGRESS_BAR = None


def output_dir_for(input_root: Path, output_root: Path, pcap: Path) -> Path:
    rel_parent = pcap.parent.relative_to(input_root)
    return output_root / rel_parent / pcap.stem


def parse_created_count(output: str) -> int | None:
    match = re.search(r"Created\s+(\d+)\s+split pcap files", output)
    if match:
        return int(match.group(1))
    return None


def count_output_pcaps(output_dir: Path, suffixes: set[str]) -> int:
    if not output_dir.exists():
        return 0
    return sum(1 for path in output_dir.rglob("*") if path.is_file() and path.suffix.lower() in suffixes)


def split_one(
    splitter: str,
    splitter_runtime: str,
    input_root: Path,
    output_root: Path,
    pcap: Path,
    timeout: int,
    overwrite: bool,
    suffixes: set[str],
) -> dict:
    output_dir = output_dir_for(input_root, output_root, pcap)
    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        return {
            "status": "skipped",
            "pcap": str(pcap),
            "output_dir": str(output_dir),
            "split_pcaps": count_output_pcaps(output_dir, suffixes),
            "warning": None,
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    command = []
    if splitter_runtime:
        command.append(splitter_runtime)
    command.extend(
        [
            splitter,
            "-r",
            str(pcap),
            "-s",
            DEFAULT_SPLIT_MODE,
            "-p",
            str(DEFAULT_MAX_OPEN_FILES),
            "-o",
            str(output_dir),
        ]
    )
    if overwrite:
        command.append("-d")

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            text=True,
            timeout=timeout if timeout > 0 else None,
        )
    except subprocess.TimeoutExpired:
        return {
            "status": "failed",
            "pcap": str(pcap),
            "output_dir": str(output_dir),
            "split_pcaps": 0,
            "warning": f"SplitCap timeout after {timeout}s: {pcap}",
        }

    detail = (result.stdout + result.stderr).strip()
    split_count = parse_created_count(detail)
    if split_count is None:
        split_count = count_output_pcaps(output_dir, suffixes)

    if result.returncode != 0:
        warning = f"SplitCap failed for {pcap}"
        if detail:
            warning = f"{warning}: {detail.splitlines()[-1]}"
        return {
            "status": "failed",
            "pcap": str(pcap),
            "output_dir": str(output_dir),
            "split_pcaps": split_count,
            "warning": warning,
        }

    return {
        "status": "ok",
        "pcap": str(pcap),
        "output_dir": str(output_dir),
        "split_pcaps": split_count,
        "warning": None,
    }


def parse_tcp_stream_ids(output: str) -> list[int]:
    stream_ids: set[int] = set()
    for line in output.splitlines():
        for item in line.replace(",", " ").split():
            try:
                stream_ids.add(int(item))
            except ValueError:
                continue
    return sorted(stream_ids)


def split_one_with_tshark(
    tshark: str,
    input_root: Path,
    output_root: Path,
    pcap: Path,
    timeout: int,
    overwrite: bool,
    suffixes: set[str],
) -> dict:
    output_dir = output_dir_for(input_root, output_root, pcap)
    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        return {
            "status": "skipped",
            "pcap": str(pcap),
            "output_dir": str(output_dir),
            "split_pcaps": count_output_pcaps(output_dir, suffixes),
            "warning": None,
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    list_command = [
        tshark,
        "-n",
        "-r",
        str(pcap),
        "-Y",
        "tcp",
        "-T",
        "fields",
        "-e",
        "tcp.stream",
    ]
    try:
        listed = subprocess.run(
            list_command,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            text=True,
            timeout=timeout if timeout > 0 else None,
        )
    except subprocess.TimeoutExpired:
        return {
            "status": "failed",
            "pcap": str(pcap),
            "output_dir": str(output_dir),
            "split_pcaps": 0,
            "warning": f"tshark tcp.stream listing timeout after {timeout}s: {pcap}",
        }
    if listed.returncode != 0:
        detail = listed.stderr.strip().splitlines()
        suffix = f": {detail[-1]}" if detail else ""
        return {
            "status": "failed",
            "pcap": str(pcap),
            "output_dir": str(output_dir),
            "split_pcaps": 0,
            "warning": f"tshark failed to list tcp.stream for {pcap}{suffix}",
        }

    stream_ids = parse_tcp_stream_ids(listed.stdout)
    split_count = 0
    for stream_id in stream_ids:
        output_file = output_dir / f"{pcap.stem}_tcp_stream_{stream_id:06d}.pcap"
        command = [
            tshark,
            "-n",
            "-r",
            str(pcap),
            "-Y",
            f"tcp.stream == {stream_id}",
            "-F",
            "pcap",
            "-w",
            str(output_file),
        ]
        try:
            result = subprocess.run(
                command,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                text=True,
                timeout=timeout if timeout > 0 else None,
            )
        except subprocess.TimeoutExpired:
            return {
                "status": "failed",
                "pcap": str(pcap),
                "output_dir": str(output_dir),
                "split_pcaps": split_count,
                "warning": f"tshark tcp.stream split timeout after {timeout}s: {pcap} stream={stream_id}",
            }
        if result.returncode != 0:
            detail = result.stderr.strip().splitlines()
            suffix = f": {detail[-1]}" if detail else ""
            return {
                "status": "failed",
                "pcap": str(pcap),
                "output_dir": str(output_dir),
                "split_pcaps": split_count,
                "warning": f"tshark failed to split {pcap} stream={stream_id}{suffix}",
            }
        split_count += 1

    return {
        "status": "ok",
        "pcap": str(pcap),
        "output_dir": str(output_dir),
        "split_pcaps": split_count,
        "warning": None,
    }


def main() -> int:
    args = parse_args()
    input_root = Path(args.input_root).expanduser()
    output_root = Path(args.output_root).expanduser()
    suffixes = normalize_suffixes(DEFAULT_SUFFIXES)

    if not input_root.is_dir():
        print(f"error: input root does not exist: {input_root}", file=sys.stderr)
        return 2
    if args.workers < 0:
        print("error: --workers must be >= 0", file=sys.stderr)
        return 2
    timeout = 0

    try:
        backend, splitter, splitter_runtime, tshark = resolve_split_backend(args.tool, args.splitter, args.splitter_runtime)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    pcaps = discover_pcaps(input_root, suffixes)
    workers = choose_workers(args.workers, len(pcaps))

    mirrored_dirs = mirror_directories(input_root, output_root)

    print(f"found {len(pcaps)} pcap file(s) under {input_root}")
    print_parent_counts(input_root, pcaps)
    print(f"tool: {backend} ({'auto' if args.tool == 'auto' else 'requested'})")
    if backend == "splitcap":
        print(f"using splitter: {splitter}")
        if splitter_runtime:
            print(f"using splitter runtime: {splitter_runtime}")
    else:
        print(f"using tshark splitter fallback: {tshark}")
    print(f"split mode: {DEFAULT_SPLIT_MODE}")
    print(f"suffixes: {','.join(sorted(suffixes))}")
    print(f"workers: {workers} ({'auto' if args.workers == 0 else 'requested'})")
    print(f"output root: {output_root}")
    print("layout: output_root / relative_parent / source_pcap_stem / split_pcaps")
    print(f"mirrored {mirrored_dirs} directories")

    ok = 0
    skipped = 0
    failed = 0
    split_pcaps = 0
    warnings: list[str] = []
    started_at = time.monotonic()

    print_progress(0, len(pcaps), ok, skipped, failed, split_pcaps, started_at)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        if backend == "splitcap":
            futures = {
                executor.submit(
                    split_one,
                    splitter,
                    splitter_runtime,
                    input_root,
                    output_root,
                    pcap,
                    timeout,
                    args.overwrite,
                    suffixes,
                ): pcap
                for pcap in pcaps
            }
        else:
            futures = {
                executor.submit(
                    split_one_with_tshark,
                    tshark,
                    input_root,
                    output_root,
                    pcap,
                    timeout,
                    args.overwrite,
                    suffixes,
                ): pcap
                for pcap in pcaps
            }
        for done, future in enumerate(as_completed(futures), start=1):
            pcap = futures[future]
            try:
                result = future.result()
            except Exception as exc:  # noqa: BLE001 - keep splitting other files.
                result = {
                    "status": "failed",
                    "split_pcaps": 0,
                    "warning": f"failed to process {pcap}: {exc}",
                }

            status = result["status"]
            if status == "ok":
                ok += 1
            elif status == "skipped":
                skipped += 1
            else:
                failed += 1
            split_pcaps += int(result.get("split_pcaps", 0) or 0)
            if result.get("warning"):
                warnings.append(result["warning"])
            print_progress(done, len(pcaps), ok, skipped, failed, split_pcaps, started_at)

    print_progress(len(pcaps), len(pcaps), ok, skipped, failed, split_pcaps, started_at, final=True)

    if warnings:
        print(f"warnings: {len(warnings)} file(s) had issues", file=sys.stderr)
        for warning in warnings[:30]:
            print(f"warning: {warning}", file=sys.stderr)
        if len(warnings) > 30:
            print(f"warning: ... {len(warnings) - 30} more warning(s) omitted", file=sys.stderr)

    print(
        f"done: split {ok} source capture(s), skipped {skipped}, failed {failed}, "
        f"created/seen {split_pcaps} split pcap(s); output={output_root}"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
