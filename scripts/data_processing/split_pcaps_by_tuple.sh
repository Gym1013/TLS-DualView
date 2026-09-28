#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
set -euo pipefail

# Paths.
INPUT_ROOT="${INPUT_ROOT:-${REPO_ROOT}/outputs/repro/data_processing/tcp_only}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/outputs/repro/data_processing/tuple_split}"

# Runtime resources.
WORKERS="${WORKERS:-8}"

# Splitting tool: auto, splitcap, or tshark.
TOOL="${TOOL:-auto}"

# SplitCap path settings. Leave empty for auto-detection.
SPLITTER="${SPLITTER:-}"
SPLITTER_RUNTIME="${SPLITTER_RUNTIME:-}"

python3 -m data_processing.split_pcaps_by_tuple \
  --input-root "${INPUT_ROOT}" \
  --output-root "${OUTPUT_ROOT}" \
  --workers "${WORKERS}" \
  --tool "${TOOL}" \
  --splitter "${SPLITTER}" \
  --splitter-runtime "${SPLITTER_RUNTIME}"
