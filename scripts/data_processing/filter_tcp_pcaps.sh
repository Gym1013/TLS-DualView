#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
set -euo pipefail

# Paths.
INPUT_ROOT="${INPUT_ROOT:-${REPO_ROOT}/data/pcap_sample}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/outputs/repro/data_processing/tcp_only}"

# Runtime resources.
WORKERS="${WORKERS:-8}"

# Filtering tool: auto, tcpdump, or tshark.
TOOL="${TOOL:-auto}"

python3 -m data_processing.filter_tcp_pcaps \
  --input-root "${INPUT_ROOT}" \
  --output-root "${OUTPUT_ROOT}" \
  --workers "${WORKERS}" \
  --tool "${TOOL}"
