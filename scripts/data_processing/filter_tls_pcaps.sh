#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
set -euo pipefail

# Paths.
INPUT_ROOT="${INPUT_ROOT:-${REPO_ROOT}/outputs/repro/data_processing/tuple_split}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/outputs/repro/data_processing/tls_only}"

# Runtime resources.
WORKERS="${WORKERS:-8}"

python3 -m data_processing.filter_tls_pcaps \
  --input-root "${INPUT_ROOT}" \
  --output-root "${OUTPUT_ROOT}" \
  --workers "${WORKERS}"
