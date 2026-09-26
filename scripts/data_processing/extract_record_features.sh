#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
set -euo pipefail

# Paths.
INPUT_ROOT="${INPUT_ROOT:-${REPO_ROOT}/outputs/repro/data_processing/tls_only}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/outputs/repro/data_processing/supervised_npz}"

# Runtime resources.
WORKERS="${WORKERS:-8}"

# Feature settings.
MAX_RECORDS="${MAX_RECORDS:-127}"

# SNI/TCP timestamp masking.
#   0  keep SNI host_name and TCP timestamp option values
#   1  mask SNI host_name and TCP timestamp option values; noSNI-TS setting
REMOVE_SNI_TS=0

python3 -m data_processing.extract_record_features \
  --input-root "${INPUT_ROOT}" \
  --output-dir "${OUTPUT_DIR}" \
  --workers "${WORKERS}" \
  --max-records "${MAX_RECORDS}" \
  --remove-sni-ts "${REMOVE_SNI_TS}"