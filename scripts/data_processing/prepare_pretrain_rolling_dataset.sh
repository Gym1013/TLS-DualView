#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
set -euo pipefail

# Paths.
INPUT="${INPUT:-${REPO_ROOT}/data/raw/time_sharded_pcaps}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/outputs/repro/data_processing/rolling_tls_records}"

# Output file name.
NPY_NAME="${NPY_NAME:-tls_record_dataset.npy}"

python3 -m data_processing.build_rolling_flow_dataset \
  --input "${INPUT}" \
  --output-dir "${OUTPUT_DIR}" \
  --npy-name "${NPY_NAME}"
