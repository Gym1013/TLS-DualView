#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
set -euo pipefail

# Paths.
RESULT_DIR="${RESULT_DIR:-${REPO_ROOT}/outputs/post_training/my_dataset_main_gate}"
OUTPUT="${OUTPUT:-${RESULT_DIR}/test_eval_metrics.json}"

# Runtime resources.
DEVICE="${DEVICE:-cuda}"
NUM_WORKERS="${NUM_WORKERS:-0}"

python3 -m post_training.test "${RESULT_DIR}" \
  --output "${OUTPUT}" \
  --num-workers "${NUM_WORKERS}" \
  --device "${DEVICE}"
