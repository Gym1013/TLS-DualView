#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
set -euo pipefail

# Paths.
INPUT_ROOT="${INPUT_ROOT:-${REPO_ROOT}/data/raw/unsplit_dataset}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/data/raw/split_dataset}"

# Reproducibility.
SEED="${SEED:-42}"

python3 -m data_processing.split_labeled_dataset \
  --input-root "${INPUT_ROOT}" \
  --output-root "${OUTPUT_ROOT}" \
  --seed "${SEED}"
