#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
set -euo pipefail

DATA="${DATA:-${REPO_ROOT}/data/processed/rolling_tls_records/CSTNET-TLS1.3/tls_record_dataset.npy}"
OUTPUT="${OUTPUT:-${REPO_ROOT}/outputs/pre_training/CSTNET-TLS1.3}"
NPROC_PER_NODE="${NPROC_PER_NODE:-2}"
MASTER_PORT="${MASTER_PORT:-29531}"
BATCH_SIZE_PER_GPU="${BATCH_SIZE_PER_GPU:-128}"
EPOCHS="${EPOCHS:-3}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
DEVICE="${DEVICE:-cuda}"
NUM_WORKERS="${NUM_WORKERS:-0}"

torchrun \
  --nproc_per_node "${NPROC_PER_NODE}" \
  --master_port "${MASTER_PORT}" \
  -m pre_training.train \
  --data-path "${DATA}" \
  --output-dir "${OUTPUT}" \
  --batch-size "${BATCH_SIZE_PER_GPU}" \
  --epochs "${EPOCHS}" \
  --learning-rate "${LEARNING_RATE}" \
  --device "${DEVICE}" \
  --num-workers "${NUM_WORKERS}"
