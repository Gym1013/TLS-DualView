#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
set -euo pipefail

# Paths.
DATASET_DIR="${DATASET_DIR:-${REPO_ROOT}/data/processed/dataset_npz/my_dataset}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/outputs/post_training/my_dataset_main_gate}"
PRETRAINED="${PRETRAINED-}"

# Experiment/input mode.
#   main_gate   record + byte features with gated fusion
#   record_only record branch only
#   byte_only   byte/handshake branch only
EXPERIMENT="${EXPERIMENT:-main_gate}"

# Runtime resources.
NPROC_PER_NODE="${NPROC_PER_NODE:-2}"
MASTER_PORT="${MASTER_PORT:-29533}"
DEVICE="${DEVICE:-cuda}"
NUM_WORKERS="${NUM_WORKERS:-0}"

# Training hyperparameters.
BATCH_SIZE_PER_GPU="${BATCH_SIZE_PER_GPU:-128}"
EPOCHS="${EPOCHS:-10}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
ENCODER_LEARNING_RATE="${ENCODER_LEARNING_RATE:-2e-5}"
MAX_RECORDS="${MAX_RECORDS:-127}"

# Record branch feature choice.
#   both           use TLS record length and direction
#   length-only    ablation: record length only
#   direction-only ablation: direction only
RECORD_FEATURE_MODE="${RECORD_FEATURE_MODE:-both}"

python3 -m post_training.run_experiment \
  --experiment "${EXPERIMENT}" \
  --dataset-dir "${DATASET_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  --pretrained "${PRETRAINED}" \
  --nproc-per-node "${NPROC_PER_NODE}" \
  --master-port "${MASTER_PORT}" \
  --batch-size "${BATCH_SIZE_PER_GPU}" \
  --epochs "${EPOCHS}" \
  --learning-rate "${LEARNING_RATE}" \
  --encoder-learning-rate "${ENCODER_LEARNING_RATE}" \
  --max-records "${MAX_RECORDS}" \
  --record-feature-mode "${RECORD_FEATURE_MODE}" \
  --device "${DEVICE}" \
  --num-workers "${NUM_WORKERS}"


