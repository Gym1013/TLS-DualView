#!/usr/bin/env bash
set -e

ENV_NAME="tls-dualview"
PYTHON_VERSION="3.10"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

conda create -y -n "${ENV_NAME}" "python=${PYTHON_VERSION}" pip

CONDA_BASE="$(conda info --base)"
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"

python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.11.0
python -m pip install -r "${REPO_ROOT}/requirements.txt"

python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"