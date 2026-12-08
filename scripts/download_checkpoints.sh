#!/usr/bin/env bash
set -euo pipefail

# Download open-source Qwen-VL checkpoints for VideoSymbolic.
# Usage:
#   bash scripts/download_checkpoints.sh [CHECKPOINTS_ROOT] [core|all|MODEL_NAME...]
# Examples:
#   bash scripts/download_checkpoints.sh ./checkpoints core
#   bash scripts/download_checkpoints.sh /data/Checkpoints Qwen2.5-VL-7B-Instruct Qwen3-VL-2B-Instruct
#   HF_ENDPOINT=https://hf-mirror.com bash scripts/download_checkpoints.sh ./checkpoints core

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CKPT_ROOT="${1:-${REPO_ROOT}/checkpoints}"
shift || true

CORE_MODELS=(
  "Qwen2.5-VL-7B-Instruct"
  "Qwen3-VL-2B-Instruct"
  "Qwen3-VL-8B-Instruct"
  "Qwen3-VL-32B-Instruct"
)

ALL_MODELS=(
  "${CORE_MODELS[@]}"
  "Qwen3-VL-2B-Thinking"
  "Qwen3-VL-8B-Thinking"
  "Qwen3-VL-32B-Thinking"
  "Qwen2-VL-7B-Instruct"
  "Qwen3-VL-4B-Instruct"
  "Qwen3.5-4B"
  "Qwen3.5-9B"
)

if [[ $# -eq 0 ]] || [[ "$1" == "core" ]]; then
  TARGETS=("${CORE_MODELS[@]}")
elif [[ "$1" == "all" ]]; then
  TARGETS=("${ALL_MODELS[@]}")
else
  TARGETS=("$@")
fi

mkdir -p "${CKPT_ROOT}"
echo "Checkpoints root: ${CKPT_ROOT}"
echo "Models to download: ${TARGETS[*]}"

for MODEL in "${TARGETS[@]}"; do
  REPO_ID="Qwen/${MODEL}"
  DEST="${CKPT_ROOT}/${MODEL}"
  echo ">>> Downloading ${REPO_ID} -> ${DEST}"
  if command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download "${REPO_ID}" --local-dir "${DEST}"
  else
    python3 -c "
from huggingface_hub import snapshot_download
snapshot_download(repo_id='${REPO_ID}', local_dir='${DEST}')
"
  fi
done

echo "All requested checkpoints downloaded into ${CKPT_ROOT}."
