#!/usr/bin/env bash
set -euo pipefail

# Download and restore datasets from HuggingFace Dataset: BMReturn/VideoSymbolic
# Usage:
#   bash scripts/setup_data.sh [DATA_DIR]
#   HF_ENDPOINT=https://hf-mirror.com bash scripts/setup_data.sh ./data

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DATA_DIR="${1:-${REPO_ROOT}/data}"

REPO_ID="BMReturn/VideoSymbolic"
EXPECTED_SHA256="ecb8542085650fc2dc9b5c8aa983d22387f8d7a27bf86920c607d89be7f535c4"

echo "[1/3] Downloading dataset '${REPO_ID}' into '${DATA_DIR}'..."
mkdir -p "${DATA_DIR}"

if command -v huggingface-cli >/dev/null 2>&1; then
  huggingface-cli download "${REPO_ID}" \
    --repo-type dataset \
    --local-dir "${DATA_DIR}"
else
  python3 -c "
from huggingface_hub import snapshot_download
snapshot_download(repo_id='${REPO_ID}', repo_type='dataset', local_dir='${DATA_DIR}')
"
fi

TAR_PATH="${DATA_DIR}/NarrativeTrack/videos.tar"
if [[ ! -f "${TAR_PATH}" ]]; then
  echo "ERROR: Expected archive not found at ${TAR_PATH}" >&2
  exit 1
fi

echo "[2/3] Verifying SHA-256 of NarrativeTrack/videos.tar..."
ACTUAL_SHA256="$(sha256sum "${TAR_PATH}" | awk '{print $1}')"
if [[ "${ACTUAL_SHA256}" != "${EXPECTED_SHA256}" ]]; then
  echo "ERROR: SHA-256 mismatch!" >&2
  echo "  Expected: ${EXPECTED_SHA256}" >&2
  echo "  Actual:   ${ACTUAL_SHA256}" >&2
  exit 1
fi
echo "SHA-256 verified OK."

echo "[3/3] Extracting NarrativeTrack videos..."
tar -xf "${TAR_PATH}" -C "${DATA_DIR}/NarrativeTrack/"

MP4_COUNT="$(find "${DATA_DIR}/NarrativeTrack/videos" -type f -name '*.mp4' | wc -l)"
echo "Done! Extracted ${MP4_COUNT} NarrativeTrack videos into ${DATA_DIR}/NarrativeTrack/videos"
