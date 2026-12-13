#!/usr/bin/env bash
# Run locally in the normal Mac Terminal so the Apple GPU is exposed.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p outputs/full_baseline
export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTHONUNBUFFERED=1
.venv/bin/python scripts/train_full_baseline.py \
    --device "${DEVICE:-mps}" --epochs "${EPOCHS:-50}" \
    --batch "${BATCH:-8}" --imgsz "${IMGSZ:-640}" --workers "${WORKERS:-2}" \
    "$@" 2>&1 | tee -a outputs/full_baseline/train.log
