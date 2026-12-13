#!/usr/bin/env bash
# Local-only: downloads public Python packages/weights; does not upload dataset.
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_CACHE_DIR="$PWD/outputs/local_smoke/uv-cache"
mkdir -p weights outputs/local_smoke
if [[ ! -x .venv/bin/python ]]; then
    uv venv --python 3.12 .venv
fi
if ! .venv/bin/python -c 'from importlib.metadata import version; [version(p) for p in ("torch", "torchvision", "ultralytics", "pycocotools")]' >/dev/null 2>&1; then
    uv pip install --python .venv/bin/python -r requirements-smoke.txt
fi
uv pip freeze --python .venv/bin/python > outputs/local_smoke/installed-requirements.txt
if [[ ! -s weights/yolo11n.pt ]]; then
    curl --fail --location --retry 2 --connect-timeout 15 \
        https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt \
        --output weights/yolo11n.pt.part
    mv weights/yolo11n.pt.part weights/yolo11n.pt
fi
if [[ -z "${DEVICE:-}" ]]; then
    DEVICE="$(.venv/bin/python -c 'import torch; print("mps" if torch.backends.mps.is_available() else "cpu")')"
fi
echo "Training and evaluating on ${DEVICE}"
.venv/bin/python scripts/smoke_train.py --device "${DEVICE}" --model weights/yolo11n.pt \
    --epochs "${EPOCHS:-5}" --batch "${BATCH:-4}" --imgsz "${IMGSZ:-640}"
.venv/bin/python scripts/evaluate_smoke.py --device "${DEVICE}" \
    --batch "${BATCH:-4}" --imgsz "${IMGSZ:-640}"
