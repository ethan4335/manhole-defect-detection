#!/usr/bin/env bash
# Run on the rented Linux GPU server; no Mac paths or virtual environment required.
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python}"
MODEL="${MODEL:-yolo11s}"
DEVICE="${DEVICE:-0}"
IMGSZ="${IMGSZ:-640}"
BATCH="${BATCH:-8}"
EPOCHS="${EPOCHS:-50}"
WORKERS="${WORKERS:-4}"
RUN_NAME="${RUN_NAME:-${MODEL}_${IMGSZ}_b${BATCH}_e${EPOCHS}}"
case "$MODEL" in yolo11n|yolo11s|yolo11m|yolo11l|yolo11x) ;; *) echo "Unsupported MODEL=$MODEL"; exit 2;; esac
export PYTHONUNBUFFERED=1
export WANDB_MODE=disabled
mkdir -p "outputs/full_baseline/$RUN_NAME" weights
"$PYTHON" - <<'PY'
import torch
import ultralytics, pycocotools
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available. Select a CUDA-enabled PyTorch image.")
print("CUDA GPUs:", [(i,torch.cuda.get_device_name(i),round(torch.cuda.get_device_properties(i).total_memory/2**30,1)) for i in range(torch.cuda.device_count())])
print("PyTorch:",torch.__version__,"CUDA:",torch.version.cuda,"Ultralytics:",ultralytics.__version__)
PY
if [[ ! -s "weights/$MODEL.pt" ]]; then
    curl --fail --location --retry 2 \
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/$MODEL.pt" \
        -o "weights/$MODEL.pt.part"
    mv "weights/$MODEL.pt.part" "weights/$MODEL.pt"
fi
"$PYTHON" scripts/train_full_baseline.py \
    --device "$DEVICE" --model "weights/$MODEL.pt" \
    --epochs "$EPOCHS" --batch "$BATCH" --imgsz "$IMGSZ" --workers "$WORKERS" \
    --run-name "$RUN_NAME" "$@" 2>&1 | tee -a "outputs/full_baseline/$RUN_NAME/train.log"
