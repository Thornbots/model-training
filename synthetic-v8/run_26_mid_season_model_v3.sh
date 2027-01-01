#!/usr/bin/env bash
set -euo pipefail
BASE=${ARMOR_SIM_ROOT:-/home/blaise/scratch/armor-sim-archlinux}
V8=$(cd "$(dirname "$0")" && pwd)
DATA=$BASE/v8_data
PY=$BASE/venv-yolo26/bin/python
RUN_DIR=$BASE/runs/26-mid-season-model-v3

echo "=== START 26-mid-season-model-v3 (848x480 15k) $(date) ==="
NVIDIA_SMI_FORCE=1 nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader || true

$PY -u $V8/train_v9.py \
  --weights $BASE/runs/26-mid-season-model-v2/weights/best.pt \
  --data $DATA/848_15k.yaml \
  --project $BASE/runs \
  --name 26-mid-season-model-v3 \
  --trainer v9_highrec \
  --epochs 30 --batch 8 --imgsz 832 --workers 16 --main-threads 8 --device 0 --cache false \
  --optimizer AdamW --lr0 0.0008 --lrf 0.01 --warmup-epochs 1.0 \
  --mosaic 0.75 --close-mosaic 8 --fliplr 0.0 --erasing 0.08 --scale 0.85 --degrees 10.0 \
  --cls 0.50 --box 7.5 --pose 12.0 --save-period 2 --patience 30 --agnostic-nms \
  --auto-augment none --realsense-albu

if [ -f "$RUN_DIR/weights/best.pt" ]; then
  $PY $V8/train_v9.py --data dummy --name dummy --export-only "$RUN_DIR/weights/best.pt" --imgsz 832 --agnostic-nms || true
fi
echo "=== DONE 26-mid-season-model-v3 (848x480 15k) $(date) ==="
