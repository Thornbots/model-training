#!/usr/bin/env bash
# 26-mid-season-model-v4 on the Mac mini: render, split, train, export, evaluate.
#   run_26_mid_season_model_v4.sh {render|splits|train|export|eval|all}
# Override any path below from the environment.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
ROOT="${ARMOR_ROOT:-/Users/blaise/ros2_ws/scratch/armor-gen}"
export ARMOR_ASSETS="${ARMOR_ASSETS:-/Users/blaise/ros2_ws/scratch/cv-aiming-synthetic/armor_module}"
export ARMOR_SIM="${ARMOR_SIM:-/Users/blaise/ros2_ws/src/sim}"
export ARMOR_HDRI="${ARMOR_HDRI:-/Users/blaise/ros2_ws/scratch/armor-synthetic-assets/hdri_v5}"
export BLENDER="${BLENDER:-/Users/blaise/ros2_ws/scratch/cv-aiming-synthetic/model-training/.local-Blender.app/Contents/MacOS/Blender}"
export ARMOR_PYTHON="${ARMOR_PYTHON:-$ROOT/venv/bin/python}"
export ARMOR_OUT="${ARMOR_OUT:-$ROOT/data}"
JOBS="${ARMOR_JOBS:-/Users/blaise/ros2_ws/scratch/armor-jobs}"
V3="$JOBS/26-mid-season-model-v3/best.pt"
RUNS="$ROOT/runs"
NAME=26-mid-season-model-v4
EPOCHS="${EPOCHS:-40}"
PY="$ARMOR_PYTHON"

stage_render() {
  (cd "$HERE" && cargo build --release -q)
  "$HERE/target/release/armor-gen" --config "$HERE/config/armor-v4-stickers.toml" render
}

stage_splits() {
  "$PY" "$HERE/scripts/build_splits.py" --data "$ARMOR_OUT"
}

stage_train() {
  "$PY" -u "$HERE/scripts/train_v4.py" \
    --weights "$V3" --data "$ARMOR_OUT/splits/v4.yaml" --project "$RUNS" --name "$NAME" \
    --epochs "$EPOCHS" --patience 10 --batch 16 --imgsz 960 --workers 6 --device mps \
    --optimizer AdamW --lr0 0.0008 --lrf 0.01 --warmup-epochs 1.0 \
    --mosaic 0.75 --close-mosaic 8 --fliplr 0.0 --erasing 0.08 --scale 0.6 \
    --degrees 5.0 --shear 2.0 --perspective 0.0004 --vstretch-p 0.15 --vstretch-min 0.70 \
    --cls 0.50 --box 7.5 --pose 12.0 --save-period 5
}

stage_export() {
  "$PY" "$HERE/scripts/train_v4.py" --export-only "$RUNS/$NAME/weights/best.pt" --export-shapes 544x960 960x960
}

stage_eval() {
  local out="$RUNS/$NAME/eval"
  mkdir -p "$out"
  for m in "v2:$JOBS/26-mid-season-model-v2/best.onnx" "v3:$JOBS/26-mid-season-model-v3/best.onnx" \
           "v4_544x960:$RUNS/$NAME/weights/best_544x960.onnx" "v4_960:$RUNS/$NAME/weights/best_960x960.onnx"; do
    local tag="${m%%:*}" model="${m#*:}"
    [ -f "$model" ] || { echo "skip $tag: $model missing"; continue; }
    for split in gate test val; do
      "$PY" "$HERE/scripts/eval_gate.py" --model "$model" --list "$ARMOR_OUT/splits/$split.txt" \
        --conf 0.20 0.25 --out "$out/${tag}_${split}.json"
    done
    if [ "$tag" = v4_960 ]; then
      "$PY" "$HERE/scripts/gate_summary.py" --model v4 --eval "$out/${tag}_gate.json" \
        --conf 0.25 --out "$ROOT/eval/v4.json"
    fi
    for conf in 0.25 0.20; do
      "$PY" "$HERE/scripts/eval_real_val.py" --model "$model" --conf "$conf" \
        --list "$JOBS/val_real_26_midseason.txt" --out "$out/${tag}_real_c${conf}.json"
    done
  done
}

case "${1:-all}" in
  render) stage_render ;;
  splits) stage_splits ;;
  train) stage_train ;;
  export) stage_export ;;
  eval) stage_eval ;;
  all) stage_render; stage_splits; stage_train; stage_export; stage_eval ;;
  *) echo "usage: $0 {render|splits|train|export|eval|all}" >&2; exit 2 ;;
esac
