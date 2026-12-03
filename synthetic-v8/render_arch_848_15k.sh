#!/usr/bin/env bash
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
BASE=${ARMOR_SIM_ROOT:-/home/blaise/scratch/armor-sim-archlinux}
PY=$BASE/venv-yolo26/bin/python
BLENDER=${BLENDER:-$(command -v blender)}
HDRI=$BASE/armor-synthetic-assets/hdri_v5/train_all
ASSETS=$BASE/.local-armor
SIM=$BASE/sim

echo "=== Render v8_848_std (3,000 imgs, 848x480, seed=1001) $(date) ==="
$PY -u "$HERE/render_split_v8.py" \
  --output $BASE/v8_848_std --count 3000 --seed 1001 \
  --hdri $HDRI --assets $ASSETS --sim $SIM \
  --faces sticker --views-per-scene 4 --samples 6 \
  --width 848 --height 480 \
  --chunk-size 252 --workers 4 --threads-per-worker 5 --device OPTIX --apply-noise \
  --blender $BLENDER --python $PY

echo "=== Render v8_848_bright (3,000 imgs, 848x480, seed=1002) $(date) ==="
$PY -u "$HERE/render_split_v8.py" \
  --output $BASE/v8_848_bright --count 3000 --seed 1002 \
  --hdri $HDRI --assets $ASSETS --sim $SIM \
  --faces sticker --bright --views-per-scene 4 --samples 6 \
  --width 848 --height 480 \
  --chunk-size 252 --workers 4 --threads-per-worker 5 --device OPTIX --apply-noise \
  --blender $BLENDER --python $PY

echo "=== Render v8_848_hard (3,000 imgs, 848x480, seed=1004) $(date) ==="
$PY -u "$HERE/render_split_v8.py" \
  --output $BASE/v8_848_hard --count 3000 --seed 1004 \
  --hdri $HDRI --assets $ASSETS --sim $SIM \
  --faces sticker --hard --views-per-scene 4 --samples 6 \
  --width 848 --height 480 \
  --chunk-size 252 --workers 4 --threads-per-worker 5 --device OPTIX --apply-noise \
  --blender $BLENDER --python $PY

echo "=== Render v8_848_bright_hard (3,000 imgs, 848x480, seed=1005) $(date) ==="
$PY -u "$HERE/render_split_v8.py" \
  --output $BASE/v8_848_bright_hard --count 3000 --seed 1005 \
  --hdri $HDRI --assets $ASSETS --sim $SIM \
  --faces sticker --bright --hard --views-per-scene 4 --samples 6 \
  --width 848 --height 480 \
  --chunk-size 252 --workers 4 --threads-per-worker 5 --device OPTIX --apply-noise \
  --blender $BLENDER --python $PY

echo "=== Render v8_848_neg (1,500 imgs, 848x480, seed=1003) $(date) ==="
$PY -u "$HERE/render_split_v8.py" \
  --output $BASE/v8_848_neg --count 1500 --seed 1003 \
  --hdri $HDRI --assets $ASSETS --sim $SIM \
  --faces sticker --off-panels --views-per-scene 4 --samples 6 \
  --width 848 --height 480 \
  --chunk-size 252 --workers 4 --threads-per-worker 5 --device OPTIX --apply-noise \
  --blender $BLENDER --python $PY

echo "=== Render v8_848_val (1,500 imgs, 848x480, seed=1099) $(date) ==="
$PY -u "$HERE/render_split_v8.py" \
  --output $BASE/v8_848_val --count 1500 --seed 1099 \
  --hdri $HDRI --assets $ASSETS --sim $SIM \
  --faces sticker --heldout --views-per-scene 4 --samples 6 \
  --width 848 --height 480 \
  --chunk-size 252 --workers 4 --threads-per-worker 5 --device OPTIX --apply-noise \
  --blender $BLENDER --python $PY

echo "=== ARCHLINUX 15,000 (848x480) SPLITS RENDERED $(date) ==="
