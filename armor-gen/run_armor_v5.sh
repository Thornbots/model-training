#!/usr/bin/env bash
# armor v5 (2027 LED panels): build, render over several machines, publish training sets, gate.
#   run_armor_v5.sh {build|farm|publish N HOST...|gate TAG MODEL.onnx}
# ROOT holds build/, data/ (train and val), held/ (test and gate), farm/ and hosts.json.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
ROOT="${ARMOR_ROOT:-$HOME/scratch/armor-v5}"
PY="${ARMOR_PYTHON:-$ROOT/venv/bin/python}"
CONFIG="$HERE/config/armor_v5.toml"

case "${1:-}" in
  build)
    # Asset and tool paths are per machine (hosts.json), so placeholders do here.
    (cd "$HERE" && cargo build --release -q)
    ARMOR_SIM="${ARMOR_SIM:-/unset}" ARMOR_HDRI="${ARMOR_HDRI:-/hdri_v5}" BLENDER="${BLENDER:-blender}" \
      ARMOR_PYTHON="$PY" ARMOR_OUT="$ROOT/build" "$HERE/target/release/armor-gen" --config "$CONFIG" build
    echo "copy $ROOT/build and $HERE/{blender,scripts} (as gen/) to each machine's work folder"
    ;;
  farm) exec python3 -u "$HERE/scripts/render_farm.py" --root "$ROOT" --hosts "$ROOT/hosts.json" --push ${ARMOR_PUSH:-} ;;
  publish) n="$2"; shift 2; exec python3 "$HERE/scripts/publish_set.py" "$n" --root "$ROOT" --hosts "$ROOT/hosts.json" --to "$@" ;;
  gate)
    mkdir -p "$ROOT/eval"
    find "$ROOT/held/gate/images" -name '*.jpg' | sort > "$ROOT/eval/gate.txt"
    "$PY" "$HERE/scripts/eval_gate.py" --model "$3" --list "$ROOT/eval/gate.txt" --keypoints "$ROOT/build/keypoints.json" \
      --conf 0.20 0.25 --out "$ROOT/eval/$2_gate.json"
    ;;
  *) echo "usage: $0 {build|farm|publish N HOST...|gate TAG MODEL.onnx}" >&2; exit 2 ;;
esac
