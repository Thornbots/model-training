#!/bin/bash
# install.sh CHIP: runs on the computer with the card, started by setup.sh. Writes only to this folder; safe to run again.
set -euo pipefail
cd "$(dirname "$0")"; chip=$1; MIN_GB=${MIN_GB:-80}
free=$(df --output=avail -BG . | tail -1 | tr -dc 0-9); [ "$free" -ge "$MIN_GB" ] || { echo "only $free GB free, need $MIN_GB"; exit 1; }
export UV_CACHE_DIR=$PWD/cache/uv UV_PYTHON_INSTALL_DIR=$PWD/tools/python
mkdir -p tools wheels; files=()
while read -r sum for url; do
  [ "$for" = all ] || [ "$for" = "$chip" ] || continue
  f=wheels/$(basename "$url" | sed 's/%2B/+/g')
  [ -s "$f" ] || { curl -fsSL --retry 5 --limit-rate "${RATE:-9M}" -o "$f.part" "$url"; mv "$f.part" "$f"; }
  echo "$sum  $f" | sha256sum -c --quiet || { echo "wrong checksum: $f"; exit 1; }
  case $f in *.whl) files+=("$f");; *) tar xzf "$f" -C tools --strip-components=1;; esac
done < wheels.txt
[ -d env ] || tools/uv venv -q -p 3.12 --seed env
env/bin/python -m pip install -q --no-deps --no-index --disable-pip-version-check "${files[@]}"  # uv refuses rocm_sdk_core
VIRTUAL_ENV=$PWD/env tools/uv pip install -q --no-deps -r requirements.txt
echo "$chip" > chip
HIP_VISIBLE_DEVICES= ./run.sh -c 'import torch, torchvision, ultralytics, cv2; print("READY", torch.__version__, torchvision.__version__, ultralytics.__version__)'
