#!/usr/bin/env bash
# start.sh HOST NAME ARGS...: on the controlling machine. Passes review/APPROVED.json on to HOST, then launches there.
# Optional: ARMOR_ROOT, the work folder here (default: the folder above this script); ARMOR_REMOTE_ROOT, the one on HOST,
# relative to its home folder
set -eu; H=$1; shift; HERE=$(cd "$(dirname "$0")" && pwd); R=${ARMOR_ROOT:-$(dirname "$HERE")}; W=${ARMOR_REMOTE_ROOT:-armor-v5}
[ -f "$R/review/APPROVED.json" ] || { echo "no review/APPROVED.json: not starting"; exit 1; }
ssh "$H" "mkdir -p $W/data $W/train; ls $W/data/READY-*.json >/dev/null"
rsync -a "$HERE"/*.py "$HERE"/*.sh "${H}:$W/train/"
scp -q "$R/review/APPROVED.json" "${H}:$W/data/APPROVED.json"
ssh "$H" "bash $W/train/launch.sh $(printf '%q ' "$@")"
