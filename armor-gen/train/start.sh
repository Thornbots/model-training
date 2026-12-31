#!/usr/bin/env bash
# start.sh HOST NAME ARGS...: on the mini. Passes the lead's approval on to HOST, then launches there.
set -eu; H=$1; shift; R=~/ros2_ws/scratch/armor-v5
[ -f $R/review/APPROVED.json ] || { echo "no review/APPROVED.json: not starting"; exit 1; }
rsync -a $R/train/*.py $R/train/*.sh "${H}:scratch/armor-v5/train/"
ssh "$H" 'mkdir -p ~/scratch/armor-v5/data; ls ~/scratch/armor-v5/data/READY-*.json >/dev/null'
scp -q $R/review/APPROVED.json "${H}:scratch/armor-v5/data/APPROVED.json"
ssh "$H" "bash ~/scratch/armor-v5/train/launch.sh $(printf '%q ' "$@")"
