#!/usr/bin/env bash
# launch.sh NAME ARGS...: on the training machine, start train_v5.py detached; log in logs/train-NAME.log, pid in logs/train-NAME.pid
set -eu; N=$1; shift; R=~/scratch/armor-v5; cd $R; export YOLO_CONFIG_DIR=$R/.ultralytics
PY=$R/venv/bin/python; [ "$(hostname)" = archlinux ] && PY=~/scratch/armor-sim-archlinux/venv-yolo26/bin/python
if pgrep -f "[t]rain/train_v5.py" >/dev/null; then echo "a training run is already active"; pgrep -af "[t]rain/train_v5.py" | head -1; exit 1; fi
if pgrep -x blender >/dev/null; then echo 'blender is rendering here; not starting'; exit 1; fi
# archlinux: efficiency cores only, 82 C instead of 101 C for 9% less speed
PIN=; [ "$(hostname)" = archlinux ] && PIN='taskset -c 12-19'
setsid nohup $PIN nice -n 5 $PY -u train/train_v5.py "$@" >> logs/train-$N.log 2>&1 < /dev/null &
echo $! > logs/train-$N.pid; echo "started $N pid $!"
