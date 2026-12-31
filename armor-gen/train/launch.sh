#!/usr/bin/env bash
# launch.sh NAME ARGS...: on the training machine, start train_v5.py detached; log in logs/train-NAME.log, pid in logs/train-NAME.pid
# Optional: ARMOR_PYTHON, the Python to use; ARMOR_CPUS, cores to pin to, such as 12-19 (fewer or slower cores run cooler)
set -eu; N=$1; shift; R=$(cd "$(dirname "$0")/.." && pwd); cd "$R"; mkdir -p logs; export YOLO_CONFIG_DIR=$R/.ultralytics
PY=${ARMOR_PYTHON:-$R/venv/bin/python}
if pgrep -f "[t]rain/train_v5.py" >/dev/null; then echo "a training run is already active"; pgrep -af "[t]rain/train_v5.py" | head -1; exit 1; fi
if pgrep -x blender >/dev/null; then echo 'blender is rendering here; not starting'; exit 1; fi
PIN=${ARMOR_CPUS:+taskset -c $ARMOR_CPUS}
setsid nohup $PIN nice -n 5 "$PY" -u train/train_v5.py "$@" >> logs/train-"$N".log 2>&1 < /dev/null &
echo $! > logs/train-"$N".pid; echo "started $N pid $!"
