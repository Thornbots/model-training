#!/usr/bin/env bash
# watch.sh NAME EPOCH MAXMIN SEEN_READY: on the training machine; prints one line and exits at the first event worth a look
N=$1 E=$2 M=$3 S=$4; R=$(cd "$(dirname "$0")/.." && pwd); L=$R/logs/train-$N.log; P=$(cat $R/logs/train-$N.pid); T0=$(date +%s)
HOT=0; CT=
for h in /sys/class/hwmon/hwmon*; do case $(cat $h/name) in coretemp|k10temp) for l in $h/temp*_label; do case "$(cat $l)" in 'Package id 0'|Tctl) CT=${l%_label}_input;; esac; done;; esac; done
ev() { echo "EVENT $N: $*"; exit 0; }
while :; do
  n=$(wc -l < $R/runs/$N/report.jsonl 2>/dev/null || echo 0)
  kill -0 $P 2>/dev/null || { grep -aq "^DONE" $L && ev "finished, $n reports"; ev "CRASHED: $(tail -c 600 $L | tr '\r\n' '  ')"; }
  tail -c 3000 $L | tr '\r' '\n' | tail -2 | grep -aqwi nan && ev "NaN in the loss"
  tail -c 20000 $L | grep -aqi "out of memory\|Reducing to batch" && ev "out of memory"
  [ $(( $(date +%s) - $(stat -c %Y $L) )) -gt 300 ] && ev "log stalled 5 min"
  t=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader); t=${t%%.*}; [ "${t:-0}" -ge 88 ] && ev "GPU at $t C"
  [ $(( $(cat $CT) / 1000 )) -gt 100 ] && HOT=$((HOT+1)) || HOT=0; [ $HOT -ge 16 ] && ev "CPU over 100 C for 4 min"
  pgrep -x blender >/dev/null && ev "blender is running beside training"
  [ "$(df --output=avail -BG ~ | tail -1 | tr -dc 0-9)" -lt 15 ] && ev "disk under 15 GB"
  [ "$(awk '/MemAvailable/{print int($2/1e6)}' /proc/meminfo)" -lt 3 ] && ev "RAM under 3 GB free"
  r=$(ls $R/data/READY-*.json 2>/dev/null | wc -l); [ "$r" -gt "$S" ] && ev "new data set, $r published"
  [ "$n" -ge "$E" ] && ev "epoch $n done"
  [ $(( $(date +%s) - T0 )) -gt $(( M * 60 )) ] && ev "time to look, epoch $n"
  sleep 15
done
