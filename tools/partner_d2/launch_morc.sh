#!/usr/bin/env bash
# Launch the 4-seed M_orc runs (detached, resumable, each under the GPU slot lock), queueing seeds until a card passes the gate.
#   setsid nohup tools/partner_d2/launch_morc.sh > /bhallukah/dd25007/phaseD2/logs/launch_morc.log 2>&1 &
# A card passes if: >= 16 GiB free, no live slot lock (BECA_LOCK_DIR), and no beca-al process (cwd containing "beca-al") on it.
set -u
cd /storage/dd25007/AAS-ideas
export BECA_LOCK_DIR=/bhallukah/dd25007/gpu_locks
OUTR=/bhallukah/dd25007/phaseD2/runs/M_orc
declare -A CAP=([0]=67358 [1]=68413 [2]=66129 [3]=67358)      # C0 same-seed totals (Phase A A4c)
beca_gpus() {   # indices of GPUs that host a process whose cwd contains beca-al
  nvidia-smi --query-gpu=index,gpu_bus_id --format=csv,noheader | tr -d ' ' > /tmp/busmap.$$
  for l in $(nvidia-smi --query-compute-apps=gpu_bus_id,pid --format=csv,noheader | tr -d ' '); do
    bus=${l%,*}; pid=${l#*,}
    case "$(readlink /proc/$pid/cwd 2>/dev/null)" in *beca-al*) grep ",$bus\$" /tmp/busmap.$$ | cut -d, -f1;; esac
  done | sort -u
  rm -f /tmp/busmap.$$
}
pick_gpu() {
  local busy beca g free
  busy=$(python3 scripts/gpu_locks.py busy); beca=$(beca_gpus)
  for g in 0 1 2 3 4 5 6 7; do
    echo " $busy " | grep -q " $g " && continue
    echo "$beca" | grep -qx "$g" && continue
    free=$(nvidia-smi --id=$g --query-gpu=memory.free --format=csv,noheader,nounits)
    [ "$free" -ge 16384 ] && { echo $g; return; }
  done
}
for s in 0 1 2 3; do
  [ -f $OUTR/s$s/wrapper.log ] && { echo "seed $s already launched"; continue; }
  while true; do
    g=$(pick_gpu)
    if [ -n "$g" ]; then
      mkdir -p $OUTR/s$s
      echo "$(date -Iseconds) seed $s -> GPU $g"
      setsid nohup scripts/run_resumable.sh $g $OUTR/s$s -d wildlife --subset combined -s ConSam --seed 1 --split-seed 0 --canonical-pairs \
        --data-dir /storage/dd25007/AAS-ideas/dataroot -j 6 --deterministic --train-seed $s --fast-rerank \
        --merge-queries oracle20 --merge-q-per-cycle 1250 --merge-cycles 1,2,3,4 --consam-cycle0-cut 5000 --human-pair-cap ${CAP[$s]} \
        > $OUTR/s$s/launch.out 2>&1 &
      sleep 90                      # let the slot lock settle before the next pick
      break
    fi
    echo "$(date -Iseconds) seed $s waiting for a card that passes the gate"; sleep 300
  done
done
echo "$(date -Iseconds) all four seeds launched"
