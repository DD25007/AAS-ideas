#!/usr/bin/env bash
# Launch the 4 C_cut runs (ConSam with --consam-cycle0-cut 5000, --merge-queries off, --human-pair-cap = the C0 total; seeds 0-3), detached, resumable, slot-locked.
#   setsid nohup tools/partner_d4/launch_cut.sh > /bhallukah/dd25007/phaseD4/logs/launch_cut.log 2>&1 &
# Card choice as in D3: >= 16 GiB free, no live slot lock, no beca-al process.  OOM guard on (ballast 14 GiB, re-ranking retry): see infra/oom_guard.py, verified in D4.1.
# Restarting dead runs: tools/partner_d4/relaunch_failed.sh
set -u
cd /storage/dd25007/AAS-ideas
export BECA_LOCK_DIR=/bhallukah/dd25007/gpu_locks
OUTR=/bhallukah/dd25007/phaseD4/runs/C_cut
declare -A CAP=([0]=67358 [1]=68413 [2]=66129 [3]=67358)
beca_gpus() {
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
  d=$OUTR/s$s
  [ -f $d/wrapper.log ] && { echo "C_cut seed $s already launched"; continue; }
  while true; do
    g=$(pick_gpu)
    if [ -n "$g" ]; then
      mkdir -p $d
      echo "$(date -Iseconds) C_cut seed $s -> GPU $g"
      OOM_GUARD_BALLAST_GB=14 OOM_GUARD=1 setsid nohup scripts/run_resumable.sh $g $d -d wildlife --subset combined -s ConSam --seed 1 --split-seed 0 --canonical-pairs \
        --data-dir /storage/dd25007/AAS-ideas/dataroot -j 6 --deterministic --train-seed $s --fast-rerank \
        --merge-queries off --consam-cycle0-cut 5000 --human-pair-cap ${CAP[$s]} > $d/launch.out 2>&1 &
      sleep 90
      break
    fi
    echo "$(date -Iseconds) C_cut seed $s waiting for a card that passes the gate"; sleep 300
  done
done
echo "$(date -Iseconds) all four C_cut runs launched"
