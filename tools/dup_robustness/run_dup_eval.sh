#!/usr/bin/env bash
# Queue for ONE card (>= 16 GiB free, no live slot lock, no beca-al process), then run dup_eval.py under the slot lock for the job's lifetime.  Hard cap 3 GPU-h of card-held time (timeout).
#   setsid nohup tools/dup_robustness/run_dup_eval.sh > /bhallukah/dd25007/dupeval/queue.log 2>&1 < /dev/null &
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd); cd $REPO
export BECA_LOCK_DIR=/bhallukah/dd25007/gpu_locks PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
OUT=/bhallukah/dd25007/dupeval; mkdir -p $OUT
beca_gpus() {
  nvidia-smi --query-gpu=index,gpu_bus_id --format=csv,noheader | tr -d ' ' > /tmp/busmap_dup.$$
  for l in $(nvidia-smi --query-compute-apps=gpu_bus_id,pid --format=csv,noheader | tr -d ' '); do
    bus=${l%,*}; pid=${l#*,}
    case "$(readlink /proc/$pid/cwd 2>/dev/null)" in *beca-al*) grep ",$bus\$" /tmp/busmap_dup.$$ | cut -d, -f1;; esac
  done | sort -u
  rm -f /tmp/busmap_dup.$$
}
while true; do
  busy=$(python3 scripts/gpu_locks.py busy); beca=$(beca_gpus); g=""
  for c in 0 1 2 3 4 5 6 7; do
    echo " $busy " | grep -q " $c " && continue
    echo "$beca" | grep -qx "$c" && continue
    free=$(nvidia-smi --id=$c --query-gpu=memory.free --format=csv,noheader,nounits)
    [ "$free" -ge 16384 ] && { g=$c; break; }
  done
  [ -z "$g" ] && { echo "$(date -Iseconds) no card passes the gate (busy: $busy)"; sleep 120; continue; }
  SLOT=$(python3 scripts/gpu_locks.py acquire $g $OUT $$) || { echo "$(date -Iseconds) GPU $g lock refused, retry"; sleep 30; continue; }
  trap 'python3 scripts/gpu_locks.py release "$SLOT"' EXIT
  echo "$(date -Iseconds) GPU $g slot $SLOT free $(nvidia-smi --id=$g --query-gpu=memory.free --format=csv,noheader,nounits) MiB: start"
  CUDA_VISIBLE_DEVICES=$g timeout 10500 /storage/dd25007/conda_envs/hitl/bin/python -u tools/dup_robustness/dup_eval.py --out $OUT >> $OUT/dup_eval.log 2>&1
  rc=$?; echo "$(date -Iseconds) dup_eval exit $rc"; exit $rc
done
