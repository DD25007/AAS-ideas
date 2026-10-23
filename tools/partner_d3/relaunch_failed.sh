#!/usr/bin/env bash
# Continue D3 runs whose wrapper gave up (run.done = RUN_FAILED after 3 resumes).  All failures seen were CUDA / faiss out-of-memory caused by other jobs filling the shared
# cards, not by the code.  Standing loop: for each such run, wait for a card that passes the gate (>= 16 GiB free, no live slot lock, no beca-al process; this script asks for
# >= 24 GiB because the failures were out-of-memory), then restart the SAME run dir from its newest resume file (or from scratch if none) with the SAME arguments (taken
# from cmd.txt).  Attempt numbering continues, so no attempt log is overwritten; the old run.done is kept as run.done.failed_<k>.  Gives up on a run after 4 such rounds.
#   setsid nohup tools/partner_d3/relaunch_failed.sh > /bhallukah/dd25007/phaseD3/logs/relaunch_failed.log 2>&1 &
set -u
cd /storage/dd25007/AAS-ideas
export BECA_LOCK_DIR=/bhallukah/dd25007/gpu_locks
R=/bhallukah/dd25007/phaseD3/runs
MINFREE=${MINFREE:-24576}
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
    [ "$free" -ge $MINFREE ] && { echo $g; return; }
  done
}
while true; do
  pending=0
  for arm in M_B M_DINO; do for s in 0 1 2 3; do
    d=$R/$arm/s$s
    [ "$(cat $d/run.done 2>/dev/null)" = "RUN_FAILED" ] || continue
    k=$(ls $d/run.done.failed_* 2>/dev/null | wc -l)
    [ $k -ge 4 ] && { echo "$(date -Iseconds) $arm s$s failed $k rounds already; leaving it"; continue; }
    pending=$((pending+1))
    g=$(pick_gpu); [ -n "$g" ] || continue
    last_attempt=$(ls $d/attempt_*.log | sed 's/.*attempt_\([0-9]*\)\.log/\1/' | sort -n | tail -1)
    latest=$(ls -t $d/logs/resume_epoch*.pth 2>/dev/null | head -1)
    args=$(sed 's/^gpu=[0-9]* run_dir=[^ ]* args: //' $d/cmd.txt)
    mv $d/run.done $d/run.done.failed_$((k+1))
    echo "$(date -Iseconds) continuing $arm s$s on GPU $g from ${latest:-scratch} as attempt $((last_attempt+1)) (round $((k+1)))"
    ATTEMPT_START=$((last_attempt+1)) MAX_RESUMES=$((last_attempt+4)) RESUME_FROM=$latest setsid nohup scripts/run_resumable.sh $g $d $args > $d/launch_round$((k+1)).out 2>&1 &
    sleep 90
  done; done
  [ $pending -eq 0 ] && { echo "$(date -Iseconds) no failed run left; exiting"; exit 0; }
  sleep 300
done
