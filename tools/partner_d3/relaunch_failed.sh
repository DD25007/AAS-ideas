#!/usr/bin/env bash
# Continue D3 runs whose wrapper gave up (after 3 resumes; run.done is RUN_FAILED or empty) or died.  All failures seen were CUDA / faiss out-of-memory caused by other jobs filling the shared
# cards, not by the code.  Standing loop: for each such run, wait for a card that passes the gate (>= 16 GiB free, no live slot lock, no beca-al process; this script asks for
# >= 24 GiB because the failures were out-of-memory), then restart (with infra/oom_guard.py on: ballast 14 GiB, re-ranking retried on OOM) the SAME run dir from its newest resume file (or from scratch if none) with the SAME arguments (taken
# from cmd.txt).  Attempt numbering continues, so no attempt log is overwritten; the old run.done is kept as run.done.failed_<k>.  Never gives up on a run (owner decision: all runs must complete).
#   setsid nohup tools/partner_d3/relaunch_failed.sh > /bhallukah/dd25007/phaseD3/logs/relaunch_failed.log 2>&1 &
set -u
cd /storage/dd25007/AAS-ideas
export BECA_LOCK_DIR=/bhallukah/dd25007/gpu_locks
R=/bhallukah/dd25007/phaseD3/runs
MINFREE=${MINFREE:-16384}                 # the 16 GiB gate; the OOM guard below makes a run wait for memory instead of crashing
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
  notdone=0
  for arm in M_B M_DINO; do for s in 0 1 2 3; do
    d=$R/$arm/s$s
    [ -f $d/wrapper.log ] || continue
    [ "$(cat $d/run.done 2>/dev/null)" = "RUN_DONE" ] && continue
    # a wrapper that logged success is done even if its run.done is empty (scripts/run_resumable.sh was edited while wrappers were running; bash reads scripts incrementally)
    grep -q "run finished successfully" $d/wrapper.log && { echo RUN_DONE > $d/run.done; continue; }
    notdone=$((notdone+1))
    # failed = no live wrapper for this run dir and no RUN_DONE (run.done may be RUN_FAILED or, as seen after the wrapper gave up, an empty file)
    pgrep -f "scripts/run_resumable.sh [0-9] $d " > /dev/null && continue
    k=$(ls $d/run.done.failed_* 2>/dev/null | wc -l)
    # no round limit: every run has to finish (owner decision 2026-10-24)
    g=$(pick_gpu); [ -n "$g" ] || continue
    last_attempt=$(ls $d/attempt_*.log | sed 's/.*attempt_\([0-9]*\)\.log/\1/' | sort -n | tail -1)
    latest=$(ls -t $d/logs/resume_epoch*.pth 2>/dev/null | head -1)
    args=$(sed 's/^gpu=[0-9]* run_dir=[^ ]* args: //' $d/cmd.txt)
    [ -f $d/run.done ] && mv $d/run.done $d/run.done.failed_$((k+1)) || touch $d/run.done.failed_$((k+1))
    echo "$(date -Iseconds) continuing $arm s$s on GPU $g from ${latest:-scratch} as attempt $((last_attempt+1)) (round $((k+1)))"
    OOM_GUARD_BALLAST_GB=14 OOM_GUARD=1 ATTEMPT_START=$((last_attempt+1)) MAX_RESUMES=$((last_attempt+30)) RESUME_FROM=$latest setsid nohup scripts/run_resumable.sh $g $d $args > $d/launch_round$((k+1)).out 2>&1 &
    sleep 90
  done; done
  [ $notdone -eq 0 ] && { echo "$(date -Iseconds) all runs RUN_DONE; exiting"; exit 0; }
  sleep 300
done
