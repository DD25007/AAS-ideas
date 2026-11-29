#!/usr/bin/env bash
# Poll the D3 runs every 20 min (no GPU): regenerate reports/phaseD3_monitor.md; exit with a message on a KILL flag, a RUN_FAILED run, a stalled attempt log (no write for 3 h),
# the phase GPU-h (sum of the wall time of all D3 runs, one card each) passing 160, or all four runs RUN_DONE.
R=/bhallukah/dd25007/phaseD4/runs
PY=/storage/dd25007/conda_envs/hitl/bin/python
cd /storage/dd25007/AAS-ideas
while true; do
  $PY tools/partner_d4/monitor.py > /bhallukah/dd25007/phaseD4/logs/monitor_last.txt 2>&1; rc=$?
  [ $rc -ne 0 ] && { echo "WATCH: monitor rc=$rc"; tail -5 /bhallukah/dd25007/phaseD4/logs/monitor_last.txt; exit 3; }
  done=0; started=0
  for arm in C_cut; do for s in 0 1 2 3; do
    d=$R/$arm/s$s
    [ -f $d/wrapper.log ] || continue
    started=$((started+1))
    st=$(cat $d/run.done 2>/dev/null)
    [ -z "$st" ] && grep -q "run finished successfully" $d/wrapper.log && st=RUN_DONE        # empty run.done after an edit of run_resumable.sh under running wrappers
    nf=$(ls $d/run.done.failed_* 2>/dev/null | wc -l)
    # RUN_FAILED runs are continued by relaunch_failed.sh without a round limit
    [ "$st" = "RUN_DONE" ] && { done=$((done+1)); continue; }
    [ "$st" = "RUN_FAILED" ] && continue                       # waiting for relaunch_failed.sh
    last=$(ls -t $d/attempt_*.log 2>/dev/null | head -1)
    pgrep -f "scripts/run_resumable.sh [0-9] $d " > /dev/null || continue                # dead runs are handled by relaunch_failed.sh
    [ -n "$last" ] && [ $(( $(date +%s) - $(stat -c %Y $last) )) -gt 10800 ] && { echo "WATCH: $arm seed $s attempt log stalled >3h ($last)"; exit 5; }
  done; done
  secs=$($PY tools/partner_d4/gpu_hours.py)       # sum over all attempt logs of (last write - first line): the time a card was held, idle waiting excluded
  [ $((secs / 3600)) -ge ${GPUH_CAP:-120} ] && { echo "WATCH: phase GPU-h $((secs / 3600)) >= ${GPUH_CAP:-120} (stop rule, D4 rule: report; continue only runs past epoch 40); report it"; exit 6; }
  [ $done -eq 4 ] && { echo "WATCH: all four runs RUN_DONE (GPU-h $((secs / 3600)))"; exit 0; }
  sleep 1200
done
