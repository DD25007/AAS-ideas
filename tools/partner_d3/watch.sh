#!/usr/bin/env bash
# Poll the D3 runs every 20 min (no GPU): regenerate reports/phaseD3_monitor.md; exit with a message on a KILL flag, a RUN_FAILED run, a stalled attempt log (no write for 3 h),
# the phase GPU-h (sum of the wall time of all D3 runs, one card each) passing 160, or all eight runs RUN_DONE.
R=/bhallukah/dd25007/phaseD3/runs
PY=/storage/dd25007/conda_envs/hitl/bin/python
cd /storage/dd25007/AAS-ideas
while true; do
  $PY tools/partner_d3/monitor.py > /bhallukah/dd25007/phaseD3/logs/monitor_last.txt 2>&1; rc=$?
  [ $rc -ne 0 ] && { echo "WATCH: monitor rc=$rc"; tail -5 /bhallukah/dd25007/phaseD3/logs/monitor_last.txt; exit 3; }
  done=0; started=0; secs=0
  for arm in M_B M_DINO; do for s in 0 1 2 3; do
    d=$R/$arm/s$s
    [ -f $d/wrapper.log ] || continue
    started=$((started+1))
    t0=$(date -d "$(grep -m1 'launch pid' $d/wrapper.log | sed 's/^\[wrapper\] \([^ ]*\).*/\1/')" +%s)
    st=$(cat $d/run.done 2>/dev/null)
    if [ -n "$st" ]; then t1=$(stat -c %Y $d/run.done); else t1=$(date +%s); fi
    secs=$((secs + t1 - t0))
    [ "$st" = "RUN_FAILED" ] && { echo "WATCH: $arm seed $s RUN_FAILED"; exit 4; }
    [ "$st" = "RUN_DONE" ] && { done=$((done+1)); continue; }
    last=$(ls -t $d/attempt_*.log 2>/dev/null | head -1)
    [ -n "$last" ] && [ $(( $(date +%s) - $(stat -c %Y $last) )) -gt 10800 ] && { echo "WATCH: $arm seed $s attempt log stalled >3h ($last)"; exit 5; }
  done; done
  [ $((secs / 3600)) -ge 160 ] && { echo "WATCH: phase GPU-h $((secs / 3600)) >= 160 (stop rule); report it"; exit 6; }
  [ $done -eq 8 ] && { echo "WATCH: all eight runs RUN_DONE (GPU-h $((secs / 3600)))"; exit 0; }
  sleep 1200
done
