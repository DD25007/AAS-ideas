#!/usr/bin/env bash
# Poll the M_orc runs every 20 min (no GPU): regenerate reports/phaseD2_monitor.md; exit with a message on a KILL flag, a RUN_FAILED seed,
# a stalled attempt log (no write for 3 h) or when all four seeds have RUN_DONE.
R=/bhallukah/dd25007/phaseD2/runs/M_orc
PY=/storage/dd25007/conda_envs/hitl/bin/python
cd /storage/dd25007/AAS-ideas
while true; do
  $PY tools/partner_d2/monitor.py > /bhallukah/dd25007/phaseD2/logs/monitor_last.txt 2>&1; rc=$?
  [ $rc -ne 0 ] && { echo "WATCH: monitor rc=$rc"; tail -5 /bhallukah/dd25007/phaseD2/logs/monitor_last.txt; exit 3; }
  done=0
  for s in 0 1 2 3; do
    d=$R/s$s
    [ -d $d ] || continue
    st=$(cat $d/run.done 2>/dev/null)
    [ "$st" = "RUN_FAILED" ] && { echo "WATCH: seed $s RUN_FAILED"; exit 4; }
    [ "$st" = "RUN_DONE" ] && { done=$((done+1)); continue; }
    last=$(ls -t $d/attempt_*.log 2>/dev/null | head -1)
    [ -n "$last" ] && [ $(( $(date +%s) - $(stat -c %Y $last) )) -gt 10800 ] && { echo "WATCH: seed $s attempt log stalled >3h ($last)"; exit 5; }
  done
  [ $done -eq 4 ] && { echo "WATCH: all four seeds RUN_DONE"; exit 0; }
  sleep 1200
done
