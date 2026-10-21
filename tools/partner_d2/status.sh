#!/usr/bin/env bash
# usage: tools/partner_d2/status.sh [runs_dir]   -- per seed of the M_orc runs: epoch, last AL cycle, consumed_total, GPU, alive?
R=${1:-/bhallukah/dd25007/phaseD2/runs/M_orc}
PY=/storage/dd25007/conda_envs/hitl/bin/python
printf "%-4s %-9s %-26s %-9s %-5s %-8s %s\n" seed epoch "last_AL_cycle(epoch,cycle)" consumed gpu alive state
for s in 0 1 2 3; do
  d=$R/s$s
  [ -d "$d" ] || { printf "%-4s (no run dir)\n" $s; continue; }
  last=$(ls -t $d/attempt_*.log 2>/dev/null | head -1)
  ep=$( [ -n "$last" ] && grep -o "Epoch: \[[0-9]*\]" "$last" | tail -1 | tr -dc '0-9' )
  fin=$( [ -n "$last" ] && grep -c "Finished epoch" "$last" )
  cyc=$($PY - "$d/logs/run_record.json" <<'PY'
import json, sys
try:
    c = json.load(open(sys.argv[1]))["cycles"]
    print(f"({c[-1]['epoch']},{c[-1]['cycle']}) {c[-1]['consumed_total']}" if c else "(none) -")
except Exception:
    print("(none) -")
PY
)
  gpu=$(grep -o "gpu=[0-9]*" $d/cmd.txt 2>/dev/null | head -1 | cut -d= -f2)
  pid=$(grep -o "launch pid=[0-9]*" $d/wrapper.log 2>/dev/null | head -1 | cut -d= -f2)
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then alive=yes; else alive=no; fi
  state=$(cat $d/run.done 2>/dev/null || echo running-or-stopped)
  printf "%-4s %-9s %-26s %-9s %-5s %-8s %s\n" $s "${ep:--}(fin:${fin:-0})" "${cyc% *}" "${cyc#* }" "${gpu:--}" $alive "$state"
done
