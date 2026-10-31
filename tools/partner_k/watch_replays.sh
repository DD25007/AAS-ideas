#!/usr/bin/env bash
# polls the replay directories and runs process_state.sh once per finished segment; exits when all 12 are processed
cd "$(dirname "$0")/../.."
PH=/bhallukah/dd25007/phaseK
while true; do
  n=0
  for s in 0 1 2 3; do for e in 20 30 40; do
    [ -e $PH/gates_s${s}_ep${e}.txt ] && grep -q "K arms done\|GATE FAILED" $PH/gates_s${s}_ep${e}.txt && { n=$((n+1)); continue; }
    [ "$(cat $PH/dump/replay/s${s}_ep${e}/exit_code 2>/dev/null)" = 0 ] && tools/partner_k/process_state.sh $s $e
  done; done
  [ $n -ge 12 ] && break
  sleep 120
done
echo "all processed"
