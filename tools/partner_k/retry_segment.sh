#!/usr/bin/env bash
# Phase K-R: run one segment replay to success, retrying after resource failures (card taken by another job: OOM, cuBLAS init, slot race).  Each failed attempt dir is kept as
# <dir>.failed<N>.  usage: retry_segment.sh <seed> <epoch> [max_attempts]
set -u
cd "$(dirname "$0")/../.."
. tools/partner_e1/common.sh
s=$1; e=$2; MAXA=${3:-6}; OUT=/bhallukah/dd25007/phaseK/dump/replay/s${s}_ep${e}; n=0
while [ $n -lt $MAXA ]; do
  [ "$(cat $OUT/exit_code 2>/dev/null)" = 0 ] && { echo "$(date -Iseconds) s$s ep$e done"; exit 0; }
  g=$(pick_gpu); [ -z "$g" ] && { sleep 300; continue; }
  echo "$(date -Iseconds) s$s ep$e attempt $((n+1)) on GPU $g"
  tools/partner_k/replay_segment.sh $g $s $e > /bhallukah/dd25007/phaseK/dump/launch_s${s}_ep${e}.out 2>&1; rc=$?
  if [ $rc -eq 0 ]; then echo "$(date -Iseconds) s$s ep$e finished OK"; exit 0; fi
  if [ $rc -eq 3 ] || [ ! -e $OUT/attempt.log ]; then echo "$(date -Iseconds) s$s ep$e: card refused (rc=$rc), not counted"; sleep 60; continue; fi
  n=$((n+1)); mv $OUT $OUT.failed$n; echo "$(date -Iseconds) s$s ep$e attempt $n failed rc=$rc -> $OUT.failed$n"; sleep 120
done
echo "$(date -Iseconds) s$s ep$e gave up after $MAXA attempts"; exit 1
