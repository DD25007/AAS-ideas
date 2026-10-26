#!/usr/bin/env bash
# E1.3 gate 3 smoke test: one arm through the real train_al.py merge step on seed 0, merge step forced at cycle 0 (--merge-cycles 0), stopped right after the merge step (as the D3 smoke test).
#   tools/partner_e1/smoke.sh <gpu> <M_FU|M_FR>
set -u
cd /storage/dd25007/AAS-ideas
. tools/partner_e1/common.sh
GPU=$1; ARM=$2
D=/bhallukah/dd25007/phaseE1/gates/smoke_$ARM
mkdir -p $D
setsid nohup scripts/run_resumable.sh $GPU $D -d wildlife --subset combined -s ConSam --seed 1 --split-seed 0 --canonical-pairs \
  --data-dir /storage/dd25007/AAS-ideas/dataroot -j 6 --deterministic --train-seed 0 --fast-rerank $(arm_flags $ARM 0 $D/state) --merge-cycles 0 --stop-after-epoch 0 > $D/launch.out 2>&1 &
W=$!
PAT='"stage": "after_merge"'
until grep -q "$PAT" $D/attempt_0.log 2>/dev/null; do
  kill -0 $W 2>/dev/null || { echo "wrapper exited before the merge step"; exit 1; }
  sleep 10
done
sleep 5
echo "smoke test stopped by tools/partner_e1/smoke.sh at $(date -Is) after the cycle-0 merge step (training epoch not needed)" > $D/STOPPED.txt
pkill -TERM -s $W; sleep 3; pkill -KILL -s $W
echo done
