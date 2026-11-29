#!/usr/bin/env bash
# D3.1 gate 3 smoke test: one merge mode through the real train_al.py merge step on seed 0, stopped right after the merge step.
# The merge step runs at the first AL cycle (epoch 0) instead of cycle 1 (epoch 10) because reaching epoch 10 costs ~3.3 GPU-h per run against the 2 GPU-h cap of this gate;
# everything the step reads (pseudo-labels, memory bank, ML/CL, DINO cache) exists at epoch 0.
#   tools/partner_d3/smoke.sh <gpu> <centroid20|dino20|off>
set -u
GPU=$1; MODE=$2
cd /storage/dd25007/AAS-ideas
export BECA_LOCK_DIR=/bhallukah/dd25007/gpu_locks
D=/bhallukah/dd25007/phaseD3/gates/smoke_$MODE
mkdir -p $D
EXTRA="--merge-queries $MODE --merge-cycles 0 --merge-q-per-cycle 1250 --consam-cycle0-cut 5000 --human-pair-cap 67358"
[ "$MODE" = off ] && EXTRA=""
setsid nohup scripts/run_resumable.sh $GPU $D -d wildlife --subset combined -s ConSam --seed 1 --split-seed 0 --canonical-pairs \
  --data-dir /storage/dd25007/AAS-ideas/dataroot -j 6 --deterministic --train-seed 0 --fast-rerank $EXTRA --stop-after-epoch 0 > $D/launch.out 2>&1 &
W=$!
if [ "$MODE" = off ]; then PAT='"\[record\]"'; PAT='\[record\] '; else PAT='"stage": "after_merge"'; fi
until grep -q "$PAT" $D/attempt_0.log 2>/dev/null; do
  kill -0 $W 2>/dev/null || { echo "wrapper exited before the merge step"; exit 1; }
  sleep 10
done
sleep 5
echo "smoke test stopped by tools/partner_d3/smoke.sh at $(date -Is) after the cycle-0 merge step (training epoch not needed)" > $D/STOPPED.txt
pkill -TERM -s $W; sleep 3; pkill -KILL -s $W
echo done
