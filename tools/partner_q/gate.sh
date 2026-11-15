#!/usr/bin/env bash
# Phase Q gate G-tree (run part): C0 train-seed 0 in the run tree to the end of epoch 0, iters as normal (400), with the flags every Phase Q run carries (--save-state, resume saves) and --loss-trace.
#   gate.sh <gpu>      (cwd = the run tree) -> /storage/dd25007/phaseQ_runs/gates/gtree ; verdict by tools/partner_q/gate_check.py
set -uo pipefail
GPU=${1:?gpu}; D=/storage/dd25007/phaseQ_runs/gates/gtree; mkdir -p $D/logs $D/state_save
source /bhallukah/dd25007/phaseV/env.sh; export BECA_LOCK_DIR=
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OOM_GUARD=1 OOM_GUARD_BALLAST_GB=14 CUDA_VISIBLE_DEVICES=$GPU HITL_GALLERY_CACHE=/storage/dd25007/AAS-ideas/.cache/gallery
export TMPDIR=/storage/dd25007/phaseQ_runs/tmp; mkdir -p $TMPDIR
ARGS="-d wildlife --subset combined -s ConSam --seed 1 --split-seed 0 --canonical-pairs --data-dir /storage/dd25007/AAS-ideas/dataroot -j 6 --deterministic --train-seed 0 --fast-rerank
 --resume-save-epochs 10,20,30,40 --save-state $D/state_save --save-rerank-epochs 99 --stop-after-epoch 0 --loss-trace --logs-dir $D/logs"
echo "git=$(git rev-parse HEAD) tree=$(pwd) gpu=$GPU started=$(date -Iseconds) args: $ARGS" >> $D/cmd.txt
$PY -u scripts/train_forkserver.py $ARGS 2>&1 | gawk '{ print strftime("%Y-%m-%dT%H:%M:%S"), $0; fflush(); }' > $D/attempt_0.log
EXIT=${PIPESTATUS[0]}; echo "exit $EXIT" >> $D/status.txt
[ $EXIT -eq 0 ] && echo FINISHED > $D/run.done || echo FAILED > $D/run.done
