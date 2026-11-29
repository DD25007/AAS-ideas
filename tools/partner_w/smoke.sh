#!/usr/bin/env bash
# Phase W smoke test of the new flags through the real train_al.py (short epochs: --iters 3).  Two attempts:
#  A: epochs 0-1 from scratch (merge rounds at epoch 0 = AL cycle, epoch 1 = between cycles), resume file after epoch 1, exit.
#  B: --resume that file: epoch 2 (between cycles, first round after a resume: needs the sampler's own ML/CL lists), epoch 3 (AL cycle with merge, uneven round sizes, history from earlier off-cycle rounds), epoch 4 (between cycles); exit.
#   smoke.sh <gpu>      (eval-step 3, so epochs 0 and 3 are AL cycles; the evaluation at epoch 2 is part of the test)
set -u
GPU=${1:?gpu}
cd "$(dirname "$0")/../.."
source /bhallukah/dd25007/phaseV/env.sh; export BECA_LOCK_DIR=
export CUDA_VISIBLE_DEVICES=$GPU HITL_GALLERY_CACHE=/storage/dd25007/AAS-ideas/.cache/gallery
D=/bhallukah/dd25007/phaseW/gates/smoke; rm -rf $D; mkdir -p $D/logs
ARGS="-d wildlife --subset combined -s ConSam --seed 1 --split-seed 0 --canonical-pairs --data-dir /storage/dd25007/AAS-ideas/dataroot -j 6 --deterministic --train-seed 0 --fast-rerank
 --iters 3 --eval-step 3 --merge-queries fuse_u --merge-epochs 0,1,2,3,4 --merge-q-list 100,100,90,90,80 --merge-warmup 100 --merge-refit 20 --consam-cycle0-cut 400 --human-pair-cap 67358
 --merge-state-dir $D/state --logs-dir $D/logs"
echo "git=$(git rev-parse HEAD) gpu=$GPU $ARGS" > $D/cmd.txt
$PY -u scripts/train_forkserver.py $ARGS --resume-save-epochs 0,1 --exit-after-epoch 1 > $D/attempt_A.log 2>&1; echo "A exit $?" >> $D/status.txt
$PY -u scripts/train_forkserver.py $ARGS --resume $D/logs/resume_epoch1.pth --resume-save-epochs 4 --exit-after-epoch 4 > $D/attempt_B.log 2>&1; echo "B exit $?" >> $D/status.txt
echo SMOKE_DONE >> $D/status.txt
[ "$(grep -c "exit 0" $D/status.txt)" = 2 ] && echo FINISHED > $D/run.done || echo FAILED > $D/run.done
