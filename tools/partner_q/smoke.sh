#!/usr/bin/env bash
# Phase Q smoke test of --save-state combined with the two merge paths (the state saver has never run together with --merge-q-list / the M_FU merge path in an end-to-end run; a deterministic crash at the first
# merge round would loop for hours).  Short epochs (--iters 3, eval-step 3 -> AL cycles at epochs 0, 3, 6; merge rounds at AL cycles 1,2 = epochs 3, 6).
#  Q: Q30 style (q-list 100,90; warm-up 100, refit 20, cut 400) attempt A epochs 0-3 with resume file at 3, attempt B resumes epoch 3 -> 6 (restore of the saver's counters, merge at epoch 6).
#  M: M_FU style (default q-per-cycle; q-per-cycle 100), same two attempts.
#   smoke.sh <gpu>  (cwd = the run tree) -> /storage/dd25007/phaseQ_runs/gates/smoke/{Q,M}
set -u
GPU=${1:?gpu}; source /bhallukah/dd25007/phaseV/env.sh; export BECA_LOCK_DIR=
export CUDA_VISIBLE_DEVICES=$GPU HITL_GALLERY_CACHE=/storage/dd25007/AAS-ideas/.cache/gallery OOM_GUARD=1 OOM_GUARD_BALLAST_GB=14
export TMPDIR=/storage/dd25007/phaseQ_runs/tmp; mkdir -p $TMPDIR
R=/storage/dd25007/phaseQ_runs/gates/smoke; rm -rf $R; mkdir -p $R
for K in Q M; do
  D=$R/$K; mkdir -p $D/logs $D/state_save $D/state
  if [ $K = Q ]; then FL="--merge-q-list 100,90 --merge-warmup 100 --merge-refit 20"; else FL="--merge-q-per-cycle 100"; fi
  ARGS="-d wildlife --subset combined -s ConSam --seed 1 --split-seed 0 --canonical-pairs --data-dir /storage/dd25007/AAS-ideas/dataroot -j 6 --deterministic --train-seed 0 --fast-rerank
 --iters 3 --eval-step 3 --merge-queries fuse_u --merge-cycles 1,2 $FL --consam-cycle0-cut 400 --human-pair-cap 67358 --merge-state-dir $D/state --save-state $D/state_save --save-rerank-epochs 99 --logs-dir $D/logs"
  echo "git=$(git rev-parse HEAD) gpu=$GPU $ARGS" > $D/cmd.txt
  $PY -u scripts/train_forkserver.py $ARGS --resume-save-epochs 3 --exit-after-epoch 3 > $D/attempt_A.log 2>&1; echo "A exit $?" >> $D/status.txt
  $PY -u scripts/train_forkserver.py $ARGS --resume $D/logs/resume_epoch3.pth --resume-save-epochs 6 --exit-after-epoch 6 > $D/attempt_B.log 2>&1; echo "B exit $?" >> $D/status.txt
done
echo SMOKE_DONE >> $R/status.txt
[ "$(cat $R/Q/status.txt $R/M/status.txt | grep -c 'exit 0')" = 4 ] && echo FINISHED > $R/run.done || echo FAILED > $R/run.done
