#!/usr/bin/env bash
# Phase R: re-extract the final-model features of Phase W's Q30 seeds 0-3 (their checkpoint_50, read only) for the R1-removed macro of the comparator; exact-reproduction gate as in embed.py.  embq30.sh <seed> <gpu>
S=${1:?seed}; GPU=${2:?gpu}; PR=/bhallukah/dd25007/phaseR; D=$PR/feats_old/Q30_s$S; mkdir -p $D
source /bhallukah/dd25007/phaseV/env.sh; export BECA_LOCK_DIR= PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=$GPU HITL_GALLERY_CACHE=/storage/dd25007/AAS-ideas/.cache/gallery TMPDIR=/storage/dd25007/phaseR_tmp
mkdir -p $TMPDIR
$PY tools/partner_r/embed.py Q30_s$S /bhallukah/dd25007/phaseW/runs/Q30/s$S --device cuda:0 --scratch $D --out $D/feats_Q30_s$S.npz > $D/embed.log 2>&1 && echo FINISHED > $D/run.done || echo FAILED > $D/run.done
