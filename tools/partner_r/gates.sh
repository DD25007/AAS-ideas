#!/usr/bin/env bash
# Phase R gate runs (one GPU job each; cwd = the run tree).   gates.sh <name> <gpu>      -> /bhallukah/dd25007/phaseR/gates/<name>   verdicts: tools/partner_r/gate_check.py
#  goff_c0   C0 train-seed 0 to the end of epoch 0, flags absent, 400 iterations, --loss-trace (G-off part 1; = Phase Q's G-tree run)
#  goff_q30  Q30 train-seed 0 (Phase W's flags, new flags absent) to the end of epoch 10 = merge round 1 + the first epoch trained on its labels, --loss-trace (G-off part 2 and the reference of G-share)
#  gshare    as goff_q30 with --merge-round-shares 0.25,0.25,0.25,0.25 in place of --merge-q-list (G-share)
#  gsq_c0    C0 with --train-input sq224, 2 epochs (--iters 20 --epochs 2 --eval-step 2: AL cycle at epoch 0, evaluation at the end of epoch 1) (G-sq)
#  gsq_q30   Q30 style with sq224, one merge round (epochs 4, AL cycles 0 and 2, round at epoch 2, q-list 100, cut 400) in two attempts with a resume file between (G-sq)
#  gsq_front FRONT30 style (256x128), four merge rounds in 5 epochs (--eval-step 1, cut 400 -> shares 0.40/0.40/0.15/0.05 -> 160/160/60/20), cap N_0 (G-sq)
#  gsmk_sky / gsmk_skysq   full supervision (256x128 / sq224), 4 epochs, resume file at epoch 2 and a second attempt (does --save-state and the resume path work without a sampler?)
set -uo pipefail
NAME=${1:?name}; GPU=${2:?gpu}; PR=/bhallukah/dd25007/phaseR; D=$PR/gates/$NAME; mkdir -p $D/logs $D/state_save $D/state
source /bhallukah/dd25007/phaseV/env.sh; export BECA_LOCK_DIR=
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OOM_GUARD=1 OOM_GUARD_BALLAST_GB=14 CUDA_VISIBLE_DEVICES=$GPU HITL_GALLERY_CACHE=/storage/dd25007/AAS-ideas/.cache/gallery
export TMPDIR=/storage/dd25007/phaseR_tmp; mkdir -p $TMPDIR; export VRAM_DT=5
COMMON="-d wildlife --subset combined --seed 1 --split-seed 0 --canonical-pairs --data-dir /storage/dd25007/AAS-ideas/dataroot -j 6 --deterministic --train-seed 0 --fast-rerank"
SAVE="--save-state $D/state_save --save-rerank-epochs 99 --logs-dir $D/logs"
Q30FL=$($PY tools/partner_r/plan.py flags Q30 0 $D)      # Phase W's Q30 seed-0 flags (rounds 5052,5052,5052,5051; warm-up 5052; refit 1010; cut 20207; cap 67358)
MERGE="--merge-queries fuse_u --merge-state-dir $D/state"
SMK="--iters 20 --eval-step 2"
declare -a RUNS     # each entry: "<attempt name>|<extra args>"
case $NAME in
  goff_c0)   RUNS=("A|-s ConSam $COMMON --resume-save-epochs 10,20,30,40 $SAVE --stop-after-epoch 0 --loss-trace");;
  goff_q30)  RUNS=("A|-s ConSam $COMMON $MERGE $Q30FL --resume-save-epochs 10,20,30,40 $SAVE --exit-after-epoch 10 --loss-trace");;
  gshare)    SH=$(echo "$Q30FL" | sed 's/--merge-q-list [0-9,]*/--merge-round-shares 0.25,0.25,0.25,0.25/'); RUNS=("A|-s ConSam $COMMON $MERGE $SH --resume-save-epochs 10,20,30,40 $SAVE --exit-after-epoch 10 --loss-trace");;
  gsq_c0)    RUNS=("A|-s ConSam $COMMON $SMK --epochs 2 --train-input sq224 --resume-save-epochs 1 $SAVE --loss-trace");;
  gsq_q30)   FL="$MERGE $SMK --epochs 4 --merge-cycles 1 --merge-q-per-cycle 100 --merge-q-list 100 --merge-warmup 100 --merge-refit 20 --consam-cycle0-cut 400 --human-pair-cap 67358 --train-input sq224"
             RUNS=("A|-s ConSam $COMMON $FL --resume-save-epochs 2 $SAVE --exit-after-epoch 2 --loss-trace" "B|-s ConSam $COMMON $FL --resume-save-epochs 3 $SAVE --resume $D/logs/resume_epoch2.pth --loss-trace");;
  gsq_front) FL="$MERGE --iters 20 --eval-step 1 --epochs 5 --merge-cycles 1,2,3,4 --merge-q-per-cycle 100 --merge-round-shares 0.40,0.40,0.15,0.05 --merge-warmup 160 --merge-refit 20 --consam-cycle0-cut 400 --human-pair-cap 67358"
             RUNS=("A|-s ConSam $COMMON $FL $SAVE --loss-trace");;
  gsmk_sky)  FL="--full-supervision $SMK --epochs 4"; RUNS=("A|$COMMON $FL --resume-save-epochs 2 $SAVE --exit-after-epoch 2 --loss-trace" "B|$COMMON $FL --resume-save-epochs 3 $SAVE --resume $D/logs/resume_epoch2.pth --loss-trace");;
  gsmk_skysq) FL="--full-supervision $SMK --epochs 4 --train-input sq224"; RUNS=("A|$COMMON $FL --resume-save-epochs 2 $SAVE --exit-after-epoch 2 --loss-trace" "B|$COMMON $FL --resume-save-epochs 3 $SAVE --resume $D/logs/resume_epoch2.pth --loss-trace");;
  *) echo "unknown gate $NAME"; exit 2;;
esac
vram_watch() { local root=$1 pids tot c
  while kill -0 $root 2>/dev/null; do
    pids=" $root $(pgrep -P $root | tr '\n' ' ')"; for c in $(pgrep -P $root); do pids="$pids $(pgrep -P $c | tr '\n' ' ')"; done
    tot=$(nvidia-smi --id=$GPU --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null | awk -F', *' -v p="$pids" 'BEGIN{n=split(p,a," ");for(i=1;i<=n;i++)m[a[i]]=1} ($1 in m){s+=$2} END{print s+0}')
    echo "$(date +%s),$tot" >> $D/vram.csv; sleep $VRAM_DT
  done; }
OK=1
for R in "${RUNS[@]}"; do
  AT=${R%%|*}; ARGS=${R#*|}
  echo "git=$(git rev-parse HEAD) tree=$(pwd) gpu=$GPU attempt=$AT started=$(date -Iseconds) args: $ARGS" >> $D/cmd.txt
  $PY -u scripts/train_forkserver.py $ARGS > >(gawk '{ print strftime("%Y-%m-%dT%H:%M:%S"), $0; fflush(); }' > $D/attempt_$AT.log) 2>&1 &
  J=$!; vram_watch $J & W=$!; wait $J; EX=$?; kill $W 2>/dev/null; sleep 3
  echo "attempt $AT exit $EX" >> $D/status.txt; [ $EX -eq 0 ] || OK=0
done
[ $OK -eq 1 ] && echo FINISHED > $D/run.done || echo FAILED > $D/run.done
