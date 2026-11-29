#!/usr/bin/env bash
# Phase R job wrapper (from tools/partner_q/run_job.sh).  ONE job <-> one card slot; tools/partner_r/sched.py claims the slot and keeps the claim for the wrapper's lifetime.
#   run_job.sh <ARM> <seed> <gpu>      ARM in C0CUT SKY256 SKYSQ C0SQ Q30SQ Q45 FRONT30 GSUP  -> $PR/runs/<ARM>/s<seed>    (PR = /bhallukah/dd25007/phaseR)
# The code tree is the current directory (the scheduler starts every job in the frozen run tree).  A crashed attempt is restarted from the newest resume file of its own run dir (else from scratch) once the card
# again has NEED_MIB free; at most MAXATT attempts, 6 attempts in a row that die within 5 minutes end the job (GAVE_UP).  The job's footprint (process tree) is sampled every 30 s into vram.csv.
# After a successful training (exit 0, checkpoint_50): post steps = embed.py (reproduces the logged epoch-49 evaluation from checkpoint_50, saves query/gallery/pool features) and copy_ckpt.sh (backup).
# Saved in every run: pseudo-labels of every epoch (--save-state: state_save/epoch<e>_labels_post.npy, also _labels_pre and _dbscan_raw), the question lists with answers (logs/merge_fuse/questions_epoch*.jsonl),
# resume files at 10/20/30/40, checkpoint_50, features.
set -uo pipefail
ARM=${1:?arm}; S=${2:?seed}; GPU=${3:?gpu}
TREE=$(pwd); PR=/bhallukah/dd25007/phaseR
OUT=$PR/runs/$ARM/s$S; NEED=${NEED_MIB:-18728}
[ -e $OUT/wrapper.log ] || mkdir -p $OUT/logs $OUT/state $OUT/state_save
source /bhallukah/dd25007/phaseV/env.sh; export BECA_LOCK_DIR=
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OOM_GUARD=1 OOM_GUARD_BALLAST_GB=14 CUDA_VISIBLE_DEVICES=$GPU
export HITL_GALLERY_CACHE=/storage/dd25007/AAS-ideas/.cache/gallery
export TMPDIR=/storage/dd25007/phaseR_tmp; mkdir -p $TMPDIR            # multiprocessing temp dirs on /storage (the /bhallukah NFS hung in Phase W); no effect on any number
FL=$($PY tools/partner_r/plan.py flags $ARM $S $OUT) || { echo "no plan for $ARM s$S (C0SQ seed $S not finished?)"; exit 2; }
if [ "$($PY -c "import json;print(json.load(open('$OUT/plan.json')).get('merge', False))")" = True ]; then FL="--merge-queries fuse_u --merge-state-dir $OUT/state $FL"; fi
if [ "$($PY -c "import json;print(json.load(open('$OUT/plan.json')).get('supervised', False))")" = True ]; then SAMPLER=""; else SAMPLER="-s ConSam"; fi
SAVE="--save-state $OUT/state_save --save-rerank-epochs 99"; [ -e $PR/gates/NO_SAVE_STATE_SUPERVISED ] && [ -z "$SAMPLER" ] && SAVE=""        # written by the G-sup smoke if the saver cannot run without a sampler
BASEARGS="-d wildlife --subset combined $SAMPLER --seed 1 --split-seed 0 --canonical-pairs --data-dir /storage/dd25007/AAS-ideas/dataroot -j 6 --deterministic --train-seed $S --fast-rerank
 $FL --resume-save-epochs 10,20,30,40 $SAVE --logs-dir $OUT/logs"
echo "arm=$ARM seed=$S gpu=$GPU gpu_model=\"$(nvidia-smi --id=$GPU --query-gpu=name --format=csv,noheader)\" tree=$TREE git=$(git rev-parse HEAD) started=$(date -Iseconds) need_mib=$NEED args: $BASEARGS" >> $OUT/cmd.txt
echo "$(date -Iseconds) wrapper start arm=$ARM gpu=$GPU seed=$S tree=$TREE git=$(git rev-parse --short HEAD)" >> $OUT/wrapper.log
vram_watch() {   # $1 = pid; appends "<epoch s>,<MiB summed over the job's process tree>" every VRAM_DT s (30) until it exits
  local root=$1 pids tot c
  while kill -0 $root 2>/dev/null; do
    pids=" $root $(pgrep -P $root | tr '\n' ' ')"; for c in $(pgrep -P $root); do pids="$pids $(pgrep -P $c | tr '\n' ' ')"; done
    tot=$(nvidia-smi --id=$GPU --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null | awk -F', *' -v p="$pids" 'BEGIN{n=split(p,a," ");for(i=1;i<=n;i++)m[a[i]]=1} ($1 in m){s+=$2} END{print s+0}')
    echo "$(date +%s),$tot" >> $OUT/vram.csv; sleep ${VRAM_DT:-30}
  done
}
post_steps() {
  local ok=0 cmd i
  for cmd in "$PY tools/partner_r/embed.py ${ARM}_s$S $OUT --device cuda:0 --out $OUT/feats_${ARM}_s$S.npz" "bash tools/partner_r/copy_ckpt.sh ${ARM}_s$S $OUT"; do
    for i in 1 2 3; do
      echo "$(date -Iseconds) post: $cmd (try $i)" >> $OUT/wrapper.log
      eval "$cmd" >> $OUT/post.log 2>&1 && break
      [ $i -eq 3 ] && ok=1; sleep 60
    done
  done
  return $ok
}
ATT=$(ls $OUT/attempt_*.log 2>/dev/null | wc -l); MAXATT=${MAXATT:-40}; QUICK=0
while :; do
  NEWEST=$(ls $OUT/logs/resume_epoch*.pth 2>/dev/null | sed 's/.*resume_epoch\([0-9]*\)\.pth/\1 &/' | sort -n | tail -1 | cut -d' ' -f2)
  RES=""; [ -n "$NEWEST" ] && RES="--resume $NEWEST"
  echo "$(date -Iseconds) attempt $ATT resume='${NEWEST}'" >> $OUT/wrapper.log
  export RUN_MEMLOG=$OUT/memlog_attempt$ATT.json
  T0=$(date +%s)
  $PY -u scripts/train_forkserver.py $BASEARGS $RES > >(gawk '{ print strftime("%Y-%m-%dT%H:%M:%S"), $0; fflush(); }' > $OUT/attempt_$ATT.log) 2>&1 &
  JOB=$!; vram_watch $JOB & WATCH=$!
  wait $JOB; EXIT=$?; kill $WATCH 2>/dev/null; sleep 5
  echo "$(date -Iseconds) attempt $ATT exit $EXIT" >> $OUT/wrapper.log
  if [ $EXIT -eq 0 ]; then
    if [ ! -f $OUT/logs/checkpoint_50.pth.tar ]; then echo EXIT0_NO_CKPT50 > $OUT/run.done; exit 1; fi
    echo TRAINED > $OUT/train.done
    if post_steps; then echo "$(date -Iseconds) post steps ok" >> $OUT/wrapper.log; else echo "$(date -Iseconds) post steps FAILED (the run itself is complete; see post.log)" >> $OUT/wrapper.log; echo POST_FAILED > $OUT/post.status; fi
    echo FINISHED > $OUT/run.done; exit 0
  fi
  [ $(( $(date +%s) - T0 )) -lt 300 ] && QUICK=$((QUICK+1)) || QUICK=0
  ATT=$((ATT+1))
  if [ $ATT -ge $MAXATT ] || [ $QUICK -ge 6 ]; then echo "$(date -Iseconds) giving up after $ATT attempts ($QUICK quick failures in a row)" >> $OUT/wrapper.log; echo GAVE_UP > $OUT/run.done; exit 1; fi
  sleep 60
  while [ "$(nvidia-smi --id=$GPU --query-gpu=memory.free --format=csv,noheader,nounits)" -lt "$NEED" ]; do sleep 120; done      # re-gate the restart on the same rule
done
