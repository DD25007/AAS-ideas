#!/usr/bin/env bash
# Phase W job wrapper (one job <-> one card; tools/partner_w/sched.py claims the card and keeps the claim for the wrapper's lifetime).
#   run_job.sh goff 0 <gpu>          G-off: the M_FU launch, no new flag, epoch 0 -> end of epoch 10  -> runs/GOFF/s0
#   run_job.sh <E|Q15|Q30> <seed> <gpu>   the arm, full run from epoch 0, flags from plan.json     -> runs/<arm>/s<seed>
# The code tree is the current directory (the scheduler starts every job in the tree frozen at the launch commit).  A crashed attempt is restarted from the newest resume file of its own run
# dir (else from scratch) once the card again has NEED_MIB free; at most MAXATT attempts, and 6 attempts in a row that die within 5 minutes end the job (GAVE_UP) so a deterministic crash is
# not looped.  The job's footprint is sampled from nvidia-smi every 30 s (vram.csv).
set -uo pipefail
ARM=${1:?arm}; S=${2:?seed}; GPU=${3:?gpu}
TREE=$(pwd); PW=/bhallukah/dd25007/phaseW
declare -A CAP=([0]=67358 [1]=68413 [2]=66129 [3]=67358)
if [ "$ARM" = goff ]; then
  OUT=$PW/runs/GOFF/s$S; EXTRA="--merge-cycles 1,2,3,4 --merge-q-per-cycle 1250 --consam-cycle0-cut 5000 --human-pair-cap ${CAP[$S]} --resume-save-epochs 4,9,10 --exit-after-epoch 10"
else
  OUT=$PW/runs/$ARM/s$S
  FL=$(python3 - "$ARM" "$S" <<'PY'
import json, sys
print(json.load(open("/bhallukah/dd25007/phaseW/plan.json"))[f"{sys.argv[1]}_s{sys.argv[2]}"]["flags"])
PY
)
  [ -n "$FL" ] || { echo "no plan for $ARM s$S"; exit 2; }
  EXTRA="$FL --resume-save-epochs 4,9,10,14,15,19,20,29,30,39,40"
fi
[ -e $OUT/wrapper.log ] || mkdir -p $OUT/logs/merge_fuse $OUT/state
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OOM_GUARD=1 OOM_GUARD_BALLAST_GB=14
export HITL_GALLERY_CACHE=/storage/dd25007/AAS-ideas/.cache/gallery
source /bhallukah/dd25007/phaseV/env.sh; export BECA_LOCK_DIR=
export TMPDIR=/storage/dd25007/phaseW_runs/tmp; mkdir -p $TMPDIR      # 14 Nov: the NFS (/bhallukah) hung for days; multiprocessing temp dirs now live on /storage (no effect on any number)
BASEARGS="-d wildlife --subset combined -s ConSam --seed 1 --split-seed 0 --canonical-pairs --data-dir /storage/dd25007/AAS-ideas/dataroot -j 6 --deterministic --train-seed $S --fast-rerank
 --merge-queries fuse_u --merge-state-dir $OUT/state --logs-dir $OUT/logs $EXTRA"
echo "arm=$ARM seed=$S gpu=$GPU gpu_model=\"$(nvidia-smi --id=$GPU --query-gpu=name --format=csv,noheader)\" tree=$TREE git=$(git rev-parse HEAD) started=$(date -Iseconds) args: $BASEARGS" >> $OUT/cmd.txt
echo "$(date -Iseconds) wrapper start arm=$ARM gpu=$GPU seed=$S tree=$TREE git=$(git rev-parse --short HEAD)" >> $OUT/wrapper.log
vram_watch() {   # $1 = pid; appends "<epoch s>,<MiB summed over the job's process tree>" every 30 s until it exits
  local root=$1 pids tot c
  while kill -0 $root 2>/dev/null; do
    pids=" $root $(pgrep -P $root | tr '\n' ' ')"; for c in $(pgrep -P $root); do pids="$pids $(pgrep -P $c | tr '\n' ' ')"; done
    tot=$(nvidia-smi --id=$GPU --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null | awk -F', *' -v p="$pids" 'BEGIN{n=split(p,a," ");for(i=1;i<=n;i++)m[a[i]]=1} ($1 in m){s+=$2} END{print s+0}')
    echo "$(date +%s),$tot" >> $OUT/vram.csv; sleep 30
  done
}
ATT=$(ls $OUT/attempt_*.log 2>/dev/null | wc -l); MAXATT=${MAXATT:-40}; QUICK=0
while :; do
  NEWEST=$(ls $OUT/logs/resume_epoch*.pth 2>/dev/null | sed 's/.*resume_epoch\([0-9]*\)\.pth/\1 &/' | sort -n | tail -1 | cut -d' ' -f2)
  RES=""; [ -n "$NEWEST" ] && RES="--resume $NEWEST"
  if [ "$ARM" = goff ] && [ -f $OUT/logs/resume_epoch10.pth ]; then echo "$(date -Iseconds) resume_epoch10.pth exists" >> $OUT/wrapper.log; echo FINISHED > $OUT/run.done; exit 0; fi
  echo "$(date -Iseconds) attempt $ATT resume='${NEWEST}'" >> $OUT/wrapper.log
  export RUN_MEMLOG=$OUT/memlog_attempt$ATT.json
  T0=$(date +%s)
  $PY -u scripts/train_forkserver.py $BASEARGS $RES > >(gawk '{ print strftime("%Y-%m-%dT%H:%M:%S"), $0; fflush(); }' > $OUT/attempt_$ATT.log) 2>&1 &
  JOB=$!; vram_watch $JOB & WATCH=$!
  wait $JOB; EXIT=$?; kill $WATCH 2>/dev/null; sleep 5
  echo "$(date -Iseconds) attempt $ATT exit $EXIT" >> $OUT/wrapper.log
  if [ $EXIT -eq 0 ]; then
    if [ "$ARM" = goff ]; then [ -f $OUT/logs/resume_epoch10.pth ] && echo FINISHED > $OUT/run.done || echo EXIT0_NO_RESUME > $OUT/run.done
    else [ -f $OUT/logs/checkpoint_50.pth.tar ] && echo FINISHED > $OUT/run.done || echo EXIT0_NO_CKPT50 > $OUT/run.done; fi
    exit 0
  fi
  [ $(( $(date +%s) - T0 )) -lt 300 ] && QUICK=$((QUICK+1)) || QUICK=0
  ATT=$((ATT+1))
  if [ $ATT -ge $MAXATT ] || [ $QUICK -ge 6 ]; then echo "$(date -Iseconds) giving up after $ATT attempts ($QUICK quick failures in a row)" >> $OUT/wrapper.log; echo GAVE_UP > $OUT/run.done; exit 1; fi
  sleep 60
  while [ "$(nvidia-smi --id=$GPU --query-gpu=memory.free --format=csv,noheader,nounits)" -lt "${NEED_MIB:-33058}" ]; do sleep 120; done      # re-gate the restart on the same rule
done
