#!/usr/bin/env bash
# Phase V2a job wrapper (one job <-> one card; the scheduler tools/partner_v2/sched.py claims the card and holds the claim for the wrapper's lifetime).
#   run_job.sh <kind> <seed> <gpu>
#     pre   M_FU from scratch to the end of epoch 9, writes resume_epoch9.pth (= pre_r1: the state just before epoch 10's ConSam selection and R1)          -> runs/PRE/s<S>
#     gpre  G-pre: from pre_r1 with the DEFAULT view (DINOv2-L) through the end of epoch 10 (R1 + one epoch); compared with E1's resume_epoch10.pth          -> runs/GPRE/s<S>
#     S     M_S: from pre_r1 to epoch 50 with --merge-dino-cache = DINOv2-S (V1 view cache)                                                                  -> runs/M_S/s<S>
#     Bv    M_B: same with DINOv2-B                                                                                                                         -> runs/M_B/s<S>
#     B     M_LF: --merge-lf; seeds 1-3 from the E1 resume_epoch10.pth, seed 0 from the V1 G-on resume_epoch20.pth (copied to the run dir)                   -> runs/M_LF/s<S>
# The code tree is the current directory: the scheduler starts B jobs in the tree frozen at d0b191c (the commit of the G-on segment) and every other job in the tree frozen at the launch commit.
# Everything else is the frozen M_FU of tools/partner_e1/common.sh arm_flags.  Restart policy: a crashed attempt is restarted (after the card again has NEED_MIB free) from the newest
# resume file of its own run dir, else from the job's first start state; at most MAXATT attempts.  The job's footprint is sampled from nvidia-smi every 30 s (vram.csv).
set -uo pipefail
KIND=${1:?kind}; S=${2:?seed}; GPU=${3:?gpu}
TREE=$(pwd)
declare -A CAP=([0]=67358 [1]=68413 [2]=66129 [3]=67358)
E1=/bhallukah/dd25007/phaseE1/runs/M_FU/s$S/logs
PV=/bhallukah/dd25007/phaseV; BASE=/bhallukah/dd25007/phaseV2/runs
VIEWS=$PV/views
case $KIND in
  pre)  OUT=$BASE/PRE/s$S;  START=""; EXTRA="--resume-save-epochs 4,9 --exit-after-epoch 9";;
  gpre) OUT=$BASE/GPRE/s$S; START=$BASE/PRE/s$S/logs/resume_epoch9.pth; EXTRA="--resume-save-epochs 10 --exit-after-epoch 10";;
  S)    OUT=$BASE/M_S/s$S;  START=$BASE/PRE/s$S/logs/resume_epoch9.pth; EXTRA="--resume-save-epochs 10,20,30,40 --merge-dino-cache $VIEWS/dinos.npy";;
  Bv)   OUT=$BASE/M_B/s$S;  START=$BASE/PRE/s$S/logs/resume_epoch9.pth; EXTRA="--resume-save-epochs 10,20,30,40 --merge-dino-cache $VIEWS/dinob.npy";;
  B)    OUT=$BASE/M_LF/s$S
        if [ "$S" = 0 ]; then START=$OUT/logs/resume_epoch20.pth; EXTRA="--resume-save-epochs 30,40 --merge-lf $OUT/lf_cache"
        else START=$E1/resume_epoch10.pth; EXTRA="--resume-save-epochs 20,30,40 --merge-lf $OUT/lf_cache --dump-merge-state $OUT/dump"; fi;;
  *) echo "kind?"; exit 2;;
esac
[ -n "$START" ] && [ ! -f "$START" ] && [ "$KIND" != B ] && { echo "missing start state $START"; exit 2; }
if [ ! -e $OUT/wrapper.log ]; then
  mkdir -p $OUT/logs/merge_fuse $OUT/state
  if [ "$KIND" = B ]; then
    mkdir -p $OUT/dump
    cp -al $PV/lf_cache $OUT/lf_cache                       # hard links of the V1 cache chunks (LF0's 210,982 pairs + the 72,598 pairs matched in V1); new chunks of this run go in its own dir
    if [ "$S" = 0 ]; then
      G=$PV/gates/g_on_s0_ep20; [ "$(cat $G/run.done)" = GATE_SEGMENT_DONE ] || { echo "G-on segment not finished"; exit 2; }
      cp -a $G/logs/. $OUT/logs/; cp -a $G/state/. $OUT/state/       # continue the G-on segment's run dir; the original G-on directory stays untouched as evidence
    else
      cp $E1/merge_fuse/hist_epoch10.npz $E1/merge_fuse/questions_epoch10.jsonl $OUT/logs/merge_fuse/
    fi
  fi
fi
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OOM_GUARD=1 OOM_GUARD_BALLAST_GB=14
export HITL_GALLERY_CACHE=/storage/dd25007/AAS-ideas/.cache/gallery
source $PV/env.sh; export BECA_LOCK_DIR=
BASEARGS="-d wildlife --subset combined -s ConSam --seed 1 --split-seed 0 --canonical-pairs --data-dir /storage/dd25007/AAS-ideas/dataroot -j 6 --deterministic --train-seed $S --fast-rerank --merge-cycles 1,2,3,4
 --merge-queries fuse_u --merge-q-per-cycle 1250 --consam-cycle0-cut 5000 --human-pair-cap ${CAP[$S]} --merge-state-dir $OUT/state --logs-dir $OUT/logs $EXTRA"
echo "kind=$KIND seed=$S gpu=$GPU gpu_model=\"$(nvidia-smi --id=$GPU --query-gpu=name --format=csv,noheader)\" tree=$TREE git=$(git rev-parse HEAD) start=$START started=$(date -Iseconds) base_args: $BASEARGS" >> $OUT/cmd.txt
echo "$(date -Iseconds) wrapper start kind=$KIND gpu=$GPU seed=$S tree=$TREE git=$(git rev-parse --short HEAD)" >> $OUT/wrapper.log
vram_watch() {   # $1 = pid; appends "<epoch s>,<MiB summed over the job's process tree>" every 30 s until it exits
  local root=$1 pids tot c
  while kill -0 $root 2>/dev/null; do
    pids=" $root $(pgrep -P $root | tr '\n' ' ')"; for c in $(pgrep -P $root); do pids="$pids $(pgrep -P $c | tr '\n' ' ')"; done
    tot=$(nvidia-smi --id=$GPU --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null | awk -F', *' -v p="$pids" 'BEGIN{n=split(p,a," ");for(i=1;i<=n;i++)m[a[i]]=1} ($1 in m){s+=$2} END{print s+0}')
    echo "$(date +%s),$tot" >> $OUT/vram.csv; sleep 30
  done
}
ATT=$(ls $OUT/attempt_*.log 2>/dev/null | wc -l); MAXATT=${MAXATT:-40}
while :; do
  NEWEST=$(ls $OUT/logs/resume_epoch*.pth 2>/dev/null | sed 's/.*resume_epoch\([0-9]*\)\.pth/\1 &/' | sort -n | tail -1 | cut -d' ' -f2)
  [ -z "$NEWEST" ] && NEWEST=$START
  RES=""; [ -n "$NEWEST" ] && RES="--resume $NEWEST"
  if [ "$KIND" = pre ] && [ -f $OUT/logs/resume_epoch9.pth ]; then echo "$(date -Iseconds) resume_epoch9.pth exists" >> $OUT/wrapper.log; echo FINISHED > $OUT/run.done; exit 0; fi
  if [ "$KIND" = gpre ] && [ -f $OUT/logs/resume_epoch10.pth ]; then echo "$(date -Iseconds) resume_epoch10.pth exists" >> $OUT/wrapper.log; echo FINISHED > $OUT/run.done; exit 0; fi
  echo "$(date -Iseconds) attempt $ATT resume='${NEWEST}'" >> $OUT/wrapper.log
  export RUN_MEMLOG=$OUT/memlog_attempt$ATT.json
  $PY -u scripts/train_forkserver.py $BASEARGS $RES > >(gawk '{ print strftime("%Y-%m-%dT%H:%M:%S"), $0; fflush(); }' > $OUT/attempt_$ATT.log) 2>&1 &
  JOB=$!; vram_watch $JOB & WATCH=$!
  wait $JOB; EXIT=$?; kill $WATCH 2>/dev/null
  echo "$(date -Iseconds) attempt $ATT exit $EXIT" >> $OUT/wrapper.log
  if [ $EXIT -eq 0 ]; then
    case $KIND in
      pre)  [ -f $OUT/logs/resume_epoch9.pth ] && echo FINISHED > $OUT/run.done || echo EXIT0_NO_RESUME > $OUT/run.done;;
      gpre) [ -f $OUT/logs/resume_epoch10.pth ] && echo FINISHED > $OUT/run.done || echo EXIT0_NO_RESUME > $OUT/run.done;;
      *)    [ -f $OUT/logs/checkpoint_50.pth.tar ] && echo FINISHED > $OUT/run.done || echo EXIT0_NO_CKPT50 > $OUT/run.done;;
    esac
    exit 0
  fi
  ATT=$((ATT+1)); [ $ATT -ge $MAXATT ] && { echo "$(date -Iseconds) giving up after $ATT attempts" >> $OUT/wrapper.log; echo GAVE_UP > $OUT/run.done; exit 1; }
  sleep 60
  while [ "$(nvidia-smi --id=$GPU --query-gpu=memory.free --format=csv,noheader,nounits)" -lt "${NEED_MIB:-33058}" ]; do sleep 120; done      # re-gate the restart on the same rule
done
