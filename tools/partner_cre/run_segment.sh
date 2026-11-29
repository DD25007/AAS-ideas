#!/usr/bin/env bash
# Phase CR-E: one segment of M_FU / M_CR2 from the E1 M_FU run's resume_epoch10.pth (M_FU arguments of tools/partner_e1/common.sh arm_flags, code of this worktree).
#   run_segment.sh <kind> <gpu> <seed> [order]
#     kind gate_off : --merge-order p (flag not given), --dump-merge-state, --resume-save-epochs 20, --exit-after-epoch 20      -> phaseCRE/gates/g_off_s<S>_ep20
#     kind gate_on  : --merge-order macro_norm, same as above                                                                  -> phaseCRE/gates/g_on_s<S>_ep20
#     kind arm      : --merge-order macro_norm, through epoch 50, --resume-save-epochs 20,30,40, restarts from its own newest resume file after a failed attempt -> phaseCRE/runs/M_CR2/s<S>
# No lock directory (prereg).  The caller has checked the card (tools/partner_cre/cards.sh); a restart waits until the card again has NEED_MIB free (default 18432).
# The job's footprint is sampled every 30 s from nvidia-smi over the job's process tree (vram.csv); RUN_MEMLOG gives torch's own peak.
set -uo pipefail
KIND=${1:?kind}; GPU=${2:?gpu}; S=${3:?seed}
cd "$(dirname "$0")/../.."
declare -A CAP=([0]=67358 [1]=68413 [2]=66129 [3]=67358)
SRC=/bhallukah/dd25007/phaseE1/runs/M_FU/s$S/logs
BASE=/bhallukah/dd25007/phaseCRE
case $KIND in
  gate_off) OUT=$BASE/gates/g_off_s${S}_ep20; ORDER=""; END="--resume-save-epochs 20 --exit-after-epoch 20 --dump-merge-state $OUT/dump";;
  gate_on)  OUT=$BASE/gates/g_on_s${S}_ep20;  ORDER="--merge-order macro_norm"; END="--resume-save-epochs 20 --exit-after-epoch 20 --dump-merge-state $OUT/dump";;
  arm)      OUT=$BASE/runs/M_CR2/s$S;          ORDER="--merge-order macro_norm"; END="--resume-save-epochs 20,30,40";;
  *) echo "kind?"; exit 2;;
esac
[ -f $SRC/resume_epoch10.pth ] || { echo "no $SRC/resume_epoch10.pth"; exit 2; }
[ -e $OUT/wrapper.log ] && { echo "$OUT already launched"; exit 2; }
mkdir -p $OUT/logs/merge_fuse $OUT/state $OUT/dump
cp $SRC/merge_fuse/hist_epoch10.npz $OUT/logs/merge_fuse/            # the scorer history of cycle 1, read at the epoch-20 merge step
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OOM_GUARD=1 OOM_GUARD_BALLAST_GB=14
export HITL_GALLERY_CACHE=/storage/dd25007/AAS-ideas/.cache/gallery      # the cached gallery selection of the E1 runs (this worktree has no .cache)
PY=/storage/dd25007/conda_envs/hitl/bin/python
. tools/partner_cre/cards.sh
BASEARGS="-d wildlife --subset combined -s ConSam --seed 1 --split-seed 0 --canonical-pairs --data-dir /storage/dd25007/AAS-ideas/dataroot -j 6 --deterministic --train-seed $S --fast-rerank --merge-cycles 1,2,3,4
 --merge-queries fuse_u --merge-q-per-cycle 1250 --consam-cycle0-cut 5000 --human-pair-cap ${CAP[$S]} --merge-state-dir $OUT/state --logs-dir $OUT/logs $ORDER $END"
echo "kind=$KIND gpu=$GPU git=$(git rev-parse --short HEAD) base_args: $BASEARGS" > $OUT/cmd.txt
echo "$(date -Iseconds) start kind=$KIND gpu=$GPU seed=$S" >> $OUT/wrapper.log
vram_watch() {   # $1 = pid of the job; appends "<epoch s>,<MiB summed over the job's process tree>" every 30 s until the job exits
  local root=$1 map pids tot l bus pid
  while kill -0 $root 2>/dev/null; do
    pids=" $root $(pgrep -P $root | tr '\n' ' ')"; for c in $(pgrep -P $root); do pids="$pids $(pgrep -P $c | tr '\n' ' ')"; done
    tot=$(nvidia-smi --id=$GPU --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null | awk -F', *' -v p="$pids" 'BEGIN{n=split(p,a," ");for(i=1;i<=n;i++)m[a[i]]=1} ($1 in m){s+=$2} END{print s+0}')
    echo "$(date +%s),$tot" >> $OUT/vram.csv; sleep 30
  done
}
ATT=0; MAXATT=${MAXATT:-30}
while :; do
  NEWEST=$SRC/resume_epoch10.pth
  for e in 40 30 20; do [ -f $OUT/logs/resume_epoch$e.pth ] && { NEWEST=$OUT/logs/resume_epoch$e.pth; break; }; done
  if [ -f $OUT/logs/checkpoint_50.pth.tar ] && [ "$KIND" = arm ]; then echo "$(date -Iseconds) done (checkpoint_50 present)" >> $OUT/wrapper.log; echo RUN_DONE > $OUT/run.done; exit 0; fi
  echo "$(date -Iseconds) attempt $ATT resume=$NEWEST" >> $OUT/wrapper.log
  export RUN_MEMLOG=$OUT/memlog_attempt$ATT.json
  $PY -u scripts/train_forkserver.py $BASEARGS --resume $NEWEST > >(gawk '{ print strftime("%Y-%m-%dT%H:%M:%S"), $0; fflush(); }' > $OUT/attempt_$ATT.log) 2>&1 &
  JOB=$!; vram_watch $JOB & WATCH=$!
  wait $JOB; EXIT=$?; kill $WATCH 2>/dev/null; pkill -f "forkserver" -P $$ 2>/dev/null || true
  echo "$(date -Iseconds) attempt $ATT exit $EXIT" >> $OUT/wrapper.log
  if [ $EXIT -eq 0 ]; then
    if [ "$KIND" = arm ]; then [ -f $OUT/logs/checkpoint_50.pth.tar ] && { echo RUN_DONE > $OUT/run.done; exit 0; }; else echo GATE_SEGMENT_DONE > $OUT/run.done; exit 0; fi
  fi
  ATT=$((ATT+1)); [ $ATT -ge $MAXATT ] && { echo "$(date -Iseconds) giving up after $ATT attempts" >> $OUT/wrapper.log; echo GAVE_UP > $OUT/run.done; exit 1; }
  while [ "$(nvidia-smi --id=$GPU --query-gpu=memory.free --format=csv,noheader,nounits)" -lt "${NEED_MIB:-18432}" ]; do sleep 120; done      # re-gate the restart on the same rule
  sleep 20
done
