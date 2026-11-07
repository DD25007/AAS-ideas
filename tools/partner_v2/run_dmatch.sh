#!/usr/bin/env bash
# Phase V2a part D: one shard of the diverse-member matching (LF0's matcher, tools/partner_v/lf_match_pairs.py) on one card.  usage: run_dmatch.sh <shard> <gpu>   (run from the code tree)
set -uo pipefail
SH=${1:?shard}; GPU=${2:?gpu}; D=/bhallukah/dd25007/phaseV2/D; OUT=$D/jobs/shard$SH; mkdir -p $OUT
source /bhallukah/dd25007/phaseV/env.sh; export BECA_LOCK_DIR= CUDA_VISIBLE_DEVICES=$GPU
[ -d $D/lf_cache ] || cp -al /bhallukah/dd25007/phaseV/lf_cache $D/lf_cache
echo "$(date -Iseconds) shard $SH gpu=$GPU gpu_model=\"$(nvidia-smi --id=$GPU --query-gpu=name --format=csv,noheader)\" tree=$(pwd) git=$(git rev-parse HEAD)" >> $OUT/wrapper.log
ATT=0
while [ $ATT -lt 30 ]; do
  $PY -u tools/partner_v/lf_match_pairs.py --pairs $D/todo_shard$SH.npy --cache $D/lf_cache --chunk 2000 >> $OUT/attempt_$ATT.log 2>&1 && { echo "$(date -Iseconds) done" >> $OUT/wrapper.log; echo FINISHED > $OUT/run.done; exit 0; }
  echo "$(date -Iseconds) attempt $ATT failed" >> $OUT/wrapper.log; ATT=$((ATT+1)); sleep 90
  while [ "$(nvidia-smi --id=$GPU --query-gpu=memory.free --format=csv,noheader,nounits)" -lt 3072 ]; do sleep 120; done
done
echo GAVE_UP > $OUT/run.done; exit 1
