#!/usr/bin/env bash
# Phase K-R: replay one M_FU merge cycle (seed S, cycle epoch E in 20/30/40) from the run's own resume_epoch<E-10>.pth with --dump-merge-state on, exiting at the end of epoch E.
#   tools/partner_k/replay_segment.sh <gpu> <seed> <epoch>
# Same command line as the E1 run (tools/partner_e1/common.sh arm_flags, M_FU, code 3f6f491; train_al.py / infra / spcl are unchanged since) plus the replay flags.  One attempt, no auto-restart.
# Output: /bhallukah/dd25007/phaseK/dump/replay/s<S>_ep<E>/{logs/, dump/, state/, attempt.log, cmd.txt}; the slot lock of the card is held until the job exits.
set -uo pipefail
GPU=${1:?gpu}; S=${2:?seed}; E=${3:?epoch}
cd "$(dirname "$0")/../.."
declare -A CAP=([0]=67358 [1]=68413 [2]=66129 [3]=67358)
SRC=/bhallukah/dd25007/phaseE1/runs/M_FU/s$S/logs
OUT=/bhallukah/dd25007/phaseK/dump/replay/s${S}_ep${E}
P=$((E-10))
[ -f $SRC/resume_epoch$P.pth ] || { echo "no $SRC/resume_epoch$P.pth"; exit 2; }
[ -e $OUT/attempt.log ] && { echo "$OUT already launched"; exit 2; }
mkdir -p $OUT/logs/merge_fuse $OUT/dump $OUT/state
cp $SRC/merge_fuse/hist_epoch$P.npz $OUT/logs/merge_fuse/            # the scorer history of the earlier cycles, read at the merge step
export BECA_LOCK_DIR=/bhallukah/dd25007/gpu_locks
export CUDA_VISIBLE_DEVICES=$GPU
. scripts/gpu_guard.sh
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OOM_GUARD=1 OOM_GUARD_BALLAST_GB=14
export HITL_GALLERY_CACHE=/storage/dd25007/AAS-ideas/.cache/gallery      # the cached gallery selection of the E1 runs (this worktree has no .cache)
PY=/storage/dd25007/conda_envs/hitl/bin/python
ARGS="-d wildlife --subset combined -s ConSam --seed 1 --split-seed 0 --canonical-pairs --data-dir /storage/dd25007/AAS-ideas/dataroot -j 6 --deterministic --train-seed $S --fast-rerank --merge-cycles 1,2,3,4
 --merge-queries fuse_u --merge-q-per-cycle 1250 --consam-cycle0-cut 5000 --human-pair-cap ${CAP[$S]} --merge-state-dir $OUT/state
 --logs-dir $OUT/logs --resume $SRC/resume_epoch$P.pth --resume-save-epochs $E --exit-after-epoch $E --dump-merge-state $OUT/dump"
echo "gpu=$GPU git=$(git rev-parse --short HEAD) args: $ARGS" > $OUT/cmd.txt
date -Iseconds > $OUT/started
$PY -u scripts/train_forkserver.py $ARGS > >(gawk '{ print strftime("%Y-%m-%dT%H:%M:%S"), $0; fflush(); }' > $OUT/attempt.log) 2>&1
EXIT=$?
sleep 5; date -Iseconds > $OUT/finished; echo $EXIT > $OUT/exit_code
pkill -f "forkserver" -P $$ 2>/dev/null || true
exit $EXIT
