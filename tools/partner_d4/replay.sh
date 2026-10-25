#!/usr/bin/env bash
# D4.1: replay the epoch 10 -> 20 segment of a D3 run from its own resume_epoch10.pth with the run's own arguments, stopping after the epoch-20 cycle.
#   tools/partner_d4/replay.sh <name> <src_run_dir> <gpu> [ENV=VAL ...]      (the env settings are the oom_guard settings of the replay)
# Output: /bhallukah/dd25007/phaseD4/replay/<name>/ (attempt log + logs/resume_epoch20.pth).  One attempt only (MAX_RESUMES=0): a crash is not silently restarted.
set -u
NAME=$1; SRC=$2; GPU=$3; shift 3
cd /storage/dd25007/AAS-ideas
export BECA_LOCK_DIR=/bhallukah/dd25007/gpu_locks
D=/bhallukah/dd25007/phaseD4/replay/$NAME
mkdir -p $D
args=$(sed 's/^gpu=[0-9]* run_dir=[^ ]* args: //' $SRC/cmd.txt)
FREE=$(nvidia-smi --id=$GPU --query-gpu=memory.free --format=csv,noheader,nounits)
[ "$FREE" -ge 16384 ] || { echo "GPU $GPU only $FREE MiB free (< 16 GiB gate)"; exit 4; }
env "$@" MAX_RESUMES=0 RESUME_FROM=$SRC/logs/resume_epoch10.pth RESUME_EVERY=20 setsid nohup scripts/run_resumable.sh $GPU $D $args --exit-after-epoch 20 > $D/launch.out 2>&1 &
echo "launched $NAME on GPU $GPU (free $FREE MiB): env $*"
