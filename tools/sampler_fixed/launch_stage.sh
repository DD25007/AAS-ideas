#!/usr/bin/env bash
# Sampler-fixed stage launcher: detached, resumable, slot-locked, one job per card, card gate (>= 16 GiB free, no live slot, no beca-al process).
#   stage 1:  tools/sampler_fixed/launch_stage.sh 1     AAS-fixed = C0 arguments + --consam-fixes, seeds 0-3
#   stage 2:  tools/sampler_fixed/launch_stage.sh 2     M_FU-fixed = E1 M_FU arguments + --consam-fixes, --human-pair-cap = AAS-fixed seed s final total pairs
#   setsid nohup tools/sampler_fixed/launch_stage.sh 1 > /bhallukah/dd25007/phaseSF/logs/launch_stage1.log 2>&1 &
# Load-driven cost is not a kill reason.  OOM guard (ballast + retry of the re-ranking call, no effect on any number) on, as in E1.
set -u
cd /storage/dd25007/AAS-ideas
. tools/partner_e1/common.sh
STAGE=${1:?stage 1|2}
R=/bhallukah/dd25007/phaseSF/runs
BASE="-d wildlife --subset combined -s ConSam --seed 1 --split-seed 0 --canonical-pairs --data-dir /storage/dd25007/AAS-ideas/dataroot -j 6 --deterministic --fast-rerank --consam-fixes"
for s in 0 1 2 3; do
  if [ "$STAGE" = 1 ]; then
    arm=AAS_fixed; extra=""
  else
    arm=MFU_fixed
    # final total pairs of AAS-fixed seed s = ml_total + cl_total of its last [record]
    cap=$(/storage/dd25007/conda_envs/hitl/bin/python tools/sampler_fixed/final_pairs.py $R/AAS_fixed/s$s) || { echo "no final pairs for AAS_fixed s$s"; exit 1; }
    extra="--merge-cycles 1,2,3,4 --merge-queries ${FUSE_MODE:-fuse_u} --merge-q-per-cycle 1250 --consam-cycle0-cut 5000 --human-pair-cap $cap --merge-state-dir /bhallukah/dd25007/phaseSF/state/${arm}_s$s"
    echo "$arm seed $s: cap = $cap"
  fi
  d=$R/$arm/s$s
  [ -f $d/wrapper.log ] && { echo "$arm seed $s already launched"; continue; }
  while true; do
    g=$(pick_gpu)
    if [ -n "$g" ]; then
      mkdir -p $d
      echo "$(date -Iseconds) $arm seed $s -> GPU $g"
      OOM_GUARD_BALLAST_GB=14 OOM_GUARD=1 MAX_RESUMES=30 setsid nohup scripts/run_resumable.sh $g $d $BASE --train-seed $s $extra > $d/launch.out 2>&1 &
      sleep 90; break
    fi
    echo "$(date -Iseconds) $arm seed $s waiting for a card that passes the gate"; sleep 300
  done
done
echo "$(date -Iseconds) stage $STAGE: all four runs launched"
