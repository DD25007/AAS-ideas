#!/usr/bin/env bash
# Sampler-fixed gates: 4 short runs, one per card (queue waits for a card that passes the gate).
#   G_C0_off  : C0 seed 0, flag off, stopped after epoch 10      (vs P2b_full_gate, bit-identical to the archived C0 s0)
#   G_MFU_off : M_FU seed 0, flag off, stopped after epoch 10    (vs E1 M_FU s0)
#   S_C0_on   : C0 seed 0, --consam-fixes, stopped after epoch 0 (smoke)
#   S_MFU_on  : M_FU seed 0, --consam-fixes, stopped after epoch 0 (smoke)
#   setsid nohup tools/sampler_fixed/launch_gates.sh > /bhallukah/dd25007/phaseSF/logs/launch_gates.log 2>&1 &
set -u
cd /storage/dd25007/AAS-ideas
. tools/partner_e1/common.sh
G=/bhallukah/dd25007/phaseSF/gates
mkdir -p $G /bhallukah/dd25007/phaseSF/logs
BASE="-d wildlife --subset combined -s ConSam --seed 1 --split-seed 0 --canonical-pairs --data-dir /storage/dd25007/AAS-ideas/dataroot -j 6 --deterministic --train-seed 0 --fast-rerank"
MFU="--merge-cycles 1,2,3,4 --merge-queries fuse_u --merge-q-per-cycle 1250 --consam-cycle0-cut 5000 --human-pair-cap 67358"
launch() {   # name extra-args...
  local name=$1; shift; local d=$G/$name
  [ -f $d/wrapper.log ] && { echo "$name already launched"; return; }
  while true; do
    g=$(pick_gpu)
    if [ -n "$g" ]; then
      mkdir -p $d
      echo "$(date -Iseconds) $name -> GPU $g"
      OOM_GUARD_BALLAST_GB=14 OOM_GUARD=1 MAX_RESUMES=0 setsid nohup scripts/run_resumable.sh $g $d "$@" > $d/launch.out 2>&1 &
      sleep 90; return
    fi
    echo "$(date -Iseconds) $name waiting for a card"; sleep 300
  done
}
launch S_C0_on   $BASE --stop-after-epoch 0 --consam-fixes
launch S_MFU_on  $BASE $MFU --merge-state-dir $G/S_MFU_on/state --stop-after-epoch 0 --consam-fixes
launch G_C0_off  $BASE --stop-after-epoch 10
launch G_MFU_off $BASE $MFU --merge-state-dir $G/G_MFU_off/state --stop-after-epoch 10
echo "$(date -Iseconds) all four gate runs launched"
