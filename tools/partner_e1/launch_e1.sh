#!/usr/bin/env bash
# Launch the 8 E1 runs (M_FU = fusion only, M_FR = fusion + routing; seeds 0-3), interleaved in the queue (s0 FU, s0 FR, s1 FU, ...), detached, resumable, slot-locked.
#   setsid nohup tools/partner_e1/launch_e1.sh > /bhallukah/dd25007/phaseE1/logs/launch_e1.log 2>&1 &
# Card gate before every launch (tools/partner_e1/common.sh); the queue waits (5 min poll) for a card.  The OOM guard (ballast + retry of the re-ranking call, no effect on any number) is on.
set -u
cd /storage/dd25007/AAS-ideas
. tools/partner_e1/common.sh
OUTR=/bhallukah/dd25007/phaseE1/runs
for s in 0 1 2 3; do
  for arm in M_FU M_FR; do
    d=$OUTR/$arm/s$s
    [ -f $d/wrapper.log ] && { echo "$arm seed $s already launched"; continue; }
    while true; do
      g=$(pick_gpu)
      if [ -n "$g" ]; then
        mkdir -p $d
        echo "$(date -Iseconds) $arm seed $s -> GPU $g"
        OOM_GUARD_BALLAST_GB=14 OOM_GUARD=1 setsid nohup scripts/run_resumable.sh $g $d -d wildlife --subset combined -s ConSam --seed 1 --split-seed 0 --canonical-pairs \
          --data-dir /storage/dd25007/AAS-ideas/dataroot -j 6 --deterministic --train-seed $s --fast-rerank --merge-cycles 1,2,3,4 \
          $(arm_flags $arm $s /bhallukah/dd25007/phaseE1/state/${arm}_s$s) > $d/launch.out 2>&1 &
        sleep 90                      # let the slot lock settle before the next pick
        break
      fi
      echo "$(date -Iseconds) $arm seed $s waiting for a card that passes the gate"; sleep 300
    done
  done
done
echo "$(date -Iseconds) all eight runs launched"
