#!/usr/bin/env bash
# Phase K-R: launch the remaining segment replays one per free card (16 GiB, no live slot, no beca-al process; tools/partner_e1/common.sh pick_gpu), 5-min poll.
#   setsid nohup tools/partner_k/launch_queue.sh > /bhallukah/dd25007/phaseK/dump/queue.log 2>&1 &
set -u
cd "$(dirname "$0")/../.."
. tools/partner_e1/common.sh
for job in "0 30" "0 40" "1 20" "1 30" "1 40" "2 20" "2 30" "2 40" "3 20" "3 30" "3 40"; do
  set -- $job; s=$1; e=$2
  [ -e /bhallukah/dd25007/phaseK/dump/replay/s${s}_ep${e}/attempt.log ] && { echo "s$s ep$e already launched"; continue; }
  while true; do
    g=$(pick_gpu)
    if [ -n "$g" ]; then
      echo "$(date -Iseconds) s$s ep$e -> GPU $g"
      setsid nohup tools/partner_k/replay_segment.sh $g $s $e > /bhallukah/dd25007/phaseK/dump/launch_s${s}_ep${e}.out 2>&1 &
      sleep 120; break
    fi
    echo "$(date -Iseconds) s$s ep$e waiting for a card"; sleep 300
  done
done
echo "$(date -Iseconds) all launched"
