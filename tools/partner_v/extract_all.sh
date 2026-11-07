#!/usr/bin/env bash
# Phase V1 A: extract the four frozen views serially on ONE card (card gate: >= 16 GiB free [no earlier measured peak] and no AAS-ideas* process on it).
source /bhallukah/dd25007/phaseV/env.sh
cd "$(dirname "$0")/../.."
. tools/partner_cre/cards.sh
mkdir -p $PV/views $PV/logs
until G=$(NEED_MIB=16384 pick_card); [ -n "$G" ]; do sleep 120; done
export CUDA_VISIBLE_DEVICES=$G
echo "$(date -Iseconds) extraction on card $G" >> $PV/logs/extract.log
for v in dino a a2 b; do
  [ -f $PV/views/$v.npy.json ] && continue
  $PY -u tools/partner_v/extract_views.py --view $v --out $PV/views > $PV/logs/extract_$v.log 2>&1
  echo "$(date -Iseconds) view $v exit $?" >> $PV/logs/extract.log
done
echo "$(date -Iseconds) extraction finished" >> $PV/logs/extract.log; touch $PV/views/EXTRACT_DONE
