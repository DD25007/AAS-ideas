#!/usr/bin/env bash
# Phase V1 A (addendum 1): extract on ONE card, serially: dino (DINOv2-L, A0 measurement) -> b (osnet) -> dinos -> dinob -> in224 (first 2,048 images only: peak memory / time and a consistency check against idea-2's cache).
# Card gate: >= 16 GiB free (no earlier measured peak) and no AAS-ideas* process on it.  Views whose .npy.json exists are skipped.
source /bhallukah/dd25007/phaseV/env.sh
cd "$(dirname "$0")/../.."
. tools/partner_cre/cards.sh
mkdir -p $PV/views $PV/logs
until [ -f $PV/views/dino.npy.json ]; do sleep 30; done      # the first extraction job (dino) was started by the earlier version of this script and is still holding its card
until G=$(NEED_MIB=16384 pick_card); [ -n "$G" ]; do sleep 120; done
export CUDA_VISIBLE_DEVICES=$G
echo "$(date -Iseconds) extraction on card $G" >> $PV/logs/extract.log
for v in dino b dinos dinob in224; do
  L=""; [ $v = in224 ] && L="--limit 2048"
  [ -f $PV/views/$v.npy.json ] || [ -f $PV/views/${v}_limit2048.npy.json ] && continue
  $PY -u tools/partner_v/extract_views.py --view $v $L --out $PV/views > $PV/logs/extract_$v.log 2>&1
  echo "$(date -Iseconds) view $v exit $?" >> $PV/logs/extract.log
done
echo "$(date -Iseconds) extraction finished" >> $PV/logs/extract.log; touch $PV/views/EXTRACT_DONE
