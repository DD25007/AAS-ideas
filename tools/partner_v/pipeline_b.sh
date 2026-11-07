#!/usr/bin/env bash
# Phase V1 B-prep pipeline (detached; nobody polls it).  A card is eligible iff its free memory >= the job's need (measured peak + 2 GiB) and no AAS-ideas* process runs on it
# (one job of this repo per card, no lock directory).  Steps:
#   G-off segment (flag off)         [background; needs 33,058 MiB = CR-E's measured peak of the same job (31,010) + 2 GiB]
#   matcher check vs LF0 (500 pairs) -> seed the cache with LF0's stored pairs iff all 500 counts are equal
#   match the pairs G-on needs (s0 ep20 candidates + R1 answered pairs): 3 shards on 3 cards, each retried on failure
#   G-on segment (flag on; 33,058 MiB, the larger of CR-E's two measured peaks)
#   checks: g_off_check, g_on_offline (real cache), g_on_check, measured peaks.  Writes $PV/PIPELINE_B_DONE (or $PV/STOPPED_B).
source /bhallukah/dd25007/phaseV/env.sh
cd "$(dirname "$0")/../.."
. tools/partner_cre/cards.sh
until [ -f $PV/views/EXTRACT_DONE ]; do sleep 30; done      # the extraction job holds a card between views; picking before it ends could double-book that card
G=$PV/gates; L=$PV/logs; mkdir -p $G $L $PV/lf_cache $PV/lf_shards $PV/lf_verify
LOG=$L/pipeline_b.log; say() { echo "$(date -Iseconds) $*" >> $LOG; }
stop() { say "STOPPED: $*"; echo "$*" > $PV/STOPPED_B; exit 1; }
# claimed cards: a card is claimed from the moment run_job picks it until its job exits (a job shows up in nvidia-smi only after its start-up, which is when the first double booking happened)
mkdir -p $L/claims
pick_unclaimed() {   # $1 = NEED_MIB -> lowest card with enough free memory, no AAS-ideas* process on it, and no live claim
  local g mine pid; mine=$(repo_cards)
  for g in 0 1 2 3 4 5 6 7; do
    echo "$mine" | grep -qx "$g" && continue
    pid=$(cat $L/claims/$g 2>/dev/null); [ -n "$pid" ] && kill -0 $pid 2>/dev/null && continue
    [ "$(nvidia-smi --id=$g --query-gpu=memory.free --format=csv,noheader,nounits)" -ge "$1" ] && { echo $g; return; }
  done
}
# run_job NEED MAXTRY NAME cmd...   ("@GPU@" in cmd is replaced by the picked card).  Picks a card under a lock, starts the job there, waits 100 s so nvidia-smi shows it before the next pick.
run_job() {
  local need=$1 maxtry=$2 name=$3; shift 3; local try=0 g pid args a ex
  while [ $try -lt $maxtry ]; do
    exec 9>$L/pick.lock; flock 9
    while :; do g=$(pick_unclaimed $need); [ -n "$g" ] && break; sleep 60; done
    say "$name try $try -> card $g (free $(nvidia-smi --id=$g --query-gpu=memory.free --format=csv,noheader,nounits) MiB, need $need)"
    args=(); for a in "$@"; do args+=("${a//@GPU@/$g}"); done
    CUDA_VISIBLE_DEVICES=$g "${args[@]}" > $L/job_${name}_try$try.log 2>&1 & pid=$!; echo $pid > $L/claims/$g
    sleep 100; flock -u 9; exec 9>&-
    wait $pid; ex=$?; say "$name try $try exit $ex"
    [ $ex -eq 0 ] && return 0
    try=$((try+1)); sleep 120
  done
  return 1
}
# 1. G-off (flag off) in the background; run_segment.sh restarts a failed attempt itself
( run_job 33058 1 g_off tools/partner_v/run_segment.sh gate_off @GPU@ 0 ) &
# 2. matcher check against LF0's stored counts (500 of its own pairs)
echo -n > $PV/lf_verify/empty.npy.txt; $PY -c "import numpy as np; np.save('$PV/lf_verify/empty.npy', np.zeros((0,2),np.int64))"
run_job 16384 5 verify $PY -u tools/partner_v/lf_match_pairs.py --pairs $PV/lf_verify/empty.npy --cache $PV/lf_verify --verify-lf0 500 || stop "matcher check did not run"
$PY - <<'PYEOF' || say "matcher counts differ from LF0 on the sample: the cache is NOT seeded with LF0's pairs"
import json, sys
r = json.load(open("/bhallukah/dd25007/phaseV/lf_verify/verify_lf0.json")); print(r)
sys.exit(0 if (r["matches_equal"] == r["n"] and r["inliers_equal"] == r["n"]) else 1)
PYEOF
if $PY -c "import json,sys; r=json.load(open('$PV/lf_verify/verify_lf0.json')); sys.exit(0 if (r['matches_equal']==r['n'] and r['inliers_equal']==r['n']) else 1)"; then
  $PY tools/partner_v/seed_lf_cache.py $PV/lf_cache >> $LOG 2>&1; say "cache seeded with LF0's stored pairs (500/500 equal on the sample)"
fi
NEED_MATCH=$($PY -c "import json; r=json.load(open('$PV/lf_verify/verify_lf0.json')); print(int(max(r['nvidia_smi_peak_mib'], r['peak_reserved_gib']*1024))+2048)")
say "matcher need_mib $NEED_MATCH"
# 3. pairs G-on needs, 3 shards
$PY tools/partner_v/prep_pairs.py $PV/lf_cache $PV/lf_shards 3 >> $LOG 2>&1 || stop "prep_pairs failed"
SH=()
for i in 0 1 2; do
  ( run_job $NEED_MATCH 30 match$i $PY -u tools/partner_v/lf_match_pairs.py --pairs $PV/lf_shards/todo_shard$i.npy --cache $PV/lf_cache --chunk 2000 ) &
  SH+=($!); sleep 5
done
for p in "${SH[@]}"; do wait $p || stop "a matcher shard gave up"; done
say "matching finished"
# 4. G-on (flag on)
run_job 33058 1 g_on tools/partner_v/run_segment.sh gate_on @GPU@ 0
for g in off on; do [ "$(cat $G/g_${g}_s0_ep20/run.done 2>/dev/null)" = GATE_SEGMENT_DONE ] || stop "G-$g segment did not finish ($(cat $G/g_${g}_s0_ep20/run.done 2>/dev/null))"; done
say "both segments finished; checks"
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
$PY tools/partner_v/g_off_check.py 0 20 > $L/g_off_check.log 2>&1
$PY tools/partner_v/g_on_offline.py 0 20 $PV/lf_cache > $L/g_on_offline.log 2>&1
$PY tools/partner_v/g_on_check.py 0 20 > $L/g_on_check.log 2>&1
$PY - <<'PYEOF'
import glob, json
B = "/bhallukah/dd25007/phaseV"; out = {}
for g in ("g_off", "g_on"):
    d = f"{B}/gates/{g}_s0_ep20"; v = [int(l.split(",")[1]) for l in open(f"{d}/vram.csv")]
    m = [json.load(open(f)) for f in glob.glob(f"{d}/memlog_attempt*.json")]
    out[g] = dict(nvidia_smi_peak_mib=max(v), torch_max_reserved_mib=max(x["torch_max_reserved_mib"] for x in m), torch_max_allocated_mib=max(x["torch_max_allocated_mib"] for x in m))
json.dump(out, open(f"{B}/measured_peak_gates.json", "w"), indent=1); print(out)
PYEOF
say "checks written"; date -Iseconds > $PV/PIPELINE_B_DONE
