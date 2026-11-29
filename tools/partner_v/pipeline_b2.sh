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
# (extraction finished long ago)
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
# Re-run after the first pipeline failed in both gate segments: MegaDescriptor-L-224 was missing from the redirected HF cache (copied in now).
# Matching already finished in the first run; G-off and G-on run now, each on its own card, in parallel.
( run_job 33058 1 g_off tools/partner_v/run_segment.sh gate_off @GPU@ 0 ) &
A=$!; sleep 5
( run_job 33058 1 g_on tools/partner_v/run_segment.sh gate_on @GPU@ 0 ) &
B=$!; wait $A; wait $B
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
