#!/usr/bin/env bash
# Phase CR-E pipeline (detached; no human polling): gates -> checks -> measured peak -> 4 arm runs -> evaluation.  STOPS (writes STOPPED, launches nothing more) if a gate fails or a gate job gives up.
# Assumes `launch_queue.sh gate_off:0 gate_on:0` is already running.  Final report and commit are written by hand after /bhallukah/dd25007/phaseCRE/PIPELINE_DONE appears.
cd "$(dirname "$0")/../.."
B=/bhallukah/dd25007/phaseCRE; LOG=$B/logs/pipeline.log; PY=/storage/dd25007/conda_envs/hitl/bin/python
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
say() { echo "$(date -Iseconds) $*" >> $LOG; }
stop() { say "STOPPED: $*"; echo "$*" > $B/STOPPED; exit 1; }
for g in g_off g_on; do
  until [ -f $B/gates/${g}_s0_ep20/run.done ]; do sleep 120; done
  [ "$(cat $B/gates/${g}_s0_ep20/run.done)" = GATE_SEGMENT_DONE ] || stop "$g segment did not finish ($(cat $B/gates/${g}_s0_ep20/run.done))"
done
say "gate segments finished; running the checks"
$PY tools/partner_cre/g_off_check.py 0 20 > $B/logs/g_off_check.log 2>&1
$PY tools/partner_cre/g_on_check.py 0 20 > $B/logs/g_on_check.log 2>&1
$PY - <<'PYEOF' || stop "a gate failed (see gates/g_off_s0_ep20/g_off.json, gates/g_on_s0_ep20/g_on.json)"
import json, sys
a = json.load(open("/bhallukah/dd25007/phaseCRE/gates/g_off_s0_ep20/g_off.json"))["G_off_pass"]; b = json.load(open("/bhallukah/dd25007/phaseCRE/gates/g_on_s0_ep20/g_on.json"))["G_on_pass"]
print("G-off", a, "G-on", b); sys.exit(0 if (a and b) else 1)
PYEOF
say "G-off PASS, G-on PASS"
$PY - <<'PYEOF'
import glob, json, math
B = "/bhallukah/dd25007/phaseCRE"; out = {}
for g in ("g_off", "g_on"):
    d = f"{B}/gates/{g}_s0_ep20"; v = [int(l.split(",")[1]) for l in open(f"{d}/vram.csv")]
    m = [json.load(open(f)) for f in glob.glob(f"{d}/memlog_attempt*.json")]
    out[g] = dict(nvidia_smi_peak_mib=max(v), torch_max_reserved_mib=max(x["torch_max_reserved_mib"] for x in m), torch_max_allocated_mib=max(x["torch_max_allocated_mib"] for x in m))
peak = max(o["nvidia_smi_peak_mib"] for o in out.values()); out["measured_peak_mib"] = peak; out["need_mib"] = peak + 2048
json.dump(out, open(f"{B}/measured_peak.json", "w"), indent=1); open(f"{B}/need_mib", "w").write(str(peak + 2048)); print(out)
PYEOF
say "measured peak -> need_mib $(cat $B/need_mib)"
tools/partner_cre/launch_queue.sh arm:0 arm:1 arm:2 arm:3 >> $B/logs/pipeline.log 2>&1
for s in 0 1 2 3; do until [ -f $B/runs/M_CR2/s$s/run.done ]; do sleep 300; done; say "arm s$s: $(cat $B/runs/M_CR2/s$s/run.done)"; done
for s in 0 1 2 3; do [ "$(cat $B/runs/M_CR2/s$s/run.done)" = RUN_DONE ] || stop "arm s$s did not finish"; done
$PY tools/partner_cre/evaluate.py > $B/evaluate.txt 2>&1 || stop "evaluate.py failed (see evaluate.txt)"
say "evaluation written"; date -Iseconds > $B/PIPELINE_DONE
