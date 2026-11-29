#!/usr/bin/env bash
# gates D0, G1, G2 for one replayed state; the K arms (k1, k2, k2img, k4) only when all three pass.  usage: process_state.sh <seed> <epoch>
set -u
cd "$(dirname "$0")/../.."
s=$1; e=$2; PH=/bhallukah/dd25007/phaseK; R=$PH/dump/replay/s${s}_ep${e}
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
PY=/storage/dd25007/conda_envs/hitl/bin/python
[ "$(cat $R/exit_code 2>/dev/null)" = 0 ] || { echo "s$s ep$e: replay not finished OK"; exit 1; }
$PY tools/partner_k/d0_check.py $s $e > $PH/d0_s${s}_ep${e}.log 2>&1
$PY tools/partner_k/g1.py $s $e > $PH/g1_s${s}_ep${e}.log 2>&1
$PY tools/partner_k/g2.py $s $e > $PH/g2_s${s}_ep${e}.log 2>&1
d0=$($PY -c "import json;print(json.load(open('$R/d0.json'))['D0_pass'])" 2>/dev/null)
g1=$($PY -c "import json;print(json.load(open('$PH/g1_s${s}_ep${e}.json'))['G1_pass_fallback'])" 2>/dev/null)
g2=$($PY -c "import json;print(json.load(open('$PH/g2_s${s}_ep${e}.json'))['G2_pass'])" 2>/dev/null)
echo "s$s ep$e: D0=$d0 G1(fallback-or-better)=$g1 G2=$g2" | tee $PH/gates_s${s}_ep${e}.txt
if [ "$d0" = True ] && [ "$g1" = True ] && [ "$g2" = True ]; then
  for k in k1 k2 k2img k4; do $PY tools/partner_k/$k.py $s $e > $PH/${k}_s${s}_ep${e}.log 2>&1; done
  echo "s$s ep$e: K arms done" >> $PH/gates_s${s}_ep${e}.txt
else
  echo "s$s ep$e: GATE FAILED, K arms not run" >> $PH/gates_s${s}_ep${e}.txt
fi
