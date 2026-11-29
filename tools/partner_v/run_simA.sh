#!/usr/bin/env bash
# Part A simulations (CPU only; waits for the view extraction): 12 K-R states x 7 arms + 4 R1 states, one process each, single-threaded BLAS.
source /bhallukah/dd25007/phaseV/env.sh
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
until [ -f $PV/views/EXTRACT_DONE ]; do sleep 20; done
mkdir -p $PV/simA $PV/logs/simA
( for s in 0 1 2 3; do for e in 20 30 40; do echo "tools/partner_v/simA_state.py $s $e"; done; echo "tools/partner_v/simA_r1.py $s"; done ) | xargs -P 16 -I{} bash -c '$PY -u {} > $PV/logs/simA/$(echo {} | tr " /" "__").log 2>&1'
$PY tools/partner_v/aggregate_A.py > $PV/logs/simA/aggregate.log 2>&1
touch $PV/simA/SIM_A_DONE
