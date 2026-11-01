#!/usr/bin/env bash
# run `python <script> <seed> <epoch>` on the 12 states in parallel (CPU only, 1 BLAS thread each unless THREADS is set).  usage: run_states.sh <script.py> [tag]
cd "$(dirname "$0")/../.."
sc=$1; tag=${2:-$(basename $sc .py)}
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=${THREADS:-1} OPENBLAS_NUM_THREADS=${THREADS:-1} MKL_NUM_THREADS=${THREADS:-1} PYTHONHASHSEED=0
mkdir -p /bhallukah/dd25007/phaseCR/logs
for s in 0 1 2 3; do for e in 20 30 40; do
  /storage/dd25007/conda_envs/hitl/bin/python $sc $s $e > /bhallukah/dd25007/phaseCR/logs/${tag}_s${s}_ep${e}.log 2>&1 &
done; done; wait
