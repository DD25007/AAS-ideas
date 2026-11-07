#!/usr/bin/env bash
# Post-hoc gate for an M_LF run (seeds 1-3; also usable for 0): the epoch-20 in-run question list equals an offline replay on the K-R ep20 dump (max |dP| <= 1e-12).  CPU only.
# usage: posthoc_gate.sh <seed>  (run from the code tree);  snapshot of the run's LF cache (hard links, no half-written chunk) -> replay -> check.  -> runs/M_LF/s<S>/posthoc_g_on.json
set -uo pipefail
S=${1:?seed}; R=/bhallukah/dd25007/phaseV2/runs/M_LF/s$S; source /bhallukah/dd25007/phaseV/env.sh
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
SNAP=$R/lf_cache_snapshot_ep20; rm -rf $SNAP; mkdir -p $SNAP
for f in $R/lf_cache/chunk_*.npz; do case $f in *.tmp.npz) ;; *) ln $f $SNAP/;; esac; done
$PY tools/partner_v/g_on_offline.py $S 20 $SNAP > $R/posthoc_offline.log 2>&1
$PY tools/partner_v2/g_on_check_v2.py $S 20 $R $SNAP > $R/posthoc_check.log 2>&1
tail -3 $R/posthoc_check.log
