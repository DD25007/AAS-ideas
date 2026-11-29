#!/bin/bash
# run_slurm.sh <spec.json> [--dry-run]   one Slurm job = one Phase UB run.
#   On the login node: builds the per-slice sbatch options from the spec (slice: small|medium|full, time: HH:MM:SS or D-HH:MM:SS) and submits THIS script; prints the job id.
#   Inside the job (SLURM_JOB_ID set): sources activate_env.sh + dgx_paths.sh and execs ub_dgx_job.py (so --signal=B:USR1 reaches it).
# Never --dependency, never arrays; CUDA_VISIBLE_DEVICES is Slurm's.
set -euo pipefail
H=/home/dd25007/dgx_setup/ub_dgx
SPEC=$(readlink -f "${1:?spec.json}")
if [ -n "${SLURM_JOB_ID:-}" ] && [ "${UB_SUBMIT:-0}" != "1" ]; then
  source /home/dd25007/dgx_setup/activate_env.sh
  source $H/dgx_paths.sh
  echo "$(date +%FT%T) job $SLURM_JOB_ID restart ${SLURM_RESTART_COUNT:-0} on $(hostname) partition $SLURM_JOB_PARTITION CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES cpus=$(nproc) spec=$SPEC"
  exec python -u $H/ub_dgx_job.py "$SPEC"
fi
read -r SLICE TIME OUT NAME SIG < <(python3 -I - "$SPEC" <<'EOF'
import json, sys, os
s = json.load(open(sys.argv[1]))
assert s["slice"] in ("small", "medium", "full"), s["slice"]
ub = os.environ.get("UB_ROOT", "/home/dd25007/research/phaseUB_dgx")          # live run root on /home: nothing is written to /bhallukah during training
out = s.get("out") or f"{ub}/{s.get('part','part1')}/{s['base']}/{s['recipe']}/{s.get('mode','off')}/s{s['seed']}"
assert out.startswith(ub.rstrip("/") + "/") and not out.startswith("/bhallukah/"), "output must be under the DGX live UB root: " + out
print(s["slice"], s["time"], out, s.get("name") or f"ub_{s['base']}_{s['recipe']}_{s.get('mode','off')}_s{s['seed']}", int(s.get("signal_s", 600)))
EOF
)
case $SLICE in
  small)  P=small-b200;  Q=qos_small;  G=gpu:nvidia_b200_1g.45gb:1; C=6;  M=48G ;;
  medium) P=medium-b200; Q=qos_medium; G=gpu:nvidia_b200_3g.90gb:1; C=12; M=96G ;;
  full)   P=full-b200;   Q=qos_full;   G=gpu:nvidia_b200:1;         C=24; M=192G ;;
esac
ARGS=(--job-name="$NAME" --partition=$P --qos=$Q --gres=$G --cpus-per-task=$C --mem=$M --time="$TIME" --requeue --signal=B:USR1@$SIG
      --open-mode=append --output="$OUT/slurm_%j.log" --export=ALL,UB_SUBMIT=0)
if [ "${UB_DGX_SBATCH_MINIMAL:-0}" = "1" ]; then ARGS=(--job-name="$NAME" --partition=$P --qos=$Q --gres=$G --cpus-per-task=$C --mem=$M --time="$TIME" --output="$OUT/slurm_%j.log"); fi   # debug only
if [ "${2:-}" = "--dry-run" ]; then echo "sbatch ${ARGS[*]} $H/run_slurm.sh $SPEC"; exit 0; fi
mkdir -p "$OUT"
sbatch --parsable "${ARGS[@]}" "$H/run_slurm.sh" "$SPEC"
