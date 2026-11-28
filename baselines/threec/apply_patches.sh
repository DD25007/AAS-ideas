#!/usr/bin/env bash
# apply_patches.sh [dest]: copy upstream/ to dest (default ./build), apply patches/*.patch, then compile the two Cython extensions (adapter/build_ext.py, Cython only at build time)
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd); D=${1:-$H/build}
"$H/../apply_patches_common.sh" "$H" "$D" "${2:-99}"
source "${UB_PHASEV_ENV:-/bhallukah/dd25007/phaseV/env.sh}"      # dgx-b200: DGX copy of env.sh via UB_PHASEV_ENV
$PY "$H/adapter/build_ext.py" "$D" | tail -2
