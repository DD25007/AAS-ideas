#!/usr/bin/env bash
# apply_patches.sh [dest]: copy upstream/ to dest (default ./build), apply patches/*.patch, then compile the two Cython extensions (adapter/build_ext.py, Cython only at build time)
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd); D=${1:-$H/build}
"$H/../apply_patches_common.sh" "$H" "$D" "${2:-99}"
source /bhallukah/dd25007/phaseV/env.sh
$PY "$H/adapter/build_ext.py" "$D" | tail -2
