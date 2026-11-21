#!/usr/bin/env bash
exec "$(dirname "$0")/../apply_patches_common.sh" "$(dirname "$0")" "${1:-$(dirname "$0")/build}" "${2:-99}"
