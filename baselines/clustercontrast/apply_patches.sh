#!/usr/bin/env bash
# apply_patches.sh [dest]  : copy upstream/ to dest (default: ./build) and apply patches/*.patch (see ../apply_patches_common.sh)
exec "$(dirname "$0")/../apply_patches_common.sh" "$(dirname "$0")" "${1:-$(dirname "$0")/build}"
