#!/usr/bin/env bash
# apply_patches_common.sh <base dir> <dest>  : copy <base dir>/upstream to <dest> (if dest does not exist) and apply <base dir>/patches/*.patch in name order with `patch -p1`.
# the copy leaves out weight files (*.pth, *.pth.tar: the bases load ImageNet weights from the torchvision cache) and figs/; <dest> is a COPY; upstream/ is never touched.  Exit non-zero when any patch does not apply cleanly.
set -euo pipefail
B=$(cd "$1" && pwd); D=${2:?dest}; UPTO=${3:-99}
if [ ! -e "$D" ]; then mkdir -p "$(dirname "$D")"; mkdir -p "$D" && (cd "$B/upstream" && tar --exclude="*.pth" --exclude="*.pth.tar" --exclude="__pycache__" --exclude="*.pyc" --exclude=figs -cf - .) | (cd "$D" && tar -xf -); fi
for p in "$B"/patches/*.patch; do
  [ -e "$p" ] || continue
  n=$(basename "$p" | cut -c1-2); [ "$((10#$n))" -le "$UPTO" ] || continue
  patch -p1 -d "$D" --no-backup-if-mismatch -s < "$p" && echo "applied $(basename "$p")"
done
