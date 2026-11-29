# shared by the E1 launchers: card gate (>= MINFREE MiB free, no live slot lock in BECA_LOCK_DIR, no beca-al process on the card)
export BECA_LOCK_DIR=/bhallukah/dd25007/gpu_locks
beca_gpus() {
  nvidia-smi --query-gpu=index,gpu_bus_id --format=csv,noheader | tr -d ' ' > /tmp/busmap.$$
  for l in $(nvidia-smi --query-compute-apps=gpu_bus_id,pid --format=csv,noheader | tr -d ' '); do
    bus=${l%,*}; pid=${l#*,}
    case "$(readlink /proc/$pid/cwd 2>/dev/null)" in *beca-al*) grep ",$bus\$" /tmp/busmap.$$ | cut -d, -f1;; esac
  done | sort -u
  rm -f /tmp/busmap.$$
}
pick_gpu() {
  local busy beca g free
  busy=$(python3 scripts/gpu_locks.py busy); beca=$(beca_gpus)
  for g in 0 1 2 3 4 5 6 7; do
    echo " $busy " | grep -q " $g " && continue
    echo "$beca" | grep -qx "$g" && continue
    free=$(nvidia-smi --id=$g --query-gpu=memory.free --format=csv,noheader,nounits)
    [ "$free" -ge ${MINFREE:-16384} ] && { echo $g; return; }
  done
}
declare -A CAP=([0]=67358 [1]=68413 [2]=66129 [3]=67358)      # C0 same-seed totals
arm_flags() {   # arm seed run_dir_state -> flags
  local arm=$1 s=$2 state=$3
  local f="--merge-queries ${FUSE_MODE:-fuse_u} --merge-q-per-cycle 1250 --consam-cycle0-cut 5000 --human-pair-cap ${CAP[$s]} --merge-state-dir $state"
  [ "$arm" = M_FR ] && f="$f --merge-routing yield"
  echo "$f"
}
