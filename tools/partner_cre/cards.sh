# Phase CR-E card gate (no lock directory, per the prereg): a card is eligible iff its free memory >= NEED_MIB (the job's measured peak + 2 GiB) and no process of any
# /storage/dd25007/AAS-ideas* worktree (this repo's jobs, and the AAS-ideas Stage 2 jobs) is running on it.  Other projects' processes only matter through the free memory.
#   . tools/partner_cre/cards.sh ; NEED_MIB=18432 pick_card     -> prints the lowest eligible card index (or nothing);  repo_cards -> cards held by AAS-ideas* jobs
repo_cards() {
  local map l bus pid
  map=$(mktemp); nvidia-smi --query-gpu=index,gpu_bus_id --format=csv,noheader | tr -d ' ' > $map
  for l in $(nvidia-smi --query-compute-apps=gpu_bus_id,pid --format=csv,noheader | tr -d ' '); do
    bus=${l%,*}; pid=${l#*,}
    case "$(readlink /proc/$pid/cwd 2>/dev/null)" in /storage/dd25007/AAS-ideas*) grep ",$bus\$" $map | cut -d, -f1;; esac
  done | sort -u
  rm -f $map
}
pick_card() {
  local mine g free
  mine=$(repo_cards)
  for g in 0 1 2 3 4 5 6 7; do
    echo "$mine" | grep -qx "$g" && continue
    free=$(nvidia-smi --id=$g --query-gpu=memory.free --format=csv,noheader,nounits)
    [ "$free" -ge "${NEED_MIB:?NEED_MIB}" ] && { echo $g; return; }
  done
}
