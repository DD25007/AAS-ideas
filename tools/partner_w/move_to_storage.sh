#!/usr/bin/env bash
# 14 Nov 2026, after the /bhallukah (NFS) hang of 10-14 Nov: move the arm runs that are not nearly done onto /storage.
#   - stops MY scheduler (checked by command line) and the wrapper process groups of the listed jobs (checked by cwd under /storage/dd25007/AAS-ideas-w-a); never pkill/killall
#   - fresh runs (started < 1 h ago): the old run dir is renamed *.nfs_aborted_14nov, the new run dir is created on /storage, runs/<arm>/s<S> becomes a symlink to it; the run restarts from scratch there
#   - runs with resume files (Q15_s0, Q15_s2): the run dir is COPIED to /storage (cp -a), the old one renamed, symlink as above; the wrapper resumes from its newest resume file (same as any restart)
#   - sets ARM_TREE to the tree whose run_job.sh puts TMPDIR on /storage (training path identical to 2b1d65c), restarts the scheduler (it reaps the killed jobs as pending and relaunches them)
set -u
PW=/bhallukah/dd25007/phaseW; ST=/storage/dd25007/phaseW_runs; TREE_OLD=/storage/dd25007/AAS-ideas-w-a; TREE_NEW=/storage/dd25007/AAS-ideas-w-b
SCHED=${1:?scheduler pid}; shift
own() { [ "$(readlink /proc/$1/cwd 2>/dev/null)" = "$TREE_OLD" ] || [ "$(readlink /proc/$1/cwd 2>/dev/null)" = "/storage/dd25007/AAS-ideas-w" ]; }
tr '\0' ' ' < /proc/$SCHED/cmdline | grep -q "tools/partner_w/sched.py" || { echo "pid $SCHED is not my scheduler"; exit 2; }
kill -TERM $SCHED; for i in $(seq 1 30); do kill -0 $SCHED 2>/dev/null || break; sleep 1; done; kill -0 $SCHED 2>/dev/null && { echo "scheduler did not stop"; exit 3; }
echo "scheduler $SCHED stopped"
# jobs: "<arm> <seed> <wrapper pid> <mode: fresh|resume>"
for j in "$@"; do
  set -- $(echo $j | tr ',' ' '); arm=$1; s=$2; pid=$3
  own $pid || { echo "wrapper $pid ($arm s$s) is not mine (cwd $(readlink /proc/$pid/cwd)); skipping everything for it"; continue; }
  [ "$(ps -o pgid= -p $pid | tr -d ' ')" = "$pid" ] || { echo "wrapper $pid is not a group leader; skip"; continue; }
  kill -TERM -$pid; echo "TERM group $pid ($arm s$s)"
done
sleep 20
for p in /proc/[0-9]*; do q=${p#/proc/}; c=$(readlink $p/cwd 2>/dev/null); [ "$c" = "$TREE_OLD" ] || continue; a=$(tr '\0' ' ' < $p/cmdline 2>/dev/null | cut -c1-200); echo "$q $a"; done > /tmp/claude-40294/after_kill.txt
echo "processes with cwd = $TREE_OLD after the kill (the ones that remain are the jobs left running, e.g. Q30_s1):"; cat /tmp/claude-40294/after_kill.txt | grep -E "logs-dir|run_job" | cut -c1-170
