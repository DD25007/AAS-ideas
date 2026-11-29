# ub_dgx: Phase UB on the DGX B200 (Slurm)

The files live in the run tree (`tools/partner_ub/dgx/`, branch dgx-b200); `~/dgx_setup/ub_dgx/` holds symlinks to them, plus data/, specs/, queues and logs.

## Files
| file | role |
|---|---|
| `dgx_paths.sh` | DGX path layout (UB_TREE, UB_ROOT, UB_DATA_ROOT, UB_POOL, UB_GALLERY_CACHE, UB_TORCH_HOME, HF_HOME, UB_PY, UB_TMPDIR …) read by branch `dgx-b200` |
| `phaseV_env_dgx.sh` | DGX copy of /bhallukah/dd25007/phaseV/env.sh (PY = hitl_b200, caches off phaseV); sourced by the 3C build |
| `data/pool_dgx.npz` | pool.npz with paths re-prefixed to ~/research/AAS-ideas/dataroot/wildlife (same order and count) |
| `env/` | DGX env spec: `hitl_b200.yml` (conda export), `hitl_b200_pip.txt` (pip freeze) |
| `run_slurm.sh <spec.json> [--dry-run]` | one Slurm job = one run: per-slice --partition/--qos/--gres/CPUs/mem, --time, --requeue, --signal=B:USR1@600; inside the job it sources the envs and execs ub_dgx_job.py |
| `ub_dgx_job.py` | job body: airawat's `run_job.Run` (command line, env, attempts, resume, eval, backup, run.done) minus card gate/claims; keeps Slurm's CUDA_VISIBLE_DEVICES; UB_BALLAST_GB unset; VRAM/RSS sampler; hang watchdog; `<run dir>/dgx_status.json` |
| `submitter.py` | fills each partition (one job per partition) from an ordered queue; re-submits failures (resume) up to 3 times; retries pending transfers; `full_extra` moves a not-yet-started base to a free whole B200 |
| `transfer.py <run dir>` | post step of a finished run: /home -> /bhallukah (ionice rsync, checksum dry-run 0 lines, `transferred` markers), then deletes the live copy |
| `test_launcher.py <scratch1> <scratch2>` | tests of transfer.py and the submitter state machine (Slurm stubbed) |
| `check_cmds.py` / `smoke_gates.py` / `make_queue_part1_256.py` | 29 Nov launch: line check vs airawat cmd.txt, smoke gates G1-G4, slot plan + queue |
| `make_queue.py` | builds a queue file |
| `qwatch.py` | queue monitor: free slots per partition, pending jobs, my jobs + UB run progress, submitter status (`watch -n 10 python3 -I qwatch.py`, or `--loop 30` in tmux) |
| `calib_compare.py` | ICE sq224 calibration report, DGX vs airawat (read only; `--allow-partial` = print only) → `/bhallukah/dd25007/phaseUB_dgx/calib_ice_sq224_report.md` |
| `queue_*.json` (+ `.state.json`) | queues and their state; `submitter.log` is the submitter's log |

## Submitter
```
# start (login node; it only calls squeue/sacct/sbatch)
tmux new -d -s ub_sub 'cd ~/dgx_setup/ub_dgx && source ~/dgx_setup/ub_dgx/dgx_paths.sh && python3 -I submitter.py --queue queue_part1_256.json --slices medium,small,full --interval 300'
tmux attach -t ub_sub          # detach: Ctrl-b d
tail -f ~/dgx_setup/ub_dgx/submitter.log
tmux kill-session -t ub_sub    # stop the submitter; running jobs keep running (scancel <id> to stop a job)
python3 -I submitter.py --queue Q --dry-run [--assume-free --slices medium,small]     # what it would submit
```
**Add a queue:** `python3 -I make_queue.py --base pplr --recipe sq224 --seeds 0,1,2,3 --slices medium,small --time medium=12:00:00,small=13:00:00 --env UB_MP_START=fork -o queue_X.json`.
Then add `"stall_min": N` per run (default 60) and start a submitter for it. A run keeps the slice type it first started on.
Run only one submitter per partition set: two submitters would both see a free partition.
**No self-blocking (29 Nov).** All slice types share the one node, and a pending job holds back later-submitted jobs whose time limit reaches past its planned start (seen 29 Nov 14:38-14:43: a small job waited behind another user's pending medium job). The submitter fills partitions with a free GPU of their type first, and when a job of ours could start now, it cancels any older pending job of ours that is only holding a place on a full slice type and queues it again behind (it loses its place to others who queued in between).

**State of a run:**
- `pending` → `running` (job id in `.state.json`) → `transfer_pending` (trained, copy not yet verified) → `done` (`<run dir>.transferred` exists). Smoke / `no_transfer` runs go straight to `done`.
- Anything else, including a TIMEOUT (exit 75) or a watchdog STALL (exit 76), is re-submitted with resume, at most 3 times; after that the run is `failed`.
- A wrapper GAVE_UP is final. If squeue / sacct cannot answer, nothing changes.

## Outputs (owner, 29 Nov 2026)
- **Live** run dir: `~/research/phaseUB_dgx/<part>/<base>/<recipe>/<mode>/s<seed>/` (UB_ROOT), the same layout as airawat's phaseUB. A run dir holds cmd.txt, wrapper.log, attempt_*.log, slurm_<job>.log, labels/, resume/, logs/, eval/, feats/, vram.csv, dgx_rss.csv, cgmem.csv, memlog.json and dgx_status.json. Nothing is written to /bhallukah during training.
- Backups (made by the job after eval): `~/research/phaseUB_dgx_ckpt/`.
- **Final**: after run.done FINISHED + eval + backup the job runs `transfer.py`: copy to `/bhallukah/dd25007/phaseUB_dgx/<same relative path>/`, checksum dry-run, `transferred` marker in the destination, in the backup dir and next to the live dir (`s<seed>.transferred`), then the live dir is deleted. Failure: `s<seed>.TRANSFER_PENDING`, live copy kept, the submitter retries each pass. Log: `~/research/phaseUB_dgx/transfer.log`.
- A run with `s<seed>.transferred` is never trained again; to re-run one on purpose, remove that marker and the destination dir.
- Job TMPDIR: `/tmp/dd25007/<job id>`, removed at the end.
- airawat's `/bhallukah/dd25007/phaseUB/` (and phaseV, envs, phaseE1, dupcheck) are read only from here.

## Decisions (owner, 28 Nov 2026)
- **`UB_MP_START=fork`** for every DGX run, set per queue entry `env`.
  - On dgx-b200, forkserver DataLoader workers failed (`SemLock._rebuild` ENOENT) in every run on the afternoon of 28 Nov; on the evening of 28 Nov, 7/7 runs were clean. Ruled out: logind RemoveIPC (dd25007 never logged in; `UsePam=no`), cleaners, namespaces. Every removal traced was by our own process. Root cause unknown, so fork stays.
  - The switch is env-gated in `tools/partner_ub/run_base.py`, `scripts/train_forkserver.py` and `tools/partner_ub/eval_external.py`, branch dgx-b200. Unset means forkserver, so airawat is unchanged.
- **Hang watchdog** (with fork):
  - Training: no new trainer-log bytes, labels file or resume_latest.pth for `stall_min` minutes. ICE uses 45.
  - Eval/post phase: 120 min.
  - On a stall: stall record in dgx_status.json (last epoch, last log line, threads/wchan/stack per process), SIGTERM to the trainer group, exit 76, then the submitter resubmits.
- `UB_BALLAST_GB` unset (exclusive slot); `UB_DINO_GUARD=1`.
- The full slot was not part of the 28 Nov plan. Part 1 at 256x128 (29 Nov): each base is pinned to medium or small; a whole B200 is used only if free, for a base none of whose seeds has started (`full_extra`). stall_min is per base: max(45, 4 × smoke epoch minutes).

## Cluster rules (tested 28 Nov 2026)
- Partition QOS sets the limits: small-b200/qos_small (≤6 CPU, 48G), medium-b200/qos_medium (≤12 CPU, 96G), full-b200/qos_full (≤24 CPU, 192G); over-limit CPU/mem is rejected. `--qos` is required (a mismatch is accepted, but pass the matching one). The GPU type comes from `--gres` (1g.45gb works on full-b200 too).
- One running-or-pending job per partition per user: a second sbatch is rejected at submit (never pending). A 2-task array counts as 2 jobs. `--dependency` is accepted but holds the partition's one slot while it waits.
- Always pass `--time`: without it the job gets 4 days; above MaxTime (4 days) it is accepted but pends forever (PartitionTimeLimit).
- No compute on the login node.
