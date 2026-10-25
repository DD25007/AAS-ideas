# Phase D4.1 — do resumed merge-arm runs match uninterrupted ones? And the C_cut launch

Branch `d4-validity` (from `05253b6`). Heavy outputs: `/bhallukah/dd25007/phaseD4/` (`replay/`, `out/compare_*.json`, `gates/`, `runs/`, `logs/`).

**Result: PASS.** All three replays are bit-equal to the original `resume_epoch20.pth`. The C_cut runs are launched (status at the end); this report stops there.

## What was replayed

Source segment = epoch 10 → 20 of a D3 run that ran inside a single attempt. Replay = restart from the run's own `resume_epoch10.pth`, identical arguments (from the run's `cmd.txt`), `--exit-after-epoch 20`, one attempt only, on a different physical card from the original (same model, H200), code `05253b6`. `tools/partner_d4/replay.sh`, compared with `tools/partner_d4/compare_resume.py` (every key of the resume file).

| replay | source | original segment | replay guard setting | GPU-h |
|---|---|---|---|---|
| `mb_s0_noguard` | M_B seed 0 (centroid20) | attempt 0, from scratch, **uninterrupted**, no guard (card 4) | off | 3.92 |
| `mdino_s0_guard` | M_DINO seed 0 (dino20) | attempt 8, **resumed at epoch 11, guard active** (card 3); the only guard-active 10→20 segment among the 8 runs | on (ballast 14 GiB) | 3.65 |
| `mdino_s1_forced` | M_DINO seed 1 (dino20) | attempt 0, from scratch, **uninterrupted**, no guard (card 7) | on, **forced retry once** (`OOM_GUARD_FORCE_FIRST=1`) | 3.11 |

The original `mdino_s0` segment was itself not a quiet one: its log shows the guard's retry path running during epochs 11–20 (7 `out of memory in the re-ranking call` lines in that part of the attempt, in at least 2 separate episodes, one up to try 75 ≈ 25 minutes of waiting). In `mdino_s1_forced` the hook ran the first re-ranking call to completion, discarded the result and raised an out-of-memory error at 14:42:52; the guard released torch's cache and repeated the call (1 retry logged).

## Comparison with the original `resume_epoch20.pth`

| item | mb_s0_noguard | mdino_s0_guard | mdino_s1_forced |
|---|---|---|---|
| epoch | 20 = 20 | 20 = 20 | 20 = 20 |
| `ml_pairs`, `cl_pairs`, `sampler_ml`, `sampler_cl`: element for element, and `_pairs_sha` | identical (18,916 ML / 37,361 CL), sha equal | identical (19,021 / 37,733), sha equal | identical (18,538 / 37,795), sha equal |
| model tensors | 323 of 323 bit-equal, max abs diff **0.0** | 323 of 323, **0.0** | 323 of 323, **0.0** |
| memory bank features / labels | bit-equal, 0.0 | bit-equal, 0.0 | bit-equal, 0.0 |
| optimizer, lr scheduler | equal | equal | equal |
| RNG: python, numpy, torch, cuda, loader generator | equal | equal | equal |
| best_mAP, indep_thres, det_train_seeded, save_state, args, format | equal | equal | equal |
| keys in the file | same set | same set | same set |
| **verdict** | **PASS** | **PASS** | **PASS** |

(`out/compare_<name>.json` in `/bhallukah/dd25007/phaseD4/` has the per-group model diffs.) Two of the resume files differ in size from their originals by 960 bytes (the replay files of `mb_s0_noguard` and `mdino_s1_forced`, both larger); every key compares equal as a Python/torch object, so the size difference is in how the same content was serialised (pickle), not in the content. I did not find out which field causes it. *Not measured:* a byte-for-byte file comparison.

## What this does and does not show

- A resume at epoch 10 reproduces the original epoch-20 state **exactly**, for both merge orderings, with and without the guard, with a forced retry, and on a different physical card. The ML/CL sets (including the merge answers of the cycle-2 merge step, which happens inside the segment: the segment covers the epoch-20 cycle) are identical to the sha level.
- That supports reading the D3 runs that were resumed (most of them) as the runs they would have been uninterrupted, **for the segment tested**. It does not test the other segments (20→30, 30→40, 40→50, the epoch-0→10 stretch, or the runs that restarted from scratch); each uses the same resume mechanism, but I did not replay them.
- It does not test resumes under a different `torch` / driver, or a resume across different batch composition (none occurred).
- Spent: 10.68 GPU-h, **0.68 over the 10 GPU-h cap** of this step: the three replays ran in parallel on a loaded node (about 15–20 min per epoch) and I only saw the projection once they were running. Reported, not hidden.

## Cut-only control C_cut: preparation and smoke test (D4.2)

- `--consam-cycle0-cut 5000` works with `--merge-queries off` (`infra/merge_oracle.py` `cut_last` and `limit_budget` do not depend on the merge mode; with merge queries off `reserved_merge_questions` is 0). No flag change was needed.
- **Cycle-0 smoke test** (`tools/partner_d4/smoke_cut.sh`, `gates/smoke_cut`; cut 5,000, cap 67,358, merge off, stopped after the first AL cycle): the first `[record]` shows **37,282 pairs** (12,078 ML / 25,204 CL), `cut_ml` 1,515, `cut_cl` 3,485, `[human-pair-cap]` `reserved_merge_questions` 0 and `allowed` 67,358. This is the same cycle-0 as M_B / M_DINO (identical ML/CL counts).
- Arm: ConSam `--consam-cycle0-cut 5000 --merge-queries off --human-pair-cap <C0 total>` (67,358 / 68,413 / 66,129 / 67,358), seeds 0–3, other arguments as the C0 / M_B runs; with `OOM_GUARD=1`, ballast 14 GiB (now validated by the replays above). Launcher `tools/partner_d4/launch_cut.sh`, relauncher `tools/partner_d4/relaunch_failed.sh` (restarts dead runs from their newest resume file, no round limit), monitor `tools/partner_d4/monitor.py` (consumed pairs against the cap, ConSam's pair count per cycle next to M_B, intermediate mAP next to C0 and M_B). Outputs `/bhallukah/dd25007/phaseD4/runs/C_cut/s{0..3}/`.
- Budget rule: no kill for load-driven cost; if the phase passes 120 GPU-h, report and continue only runs past epoch 40. Expected cost 4 × ~17 h ≈ 70 GPU-h plus the OOM overhead seen in D3 (205 GPU-h for 8 runs, i.e. ~26 per run), i.e. 70–105 GPU-h for four runs, plus the 10.7 GPU-h spent here.

## Pre-registered rules (verbatim)

Macro mAP over 13 datasets, seeds 0–3, exact two-sided permutation test (70 splits).
- **Cut effect, C_cut vs C0:** reported, with three readings:
  - "the cut helps" if the difference ≥ +1.0 pp and p < 0.05;
  - "no cut gain" if the difference < +0.5 pp;
  - otherwise inconclusive.
- **Merge-question effect, M_B vs C_cut and M_DINO vs C_cut (each separately):**
  - **ESTABLISHED** if the difference ≥ +1.0 pp and p < 0.05;
  - **NOT ESTABLISHED** if the difference < +0.5 pp;
  - otherwise inconclusive.
- Also report: total pairs per seed for C_cut, M_B, M_DINO and C0; per-dataset mAP for C0, C_cut, M_B and M_DINO (turtles individually); and ConSam's per-cycle pair counts in C_cut against M_B.

## Launch status

`tools/partner_d4/launch_cut.sh` started at 2026-10-25 18:34 (log `/bhallukah/dd25007/phaseD4/logs/launch_cut.log`); C_cut seed 0 went to GPU 2 at 18:39, seeds 1–3 follow as cards pass the gate (16 GiB free, no live slot, no beca-al process), each with the OOM guard on. `tools/partner_d4/relaunch_failed.sh` is running and restarts any dead run from its newest resume file without a round limit; `tools/partner_d4/watch.sh` regenerates `reports/phaseD4_monitor.md` every 20 minutes and stops on a kill flag, a stall or 120 GPU-h. Nothing has finished yet: no C_cut result exists.

## Not measured, and why

- Replays of the other segments of a run (epoch 0→10, 20→30, 30→40, 40→50) and of the runs that restarted from scratch; the 10 GPU-h cap was already exceeded by the three 10→20 replays.
- A byte-level comparison of the resume files (see above).
- Bit-equality across different torch / CUDA versions.
