# Phase UB, addendum 2 (25 Nov 2026): no DINOv2 anywhere. Replace Q30 by NOD-Q30 (merge questions without DINOv2) in every arm; add the DINOv2-free SpCL comparator. Seeds 0-3.

Paste into the Claude Code session that runs Phase UB. **Owner's rule: DINOv2 must not be used in any training run of this phase, in any form** (not as a candidate view, not as a scorer feature, not for the round-1 order, not the cached file). The main prompt's `q30` hook mode was written with the DINOv2-L view; that was wrong. This addendum replaces it.

## Step 0
Write `reports/phaseUB_addendum2.md` (this text verbatim) and its sha256 before any further launch. Commit.

## 1. Stop and set aside anything that used DINOv2
- List every run of this phase whose command line or hook mode is `q30` (with DINOv2), whether finished, running or queued.
- **Queued:** remove from the queue. **Running:** stop them now, by PID, selected by this phase's run-tree working directory (owner's explicit instruction; this overrides "never stop a run" for these runs only; never pkill / killall; touch no other process). **Finished:** keep.
- Move all their output folders to `/bhallukah/dd25007/phaseUB/superseded_dino/` (do not delete), and exclude them from every table and reading. List them in the report with their status at the time of this addendum.

## 2. The DINOv2-free merge-question path
- Bring in the NOD path from branch `ms0-msi` (MS0 Part A, `--merge-no-dino`, code in `ours/nod/` incl. `ours/nod/guard.py`): cherry-pick or copy only those files and the minimal flag-dispatch lines (quote the commits and every touched line). Do not bring in anything else from `ms0-msi`.
- NOD-Q30, as in MS0 Part A: candidates = the 20 nearest same-dataset units by memory-bank centroid cosine only; scorer = logistic regression on the 5 non-DINOv2 features (bank cosine, log bank rank, log smaller size, log larger size, min-linkage re-rank distance), same fitting rule; round-1 order = bank centroid cosine, descending; Q = round_half_up(0.30 x N_s), Q/4 per round at the merge cycles, cut from cycle-0 pairs, total capped at N_s. On another base, "memory bank" = the features the base clusters on (as before).
- Replace the hook mode `q30` by `nodq30` (calls the NOD path). The old `q30` mode is deleted from `al_hook/` (keep it in git history only).
- **Guard in every run of this phase, all modes** (`off`, `aas`, `nodq30`, `gt`, and every base alone): load `ours/nod/guard.py` at start-up so that opening any path containing "dino" (case-insensitive) or `phaseD3/dino_pool.npy`, or constructing any model whose name contains "dinov2", raises; log `DINO_ACCESS=0` at the end of every question round and at the end of the run. A run without this log line does not enter any table.
- Also grep the whole `ub-bases` tree (our code, `al_hook/`, `tools/partner_ub/`, every `baselines/*/patches` and `adapter/`) for "dino" and list every hit with a one-line reason why it cannot be reached in a run.

## Gates (STOP on failure)
- **G-nod-port:** in our repo with the ported NOD path, a run of MS0 Part A's NOD-Q30 seed 0 command (256x128) to the end of round 1 reproduces MS0's round-1 merge question list (order and answers) bit-for-bit (from MS0's saved state dump `/bhallukah/dd25007/phaseMS0/states/s0_ep10/` if it holds the list; else from MS0's question-list files).
- **G-hook-nod:** the hook's `nodq30` mode on that same pre-round-1 state returns the same list as our repo.
- **G-guard:** a deliberate test that the guard raises when the DINOv2 cache is opened, inside a hooked base run (one base is enough) and inside our repo.
- The main prompt's G-hook-port check for the old `q30` mode is void; G-hook-nod replaces it.

## 3. Arms (replacing every Q30 arm; sq224, train-seeds 0-3)
- **B-NODQ30** on the two selected bases: hook `nodq30`, seeds 0-3; launch seed s after B-AAS seed s (needs N_s^B).
- **NOD-Q30-SQ** (new comparator, SpCL in our repo): MS0's NOD-Q30 command line with `--train-input sq224`, seeds 0-3, launched after C0-SQ's N_s^sq is known (it is: Phase R). Phase R's Q30-SQ (with DINOv2) is no longer a comparator in this phase.
- Everything else (base alone, B-AAS, B-SKY, addendum 1) is unchanged; none of those arms uses DINOv2 (confirm with the guard log).

## 4. Readings (replace the Q30 readings of the main prompt)
- **NODQ30-ON-B:** B-NODQ30 - B-AAS >= +0.80 with p = 0.0286 and pairs <= N_s^B on every seed.
- **BASE-UNDER-NODQ30:** B-NODQ30 vs NOD-Q30-SQ: BETTER / WORSE / NO DIFFERENCE DETECTED, as the main prompt's three-way rule.
- **NODQ30-ON-SPCL (reference):** NOD-Q30-SQ - C0-SQ, the same +0.80 / p = 0.0286 rule.
- Descriptive: questions per round, "same" rate, units merged away, for every NOD arm; gap closed (method - B-USL) / (B-SKY - B-USL).

## Cost
Restate the GPU-hour estimate: +4 runs (NOD-Q30-SQ), and the B-NODQ30 runs that replace any B-Q30 runs already spent (report the GPU-hours lost to the superseded DINOv2 runs).

## Report
Add a section "Addendum 2" to `reports/phaseUB.md`: hash check, the superseded runs and their status, the grep result, gates, guard logs per run, the new readings. Every table in the final report states "no DINOv2 in any run (DINO_ACCESS=0 logged)".
