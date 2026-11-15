# Phase Q preregistration

Step 0 of the task prompt: this file is the task prompt of Phase Q, **verbatim** (the whole prompt, so that the context and the GPU rule are fixed together with "Step 0" to the end). Its sha256 is in `reports/phaseQ_prereg.sha256.txt`, written before any run and before any result. Changes only as hashed addenda (`reports/phaseQ_prereg_addendum*.md`), each written before the result it affects.

---

# Phase Q: confirm Q30 at L0 (AAS's setting). C0, M_FU and Q30 at train-seeds 4-7, end to end. One report, commit, STOP.

Context: read reports/phaseW.md (arm Q30, its flags, collect.py, the resume caveat), the E1 M_FU and C0 launch command lines (E1 run directories under /bhallukah/dd25007/phaseE1/runs/ and archive/idea-1/runs/C0_consam_det), and reports/phaseG1.md (GPU stacking, deviation 4 on VRAM peaks).
- New branch q-confirm from w-budget HEAD; worktree /storage/dd25007/AAS-ideas-q; code in tools/partner_q/; outputs /bhallukah/dd25007/phaseQ/. No change to train_al.py, infra/, spcl/, sampling/: `git diff 2b1d65c <run tree> -- train_al.py infra spcl scripts sampling` must be empty (2b1d65c = the tree Phase W's Q30 arms ran in). Quote the result.
- source /bhallukah/dd25007/phaseV/env.sh. Do not touch other phases' worktrees, outputs, claims or processes (Phase G2 may run at the same time).
- Backups: copy each finished run's checkpoint_50, per-epoch label files and final features (no resume files) to /storage/dd25007/phaseQ_ckpt/; check `df` first, skip if < 50 GB free; report bytes.
- Save in every run: the pseudo-labels of every epoch including the last, resume files at 10/20/30/40, checkpoint_50, final-model features of query, gallery and pool.

## GPU rule (owner, 16 Nov)
- At most 3 jobs per card from the whole AAS-ideas family (every phase's jobs count, including Phase G2's), and at most one claim per job, in a claims file. No shared lock dir.
- Launch a job on a card only if, read from nvidia-smi immediately before the launch, the card's free memory minus the job's peak is >= 2 GiB. Peak = the largest full-run peak in Phase W's vram.csv for the same arm type (M_FU / Q30; C0: E1 or W logs if recorded, else the M_FU value), not a smoke peak. Quote the values.
- After each launch on a card, wait 120 s before considering that card again (the new job must reach its peak first).
- Never pkill/killall; stop only your own PIDs (found by working directory). Never stop a run for an overrun.
- Cost: no table, no cap. State one GPU-hour estimate after the first launches and keep going. Every run must finish: wrapper with retry from the newest resume file (reuse Phase W's run_job.sh / sched.py logic).

## Step 0
Write reports/phaseQ_prereg.md (everything from here to the end, verbatim) and its sha256 before any result. Changes only as hashed addenda, before the affected result.

## Gate (STOP on failure)
- G-tree: the diff above is empty; Phase W's G-off (M_FU flag path bit-exact to E1) therefore carries over. Also run C0 train-seed 0 in this tree to the end of epoch 0 (iters as normal) and check that the cycle-0 question list (42,282 pairs) and the first 50 losses equal E1's C0 seed 0 logs bit-for-bit. Report.

## Runs (12; WR10k config frozen: combined 13, split-seed 0, 50 epochs, 5 cycles, 256x128, iterations per epoch as in C0)
1. C0, train-seeds 4, 5, 6, 7: C0's exact command line with --train-seed changed. N_s = pairs C0 asks for seed s.
2. M_FU, train-seeds 4-7: E1's M_FU command line with --train-seed changed; cap N_s; Q = 5,000 (as E1 and Phase W arm E), rounds at epochs 10/20/30/40.
3. Q30, train-seeds 4-7: Phase W's Q30 command line with --train-seed changed; Q = round_half_up(0.30 N_s), Q/4 per round at 10/20/30/40, warm-up = first round, refit every 5% of Q, cut paid from C0's cycle-0 pairs, cap N_s.
- Launch C0 seeds first; launch M_FU and Q30 of seed s as soon as C0 seed s has finished (N_s is needed). An uninterrupted run is preferred: if a run had to resume, say so; it still counts.

## Readings (apply mechanically; macro mAP x100, last epoch = the epoch-49 evaluation block)
Sets: Q30 = Phase W seeds 0-3 + this phase's seeds 4-7 (8 runs); M_FU = E1 seeds 0-3 + seeds 4-7 (8 runs); C0 = E1 seeds 0-3 + seeds 4-7.
- Test: exact two-sided permutation test of the difference in means over all C(16,8) = 12,870 splits (8 + 8). Also report Hedges g, the per-seed paired differences (seed s vs seed s) and the exact sign-flip p over 2^8 sign patterns (descriptive).
- Q30-CONFIRMED iff mean(Q30) - mean(M_FU) >= +0.50 and permutation p <= 0.05 and pairs <= N_s for every seed. Q30-WORSE iff <= -0.50 and p <= 0.05. Otherwise NOT CONFIRMED.
- Robustness (must hold for ADOPT): the same difference on uninterrupted runs only (Phase W Q30 seeds 2 and 3 plus every uninterrupted run of seeds 4-7, against all uninterrupted M_FU runs) is >= +0.50.
- ADOPT-Q30 iff Q30-CONFIRMED and Robustness holds. If adopted, M_FU's frozen Q becomes 30% in every later phase; nothing else is launched here.
- Stated condition, not part of the rule: the mean difference over the four turtle datasets (Amvrakikos, Reunion, SouthernProvince, Zakynthos) and over the other nine, with the per-dataset seed sd.
- Descriptive: M_FU vs C0 and Q30 vs C0 with 8 + 8 seeds (same test); the MDE at 80% power for 8 + 8 from the observed sds.

## Report (one file: reports/phaseQ.md; numbers in /bhallukah/dd25007/phaseQ/q_result.json; then commit and STOP)
- Prereg hash check; gate; one verdict line per reading.
- Per run: per-seed macro and micro mAP, pairs used, cap, merge questions, ConSam pairs, cut, attempts (1 = uninterrupted), wall-clock, card, VRAM peak.
- Per-dataset mAP (mean of 8) for C0, M_FU, Q30; differences; turtles vs the other nine.
- Per round: questions, "same" answers, same-rate, units merged away (8 seeds pooled); question share per dataset.
- Estimate vs actual GPU-hours; retries; deviations; "Not measured, and why"; reproduce commands. Launch nothing beyond this prompt.
