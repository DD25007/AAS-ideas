# Phase R preregistration (the task prompt, verbatim)

Written before any run, gate or result of Phase R (branch `r-recipe`, from `q-confirm` 6a6381f). The text below the line is the owner's prompt, unchanged. Operating choices that the prompt leaves open go into hashed addenda (`reports/phaseR_prereg_addendum*.md`), written before the result they affect.

---

# Phase R (AAS-ideas repo): the cut control at L0, the true ceiling in both input recipes, and two budget tunings of Q30. End to end, 4 seeds. One report, commit, STOP.

Context: read reports/phaseQ.md (C0 / M_FU / Q30 command lines, scheduler, wrapper, embed.py, the 24 h kill), reports/phaseW.md (Q30 rule), reports/phaseG2.md (the L2 cut30 control), and in the idea-2 repo HITL-ReID-idea2 branch b10 REPORT_B10-1.md @ 9249809 (the "R50sq" square-224 training input). Facts behind this phase:
- Every WR10k number so far trains at 256x128 and evaluates at 224x224 (also a bilinear / bicubic difference). Square-224 training alone took AAS from 56.24 to 60.44 and M_FU from 59.33 to 63.25 (idea-2, 4 seeds).
- The pool-only full-label skyline (63.06) was one seed, in the 256x128 recipe. Q30 (60.29, seeds 0-3) may be closer to its own ceiling than we think, or not; the ceiling in the square recipe was never measured.
- At L0, Q30's gain is confounded with the smaller cycle-0 ConSam cut (Phase Q, "Not measured").
- Q30's later rounds waste questions: "same" rate 41.5 / 40.4 / 14.8 / 4.7% by round (round 4: 40.6k questions for 1,402 merges over 8 seeds).

- New branch r-recipe from q-confirm 6a6381f; dev worktree /storage/dd25007/AAS-ideas-r, frozen run tree /storage/dd25007/AAS-ideas-r-run; code in tools/partner_r/; outputs /bhallukah/dd25007/phaseR/. Every new behaviour behind a default-off flag. source /bhallukah/dd25007/phaseV/env.sh. Do not touch other phases' worktrees, outputs, claims or processes.
- Save in every run: pseudo-labels of every epoch incl. the last, every question list with answers, resume files at 10/20/30/40, checkpoint_50, final-model features (q, g, pool) via embed.py with its exact-reproduction check. Backups as in Phase Q (no resume files; `df` first, skip if < 50 GB free; report bytes).
- GPU rule (owner): at most 3 jobs per card across the whole AAS-ideas family (every phase counts); launch only if, read from nvidia-smi just before launch, free memory minus the job's peak >= 2 GiB (peak: Phase Q's measured 16,680 MiB for 256x128 arms; for square-224 arms the arm's own smoke peak); wait after a launch as Phase Q did; claims file; never pkill/killall; stop only your own PIDs; never stop a run for an overrun. Cost: one GPU-hour estimate after the smoke runs, no cap. Every run must finish (Phase Q's wrapper, retry from the newest resume file, incl. the 24 h kill).
- WR10k config frozen: combined 13, split-seed 0, train-seeds 0-3, 50 epochs, 5 cycles, iterations per epoch as in C0. Evaluation code, query and gallery sets unchanged. Level L0 (pool only) throughout.
- Step 0: write reports/phaseR_prereg.md (everything below, verbatim) and its sha256 before any result. Changes only as hashed addenda, before the affected result.

## Code (default off)
- `--train-input sq224`: training images resized to 224x224 with the interpolation the evaluation uses (quote both before and after), all other augmentation unchanged. Port the setting from idea-2 b10 (quote its code); do not port anything else.
- `--merge-round-shares a,b,c,d`: the share of Q asked in each of the four merge rounds (default 0.25,0.25,0.25,0.25 = today). Refit cadence stays 5% of Q; the warm-up stays the first round.
- A C0 arm with a cycle-0 cut and no merge questions (as G2's L2-AAS-cut30, at L0): reuse the existing cut code path with Q questions disabled.

## Gates (STOP on failure)
- G-off: with every new flag absent, the run tree reproduces Phase Q's C0 seed 0 to the end of epoch 0 bit-for-bit (Phase Q's G-tree checks: record fields, cycle-0 pair list, first 50 losses, epoch-0 labels) and Q30 seed 0's round-1 merge question list (order and answers) from Phase W's Q30 seed 0 pre-round-1 state if saved, else from a fresh run to the end of round 1 compared with Phase W's logged round-1 list.
- G-share: with `--merge-round-shares 0.25,0.25,0.25,0.25` the Q30 path is bit-identical to the flag absent (round-1 list and first 50 losses after round 1).
- G-sq: a 2-epoch smoke of C0 with sq224: input tensors are 3x224x224 in training and evaluation; record the VRAM peak. A 1-round smoke of Q30 with sq224 and of FRONT30 (shares as planned, cap holds).
- G-sup: the full-supervision path (`train_al.py --full-supervision`, the 63.06 run's command line, quote it) reproduces the saved per-dataset metrics of that run (tools/fragment_sim/ref_metrics/) at seed 0 to <= 0.05 pp if run to the end; otherwise reproduce its epoch-0 losses against any saved log and say what could be compared.

## Arms (train-seeds 0-3; 27 runs)
Part 1, controls and ceilings:
1. C0-cut30 (256x128): C0 with Q30's cycle-0 cut (round_half_up(0.30 N_s), N_s from C0 of the same seed), no merge questions.
2. SKY-256: full supervision, pool only, 256x128: seeds 1, 2, 3 (seed 0 = the existing 63.06).
3. SKY-SQ: full supervision, pool only, sq224: seeds 0-3.
4. C0-SQ: C0's command line with sq224. N_s^sq = its pairs.
5. Q30-SQ: Q30's command line with sq224; Q = round_half_up(0.30 N_s^sq); launch seed s after C0-SQ seed s.
Part 2, budget tuning (256x128):
6. Q45: as Q30 with Q = round_half_up(0.45 N_s); if Q > (cycle-0 pairs of C0 for that seed - 2,000), cap Q there and report it.
7. FRONT30: Q30 with `--merge-round-shares 0.40,0.40,0.15,0.05`.
- Comparators: C0 = E1 seeds 0-3; Q30 = Phase W seeds 0-3 (as Phase Q quoted them); M_FU-SQ and C0-SQ of idea-2 are descriptive only (different repo).
- Launch order: C0-SQ and C0-cut30 seed 0, SKY-SQ seed 0, Q45 seed 0, FRONT30 seed 0; then the rest as cards free; Q30-SQ seed s after C0-SQ seed s. After all seed-0 runs, write an INTERIM table (n = 1, descriptive) at the top of reports/phaseR.md, commit, keep going.

## Readings (apply mechanically; macro mAP x100, epoch-49 block, all closed queries (also R1 removed); exact two-sided permutation test, 4 + 4, minimum p 0.0286)
- QUESTIONS-NOT-CUT-L0: Q30 - C0-cut30 >= +0.80 with p = 0.0286. Also C0-cut30 - C0 (descriptive).
- SQ-WIN: Q30-SQ - C0-SQ >= +0.80 with p = 0.0286 and pairs <= N_s^sq for every seed.
- CEILING (descriptive, per recipe): SKY mean and sd; gap to it of C0, Q30 (256x128) and C0-SQ, Q30-SQ (sq224); share of the C0-to-SKY gap closed by Q30 in each recipe; per dataset.
- Q45: ADOPT iff Q45 - Q30 >= +0.80 with p = 0.0286 and pairs <= N_s; WORSE iff <= -0.5 with p < 0.05; else NO DIFFERENCE DETECTED (MDE about 0.8).
- FRONT30: the same rule against Q30.
- If both Q45 and FRONT30 are ADOPT, neither is adopted here; report both and STOP (a combination is a later phase).

## Report (one file: reports/phaseR.md; long tables in reports/phaseR_tables.md; numbers in /bhallukah/dd25007/phaseR/r_result.json; then commit and STOP)
- Prereg hash check; gates; one verdict line per reading.
- Per run: macro and micro mAP, pairs used, cap, merge questions, ConSam pairs, cut, attempts, compute and wall hours, card, VRAM peak.
- Per dataset (mean of 4) for every arm next to C0, Q30, SKY-256 and SKY-SQ; the four turtle sets vs the other nine.
- Per round (pooled): questions, "same", rate, units merged away, for Q30, Q45, FRONT30, Q30-SQ.
- Label quality per epoch (F0 Q5 T and P) for every arm, incl. SKY (= 1 by construction; say so).
- Estimate vs actual GPU-hours; retries; deviations; "Not measured, and why"; reproduce commands. Launch nothing beyond this prompt.
