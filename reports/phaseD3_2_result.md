# Phase D3.2 — real (non-oracle) merge rankers vs C0 and vs the oracle bound, 4 seeds each

Branch `d3-real-rankers`. Runs: `/bhallukah/dd25007/phaseD3/runs/{M_B,M_DINO}/s{0..3}`. Tables: `tools/partner_d3/evaluate.py` (output `/bhallukah/dd25007/phaseD3/out/evaluate.txt`, `.json`), per-cycle monitor `reports/phaseD3_monitor.md`. Design and gates: `reports/phaseD3_1_gate.md`.
C0 = plain ConSam seeds 0–3 (Phase A A4b); M_orc = D2 (`reports/phaseD2_2_result.md`, macro 59.69 ± 0.30), shown for reference.

**M_B** (`centroid20`) orders the 20-nearest-unit candidate pairs by centroid cosine in the run's memory bank. **M_DINO** (`dino20`) orders them by cosine of frozen DINOv2-large CLS unit centroids. Everything else is as M_orc (cycle-0 cut 5,000; 1,250 merge questions at cycles 1–4, counted as human pairs; per-seed cap = the C0 total). Ground truth is used only to answer.

## Pre-registered decision rules (verbatim, unchanged)

Macro mAP over 13 datasets, seeds 0–3; exact two-sided permutation test, 70 splits; pairs condition = every seed's total pairs ≤ its C0 seed's total.
- **Arm vs C0** (for M_B and for M_DINO separately):
  - **WINS** if the difference ≥ +1.0 pp, p < 0.05 and the pairs condition holds;
  - **FAILS** if the difference < +0.5 pp;
  - otherwise **inconclusive**.
- **Captured share of the bound:** (arm − C0) / (M_orc − C0), with M_orc = 59.69 and C0 = 56.19. Descriptive.
- **M_DINO vs M_B:** DINO **adds** if the difference ≥ +1.0 pp and p < 0.05; **no added value** if the difference < +0.5 pp; otherwise inconclusive.
- Report micro mAP; per-dataset mAP for C0, M_orc, M_B and M_DINO, with turtles individually; per-cycle same/different and per-dataset question shares; and total pairs per seed.

## Result

| arm | macro mAP (mean ± sd, ddof=1) | vs C0 | exact p (70 splits) | Hedges g | micro mAP | pairs ≤ C0 on every seed | captured share of the bound | verdict |
|---|---|---|---|---|---|---|---|---|
| C0 | 56.19 ± 0.25 | – | – | – | 58.90 ± 0.52 | – | – | – |
| **M_B** (centroid20) | 58.09 ± 0.59 | **+1.90 pp** | 0.0286 | 3.65 | 61.37 ± 0.49 (+2.47 pp, p = 0.0286) | yes | **54 %** | **WINS** |
| **M_DINO** (dino20) | 58.69 ± 0.45 | **+2.50 pp** | 0.0286 | 6.03 | 61.68 ± 0.41 (+2.78 pp, p = 0.0286) | yes | **71 %** | **WINS** |
| M_orc (D2, reference) | 59.69 ± 0.30 | +3.50 pp | 0.0286 | 11.13 | 64.38 ± 0.43 | yes | 100 % | – |

- **M_DINO vs M_B:** +0.60 pp macro (exact p = 0.1714, Hedges g = 1.01); micro +0.31 pp (p = 0.4571). The difference is between +0.5 and +1.0 pp and p is not below 0.05, so the pre-registered verdict is **INCONCLUSIVE**: DINO neither adds (≥ +1.0, p < 0.05) nor is shown to add nothing (< +0.5).
- p = 0.0286 (= 2/70) is the smallest p the test can give with 4 + 4 seeds. It is reached when all four seeds of an arm lie above all four C0 seeds, which holds for both arms: M_B per seed 57.60 / 58.39 / 58.78 / 57.60, M_DINO 58.50 / 58.19 / 58.88 / 59.21, C0 56.20 / 55.90 / 56.16 / 56.51.
- Total pairs (all human pairs, merge questions included), seeds 0–3: M_B 63,800 / 64,609 / 65,330 / 65,687; M_DINO 64,155 / 64,315 / 65,333 / 63,811; C0 67,358 / 68,413 / 66,129 / 67,358. Every seed of both arms is below its C0 total, by 796 to 4,098 pairs (smallest margins: seed 2, M_B 799 and M_DINO 796).

### Per-dataset macro components: mAP (%), mean ± sd over 4 seeds

| dataset | C0 | M_orc | M_B | M_DINO |
|---|---|---|---|---|
| AmvrakikosTurtles (turtle) | 20.93 ± 1.93 | 20.80 ± 1.31 | 20.82 ± 1.40 | 21.65 ± 1.20 |
| CatIndividualImages | 67.85 ± 0.49 | 74.18 ± 0.55 | 69.96 ± 0.65 | 70.68 ± 0.33 |
| Chicks4FreeID | 72.14 ± 1.29 | 75.04 ± 0.62 | 75.01 ± 1.32 | 74.36 ± 1.50 |
| CowDataset | 82.33 ± 1.33 | 83.86 ± 1.05 | 82.55 ± 1.87 | 83.47 ± 1.88 |
| DogFaceNet | 40.67 ± 0.68 | 43.50 ± 1.09 | 41.44 ± 0.58 | 41.21 ± 0.40 |
| MPDD | 82.65 ± 0.69 | 84.20 ± 0.75 | 82.90 ± 0.64 | 82.38 ± 0.94 |
| MultiCamCows2024 | 59.94 ± 2.20 | 70.45 ± 1.57 | 66.54 ± 1.70 | 65.15 ± 1.63 |
| PolarBearVidID | 60.39 ± 1.02 | 64.83 ± 1.96 | 63.35 ± 1.85 | 63.03 ± 0.79 |
| PrimFace | 50.99 ± 0.92 | 56.37 ± 0.90 | 55.05 ± 0.81 | 56.92 ± 0.93 |
| ReunionTurtles (turtle) | 28.46 ± 0.76 | 29.96 ± 0.81 | 28.57 ± 0.67 | 29.29 ± 1.62 |
| SeaStarReID2023 | 78.94 ± 1.97 | 83.65 ± 1.92 | 82.70 ± 1.48 | 86.13 ± 1.66 |
| SouthernProvinceTurtles (turtle) | 55.34 ± 1.54 | 58.72 ± 1.46 | 56.85 ± 2.55 | 56.36 ± 3.94 |
| ZakynthosTurtles (turtle) | 29.91 ± 1.48 | 30.46 ± 3.53 | 29.43 ± 3.28 | 32.39 ± 1.82 |

### M_DINO − M_B per dataset (descriptive only; 4 + 4 seeds, no per-dataset test, no multiplicity correction)

| dataset | M_DINO − M_B (pp) | | dataset | M_DINO − M_B (pp) |
|---|---|---|---|---|
| SeaStarReID2023 | **+3.43** | | MPDD | −0.52 |
| ZakynthosTurtles (turtle) | +2.96 | | SouthernProvinceTurtles (turtle) | −0.49 |
| PrimFace | +1.88 | | PolarBearVidID | −0.32 |
| CowDataset | +0.92 | | DogFaceNet | −0.23 |
| AmvrakikosTurtles (turtle) | +0.82 | | Chicks4FreeID | −0.65 |
| CatIndividualImages | +0.72 | | **MultiCamCows2024** | **−1.39** |
| ReunionTurtles (turtle) | +0.72 | | | |

DINO is ahead on SeaStar, Zakynthos and PrimFace and behind on MultiCamCows2024 (−1.4); on the other nine datasets the difference is within about ±1 pp, the size of the seed-to-seed sd. For several datasets the sign could flip with other seeds. The macro difference (+0.60) is the mean of these thirteen numbers.

### Gap to the oracle bound (M_orc − arm, pp): CatIndividualImages 4.2 (M_B) / 3.5 (M_DINO); MultiCamCows2024 3.9 / 5.3; PrimFace 1.3 / −0.6; SeaStar 0.95 / −2.5.
M_DINO is above M_orc on PrimFace and SeaStarReID2023 and on the two turtle sets Amvrakikos and Zakynthos (all within about one sd of M_orc); no arm is statistically distinguished from M_orc per dataset here.

### Merge questions (4 seeds × 4 cycles × 1,250 = 20,000 per arm)

Share of "same" answers by cycle (epochs 10 / 20 / 30 / 40), mean over seeds: M_B 44 % / 66 % / 50 % / 33 %; M_DINO 68 % / 47 % / 35 % / 29 % (M_orc, D2: 84–92 % in cycles 1–3, 34–41 % in cycle 4). Units after / before the merge step, mean ratio: M_B 0.94 / 0.87 / 0.88 / 0.90; M_DINO 0.88 / 0.89 / 0.90 / 0.90.
Per-cycle per-seed counts are in `/bhallukah/dd25007/phaseD3/out/evaluate.txt`; the monitor rows are in `reports/phaseD3_monitor.md`.

| dataset | M_B share of questions | M_B share of "same" | M_DINO share of questions | M_DINO share of "same" |
|---|---|---|---|---|
| AmvrakikosTurtles | 0.0 % | 0.0 % | 0.5 % | 0.4 % |
| CatIndividualImages | 38.0 % | 28.6 % | 19.4 % | 32.1 % |
| Chicks4FreeID | 4.1 % | 5.2 % | 2.1 % | 3.7 % |
| CowDataset | 4.4 % | 6.1 % | 6.0 % | 6.9 % |
| DogFaceNet | 12.3 % | 9.2 % | 2.4 % | 5.3 % |
| MPDD | 4.4 % | 4.6 % | 0.5 % | 1.1 % |
| MultiCamCows2024 | 18.0 % | 21.1 % | 16.9 % | 8.1 % |
| PolarBearVidID | 6.0 % | 8.7 % | 5.0 % | 6.5 % |
| PrimFace | 4.4 % | 5.8 % | 9.2 % | 10.6 % |
| ReunionTurtles | 0.1 % | 0.1 % | 3.3 % | 1.0 % |
| SeaStarReID2023 | 7.2 % | 9.6 % | 32.3 % | 22.7 % |
| SouthernProvinceTurtles | 1.0 % | 1.0 % | 1.8 % | 1.1 % |
| ZakynthosTurtles | 0.1 % | 0.1 % | 0.7 % | 0.5 % |

The two rankers send their questions to different datasets: M_B puts 38 % on CatIndividualImages and 12 % on DogFaceNet, M_DINO 32 % on SeaStarReID2023 and 19 % on Cat. Turtles get few questions under M_B (1.2 % in total) and 6.3 % under M_DINO.

## Checks (Prompt 2, step 1)

- **All 8 runs completed 50 epochs:** evals after epochs 9/19/29/39/49 present, `checkpoint_50.pth.tar` present, final table present, `run.done` = RUN_DONE for all 8 (wrapper logged success for each).
- **Pairs within caps:** yes, every run below its cap at every cycle (final totals above).
- **Monitor** (32 seed-cycle rows over both arms, `reports/phaseD3_monitor.md`): 1,250 questions in every row; cross-dataset, self-pair, implied and repeated questions: 0 in every row; every answer equals the ground truth; `order_uses_gt` = False in all rows; the DINO cache sha `5775d02b…` in all M_DINO rows. **No kill flag at any time.**
- The final table of each run is the one printed after "Test with the best model" in its last attempt; its micro mAP equals the epoch-49 evaluation's micro mAP in all 8 runs (and in the 4 D2 runs).

## Correction made during the evaluation

~~M_B seed 2 macro 45.27, M_B 54.71 ± 6.30, diff −1.48 pp, p = 1.0000, verdict FAILS~~ was the first-pass output of `evaluate.py` and was **wrong**. `final_table()` (from D2) sorted the attempt logs as text, so with 13 attempt logs `attempt_4.log` (an epoch-9 table of the early attempt) sorted after `attempt_12.log` and was taken as the final table. I found it because M_B seed 2's final micro (61.79) in its own log did not match the table used. Fixed to numeric order (`tools/partner_d2/evaluate.py`), and a check that every run's final-table micro equals its epoch-49 micro now passes for all 12 runs (D3 and D2). The D2 result is unchanged (its runs had at most 4 attempts, so the text and numeric order coincide; M_orc values are identical before and after). All numbers in this report are from the corrected run.

## How the runs went, and what to be careful about

- **The runs were disturbed.** The cards were shared with other jobs, and out-of-memory errors (CUDA and faiss) killed attempts repeatedly: attempts per run M_B 5 / 9 / 13 / 5 and M_DINO 9 / 3 / 3 / 5 (seeds 0–3). Each was continued from its newest resume file (`tools/partner_d3/relaunch_failed.sh`); M_B seed 2 had to restart from epoch 0 once before its first resume file existed. Card-held time was 739,085 s = **205 GPU-h** (the stop rule was 160; you raised the cap to 300). Some runs after 2026-10-24 ran with `infra/oom_guard.py` (ballast and retry of the re-ranking call; env-gated, no effect on numbers by design); its log lines appear in 6 of the 8 runs.
- **I did not verify that a resumed run reproduces an uninterrupted run bit for bit** for these arms (that was shown for C0 in Phase 2b, not with the merge flags, and not across a change of card). The resumed runs' results are in line with the unresumed M_DINO seeds 1 and 2 (3 attempts each); seeds with many attempts are not outliers (M_B seed 2 58.78 is the highest M_B seed).
- **`scripts/run_resumable.sh` was edited while wrappers were running** (to add `ATTEMPT_START` and `RESUME_FROM`). Bash reads a script as it runs, so some wrappers wrote an empty `run.done` instead of RUN_DONE / RUN_FAILED. I corrected `run.done` by hand for M_DINO seeds 1 and 2 (the wrapper log says success; a note was appended to their `wrapper.log`) and made the relauncher and watcher accept a logged success. This changed no training; it caused the late-detection of two dead runs.
- **Statistics:** n = 4 per arm. p = 0.0286 is the floor and says only that the two sets of four do not overlap. Hedges g values of 3.7 and 6.0 come from very small sds and are not precise effect sizes. M_DINO vs M_B is not resolved by these data (g = 1.0, p = 0.17).
- **M_DINO's advantage in D1 was GT-assisted** (D3.1 gate 1: D1's R_DINO row let only the fragment units generate candidates). The in-run M_DINO uses all units, which recovers about 7–16 % fewer merges offline on seed 0, so a smaller advantage over M_B than D1 suggested is consistent with that.

## Not measured, and why

- Why M_B and M_DINO capture 54 % and 71 % of the bound (and not more), or how much of the gap is the candidate list (20 nearest units by memory-bank centroid), the medoid-pair question, or the ranker. Not isolated; no run varies one factor.
- The effect of the 5,000-pair cut and of the merge questions separately, as in D2.
- Other rankers (other DINO sizes, patch features, fine-tuned or local-feature matchers), other question budgets, more seeds. The decision rules do not allow extra seeds without a new rule.
- A full-length bit-for-bit resume check for the merge arms (see above).
- Per-dataset significance.
