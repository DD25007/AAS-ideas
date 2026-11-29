# Phase D2.2 — M_orc (bounded-oracle merge arm) vs C0, 4 seeds

Branch `d2-merge-bound`, code `594d2bc` (launched with no re-gate, owner decision). Runs: `/bhallukah/dd25007/phaseD2/runs/M_orc/s{0..3}`.
Tables: `tools/partner_d2/evaluate.py` (output `/bhallukah/dd25007/phaseD2/out/evaluate.txt`, `.json`), per-cycle monitor `reports/phaseD2_monitor.md` (`tools/partner_d2/monitor.py`).
C0 = plain ConSam seeds 0–3, existing runs (Phase A A4b table).

**M_orc** = ConSam with the cycle-0 budget cut by 5,000 pairs, plus 1,250 oracle-ordered merge questions at each of cycles 1–4 (5,000 per run), every merge question counted as a human pair.
It uses ground truth to answer and to order the questions, so it is an upper bound on what a partner-discovery method could gain at that question budget, not a deployable method.

## Pre-registered rule (unchanged, verbatim from `reports/phaseD2_1_gate.md`)

Compare M_orc (seeds 0–3) with C0 (seeds 0–3, existing runs), macro mAP over 13 datasets: BOUND PASSES if mean(M_orc) − mean(C0) ≥ +1.0 pp and exact two-sided permutation p < 0.05 (70 splits, 4+4) and every M_orc seed's total pairs ≤ its C0 seed's total; DIRECTION CLOSED if difference < +0.5 pp; otherwise inconclusive (no extra seeds without a new rule).

## Result: BOUND PASSES

| | M_orc (mean ± sd, ddof=1) | C0 | difference | exact two-sided permutation p |
|---|---|---|---|---|
| macro mAP (13 datasets) | 59.69 ± 0.30 | 56.19 ± 0.25 | **+3.50 pp** | 0.0286 (70 splits) |
| micro mAP | 64.38 ± 0.43 | 58.90 ± 0.52 | +5.48 pp | 0.0286 |

- Hedges g (macro) = 11.13. With 4 + 4 seeds, p = 0.0286 (= 2/70) is the smallest p the test can give; it is reached when every M_orc seed beats every C0 seed, which is the case here.
- Per-seed macro, M_orc: 60.10, 59.70, 59.43, 59.54. C0: 56.20, 55.90, 56.16, 56.51. All four M_orc seeds are above all four C0 seeds.
- Total pairs (all human pairs incl. the 5,000 merge questions), M_orc vs C0: s0 61,634 vs 67,358; s1 64,034 vs 68,413; s2 64,411 vs 66,129; s3 63,772 vs 67,358. Every seed is below its C0 total, by 1,718 to 5,724 pairs. No seed exceeded its cap.
- Rule check: +3.50 ≥ +1.0, p = 0.0286 < 0.05, pairs condition true, therefore BOUND PASSES.

### Per-dataset mAP (mean ± sd over 4 seeds, %)

| dataset | M_orc | C0 | diff (pp) |
|---|---|---|---|
| AmvrakikosTurtles (turtle) | 20.80 ± 1.31 | 20.93 ± 1.93 | −0.12 |
| CatIndividualImages | 74.18 ± 0.55 | 67.85 ± 0.49 | +6.33 |
| Chicks4FreeID | 75.04 ± 0.62 | 72.14 ± 1.29 | +2.90 |
| CowDataset | 83.86 ± 1.05 | 82.33 ± 1.33 | +1.52 |
| DogFaceNet | 43.50 ± 1.09 | 40.67 ± 0.68 | +2.83 |
| MPDD | 84.20 ± 0.75 | 82.65 ± 0.69 | +1.56 |
| MultiCamCows2024 | 70.45 ± 1.57 | 59.94 ± 2.20 | +10.52 |
| PolarBearVidID | 64.83 ± 1.96 | 60.39 ± 1.02 | +4.44 |
| PrimFace | 56.37 ± 0.90 | 50.99 ± 0.92 | +5.38 |
| ReunionTurtles (turtle) | 29.96 ± 0.81 | 28.46 ± 0.76 | +1.49 |
| SeaStarReID2023 | 83.65 ± 1.92 | 78.94 ± 1.97 | +4.71 |
| SouthernProvinceTurtles (turtle) | 58.72 ± 1.46 | 55.34 ± 1.54 | +3.38 |
| ZakynthosTurtles (turtle) | 30.46 ± 3.53 | 29.91 ± 1.48 | +0.56 |

The gain is largest on MultiCamCows2024 (+10.5), CatIndividualImages (+6.3) and PrimFace (+5.4). Turtles individually: Amvrakikos −0.12 (about 0.1 % of the questions went there), Reunion +1.49, SouthernProvince +3.38, Zakynthos +0.56 (differences below one sd of the C0 or M_orc seeds for Amvrakikos, Zakynthos). Per-dataset differences are from 4 + 4 seeds without a per-dataset test; read them as descriptive.

### Merge questions (4 seeds × 4 cycles × 1,250 = 20,000)

| dataset | share of merge questions | share of "same" answers |
|---|---|---|
| AmvrakikosTurtles | 0.1 % | 0.2 % |
| CatIndividualImages | 31.6 % | 26.9 % |
| Chicks4FreeID | 4.4 % | 4.8 % |
| CowDataset | 4.5 % | 5.3 % |
| DogFaceNet | 14.8 % | 13.4 % |
| MPDD | 3.8 % | 3.7 % |
| MultiCamCows2024 | 17.9 % | 19.8 % |
| PolarBearVidID | 5.9 % | 6.7 % |
| PrimFace | 5.0 % | 5.5 % |
| ReunionTurtles | 0.4 % | 0.5 % |
| SeaStarReID2023 | 9.8 % | 11.4 % |
| SouthernProvinceTurtles | 1.4 % | 1.6 % |
| ZakynthosTurtles | 0.2 % | 0.3 % |

Same / different per cycle (epochs 10, 20, 30, 40), summed over seeds, from `reports/phaseD2_monitor.md`: the "same" answers are 84–92 % of the questions in cycles 1–3 (1,054–1,146 of 1,250 per run) and drop to 34–41 % in cycle 4 (427–514), i.e. the oracle-ordered candidate list is nearly exhausted of true partners by cycle 4. Units went from about 5,400 → 4,600 after cycle 1 and about 2,100 → 1,750 after cycle 4.

## Monitoring checks (all 16 seed × cycle rows, `reports/phaseD2_monitor.md`)

- Merge questions asked: 1,250 in every row.
- Cross-dataset: 0 in all 16 rows (the medoid fix of `594d2bc` works in the real runs; gate 2 had found 1 of 1,250 in the unfixed code).
- Self-pairs 0, implied pairs 0, repeated pairs 0; every answer equals the ground truth, in every row.
- `consumed_total` below the seed's cap at every cycle (final totals above). The cap lowered the ConSam budget (`cap_binds` = True) in every cycle from cycle 1 on.
- ML/CL sha256 are logged at every cycle (`[record]` lines in the attempt logs), at cycle 0 and after the merge at cycles 1–4, for all seeds.
- Kill conditions: none triggered.

Intermediate evals (after epochs 9/19/29/39, M_orc minus C0 of the same seed, macro mAP; monitoring only, no decision taken): epoch 9 −1.28 / −0.09 / +1.20 / +0.84 pp; epoch 19 +1.39 / +1.16 / +2.15 / +1.76; epoch 29 +2.78 / +2.18 / +2.47 / +0.75; epoch 39 +3.56 / +3.36 / +3.15 / +3.23 (seeds 0–3).

## Runs, cost and what to be careful about

- **Wall time per seed** (1 card each): 16.8, 18.8, 16.8, 18.2 h; total about 70.7 GPU-h, marginally above the 70 GPU-h projection (node load); as instructed, no seed was stopped for that.
- **Seed 1 was resumed.** Attempt 0 crashed in epoch 47–48 (a DataLoader `ConnectionResetError`), attempts 1 and 2 hit CUDA out-of-memory because other processes had filled the shared card, and attempt 3 resumed from `resume_epoch40.pth` and finished (epochs 41–49). Resume succeeded, so this is not a kill condition. I did not separately test that a resume reproduces an M_orc run bit for bit (that was verified for C0, not with the merge flags); the merge answers of cycle 4 are in the resume file and were not redone. Seed 1's macro (59.70) is in line with the other seeds.
- Because the resume rebuilt `run_record.json`, `evaluate.py` now reads the per-cycle records from the `[record]` log lines of all attempts instead (changed in this commit; the check ml+cl = consumed_total passes for all seeds).
- **M_orc spends fewer pairs than C0, not the same number.** The cycle-0 cut is 5,000 and the merge questions are 5,000, but ConSam's later cycles end up with large unused budget (`shortfall` in the records), so the totals are 1.7–5.7 k below C0. That favours C0 on budget, so the pairs condition is met with room, but the arms are not matched pair for pair.
- **What the result means and does not mean.** It shows that if the 5,000 merge questions per run could be targeted by an oracle (ground-truth ordering of the 20-nearest-unit candidates, then answered by ground truth), the macro mAP rises by 3.5 pp at fewer total pairs. It says nothing about whether a real method can find those pairs: the ordering uses ground truth. Whether a deployable ranker can approach this ordering is the D1 question and is not answered here.
- The permutation p cannot be below 0.0286 with 4 + 4 seeds, and the Hedges g of 11 comes from very small sds; treat both as "no overlap between the arms", not as a precise effect-size estimate.
- Per-dataset differences have no multiple-comparison correction and use 4 seeds.
- Not measured here: any non-oracle ordering of merge questions, other values of Q, and which of the two changes (the 5,000-pair cut or the merge questions) contributes how much; the arm is evaluated as a package.

## Files

- `tools/partner_d2/monitor.py`, `watch.sh` (new), `evaluate.py` (reads records from logs), `status.sh`, `launch_morc.sh`.
- `reports/phaseD2_monitor.md` (16 rows plus intermediate mAP).
- Heavy outputs stay under `/bhallukah/dd25007/phaseD2/`.
