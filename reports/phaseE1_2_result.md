# Phase E1.2 — the full method (FUSE\* ordering + yield routing) vs C0 and vs M_DINO, 4 seeds each

Branch `e1-method`. Runs: `/bhallukah/dd25007/phaseE1/runs/{M_FU,M_FR}/s{0..3}` (this phase) and `/bhallukah/dd25007/phaseD3/runs/M_DINO/s{0..3}` (D3, reused). Evaluation: `tools/partner_e1/evaluate.py`; full output `/bhallukah/dd25007/phaseE1/out/evaluate.txt`, `.json`. Per-cycle monitor: `reports/phaseE1_monitor.md`. Design, gates, E1.0 and the launch: `reports/phaseE1_1_gate.md`.
C0 = plain ConSam seeds 0–3 (Phase A A4b/A4c); M_orc = D2 (macro 59.69 ± 0.30), shown for reference.

**M_FU**: 1,250 merge questions per cycle at cycles 1–4, ordered by FUSE\* = FUSE_U (E1.0: FUSE_U-SEL was not adopted). **M_FR**: the same ordering with yield routing (B_k, batches of 250, stop when a batch's same-rate falls below s_k). Both: candidate list = union of each unit's 20 nearest same-dataset units by memory bank and by DINOv2 centroid, cycle-0 cut 5,000, per-seed cap = the C0 total. The first 1,250 answers of a run are asked in R_DINO order; after that the scorer is fitted on all answers the run has received. Ground truth is used only to answer.

## Pre-registered decision rules (verbatim, unchanged)

Macro mAP over 13 datasets, seeds 0–3, exact two-sided permutation test (70 splits). The pairs condition is that every seed's total pairs ≤ its C0 seed's total. For each comparison:
- **POSITIVE** if the difference ≥ +1.0 pp, p < 0.05 and the pairs condition holds;
- **NEGATIVE** if the difference < +0.5 pp;
- otherwise **inconclusive**.

Comparisons:
1. **M_FR vs C0:** does the method beat AAS?
2. **M_FR vs M_DINO (D3):** does the full method beat the best simple ranker? This is the main novelty claim.
3. **M_FU vs M_DINO:** the fusion effect.
4. **M_FR vs M_FU:** the routing effect.

Also report: the captured share of the D2 bound; micro mAP; per-dataset mAP for C0, M_DINO, M_FU and M_FR, with turtles listed individually; per-cycle merge counts and same-rates; for M_FR, per-cycle routing (B_k, s_k, batches, stop reason) and total pairs per seed.

(The pairs condition is applied to both arms of a comparison; it holds for all of them, so the reading does not matter.)

## Result

**The main claim is not supported. M_FR vs M_DINO is NEGATIVE (−0.16 pp, p = 0.63), and routing did not help: M_FR vs M_FU is NEGATIVE (−0.80 pp). M_FR beats C0 (POSITIVE, +2.34 pp), but M_DINO already did that in D3 (+2.50). Fusion without routing (M_FU) is +0.64 pp over M_DINO, INCONCLUSIVE (p = 0.057).**

| arm | macro mAP (mean ± sd, ddof=1) | per-seed macro (s0 / s1 / s2 / s3) | micro mAP | pairs ≤ C0 on every seed | captured share of the D2 bound |
|---|---|---|---|---|---|
| C0 | 56.19 ± 0.25 | 56.20 / 55.90 / 56.16 / 56.51 | 58.90 ± 0.52 | – | – |
| M_DINO (D3) | 58.69 ± 0.45 | 58.50 / 58.19 / 58.88 / 59.21 | 61.68 ± 0.41 | yes | 71 % |
| **M_FU** | **59.33 ± 0.28** | 59.41 / 58.97 / 59.30 / 59.63 | **62.98 ± 0.51** | yes | **90 %** |
| **M_FR** | 58.53 ± 0.47 | 58.56 / 59.17 / 58.07 / 58.32 | 62.46 ± 0.34 | yes | 67 % |
| M_orc (D2, reference) | 59.69 ± 0.30 | – | 64.38 ± 0.43 | yes | 100 % |

Captured share = (arm − C0) / (M_orc − C0) with M_orc = 59.69 and C0 = 56.19 (exact means give the same figures within 0.1 pp).

| # | comparison | macro diff | exact p (70 splits) | Hedges g | micro diff (p) | **verdict** |
|---|---|---|---|---|---|---|
| 1 | M_FR vs C0 | **+2.34 pp** | 0.0286 | 5.39 | +3.56 pp (0.0286) | **POSITIVE** |
| 2 | M_FR vs M_DINO | **−0.16 pp** | 0.6286 | −0.31 | +0.78 pp (0.0286) | **NEGATIVE** |
| 3 | M_FU vs M_DINO | **+0.64 pp** | 0.0571 | 1.49 | +1.30 pp (0.0286) | **INCONCLUSIVE** (diff in [0.5, 1.0), p ≥ 0.05) |
| 4 | M_FR vs M_FU | **−0.80 pp** | 0.0571 | −1.80 | −0.52 pp (0.1714) | **NEGATIVE** |

How to read these (descriptive, not additional rules):
- p = 0.0286 (2/70) is the smallest p the test can give with 4 + 4 seeds. Comparison 3 is 4/70: M_FU's seed 1 (58.97) is below M_DINO's seed 3 (59.21), so the two sets of four overlap by one pair; the macro difference is positive on all four seeds (+0.91 / +0.78 / +0.43 / +0.42).
- NEGATIVE in this rule means only "the difference is below +0.5 pp". For comparison 2 the difference is ≈ 0 (p = 0.63): no difference was detected, not "M_FR is worse". For comparison 4 the difference is −0.80 with p = 0.057 and g = −1.8; M_FU is ahead on 3 of 4 seeds (M_FR − M_FU per seed: −0.85 / +0.20 / −1.23 / −1.31), which is suggestive of a routing cost but is not significant at 0.05.
- **Micro mAP tells a different story from macro for M_FR vs M_DINO** (micro +0.78 pp, p = 0.0286, all four M_FR seeds above all four M_DINO seeds; macro −0.16). Micro is weighted by dataset size, so the large datasets favour M_FR while the small ones (SeaStar, the turtles) pull the macro down (per-dataset table below). The pre-registered verdict is on macro.
- Not a pre-registered comparison, for orientation: M_FU vs C0 is +3.14 pp (every M_FU seed above every C0 seed, p = 0.0286) and 0.36 pp below M_orc.
- Total pairs (all human pairs, merge questions included), seeds 0–3: C0 67,358 / 68,413 / 66,129 / 67,358 (mean 67,314.5); M_DINO 64,155 / 64,315 / 65,333 / 63,811 (mean 64,403.5); **M_FU 65,011 / 63,757 / 65,669 / 63,436** (mean 64,468.3); **M_FR 62,304 / 62,228 / 63,812 / 63,689** (mean 63,008.3). Every seed of every arm is below its C0 total. M_FR ends 2,317–6,185 pairs (mean 4,306) below the C0 total, because routing stops early and the unspent merge budget is not given back to ConSam; M_FU ends 460–4,656 (mean 2,846) below.

## Checks (Prompt 2, step 1)

- **All 8 E1 runs completed 50 epochs:** `run.done` = RUN_DONE, `checkpoint_50.pth.tar` present and a final per-dataset table in the last attempt log, for all 8; each took 1 attempt (no resume, no relaunch); 0 Tracebacks in any E1 attempt log.
- **Final table = numeric attempt order, and its micro mAP equals the epoch-49 micro mAP in all 12 runs used here** (asserted in `evaluate.py`; the 8 E1 runs and the 4 D3 M_DINO runs): M_FU 0.6350 / 0.6239 / 0.6329 / 0.6274, M_FR 0.6226 / 0.6296 / 0.6235 / 0.6227, M_DINO 0.6158 / 0.6119 / 0.6175 / 0.6219 (seeds 0–3).
- **Pairs ≤ cap:** every cycle of every run is at or below the cap (closest approach over the 12 runs: M_FU seed 2, 460 pairs below its cap of 66,129 at the last cycle; M_DINO seed 2 is 796 below); the per-question monitor shows asked ≤ q_max and consumed + asked ≤ cap for every row.
- **Kill flags: none** (`reports/phaseE1_monitor.md`, regenerated after the last run finished). In all 32 seed-cycle rows (16 per arm): cross-dataset, self-pair, implied and repeated questions: 0; every answer equals the ground truth; no question was asked outside the candidate pool; the DINO cache sha `5775d02b…` and the species cache sha `3ee0241f…` are the ones used in the gate.
- Cost: 134.9 GPU-h of card-held time (the stop rule was 230).

## Per-dataset mAP (%), mean ± sd over 4 seeds

| dataset | C0 | M_DINO | M_FU | M_FR | M_FU − M_DINO (pp) | M_FR − M_DINO (pp) | M_FR − M_FU (pp) |
|---|---|---|---|---|---|---|---|
| AmvrakikosTurtles (turtle) | 20.93 ± 1.93 | 21.65 ± 1.20 | 23.13 ± 0.52 | 19.82 ± 2.04 | +1.49 | −1.82 | −3.32 |
| **CatIndividualImages** | 67.85 ± 0.49 | 70.68 ± 0.33 | 71.65 ± 0.38 | 71.58 ± 0.39 | **+0.97** | **+0.90** | −0.07 |
| Chicks4FreeID | 72.14 ± 1.29 | 74.36 ± 1.50 | 74.87 ± 0.38 | 74.25 ± 0.89 | +0.51 | −0.11 | −0.62 |
| CowDataset | 82.33 ± 1.33 | 83.47 ± 1.88 | 83.94 ± 0.35 | 83.90 ± 0.93 | +0.47 | +0.43 | −0.04 |
| DogFaceNet | 40.67 ± 0.68 | 41.21 ± 0.40 | 43.95 ± 0.76 | 43.27 ± 0.30 | +2.74 | +2.06 | −0.68 |
| MPDD | 82.65 ± 0.69 | 82.38 ± 0.94 | 83.83 ± 0.99 | 84.03 ± 0.22 | +1.45 | +1.65 | +0.20 |
| MultiCamCows2024 | 59.94 ± 2.20 | 65.15 ± 1.63 | 65.91 ± 2.20 | 64.60 ± 0.43 | +0.76 | −0.55 | −1.30 |
| PolarBearVidID | 60.39 ± 1.02 | 63.03 ± 0.79 | 63.54 ± 2.10 | 62.87 ± 1.83 | +0.52 | −0.16 | −0.68 |
| PrimFace | 50.99 ± 0.92 | 56.92 ± 0.93 | 57.02 ± 2.30 | 57.30 ± 0.91 | +0.09 | +0.38 | +0.29 |
| ReunionTurtles (turtle) | 28.46 ± 0.76 | 29.29 ± 1.62 | 28.96 ± 1.52 | 30.15 ± 0.87 | −0.33 | +0.86 | +1.18 |
| **SeaStarReID2023** | 78.94 ± 1.97 | 86.13 ± 1.66 | 83.42 ± 2.13 | 81.78 ± 0.69 | **−2.72** | **−4.36** | −1.64 |
| SouthernProvinceTurtles (turtle) | 55.34 ± 1.54 | 56.36 ± 3.94 | 59.07 ± 1.19 | 56.20 ± 1.20 | +2.71 | −0.16 | −2.87 |
| ZakynthosTurtles (turtle) | 29.91 ± 1.48 | 32.39 ± 1.82 | 31.97 ± 3.21 | 31.15 ± 2.21 | −0.42 | −1.25 | −0.83 |

The difference columns are descriptive only: 4 + 4 seeds, no per-dataset test, no multiplicity correction. The macro difference is the mean of the thirteen numbers in each column (M_FU − M_DINO +0.64, M_FR − M_DINO −0.16, M_FR − M_FU −0.80).

### SeaStar and Cat, per seed (difference to M_DINO of the same seed, pp)

| dataset | arm − M_DINO | s0 | s1 | s2 | s3 |
|---|---|---|---|---|---|
| SeaStarReID2023 | M_FU | −2.06 | −3.66 | −2.93 | −2.21 |
| SeaStarReID2023 | M_FR | −5.82 | −3.52 | −5.21 | −2.88 |
| CatIndividualImages | M_FU | +0.91 | +1.11 | +1.43 | +0.42 |
| CatIndividualImages | M_FR | +0.83 | +1.82 | +0.52 | +0.42 |

- **SeaStarReID2023** has both fused arms behind M_DINO on all four seeds (M_FU −2.7 pp, M_FR −4.4 pp), and M_DINO's 86.13 is the highest value any arm reaches on that dataset (M_orc 83.65). This is the loss that E1.0 predicted before the runs (gate report: FUSE_U recovers 36.8 % of the needed SeaStar merges against 65.1 % for R_DINO offline; "the M_FR vs M_DINO comparison can lose on SeaStar").
- **CatIndividualImages**: both fused arms are ahead of M_DINO on all four seeds (+0.97 / +0.90 pp), and are +3.8 / +3.7 pp over C0; they are below M_orc (74.18) by 2.5–2.6 pp. Cat receives 34 % of the merge questions in both fused arms against 19 % under M_DINO.
- **Where the gains are**: DogFaceNet (+2.7 / +2.1), MPDD (+1.5 / +1.7) and, for M_FU, SouthernProvinceTurtles (+2.7) and Amvrakikos (+1.5). Where M_FR is behind M_FU, the turtle sets stand out: Amvrakikos −3.3, SouthernProvince −2.9, Zakynthos −0.8 (Reunion +1.2). Per-dataset sds are 0.2–4 pp, so most of these single differences are within a seed-to-seed sd (see the sd columns).

### Relation to E1.0 (descriptive, after the fact)

E1.0 measured the offline recovery of needed merges at Q = 5,000 per dataset. Its FUSE_U − R_DINO figure (pp) next to the in-run M_FU − M_DINO mAP difference (pp):

| dataset | E1.0 recovery FUSE_U − R_DINO | in-run mAP M_FU − M_DINO |
|---|---|---|
| DogFaceNet | +30.7 | +2.74 |
| MPDD | +25.2 | +1.45 |
| SouthernProvinceTurtles | +23.0 | +2.71 |
| CatIndividualImages | +15.0 | +0.97 |
| MultiCamCows2024 | +13.9 | +0.76 |
| Chicks4FreeID | +13.9 | +0.51 |
| PolarBearVidID | +4.8 | +0.52 |
| ReunionTurtles | +2.5 | −0.33 |
| AmvrakikosTurtles, CowDataset, ZakynthosTurtles | 0.0 | +1.49, +0.47, −0.42 |
| PrimFace | −3.9 | +0.09 |
| SeaStarReID2023 | −28.3 | −2.72 |

The ordering is the same in direction: the datasets where FUSE_U recovered more than R_DINO offline gain in the runs, and SeaStar, the one with the large offline loss, loses (Spearman ρ = 0.78 over the 13 datasets; post hoc, descriptive only). The sizes are not comparable (the offline figure is a recovery rate at a fixed Q on one state; the run figure is the mAP of a trained model over five cycles with the answers of earlier cycles in the fit). This shows that the offline test pointed the right way; it does not show that the recovery difference causes the mAP difference.

## Merge questions

Questions per cycle (epochs 10 / 20 / 30 / 40), pooled over seeds, and the share of "same" answers:

| arm | questions per cycle (4 seeds pooled) | total | same-rate by cycle |
|---|---|---|---|
| M_DINO | 5,000 / 5,000 / 5,000 / 5,000 | 20,000 | 68.2 % / 46.9 % / 34.5 % / 28.6 % |
| M_FU | 5,000 / 5,000 / 5,000 / 5,000 | 20,000 | 68.2 % / 68.7 % / 69.4 % / 41.1 % |
| M_FR | 4,806 / 4,090 / 6,930 / 2,500 | 18,326 | 65.2 % / 63.4 % / 65.1 % / 57.1 % |

- Cycle 1 of M_FU is in R_DINO order throughout (the first 1,250 answers), and **its counts equal M_DINO's cycle 1 in every seed** (836 / 841 / 870 / 862 "same" of 1,250; units after the merge 4,738 / 4,759 / 4,691 / 4,747 in both). Fusion therefore acts from cycle 2 in M_FU; in M_FR it acts in cycle 1 only for the 369 questions beyond the first 1,250 (seeds 0 and 1 asked more than 1,250 there: 119 and 250 more).
- From cycle 2 on, the fitted scorer raises the same-rate of M_FU above M_DINO's (68.7 % / 69.4 % / 41.1 % against 46.9 % / 34.5 % / 28.6 %): more of the 1,250 questions per cycle are answered "same" and more units are merged (units before→after in cycle 2, mean over seeds: M_FU 4,115 → 3,395, M_DINO 4,115 → 3,660).
- Per seed and cycle (asked / same / different, then same-rate) are in `/bhallukah/dd25007/phaseE1/out/evaluate.txt` and the monitor.

### M_FR routing (B_k from the formula; s_k = share of "same" among ConSam's own answers of the cycle; batches of 250)

| seed | cycle (epoch) | B_k | s_k | batch same-rates (batches of 250, then a partial batch) | stop | asked |
|---|---|---|---|---|---|---|
| 0 | 1 (10) | 1,369 | 0.307 | .904 .788 .600 .544 .508, partial 119 @ .050 | budget | 1,369 |
| 0 | 2 (20) | 2,010 | 0.347 | .936 .908 .000 | yield | 750 |
| 0 | 3 (30) | 3,130 | 0.404 | .888 .820 .768 .660 .596 .444 .328 | yield | 1,750 |
| 0 | 4 (40) | 5,804 | 0.458 | .868 .532 .040 | yield | 750 |
| 1 | 1 (10) | 1,549 | 0.281 | .908 .724 .676 .548 .508 .096 | yield | 1,500 |
| 1 | 2 (20) | 2,090 | 0.346 | .824 .920 .864 .832 .848 .768 .660 .616, partial 90 @ .656 | budget | 2,090 |
| 1 | 3 (30) | 3,094 | 0.478 | .956 .824 .588 .432 | yield | 1,000 |
| 1 | 4 (40) | 6,685 | 0.454 | .816 .336 | yield | 500 |
| 2 | 1 (10) | 805 | 0.299 | .888 .804 .684, partial 55 @ .618 | budget | 805 |
| 2 | 2 (20) | 1,176 | 0.343 | .704 .488 .008 | yield | 750 |
| 2 | 3 (30) | 1,930 | 0.391 | .900 .896 .768 .720 .660 .440 .424, partial 180 @ .394 | budget | 1,930 |
| 2 | 4 (40) | 3,067 | 0.462 | .940 .592 .320 | yield | 750 |
| 3 | 1 (10) | 1,132 | 0.291 | .876 .788 .688 .536, partial 132 @ .568 | budget | 1,132 |
| 3 | 2 (20) | 1,645 | 0.338 | .760 .000 | yield | 500 |
| 3 | 3 (30) | 2,623 | 0.392 | .896 .896 .844 .748 .584 .540 .420 .424 .288 | yield | 2,250 |
| 3 | 4 (40) | 4,169 | 0.466 | .864 .400 | yield | 500 |

Reading: the stop reason is "yield" in 11 of 16 seed-cycles and "budget" in 5 (seed 0 cycle 1, seed 1 cycle 2, seed 2 cycles 1 and 3, seed 3 cycle 1). In cycles 2 and 4 the rule stopped on yield after 500–750 questions in 7 of 8 seed-cycles (the exception is seed 1 cycle 2: 2,090 questions, budget), so M_FR asked half as many questions in cycle 4 as M_FU (2,500 against 5,000 over the four seeds) and 18,326 in total against 20,000. In cycle 3 it asked more (6,930 against 5,000). Total pairs per seed are in the table above.

### Where the merge questions went (share of all questions of the arm, pooled over seeds and cycles)

| dataset | M_DINO | M_FU | M_FR |
|---|---|---|---|
| CatIndividualImages | 19.4 % | 34.0 % | 33.7 % |
| SeaStarReID2023 | 32.3 % | 12.9 % | 14.2 % |
| DogFaceNet | 2.4 % | 17.2 % | 15.4 % |
| MultiCamCows2024 | 16.9 % | 9.2 % | 8.7 % |
| PrimFace | 9.2 % | 5.8 % | 5.9 % |
| CowDataset | 6.0 % | 3.5 % | 3.8 % |
| PolarBearVidID | 5.0 % | 5.1 % | 6.2 % |
| Chicks4FreeID | 2.1 % | 4.1 % | 4.7 % |
| SouthernProvinceTurtles (turtle) | 1.8 % | 3.3 % | 2.7 % |
| MPDD | 0.5 % | 2.3 % | 2.1 % |
| ReunionTurtles (turtle) | 3.3 % | 1.7 % | 1.6 % |
| ZakynthosTurtles (turtle) | 0.7 % | 0.6 % | 0.7 % |
| AmvrakikosTurtles (turtle) | 0.5 % | 0.4 % | 0.3 % |

The fused scorer moves questions from SeaStar (32 % → 13–14 %, about 6,460 → 2,600 questions) to DogFaceNet (2 % → 15–17 %) and Cat (19 % → 34 %). That is the same direction as the mAP changes on those datasets, but the runs do not separate "fewer questions on SeaStar" from "worse questions on SeaStar".

## Correction to the gate report

~~"…and is far ahead on DogFaceNet (+30.5), MPDD (+25.2), SouthernProvinceTurtles (+23.0), CatIndividualImages (+14.9), Chicks4FreeID (+14.8) and MultiCamCows2024 (+13.6)" (`reports/phaseE1_1_gate.md`, line 93)~~ listed the **FUSE_U-SEL − R_DINO** column of the E1.0 per-dataset table for some datasets, while the sentence is about FUSE_U. FUSE_U − R_DINO is DogFaceNet +30.7, MPDD +25.2, SouthernProvince +23.0, Cat +15.0, MultiCamCows +13.9, Chicks4Free +13.9 (table above; SEL differs from FUSE_U by at most 0.9 pp on any dataset). The adoption decision is unaffected: it rests on the pooled recovery and on SeaStar (FUSE_U 36.8 %, SEL 36.6 %, R_DINO 65.1 %), which are right. I have not edited the gate report; the correction is here.

## Caveats

- **n = 4 per arm.** p = 0.0286 is the floor; Hedges g values of 3–5 come from very small sds and are not precise effect sizes. Comparisons 3 and 4 sit at p = 0.057, one step above the 0.05 line; four more seeds could move them either way, and the decision rules do not allow extra seeds without a new rule.
- **The comparison arms were not run under the same conditions.** The E1 runs each ran once, uninterrupted (1 attempt, 0 Tracebacks). The D3 M_DINO runs were disturbed by out-of-memory errors on the shared cards and were resumed from `resume_epoch*.pth` (attempts per run 9 / 3 / 3 / 5); a resumed run was not shown to reproduce an uninterrupted one bit for bit for the merge arms (D3 report). The two M_DINO seeds with only 3 attempts are not outliers, but the effect of the interruptions on M_DINO is not measured. The E1 merge orderings are computed single-threaded (`threadpool_limits(1)`; E1.1 gate) and the D3 ones multi-threaded; M_FU's cycle 1 equals M_DINO's cycle 1 exactly in all four seeds, so no effect shows there, and later cycles are not comparable by this test.
- **M_FU's cycle 1 is M_DINO's cycle 1 by construction** (first 1,250 answers in R_DINO order), so the fusion effect (comparison 3) comes from cycles 2–4 only; M_FR also gets fusion in cycle 1 only beyond the first 1,250 questions.
- **M_FR spends fewer pairs** (63,008 on average against 64,468 for M_FU and 64,404 for M_DINO) and stops earlier in cycle 4. Its comparison with M_FU therefore mixes "ordering of questions under routing" with "fewer questions and fewer pairs". Under the pairs condition both are allowed, and the rules do not ask for equal pairs, but M_FR vs M_FU should not be read as a pure routing effect on equal budgets.
- The pooled-over-datasets merge statistics and the per-dataset mAP differences are descriptive; only the macro and (reported) micro comparisons have a p.

## Not measured, and why

- Why M_FR is below M_FU (fewer questions in cycle 4, the pairs left unspent, the turtle sets, an effect of the yield rule itself): no run varies one of these factors; the descriptions above are not a test.
- Why M_FU/M_FR lose on SeaStarReID2023 in the runs, and whether it is the scorer's ordering or the smaller number of questions SeaStar receives; the in-run scorer's accuracy per species (the out-of-fold AUC of each refit is stored in `fits_last` of every merge record but not analysed here); the selected-sample explanation from E1.0 remains an untested hypothesis.
- Other routing rules (other R_k, s_k, batch size), FUSE_U-SEL in the runs, other seeds, a version of routing that gives unspent pairs back to ConSam, a fused ordering that keeps R_DINO for SeaStar (a per-species switch chosen by the data would need its own pre-registration; nothing was run).
- Per-dataset significance, and any test of the claim that the E1.0 offline recovery predicts the in-run mAP difference beyond the rank correlation shown.
- The effect of the BLAS thread count on D3's question order and of the D3 interruptions on M_DINO (above).
- A C0 bit-identity gate for the E1 code with all flags off was not re-run (see gate 4 in the gate report).
