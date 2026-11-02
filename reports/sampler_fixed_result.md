# Sampler-fixed — AAS-fixed (stage 1) and M_FU-fixed (stage 2), 4 seeds each

Branch `sampler-fixed`. Design, code and the three gates (flag off bit-identical for C0 s0 and M_FU s0 through epoch 10; flag on: 0 self-pairs): `reports/sampler_fixed_gate.md`. Runs: `/bhallukah/dd25007/phaseSF/runs/{AAS_fixed,MFU_fixed}/s{0..3}`; E1 M_FU runs reused from `/bhallukah/dd25007/phaseE1/runs/M_FU`, C0 from Phase A. Evaluation: `tools/sampler_fixed/evaluate.py`, full output `reports/sampler_fixed_evaluate.txt` (+ `/bhallukah/dd25007/phaseSF/out/evaluate.json`).
AAS-fixed = C0 arguments + `--consam-fixes`. M_FU-fixed = the E1 M_FU arguments + `--consam-fixes`, `--human-pair-cap` = the same-seed AAS-fixed final total (31,168 / 30,893 / 30,494 / 31,054).

## Result

**Pre-registered rule, applied mechanically: M_FU-fixed vs AAS-fixed = POSITIVE** (macro +3.28 pp, exact two-sided p = 0.0286 over 70 splits, Hedges g = 6.11, M_FU-fixed pairs ≤ AAS-fixed pairs on every seed). The difference is positive on all four seeds (+2.51 / +4.21 / +3.25 / +3.16 pp; every M_FU-fixed seed above every AAS-fixed seed). p = 0.0286 is the smallest p 4 + 4 seeds can give.

Descriptive effect of the fix (difference, p; not pre-registered verdicts): **AAS-fixed − C0 = −2.99 pp macro** (p = 0.0286, g = −6.27; micro −2.97) and **M_FU-fixed − M_FU = −2.84 pp macro** (p = 0.0286, g = −7.28; micro −3.42). Both fixed arms are *worse* than their unfixed counterparts on all four seeds, and they use less than half the human pairs (about 30–31k against 64–67k). The runs do not separate the effect of the code fix from the effect of having fewer pairs (see Caveats).

## Four arms (macro / micro mAP %, mean ± sd over seeds 0–3, ddof = 1)

| arm | macro | micro | per-seed macro (s0 / s1 / s2 / s3) | per-seed micro | total pairs per seed | mean pairs |
|---|---|---|---|---|---|---|
| C0 | 56.19 ± 0.25 | 58.90 ± 0.52 | 56.20 / 55.90 / 56.16 / 56.51 | 58.86 / 58.45 / 58.65 / 59.64 | 67,358 / 68,413 / 66,129 / 67,358 | 67,314.5 |
| M_FU (E1) | 59.33 ± 0.28 | 62.98 ± 0.51 | 59.41 / 58.97 / 59.30 / 59.63 | 63.50 / 62.39 / 63.29 / 62.74 | 65,011 / 63,757 / 65,669 / 63,436 | 64,468.2 |
| **AAS-fixed** | 53.20 ± 0.53 | 55.93 ± 0.46 | 53.55 / 52.55 / 52.99 / 53.71 | 56.28 / 55.73 / 55.38 / 56.33 | 31,168 / 30,893 / 30,494 / 31,054 | 30,902.2 |
| **M_FU-fixed** | 56.48 ± 0.39 | 59.56 ± 0.42 | 56.06 / 56.76 / 56.25 / 56.87 | 59.00 / 60.01 / 59.70 / 59.54 | 30,530 / 30,280 / 30,021 / 30,153 | 30,246.0 |

| comparison | macro diff | exact p (70 splits) | Hedges g | micro diff (p) | per-seed macro diff (pp) | role |
|---|---|---|---|---|---|---|
| M_FU-fixed vs AAS-fixed | **+3.28 pp** | 0.0286 | 6.11 | +3.63 pp (0.0286) | +2.51 / +4.21 / +3.25 / +3.16 | **pre-registered: POSITIVE** (≥ +1.0, p < 0.05, pairs condition holds: 30,530 ≤ 31,168; 30,280 ≤ 30,893; 30,021 ≤ 30,494; 30,153 ≤ 31,054) |
| AAS-fixed vs C0 | −2.99 pp | 0.0286 | −6.27 | −2.97 pp (0.0286) | −2.65 / −3.35 / −3.17 / −2.80 | descriptive |
| M_FU-fixed vs M_FU | −2.84 pp | 0.0286 | −7.28 | −3.42 pp (0.0286) | −3.35 / −2.21 / −3.06 / −2.76 | descriptive |

For orientation (not a pre-registered comparison, no test run beyond what is printed in `sampler_fixed_evaluate.txt`): the merge effect is about the same size with and without the fix (M_FU − C0 = +3.14 pp from E1; M_FU-fixed − AAS-fixed = +3.28 pp), and M_FU-fixed (56.48 at 30.2k pairs) sits at C0's level (56.19 at 67.3k pairs).

**Checks (asserted in `evaluate.py`):** all 8 new runs completed 50 epochs with 1 attempt each (no resume), 0 Tracebacks, `checkpoint_50.pth.tar` present; each run's final-table micro mAP equals its epoch-49 micro mAP (identical to 6 decimals, all 12 runs used: M_FU 0.6350 / 0.6239 / 0.6329 / 0.6274, AAS-fixed 0.5628 / 0.5573 / 0.5538 / 0.5633, M_FU-fixed 0.5900 / 0.6001 / 0.5970 / 0.5954); ml + cl of the last record = consumed_total; self-pairs asked = 0 in every cycle of all 8 runs.

## Per-dataset mAP (%), mean ± sd over 4 seeds (turtles marked)

| dataset | C0 | M_FU | AAS-fixed | M_FU-fixed | M_FU-fixed − AAS-fixed | AAS-fixed − C0 | M_FU-fixed − M_FU |
|---|---|---|---|---|---|---|---|
| AmvrakikosTurtles (turtle) | 20.93 ± 1.93 | 23.14 ± 0.52 | 19.12 ± 0.28 | 21.81 ± 0.95 | +2.70 | -1.81 | -1.32 |
| CatIndividualImages | 67.85 ± 0.49 | 71.65 ± 0.38 | 64.85 ± 0.24 | 68.67 ± 0.70 | +3.82 | -3.00 | -2.98 |
| Chicks4FreeID | 72.14 ± 1.29 | 74.87 ± 0.38 | 66.11 ± 1.80 | 70.79 ± 1.84 | +4.68 | -6.04 | -4.08 |
| CowDataset | 82.33 ± 1.33 | 83.94 ± 0.35 | 79.41 ± 1.55 | 81.28 ± 0.93 | +1.87 | -2.92 | -2.66 |
| DogFaceNet | 40.67 ± 0.68 | 43.95 ± 0.76 | 40.44 ± 0.24 | 42.59 ± 0.58 | +2.15 | -0.23 | -1.37 |
| MPDD | 82.65 ± 0.69 | 83.83 ± 0.99 | 82.21 ± 0.65 | 82.69 ± 0.89 | +0.47 | -0.43 | -1.14 |
| MultiCamCows2024 | 59.94 ± 2.20 | 65.91 ± 2.20 | 51.86 ± 2.53 | 57.17 ± 3.18 | +5.31 | -8.08 | -8.73 |
| PolarBearVidID | 60.38 ± 1.02 | 63.54 ± 2.10 | 58.13 ± 0.99 | 59.66 ± 1.85 | +1.53 | -2.25 | -3.88 |
| PrimFace | 50.99 ± 0.92 | 57.02 ± 2.30 | 46.67 ± 2.07 | 54.43 ± 1.10 | +7.76 | -4.32 | -2.59 |
| ReunionTurtles (turtle) | 28.46 ± 0.76 | 28.96 ± 1.52 | 28.26 ± 0.57 | 29.01 ± 1.68 | +0.75 | -0.20 | +0.05 |
| SeaStarReID2023 | 78.94 ± 1.97 | 83.42 ± 2.13 | 70.45 ± 4.11 | 77.31 ± 1.28 | +6.86 | -8.48 | -6.11 |
| SouthernProvinceTurtles (turtle) | 55.34 ± 1.54 | 59.07 ± 1.19 | 55.70 ± 1.53 | 57.34 ± 3.07 | +1.65 | +0.36 | -1.72 |
| ZakynthosTurtles (turtle) | 29.90 ± 1.48 | 31.97 ± 3.21 | 28.40 ± 2.24 | 31.55 ± 1.03 | +3.15 | -1.50 | -0.43 |

Difference columns are descriptive (4 + 4 seeds, no per-dataset test, no multiplicity correction); the macro differences are their means (+3.28, −2.99, −2.84). M_FU-fixed is ahead of AAS-fixed on all 13 datasets; the largest gaps are PrimFace +7.76, SeaStarReID2023 +6.86, MultiCamCows2024 +5.31, Chicks4FreeID +4.68. AAS-fixed is below C0 on 12 of 13 datasets (SouthernProvinceTurtles +0.36 is the exception), most on MultiCamCows2024 −8.08 and SeaStarReID2023 −8.48.

## Pairs per seed and cycle, merge questions, and what the cap removed

Definitions (all from lines the runs already log; nothing in the training path was changed for this): *ConSam drawn* = `[consam-fixes] asked` (before the cycle-0 cut); *ConSam kept* = pairs ConSam contributed to the cycle after the cut; *pool entries p>0* = U_us entries with p > 0 plus U_os pairs; *ConSam budget under the cap* = `sampler_budget` of the `[human-pair-cap]` line = min(42,289, cap − consumed − merge questions still to come); *dropped by the cap, ConSam* = min(42,289, pool entries) − min(capped budget, pool entries), i.e. pool entries the draw could no longer take because of the cap (counted before the repeat-pair filter); *dropped by the cap, merge* = 1,250 − `q_max` of the merge step. The run's own `cap_binds` flag only compares the cap with the base budget of 42,289 and is true in almost every cycle; it is not used.

**The cap first binds at epoch 40 (the last cycle) in seeds 0, 1 and 2 and never in seed 3; it never removes a merge question.** In seeds 0–2 it removes 463 / 948 / 1,157 ConSam pool entries at epoch 40 and nothing earlier. All merge steps ask the full 1,250 (`q_max` 1,250, stop reason "budget"). So M_FU-fixed ends 638 / 613 / 473 / 901 pairs below the AAS-fixed totals (cap not exhausted in seed 3's last cycle: ConSam's pool is the limit, 1,416 drawn against a budget of 2,317).

### M_FU-fixed

| seed | epoch | ConSam drawn | cycle-0 cut | ConSam kept | merge asked (q_max) | pool entries p>0 | ConSam budget under the cap | dropped by the cap: ConSam / merge | pairs consumed after | self-pairs asked |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 17915 | 5000 | 12915 | 0 | 17969 | 26168 | 0 / 0 | 12915 | 0 |
| 0 | 10 | 5272 | 0 | 5272 | 1250 (1250) | 5611 | 13253 | 0 / 0 | 19437 | 0 |
| 0 | 20 | 3604 | 0 | 3604 | 1250 (1250) | 4446 | 7981 | 0 / 0 | 24291 | 0 |
| 0 | 30 | 2557 | 0 | 2557 | 1250 (1250) | 3617 | 4377 | 0 / 0 | 28098 | 0 |
| 0 | 40 | 1182 | 0 | 1182 | 1250 (1250) | 2283 | 1820 | 463 / 0 | 30530 | 0 |
| 1 | 0 | 17915 | 5000 | 12915 | 0 | 17969 | 25893 | 0 / 0 | 12915 | 0 |
| 1 | 10 | 5419 | 0 | 5419 | 1250 (1250) | 5908 | 12978 | 0 / 0 | 19584 | 0 |
| 1 | 20 | 3625 | 0 | 3625 | 1250 (1250) | 4594 | 7559 | 0 / 0 | 24459 | 0 |
| 1 | 30 | 2357 | 0 | 2357 | 1250 (1250) | 3376 | 3934 | 0 / 0 | 28066 | 0 |
| 1 | 40 | 964 | 0 | 964 | 1250 (1250) | 2525 | 1577 | 948 / 0 | 30280 | 0 |
| 2 | 0 | 17915 | 5000 | 12915 | 0 | 17969 | 25494 | 0 / 0 | 12915 | 0 |
| 2 | 10 | 5316 | 0 | 5316 | 1250 (1250) | 5718 | 12579 | 0 / 0 | 19481 | 0 |
| 2 | 20 | 3535 | 0 | 3535 | 1250 (1250) | 4380 | 7263 | 0 / 0 | 24266 | 0 |
| 2 | 30 | 2551 | 0 | 2551 | 1250 (1250) | 3657 | 3728 | 0 / 0 | 28067 | 0 |
| 2 | 40 | 704 | 0 | 704 | 1250 (1250) | 2334 | 1177 | 1157 / 0 | 30021 | 0 |
| 3 | 0 | 17915 | 5000 | 12915 | 0 | 17969 | 26054 | 0 / 0 | 12915 | 0 |
| 3 | 10 | 5096 | 0 | 5096 | 1250 (1250) | 5489 | 13139 | 0 / 0 | 19261 | 0 |
| 3 | 20 | 3654 | 0 | 3654 | 1250 (1250) | 4470 | 8043 | 0 / 0 | 24165 | 0 |
| 3 | 30 | 2072 | 0 | 2072 | 1250 (1250) | 2957 | 4389 | 0 / 0 | 27487 | 0 |
| 3 | 40 | 1416 | 0 | 1416 | 1250 (1250) | 2286 | 2317 | 0 / 0 | 30153 | 0 |

Merge questions per cycle, M_FU-fixed (asked / same / different, same-rate), epochs 10 / 20 / 30 / 40: s0 1,250 / 617 / 633 (0.494), 878 / 372 (0.702), 927 / 323 (0.742), 654 / 596 (0.523); s1 0.424, 0.554, 0.767, 0.592; s2 0.482, 0.569, 0.750, 0.527; s3 0.490, 0.880, 0.768, 0.519. E1 M_FU (same ordering, unfixed sampler) for comparison: cycle 1 0.669–0.696, cycle 2 0.603–0.726, cycle 3 0.612–0.736, cycle 4 0.406–0.411. The same-rate in M_FU-fixed's first merge cycle is lower (0.42–0.49 against 0.67–0.70); the state the merge step sees is a different trajectory (the ConSam answers of cycles 0 and 1 differ), and I did not test why.

### AAS-fixed (no cap, no merge)

| seed | epoch | ConSam drawn | cycle-0 cut | ConSam kept | merge asked (q_max) | pool entries p>0 | ConSam budget under the cap | dropped by the cap: ConSam / merge | pairs consumed after | self-pairs asked |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 17915 | 0 | 17915 | 0 | 17969 | – | 0 / 0 | 17915 | 0 |
| 0 | 10 | 4203 | 0 | 4203 | 0 | 4520 | – | 0 / 0 | 22118 | 0 |
| 0 | 20 | 3541 | 0 | 3541 | 0 | 4209 | – | 0 / 0 | 25659 | 0 |
| 0 | 30 | 3384 | 0 | 3384 | 0 | 4642 | – | 0 / 0 | 29043 | 0 |
| 0 | 40 | 2125 | 0 | 2125 | 0 | 3115 | – | 0 / 0 | 31168 | 0 |
| 1 | 0 | 17915 | 0 | 17915 | 0 | 17969 | – | 0 / 0 | 17915 | 0 |
| 1 | 10 | 4065 | 0 | 4065 | 0 | 4356 | – | 0 / 0 | 21980 | 0 |
| 1 | 20 | 3584 | 0 | 3584 | 0 | 4342 | – | 0 / 0 | 25564 | 0 |
| 1 | 30 | 2971 | 0 | 2971 | 0 | 3888 | – | 0 / 0 | 28535 | 0 |
| 1 | 40 | 2358 | 0 | 2358 | 0 | 3477 | – | 0 / 0 | 30893 | 0 |
| 2 | 0 | 17915 | 0 | 17915 | 0 | 17969 | – | 0 / 0 | 17915 | 0 |
| 2 | 10 | 4174 | 0 | 4174 | 0 | 4509 | – | 0 / 0 | 22089 | 0 |
| 2 | 20 | 3478 | 0 | 3478 | 0 | 4201 | – | 0 / 0 | 25567 | 0 |
| 2 | 30 | 2756 | 0 | 2756 | 0 | 3618 | – | 0 / 0 | 28323 | 0 |
| 2 | 40 | 2171 | 0 | 2171 | 0 | 3085 | – | 0 / 0 | 30494 | 0 |
| 3 | 0 | 17915 | 0 | 17915 | 0 | 17969 | – | 0 / 0 | 17915 | 0 |
| 3 | 10 | 4524 | 0 | 4524 | 0 | 4960 | – | 0 / 0 | 22439 | 0 |
| 3 | 20 | 3783 | 0 | 3783 | 0 | 4628 | – | 0 / 0 | 26222 | 0 |
| 3 | 30 | 2699 | 0 | 2699 | 0 | 3714 | – | 0 / 0 | 28921 | 0 |
| 3 | 40 | 2133 | 0 | 2133 | 0 | 3265 | – | 0 / 0 | 31054 | 0 |

AAS-fixed's ConSam draw is limited by the pool, not by the budget, in every cycle (shortfall 24–40k of 42,289): it asks 17,915 pairs in cycle 0 (17,969 entries with p > 0) and 2.1–4.5k in each later cycle.

## Caveats

- **n = 4 per arm.** p = 0.0286 is the floor; Hedges g of 6–7 come from very small sds and are not precise effect sizes.
- **The fix and the pair count are confounded.** `--consam-fixes` bundles three changes; the s_min fix alone removes about two thirds of the U_us pool (cycle 0: 17,861 of 54,411 entries keep p > 0), so both fixed arms ask less than half the pairs of their unfixed counterparts. The −2.99 / −2.84 pp are the effect of "the fixed sampler" as it behaves with this budget, not of any single change, and not at equal pairs. No arm with the fix and an equal number of pairs, and no run of one fix at a time, exists.
- **The pre-registered verdict compares two arms at about equal pairs (30.2k vs 30.9k) but at an operating point far from E1's** (64–67k pairs); the 5,000 merge questions are 16.5% of M_FU-fixed's budget (7.7% in E1), and the cycle-0 cut of 5,000 takes 28% of its cycle-0 pairs (12,915 kept of 17,915 drawn), whereas in E1 it took 12%. The POSITIVE verdict says nothing about the fix's merit.
- **The "pairs dropped by the cap" is a derived quantity** (pool entries not drawable, before the repeat filter, with the pool size taken as U_us p>0 plus U_os pairs, which share no pair in the logged cycles of the earlier check); the logs do not print the number of pairs a draw would have produced without the cap.
- **E1 M_FU and C0 were run with earlier code.** The flag-off gates show bit-identity to those runs through epoch 10 for seed 0 only (`sampler_fixed_gate.md`); nothing was re-run for later cycles or other seeds with the flag off.
- **Incident (no effect on any number):** the launcher picked GPU 6 for M_FU-fixed seed 3 at 2026-10-31 15:34, another job took that card's slot lock first, `run_resumable.sh` refused to start, and the launcher did not notice; the run started at 2026-11-01 11:26 on GPU 7 (empty directory kept as `MFU_fixed/s3_refused_launch`). All 8 new runs ran uninterrupted; load-driven cost was not a kill reason.
- Cost (wall-clock of the single attempt, one card each): AAS-fixed 12.7 / 10.9 / 15.1 / 9.8 h = 48.5 GPU-h; M_FU-fixed 23.7 / 18.7 / 15.1 / 19.7 h = 77.2 GPU-h; gates 8 GPU-h. Total about 134 GPU-h (stage 2 estimate: ~70).

## Not measured

- Which of the three changes causes the macro drop, and whether the fixed sampler at the old pair count (e.g. with s_min lowered so the pool keeps its size) would beat C0.
- Why the first merge cycle's same-rate is lower in M_FU-fixed than in M_FU, and why MultiCamCows2024 / SeaStarReID2023 lose most under the fix.
- Anything about seeds other than 0–3, or about more cycles/epochs.
