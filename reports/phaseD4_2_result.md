# Phase D4.2 — cut-only control C_cut: is the D3 gain due to the merge questions?

Branch `d4-validity`. Runs: `/bhallukah/dd25007/phaseD4/runs/C_cut/s{0..3}`. Tables: `tools/partner_d4/evaluate.py` (output `/bhallukah/dd25007/phaseD4/out/evaluate.txt`, `.json`), monitor `reports/phaseD4_monitor.md`. D4.1 (resume identity) and the C_cut design are in `reports/phaseD4_1_gate.md`. D3 numbers are those of `reports/phaseD3_2_result.md`, re-read from the D3 runs.

**C_cut** = ConSam with `--consam-cycle0-cut 5000`, `--merge-queries off`, `--human-pair-cap` = the C0 total of the seed (67,358 / 68,413 / 66,129 / 67,358), seeds 0–3, C0 arguments otherwise; i.e. M_B / M_DINO without the 1,250 merge questions per cycle. Its first 10 epochs are the same as M_B's (same cycle 0 with 37,282 pairs; epoch-9 mAP of seed 0 is 44.99 in both).

## Pre-registered rules (verbatim, unchanged)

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

## Result

| comparison | macro difference | exact p (70 splits) | Hedges g | micro difference (p) | verdict |
|---|---|---|---|---|---|
| **C_cut vs C0** (cut effect) | **−0.44 pp** | 0.0857 | −1.74 | −0.42 pp (0.371) | **no cut gain** |
| **M_B vs C_cut** (merge-question effect) | **+2.34 pp** | 0.0286 | 4.65 | +2.89 pp (0.0286) | **ESTABLISHED** |
| **M_DINO vs C_cut** (merge-question effect) | **+2.94 pp** | 0.0286 | 7.47 | +3.20 pp (0.0286) | **ESTABLISHED** |
| (for reference, D3) M_B vs C0 | +1.90 pp | 0.0286 | 3.65 | +2.47 pp | – |
| (for reference, D3) M_DINO vs C0 | +2.50 pp | 0.0286 | 6.03 | +2.78 pp | – |

| arm | macro mAP (mean ± sd, ddof = 1) | micro mAP | per-seed macro (seeds 0–3) |
|---|---|---|---|
| C0 | 56.19 ± 0.25 | 58.90 ± 0.52 | 56.20, 55.90, 56.16, 56.51 |
| C_cut | 55.75 ± 0.19 | 58.48 ± 0.57 | 55.90, 55.67, 55.91, 55.52 |
| M_B | 58.09 ± 0.59 | 61.37 ± 0.49 | 57.60, 58.39, 58.78, 57.60 |
| M_DINO | 58.69 ± 0.45 | 61.68 ± 0.41 | 58.50, 58.19, 58.88, 59.21 |

- p = 0.0286 (= 2/70) is the smallest p possible with 4 + 4 seeds; it occurs here because every M_B and every M_DINO seed is above every C_cut seed (lowest M_B 57.60, lowest M_DINO 58.19, highest C_cut 55.91). The C_cut vs C0 p = 0.0857 means the two sets overlap (C_cut seed 2, 55.91, is above C0 seed 1, 55.90).
- **Reading.** Dropping the last 5,000 cycle-0 pairs without replacing them with merge questions costs 0.44 pp (not significant; the rule's reading is "no cut gain"). Adding the merge questions on top of the same cut gives +2.34 (centroid order) and +2.94 pp (DINOv2 order), established under the rule. So the D3 gains over C0 are not an artefact of the cut or of using fewer ConSam pairs; against the cut-only control they are 0.44 pp larger than against C0.
- Hedges g values of 4.6 and 7.5 come from small sds; treat them as "no overlap", not as precise effect sizes.

### Total pairs per seed (all human pairs; the M arms include their 5,000 merge questions)

| seed | C0 | C_cut | M_B | M_DINO |
|---|---|---|---|---|
| 0 | 67,358 | 62,101 | 63,800 | 64,155 |
| 1 | 68,413 | 62,646 | 64,609 | 64,315 |
| 2 | 66,129 | 62,082 | 65,330 | 65,333 |
| 3 | 67,358 | 63,002 | 65,687 | 63,811 |

C_cut stays within the C0 total on every seed (4,047–5,767 below C0). **The arms are not pair-matched:** M_B and M_DINO spend 809–3,251 more pairs than C_cut (M_B +1,699 / +1,963 / +3,248 / +2,685; M_DINO +2,054 / +1,669 / +3,251 / +809), i.e. 1–5 % more. Both stay below C0 on every seed. A C_cut run granted the missing 0.8–3.3 k pairs would be slightly better than measured; ConSam does not use its leftover budget, so I did not (and cannot, with the cap as defined) test that.

### ConSam's own pair count per AL cycle (merge questions excluded), mean over seeds; per-seed values in `out/evaluate.txt`

| cycle (epoch) | C0 | C_cut | M_B | M_DINO |
|---|---|---|---|---|
| 0 (0) | 42,282 | 37,282 | 37,282 | 37,282 |
| 1 (10) | 10,440 | 10,457 | 10,457 | 10,457 |
| 2 (20) | 7,765 | 7,694 | 6,816 | 6,614 |
| 3 (30) | 4,296 | 4,302 | 3,384 | 3,106 |
| 4 (40) | 2,532 | 2,723 | 1,916 | 1,944 |
| sum | 67,315 | 62,458 | 59,855 | 59,403 |

Per seed, C_cut and M_B have identical counts in cycles 0 and 1 (37,282 and 9,880 / 10,214 / 10,907 / 10,828), as they must since the merge arms only differ from the first merge step at epoch 10 on; cycle 1 of C0 is the same size as C_cut's. From cycle 2 on, ConSam in M_B and M_DINO selects 11–30 % fewer pairs per cycle than in C_cut (M_B −11 / −21 / −30 %, M_DINO −14 / −28 / −29 % in cycles 2 / 3 / 4); I did not test why (fewer, larger units are one candidate explanation). Over cycles 2–4 that is 2.6 k (M_B) and 3.1 k (M_DINO) fewer ConSam pairs, which pays back part of the 5,000 merge questions. The C_cut counts are close to C0's (the cut was not made up in later cycles: C_cut simply has about 5 k fewer pairs than C0).

### Per-dataset mAP (%), mean ± sd over 4 seeds (and mean differences in pp)

| dataset | C0 | C_cut | M_B | M_DINO | C_cut − C0 | M_B − C_cut | M_DINO − C_cut |
|---|---|---|---|---|---|---|---|
| AmvrakikosTurtles (turtle) | 20.93 ± 1.93 | 20.73 ± 1.13 | 20.82 ± 1.40 | 21.65 ± 1.20 | −0.19 | +0.09 | +0.91 |
| CatIndividualImages | 67.85 ± 0.49 | 67.31 ± 0.67 | 69.96 ± 0.65 | 70.68 ± 0.33 | −0.54 | +2.65 | +3.37 |
| Chicks4FreeID | 72.14 ± 1.29 | 72.83 ± 0.65 | 75.01 ± 1.32 | 74.36 ± 1.50 | +0.69 | +2.18 | +1.53 |
| CowDataset | 82.33 ± 1.33 | 80.69 ± 1.22 | 82.55 ± 1.87 | 83.47 ± 1.88 | −1.65 | +1.87 | +2.79 |
| DogFaceNet | 40.67 ± 0.68 | 40.65 ± 0.58 | 41.44 ± 0.58 | 41.21 ± 0.40 | −0.02 | +0.79 | +0.56 |
| MPDD | 82.65 ± 0.69 | 82.59 ± 1.59 | 82.90 ± 0.64 | 82.38 ± 0.94 | −0.06 | +0.31 | −0.21 |
| MultiCamCows2024 | 59.94 ± 2.20 | 59.09 ± 0.77 | 66.54 ± 1.70 | 65.15 ± 1.63 | −0.85 | +7.45 | +6.06 |
| PolarBearVidID | 60.39 ± 1.02 | 59.41 ± 0.80 | 63.35 ± 1.85 | 63.03 ± 0.79 | −0.98 | +3.94 | +3.62 |
| PrimFace | 50.99 ± 0.92 | 50.67 ± 1.33 | 55.05 ± 0.81 | 56.92 ± 0.93 | −0.32 | +4.37 | +6.25 |
| ReunionTurtles (turtle) | 28.46 ± 0.76 | 29.18 ± 2.27 | 28.57 ± 0.67 | 29.29 ± 1.62 | +0.72 | −0.61 | +0.11 |
| SeaStarReID2023 | 78.94 ± 1.97 | 78.93 ± 1.61 | 82.70 ± 1.48 | 86.13 ± 1.66 | −0.01 | +3.78 | +7.21 |
| SouthernProvinceTurtles (turtle) | 55.34 ± 1.54 | 54.41 ± 1.28 | 56.85 ± 2.55 | 56.36 ± 3.94 | −0.92 | +2.44 | +1.95 |
| ZakynthosTurtles (turtle) | 29.91 ± 1.48 | 28.25 ± 2.56 | 29.43 ± 3.28 | 32.39 ± 1.82 | −1.65 | +1.18 | +4.14 |

The cut lowers the mean on eleven of thirteen datasets (largest on CowDataset and ZakynthosTurtles, −1.65 each, both within about one sd; several are near 0) and the merge questions raise it on twelve of thirteen for both arms (M_B: all but ReunionTurtles, M_DINO: all but MPDD, both small decreases). Per-dataset values are descriptive: 4 + 4 seeds, no per-dataset test, no multiplicity correction. The turtle datasets individually: Amvrakikos and Reunion are flat in all arms; SouthernProvince gains 2.4 / 2.0 pp and Zakynthos 1.2 / 4.1 pp from the merge questions (M_B / M_DINO), with sds of 1.3–3.9 pp.

## Checks (Prompt 2, steps 1 and 2)

- **All 4 C_cut runs completed 50 epochs** (evals after epochs 9/19/29/39/49, `checkpoint_50.pth.tar`, final table, wrapper log "run finished successfully", `run.done` = RUN_DONE), each on a **single attempt**: no crash, no restart, no resume, no guard retry needed.
- **Pair caps respected**: final totals above, each below its seed's cap and below the C0 total; ConSam's cumulative count stayed within the cap at every cycle (monitor).
- **No kill flags** (`reports/phaseD4_monitor.md`, "KILL flags: none").
- **Final tables in numeric attempt order**, and each run's final-table micro mAP equals its epoch-49 micro mAP: checked by assertion in `evaluate.py` for all 12 runs used here (C_cut, M_B, M_DINO), all pass.
- **Cost**: Phase D4 card-held time 73.2 GPU-h (D4.1 replays and smoke test 12.1 GPU-h + four C_cut runs about 61 GPU-h), within the 120 GPU-h phase budget.

## What this does and does not show

- **Shows:** under the pre-registered rules, the merge questions have an effect beyond the cut and beyond the fewer ConSam pairs: +2.34 (M_B) and +2.94 pp (M_DINO) over a control that has the same cycle 0 and the same later-cycle ConSam rule but no merge questions. The cut itself gives no gain (−0.44 pp). D4.1 showed that a resumed segment of the merge arms (epoch 10 → 20) is bit-equal to an uninterrupted one, so the many restarts in D3 are not a likely source of the difference; C_cut itself ran uninterrupted.
- **Does not show:** that the pairs are the cause rather than the extra budget: the M arms spend 1–5 % more pairs than C_cut (above), and the merge questions change what ConSam asks later (11–30 % fewer ConSam pairs per cycle from cycle 2). A control with the same number of extra random or ConSam pairs instead of merge questions was not run. It does not separate the ranker (M_DINO vs M_B was excluded from this phase). The oracle bound M_orc (D2) was not re-run against C_cut: M_orc − C_cut would be +3.94 pp from the D2 numbers, descriptively.
- With 4 seeds per arm the smallest p is 0.0286 and the tests cannot say more than "no overlap"; the C_cut vs C0 reading ("no cut gain") rests on a point estimate of −0.44 with p = 0.086, not on a demonstrated equality.

## Not measured, and why

- An equal-pairs control (the budget shortfall of C_cut against M_B/M_DINO, 0.8–3.3 k pairs per seed, was not equalised): the cap as defined by the prompt is the C0 total and ConSam does not use leftover budget.
- Replays of resume segments other than epoch 10 → 20 (see `reports/phaseD4_1_gate.md`).
- Per-dataset significance and the M_DINO vs M_B question (out of scope for this phase).
