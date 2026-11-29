# Phase R: the cut control at L0, the ceiling in both input recipes, and two budget tunings of Q30

Branch `r-recipe` (from `q-confirm` 6a6381f), dev tree `/storage/dd25007/AAS-ideas-r`, frozen run tree `/storage/dd25007/AAS-ideas-r-run` (trees used, see below). Numbers: `/bhallukah/dd25007/phaseR/r_result.json` (`tools/partner_r/collect.py`); long tables: `reports/phaseR_tables.md`. Prereg `reports/phaseR_prereg.md` (+ addendum 1), hashed before the first gate; ~~`sha256sum -c` re-run when this report was generated: phaseR_prereg.md: FAILED open or read; phaseR_prereg_addendum1.md: FAILED open or read~~ (error in `build_report.py`, which ran `sha256sum -c` from the wrong directory and also knows only addendum 1; no file was altered). Re-run by hand after generation, all five files: **phaseR_prereg.md OK (1c03b545…2ebe1 per `reports/phaseR_prereg.sha256.txt`), addendum 1 OK (4a69345b…), addendum 2 OK (40e7b910…, gate comparator ignores `_seconds` keys), addendum 3 OK (c5c22dc7…, g_share check crash repaired), addendum 4 OK (16adb473…, re-read free VRAM before every launch).** The prompt was updated once during the phase (one added clause, addendum 4); the preregistered prompt file keeps the original wording.

## Verdicts (rules applied mechanically; macro mAP x100, epoch-49 block, all closed queries; exact two-sided permutation test over C(8,4) = 70 splits, minimum p 0.0286)

- **QUESTIONS-NOT-CUT-L0: YES.** Q30 - C0-cut30 = **+4.978** pp (bar +0.80), exact p = **0.0286** (bar 0.0286), Hedges g = 7.68; paired diffs per seed +4.98 / +3.79 / +5.41 / +5.74. Descriptive: C0-cut30 - C0 = -0.884 (p = 0.0286).
- **SQ-WIN: YES.** Q30-SQ - C0-SQ = **+5.672** pp (bar +0.80), exact p = **0.0286**, g = 13.30; pairs <= N_s^sq for every seed: **True**; paired diffs +4.89 / +6.10 / +5.89 / +5.80.
- **CEILING (256x128, descriptive):** SKY mean 63.56 (sd 0.33); C0 56.19 (gap 7.36), Q30 60.29 (gap 3.27); Q30 closes **55.6%** of the C0-to-SKY gap.
- **CEILING (sq224, descriptive):** SKY mean 69.28 (sd 0.37); C0-SQ 60.41 (gap 8.87), Q30-SQ 66.08 (gap 3.19); Q30 closes **64.0%** of the C0-to-SKY gap.
- **Q45: NO DIFFERENCE DETECTED.** Q45 - Q30 = **-0.402** pp (ADOPT bar +0.80 with p = 0.0286 and pairs <= N_s; WORSE bar <= -0.5 with p < 0.05), p = **0.4000**, g = -0.57; pairs <= N_s on every seed: **True**; paired diffs +0.35 / +0.85 / -1.03 / -1.77.
- **FRONT30: NO DIFFERENCE DETECTED.** FRONT30 - Q30 = **-0.124** pp (ADOPT bar +0.80 with p = 0.0286 and pairs <= N_s; WORSE bar <= -0.5 with p < 0.05), p = **0.8000**, g = -0.20; pairs <= N_s on every seed: **True**; paired diffs +0.02 / +0.33 / -0.09 / -0.75.
- Both Q45 and FRONT30 ADOPT: **False**.

- Descriptive, C0-cut30 vs C0: -0.884 pp, p = 0.0286, g = -2.38, 0/4 paired seeds positive.
- Descriptive, Q30 vs C0: +4.094 pp, p = 0.0286, g = 6.78, 4/4 paired seeds positive.
- Descriptive, C0-SQ vs C0 (the recipe effect): +4.216 pp, p = 0.0286, g = 11.89, 4/4 paired seeds positive.
- Descriptive, Q30-SQ vs C0-SQ: +5.672 pp, p = 0.0286, g = 13.30, 4/4 paired seeds positive.
- Descriptive, SKY-SQ vs SKY-256: +5.720 pp, p = 0.0286, g = 14.23, 4/4 paired seeds positive.
- Descriptive, Q45 vs C0: +3.692 pp, p = 0.0286, g = 7.82, 4/4 paired seeds positive.
- Descriptive, FRONT30 vs C0: +3.971 pp, p = 0.0286, g = 12.55, 4/4 paired seeds positive.

Means (sd over the seeds): C0 56.194 (0.25); C0-cut30 55.310 (0.38); Q30 60.288 (0.70); Q45 59.886 (0.52); FRONT30 60.165 (0.30); SKY-256 63.556 (0.33); C0-SQ 60.410 (0.36); Q30-SQ 66.082 (0.38); SKY-SQ 69.275 (0.37). SKY-256 = the existing 63.06 run (seed 0) + seeds 1-3 of this phase.

## Reading notes (written by hand after the generated sections were checked; descriptive, no extra tests)

- **The cut does not explain Q30's gain at L0.** C0-cut30 is *below* C0 (-0.88 pp, 0/4 seeds positive, using about 50-52k pairs instead of 66-68k), and Q30 beats it by +4.98 pp on every seed. The two arms differ by the 20k merge questions and the cut-paid pair budget being spent on them; Q30 uses 63.7-67.3k pairs in total, within the cap. Caveat: Q30 here is Phase W's seeds 0-3 (a different phase from C0-cut30, same code path by G-off), not a concurrent arm.
- **SQ-WIN holds on every seed**, with pairs <= N_s^sq on all four (60.7-64.3k vs 64.4-65.5k). The recipe alone adds +4.22 pp to C0 (C0-SQ vs C0) and +5.72 to the skyline; the question gain is +5.67 on top of C0-SQ, larger than the +4.09 of Q30 over C0 at 256x128. Both recipes use the same hyper-parameters (nothing retuned for 224x224).
- **Ceiling.** Q30 closes 55.6% of the C0-to-skyline gap at 256x128 and 64.0% at sq224; the sq224 skyline (69.28) is 5.7 pp above the 256x128 one (63.56). SKY-256's mean uses the old 63.06 seed-0 run plus three new seeds (63.71-63.73, tight), so its seed-0 value is the lowest. On the four turtle sets the skylines are *not* above the AL arms (SKY-256 32.86 vs C0 33.66 and Q30 34.34; SKY-SQ 35.48 vs Q30-SQ 36.87), so the gap is carried by the other nine datasets (other nine: Q30 71.82 vs SKY-256 77.20; Q30-SQ 79.06 vs SKY-SQ 84.30). No per-dataset test was run (per-dataset sd 1-3 pp).
- **Budget tuning.** Q45 (-0.40 pp, p = 0.40) and FRONT30 (-0.12 pp, p = 0.80) are NO DIFFERENCE DETECTED against Q30 at an MDE of about 0.8 pp: the data neither show a gain nor rule out small effects of either sign. Q45 spends 50% more questions (121k vs 81k pooled) for no detected gain, and its pairs stay below N_s on all four seeds. FRONT30 spends the same Q and uses fewer total pairs (62.3-63.7k vs Q30's 63.7-67.3k): its later rounds are small (round 3: 12.1k, round 4: 4.0k questions pooled) with a higher same-rate (17%) than Q30's rounds 3 and 4 (14.8% and 4.3%). Neither is adopted; the "both ADOPT" rule did not apply.
- **Label quality** (T = share of same-identity pairs that share a label): all question arms end near 0.95-0.97 (Q45 0.955, FRONT30 0.964, Q30-SQ 0.965; Q30 0.949 from Phase Q seeds 4-7) against 0.67-0.68 for C0, C0-cut30 and C0-SQ. FRONT30 gets there earlier (T 0.639 at epoch 10 vs 0.575 for Q30, the latter from Phase Q seeds 4-7), which did not translate into a detectable mAP difference.

## Gates

- **G-off part 1 (C0 seed 0, new flags absent, to the end of epoch 0, vs Phase Q's G-tree run, the original C0 s0 log and P2b): PASS.** cycle-0 pairs 42282 (ordered list equal: True); 400 losses bitwise equal: True; record fields differing vs Phase Q: [].
- **G-off part 2 (Q30 seed 0 to the end of round 1, vs Phase W's saved round-1 list): PASS** (after addendum 2). ~~First evaluation: FAIL~~: the strict comparator compared whole `[record]` lines and failed on `merge.merge_step_seconds` (19.6 s vs 36.9 s, wall clock) only; the round-1 list, the `[merge-queries]` line and the epoch-0 record were equal. The strict result is kept in `gates/g_off_q30_strict_FAIL.json`; the regenerated check ignores keys ending `_seconds` (the only path ignored is `/merge/merge_step_seconds`). round-1 list: 5052 vs 5052 questions, all fields equal in order: True; order_sha256 etc. equal: True.
- **G-share (`--merge-round-shares 0.25,0.25,0.25,0.25` vs the flag absent: round-1 list, all losses of epochs 0-10): PASS** (after addendum 3). ~~First evaluation: FAIL~~: the check code crashed with `KeyError: 1` (it looped over all 11 epochs but `[record]` lines exist only at epochs 0 and 10); no comparison had been made. Traceback in `gates/g_share_crash.log`; nothing was loosened. derived list 5052,5052,5052,5051; round-1 list bytes equal: True; all losses epochs 0-10 equal: True; first 50 after round 1 equal: True.
- **G-sq (sq224 shapes and smokes): PASS.** shapes: {'train_default': [3, 256, 128], 'train_sq224': [3, 224, 224], 'eval_query': [3, 224, 224], 'eval_gallery': [3, 224, 224], 'resize_equals_eval_transform': True, 'interpolation_before': 'train / cluster-feature: T.Resize((height, width), interpolation=3) = PIL BICUBIC at 256x128', 'interpolation_eval': 'Resize(size=(224, 224), interpolation=bilinear, max_size=None, antialias=True)', 'interpolation_after': 'Resize(size=(224, 224), interpolation=bilinear, max_size=None, antialias=True)'}; smokes: gsq_c0: {'stats_epoch0': ['Statistics for epoch 0: 2253 clusters, 4298 un-clustered instances, R_indep threshold is 0.4035087823867798'], 'cycle0': 42285}; gsq_q30: {'asked': [100], 'cut': [400], 'consumed_total': [41885, 49624]}; gsq_front: {'asked': [160, 160, 60, 20], 'cut': [400], 'consumed_total': [41882, 49501, 53542, 56663, 64450]}
- **full-supervision smokes (resume and --save-state without a sampler): PASS.**
- **G-sup (full-length full-supervision run at seed 0 vs the saved 63.06 per-dataset metrics, bar 0.05 pp): PASS.** max |diff| 0.0000 pp over 13 datasets; macro 63.061 vs saved 63.061.
- Gate / smoke VRAM peaks (nvidia-smi, summed over the job's process tree, 5-s sampling), MiB: {'goff_c0': 16574, 'goff_q30': 16674, 'gshare': 16674, 'gsmk_sky': 15104, 'gsmk_skysq': 15104, 'gsq_c0': 16674, 'gsq_front': 16674, 'gsq_q30': 16674}.
- Trees: da0ca6f3fa8167d0adc4e7d20bf7f592b9255497; 2026-11-18T11:56:15+05:30 f4b87ebae16dafeb812f0ab8141540d8df055fb7 (tools only; train_al.py infra spcl scripts sampling identical to da0ca6f); 2026-11-18T11:59:05+05:30 7d52847d8e0a648f55230adc516a64d49bbb1f82 (tools / reports only); 2026-11-18T15:29:13 bc2727f735c4a8d4c9ccff77c7962cb1b94db79e (embed.py VRAM gate, addendum 4; tools only)

## Per run

| arm | seed | macro | micro | pairs used | cap | merge questions | ConSam pairs | cycle-0 cut | attempts (1 = uninterrupted) | compute h (sum of attempts) | wall h | card(s) | VRAM peak MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C0 | 0 | 56.205 | 58.860 | 67358 | 67358 | 0 | 67358 | - | 3 | 16.7 | - | - | - |
| C0 | 1 | 55.902 | 58.450 | 68413 | 68413 | 0 | 68413 | - | 1 | 16.1 | - | - | - |
| C0 | 2 | 56.161 | 58.650 | 66129 | 66129 | 0 | 66129 | - | 1 | 15.8 | - | - | - |
| C0 | 3 | 56.508 | 59.640 | 67358 | 67358 | 0 | 67358 | - | 2 | 15.5 | - | - | - |
| C0-cut30 | 0 | 54.906 | 57.653 | 51579 | 67358 | 0 | 51579 | 20207 | 1 | 20.1 | 20.6 | 5 | 16680 |
| C0-cut30 | 1 | 55.794 | 58.335 | 50450 | 68413 | 0 | 50450 | 20524 | 2 | 21.0 | 21.7 | 6 | 16680 |
| C0-cut30 | 2 | 55.132 | 58.384 | 49987 | 66129 | 0 | 49987 | 19839 | 2 | 19.8 | 20.5 | 1 | 16680 |
| C0-cut30 | 3 | 55.408 | 58.269 | 51167 | 67358 | 0 | 51167 | 20207 | 1 | 18.0 | 18.3 | 3 | 31016 |
| Q30 | 0 | 59.883 | 64.890 | 67273 | 67358 | 20207 | 47066 | 20207 | 2 | 34.1 | - | 3 | 16680 |
| Q30 | 1 | 59.581 | 64.880 | 65308 | 68413 | 20524 | 44784 | 20524 | 3 | 96.8 | - | 5 | 31016 |
| Q30 | 2 | 60.542 | 65.580 | 64969 | 66129 | 19839 | 45130 | 19839 | 1 | 13.0 | - | 0 | 16680 |
| Q30 | 3 | 61.148 | 66.160 | 63729 | 67358 | 20207 | 43522 | 20207 | 1 | 12.3 | - | 4 | 16680 |
| Q45 | 0 | 60.234 | 65.397 | 64201 | 67358 | 30311 | 33890 | 30311 | 3 | 24.9 | 25.6 | 4 | 16678 |
| Q45 | 1 | 60.431 | 65.919 | 65721 | 68413 | 30786 | 34935 | 30786 | 1 | 21.9 | 22.3 | 5 | 16678 |
| Q45 | 2 | 59.507 | 64.790 | 66053 | 66129 | 29758 | 36295 | 29758 | 3 | 21.8 | 22.5 | 2 | 16678 |
| Q45 | 3 | 59.372 | 64.446 | 66185 | 67358 | 30311 | 35874 | 30311 | 3 | 20.7 | 21.1 | 1 | 31014 |
| FRONT30 | 0 | 59.899 | 65.426 | 62609 | 67358 | 20207 | 42402 | 20207 | 1 | 22.3 | 22.7 | 5 | 16680 |
| FRONT30 | 1 | 59.913 | 65.605 | 62302 | 68413 | 20524 | 41778 | 20524 | 2 | 22.6 | 23.0 | 0 | 16680 |
| FRONT30 | 2 | 60.448 | 65.698 | 62416 | 66129 | 19839 | 42577 | 19839 | 3 | 21.6 | 22.2 | 1 | 29442 |
| FRONT30 | 3 | 60.398 | 66.242 | 63709 | 67358 | 20207 | 43502 | 20207 | 2 | 20.2 | 20.5 | 3 | 31012 |
| SKY-256 | 0 | 63.061 | 68.990 | - | - | 0 | - | - | - | - | - | - | - |
| SKY-256 | 1 | 63.713 | 69.341 | - | - | 0 | - | - | 1 | 20.9 | 21.3 | 4 | 15104 |
| SKY-256 | 2 | 63.723 | 69.807 | - | - | 0 | - | - | 1 | 18.6 | 19.0 | 0 | 15104 |
| SKY-256 | 3 | 63.727 | 69.719 | - | - | 0 | - | - | 1 | 19.0 | 19.5 | 2 | 15104 |
| C0-SQ | 0 | 60.723 | 65.090 | 64391 | 64391 | 0 | 64391 | - | 3 | 19.0 | 19.9 | 6 | 16680 |
| C0-SQ | 1 | 59.938 | 64.645 | 65542 | 65542 | 0 | 65542 | - | 2 | 23.6 | 24.2 | 4 | 16680 |
| C0-SQ | 2 | 60.651 | 65.303 | 65140 | 65140 | 0 | 65140 | - | 5 | 21.1 | 21.9 | 0 | 16680 |
| C0-SQ | 3 | 60.328 | 64.761 | 64478 | 64478 | 0 | 64478 | - | 1 | 18.3 | 18.8 | 7 | 16680 |
| Q30-SQ | 0 | 65.611 | 72.958 | 64278 | 64391 | 19317 | 44961 | 19317 | 1 | 11.8 | 12.0 | 6 | 16680 |
| Q30-SQ | 1 | 66.041 | 73.999 | 61843 | 65542 | 19663 | 42180 | 19663 | 4 | 14.6 | 15.3 | 2 | 16680 |
| Q30-SQ | 2 | 66.545 | 73.765 | 60709 | 65140 | 19542 | 41167 | 19542 | 2 | 15.8 | 21.8 | 5 | 16680 |
| Q30-SQ | 3 | 66.131 | 73.373 | 60840 | 64478 | 19343 | 41497 | 19343 | 1 | 15.9 | 16.1 | 5 | 16680 |
| SKY-SQ | 0 | 69.466 | 78.027 | - | - | 0 | - | - | 1 | 17.7 | 18.2 | 7 | 15104 |
| SKY-SQ | 1 | 68.924 | 77.548 | - | - | 0 | - | - | 1 | 17.0 | 17.4 | 6 | 15104 |
| SKY-SQ | 2 | 69.014 | 77.422 | - | - | 0 | - | - | 1 | 17.7 | 18.2 | 2 | 15104 |
| SKY-SQ | 3 | 69.698 | 77.752 | - | - | 0 | - | - | 3 | 20.3 | 21.2 | 3 | 15104 |
| G-sup run (SKY-256 s0 rerun) | 0 | 63.061 | 68.992 | - | - | 0 | - | - | 1 | 19.0 | 19.4 | 7 | 15104 |

(C0 / Q30 seeds 0-3: Phase Q's extraction of the E1 / Phase W logs; cards and VRAM peaks only where a `cmd.txt` / `vram.csv` exists. SKY-256 seed 0 = the existing run, no pairs: pool labels are the ground truth, so no human pairs are used by that skyline.)

## Tests (4 + 4; macro x100)

| comparison | mean difference | permutation p (70 splits) | Hedges g | paired diffs per seed | positive |
|---|---|---|---|---|---|
| Q30 - C0-cut30 | +4.978 | 0.0286 | 7.68 | +4.98 / +3.79 / +5.41 / +5.74 | 4/4 |
| Q30-SQ - C0-SQ | +5.672 | 0.0286 | 13.30 | +4.89 / +6.10 / +5.89 / +5.80 | 4/4 |
| Q45 - Q30 | -0.402 | 0.4000 | -0.57 | +0.35 / +0.85 / -1.03 / -1.77 | 2/4 |
| FRONT30 - Q30 | -0.124 | 0.8000 | -0.20 | +0.02 / +0.33 / -0.09 / -0.75 | 2/4 |
| C0-cut30 - C0 | -0.884 | 0.0286 | -2.38 | -1.30 / -0.11 / -1.03 / -1.10 | 0/4 |
| Q30 - C0 | +4.094 | 0.0286 | 6.78 | +3.68 / +3.68 / +4.38 / +4.64 | 4/4 |
| C0-SQ - C0 | +4.216 | 0.0286 | 11.89 | +4.52 / +4.04 / +4.49 / +3.82 | 4/4 |
| SKY-SQ - SKY-256 | +5.720 | 0.0286 | 14.23 | +6.41 / +5.21 / +5.29 / +5.97 | 4/4 |
| Q45 - C0 | +3.692 | 0.0286 | 7.82 | +4.03 / +4.53 / +3.35 / +2.86 | 4/4 |
| FRONT30 - C0 | +3.971 | 0.0286 | 12.55 | +3.69 / +4.01 / +4.29 / +3.89 | 4/4 |

MDE at 80% power with 4 + 4 runs and sd about 0.4 is about 0.8 pp (the prompt's figure); the p = 0.0286 floor is reached only when every seed of one arm is above every seed of the other.

## Macro mAP with the R1 removal set (219 queries, 100 closed; descriptive, recomputed from saved final-model features; C0 from Phase G2's table)

| arm | macro, all closed queries (mean) | macro, R1 removed (mean) | difference | seeds |
|---|---|---|---|---|
| C0 | 56.19 | 56.24 | +0.05 | 4 |
| C0-cut30 | 55.31 | 55.36 | +0.05 | 4 |
| Q30 | 60.29 | 60.36 | +0.07 | 4 |
| Q45 | 59.89 | 59.96 | +0.07 | 4 |
| FRONT30 | 60.16 | 60.24 | +0.07 | 4 |
| SKY-256 | 63.72 | 63.82 | +0.09 | 3 |
| C0-SQ | 60.41 | 60.47 | +0.06 | 4 |
| Q30-SQ | 66.08 | 66.18 | +0.10 | 4 |
| SKY-SQ | 69.28 | 69.39 | +0.12 | 4 |

The SKY-256 seed 0 (existing run) has no saved features and Q30 / SKY rows count only the seeds with features; the comparisons above use all closed queries (the prompt's headline).

## Per dataset: summary (mAP %, mean of the arm's seeds; full table in `reports/phaseR_tables.md`)

| group | C0 | C0-cut30 | Q30 | Q45 | FRONT30 | SKY-256 | C0-SQ | Q30-SQ | SKY-SQ |
|---|---|---|---|---|---|---|---|---|---|
| macro (13) | 56.19 | 55.31 | 60.29 | 59.89 | 60.16 | 63.56 | 60.41 | 66.08 | 69.28 |
| four turtle sets | 33.66 | 32.68 | 34.34 | 33.61 | 33.49 | 32.86 | 34.93 | 36.87 | 35.48 |
| other nine | 66.21 | 65.37 | 71.82 | 71.56 | 72.02 | 77.20 | 71.74 | 79.06 | 84.30 |

## Questions per round (pooled over the arm's seeds; "same" = answered same identity)

| arm | round (epoch) | questions | same | same-rate | units merged away |
|---|---|---|---|---|---|
| Q30 | 1 (10) | 20195 | 8223 | 40.7% | 6163 |
| Q30 | 2 (20) | 20195 | 8250 | 40.9% | 6465 |
| Q30 | 3 (30) | 20195 | 2984 | 14.8% | 2292 |
| Q30 | 4 (40) | 20192 | 861 | 4.3% | 622 |
| **Q30** | all | 80777 | 20318 | 25.2% | 15542 |
| Q45 | 1 (10) | 30293 | 11332 | 37.4% | 8563 |
| Q45 | 2 (20) | 30293 | 9286 | 30.7% | 7327 |
| Q45 | 3 (30) | 30291 | 2920 | 9.6% | 2205 |
| Q45 | 4 (40) | 30289 | 972 | 3.2% | 709 |
| **Q45** | all | 121166 | 24510 | 20.2% | 18804 |
| FRONT30 | 1 (10) | 32312 | 10898 | 33.7% | 8144 |
| FRONT30 | 2 (20) | 32311 | 7653 | 23.7% | 6123 |
| FRONT30 | 3 (30) | 12116 | 2060 | 17.0% | 1596 |
| FRONT30 | 4 (40) | 4038 | 691 | 17.1% | 514 |
| **FRONT30** | all | 80777 | 21302 | 26.4% | 16377 |
| Q30-SQ | 1 (10) | 19468 | 7945 | 40.8% | 5819 |
| Q30-SQ | 2 (20) | 19467 | 8180 | 42.0% | 6796 |
| Q30-SQ | 3 (30) | 19466 | 2786 | 14.3% | 2169 |
| Q30-SQ | 4 (40) | 19464 | 1066 | 5.5% | 830 |
| **Q30-SQ** | all | 77865 | 19977 | 25.7% | 15614 |

## Label quality per epoch (F0 Q5: T = same-identity image pairs sharing a label / all same-identity pairs; P = purity of the labels of size >= 2, by images; scope pool without the 596 byte-identical-file images; pooled; mean over the arm's seeds)

SKY-256 and SKY-SQ train on the ground-truth labels: **T = P = 1 by construction** (nothing is computed). C0 / Q30 rows are Phase Q's **seeds 4-7** (the seeds 0-3 comparators have no per-epoch label files): descriptive, other seeds. Epochs 9, 19, 29, 39 are the labels before the next AL cycle; epochs 10, 20, ... carry the new cycle's labels (and the merge round at 10-40). Per-epoch values for all 50 epochs: `r_result`-adjacent `labelq.json`.

| arm (runs) | measure | e0 | e4 | e9 | e10 | e14 | e19 | e20 | e29 | e30 | e39 | e40 | e49 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C0 (seeds 4-7) (4) | pooled T | 0.364 | 0.443 | 0.465 | 0.431 | 0.469 | 0.483 | 0.498 | 0.571 | 0.583 | 0.614 | 0.648 | 0.682 |
| C0 (seeds 4-7) (4) | pooled P | 0.957 | 0.550 | 0.558 | 0.890 | 0.807 | 0.785 | 0.929 | 0.884 | 0.949 | 0.897 | 0.954 | 0.940 |
| Q30 (seeds 4-7) (4) | pooled T | 0.350 | 0.413 | 0.456 | 0.575 | 0.573 | 0.598 | 0.764 | 0.775 | 0.890 | 0.912 | 0.956 | 0.949 |
| Q30 (seeds 4-7) (4) | pooled P | 0.941 | 0.637 | 0.617 | 0.922 | 0.866 | 0.857 | 0.952 | 0.886 | 0.972 | 0.939 | 0.966 | 0.957 |
| C0-cut30 (4) | pooled T | 0.351 | 0.423 | 0.447 | 0.399 | 0.444 | 0.464 | 0.492 | 0.531 | 0.555 | 0.614 | 0.633 | 0.669 |
| C0-cut30 (4) | pooled P | 0.942 | 0.663 | 0.644 | 0.903 | 0.838 | 0.832 | 0.927 | 0.881 | 0.948 | 0.921 | 0.949 | 0.921 |
| Q45 (4) | pooled T | 0.329 | 0.382 | 0.414 | 0.550 | 0.565 | 0.576 | 0.749 | 0.770 | 0.894 | 0.904 | 0.959 | 0.955 |
| Q45 (4) | pooled P | 0.868 | 0.650 | 0.637 | 0.928 | 0.871 | 0.871 | 0.956 | 0.929 | 0.975 | 0.958 | 0.970 | 0.959 |
| FRONT30 (4) | pooled T | 0.351 | 0.423 | 0.447 | 0.639 | 0.643 | 0.664 | 0.825 | 0.852 | 0.933 | 0.933 | 0.966 | 0.964 |
| FRONT30 (4) | pooled P | 0.942 | 0.663 | 0.644 | 0.934 | 0.895 | 0.891 | 0.967 | 0.937 | 0.980 | 0.917 | 0.982 | 0.968 |
| C0-SQ (4) | pooled T | 0.388 | 0.472 | 0.480 | 0.449 | 0.487 | 0.496 | 0.521 | 0.566 | 0.595 | 0.631 | 0.653 | 0.679 |
| C0-SQ (4) | pooled P | 0.958 | 0.586 | 0.585 | 0.879 | 0.790 | 0.792 | 0.917 | 0.887 | 0.936 | 0.917 | 0.949 | 0.911 |
| Q30-SQ (4) | pooled T | 0.375 | 0.448 | 0.468 | 0.590 | 0.583 | 0.606 | 0.811 | 0.832 | 0.926 | 0.929 | 0.965 | 0.965 |
| Q30-SQ (4) | pooled P | 0.944 | 0.644 | 0.626 | 0.922 | 0.861 | 0.849 | 0.950 | 0.920 | 0.969 | 0.940 | 0.962 | 0.961 |

Gate (cluster / singleton counts of every label file equal the run log's `Statistics for epoch` line): all PASS.

## GPU-hours, retries, backups

- Estimate stated after the smoke runs: Phase R GPU-hour estimate (single figure, written 2026-11-18 after the gates and smokes, before any arm run)

Basis: Phase Q measured 12-17 h of compute per clean 256x128 run (C0 mean of clean runs ~16 h, Q30 ~13-16 h; the means over all attempts, 20.5 / 26.9 h, are inflated by SIGTERM retries and rerun segments). Gate run goff_c0: 2.7 s/iter, 400 iter/epoch under the current node load.
The sq224 smokes ran only 20 iterations per epoch, so there is NO measured sq224 s/iter; assumption: 1.4x a 256x128 run (pixels x1.53, partly loader-bound). The VRAM peak of the sq224 smokes (16,674 MiB) equals the 256x128 peak (16,674 / 16,574 MiB), so the card rule uses 16,680 MiB for all arms.

  15 runs at 256x128 (C0-cut30 x4, SKY-256 x3, Q45 x4, FRONT30 x4)    ~16 h   = 240 GPU-h
  12 runs at sq224   (SKY-SQ x4, C0-SQ x4, Q30-SQ x4)                  ~22 h   = 265 GPU-h
   1 G-sup run (SKY-256 seed 0, full length)                           ~15 h   =  15 GPU-h
  Phase W Q30 s0-3 feature re-extraction (EMBQ30): done, negligible
  retries (24 h SIGTERM kills, OOM restarts): +20 %                              ~105 GPU-h
  ESTIMATE: ~625 GPU-h (range 480-800); wall time several days, set by free VRAM on the shared cards, not by the estimate.
- **Estimate vs actual:** estimate ~625 GPU-h (range 480-800); actual **~556 GPU-h** = 526.1 (27 arm runs) + 19.0 (G-sup run) + ~10.2 (gate and smoke runs, wall clock of the scheduler's records, minute resolution) + ~1.0 (Q30 feature re-extractions): **11% under the estimate, inside the range.** The estimate assumed ~22 h per sq224 run and ~16 h per 256x128 run; measured (compute incl. retries): the 12 sq224 runs mean 17.7 h (11.8-23.6), the 15 256x128 runs mean 20.9 h (18.0-24.9). So sq224 did not run slower than 256x128 here; the node load and the retries dominate the per-run hours, so no per-iteration cost ratio is claimed.
- Actual compute (sum of attempt durations): C0-cut30 79.1 h, SKY-256 58.5 h, SKY-SQ 72.7 h, C0-SQ 82.0 h, Q30-SQ 58.1 h, Q45 89.2 h, FRONT30 86.6 h, G-sup run 19.0 h; total of the 27 arm runs **526.1 GPU-h** (+ G-sup 19.0 h + gate and smoke runs, see `/bhallukah/dd25007/phaseR/gates`).
- Retries (attempts > 1): {'C0CUT_s1': 2, 'C0CUT_s2': 2, 'SKYSQ_s3': 3, 'C0SQ_s0': 3, 'C0SQ_s1': 2, 'C0SQ_s2': 5, 'Q30SQ_s1': 4, 'Q30SQ_s2': 2, 'Q45_s0': 3, 'Q45_s2': 3, 'Q45_s3': 3, 'FRONT30_s1': 2, 'FRONT30_s2': 3, 'FRONT30_s3': 2}; scheduler wrapper restarts without verdict: none.
- Backups to `/storage/dd25007/phaseR_ckpt/` (checkpoint_50, per-epoch label files, question lists, features; no resume files): 28 of 28 copies complete, **11,428,123,725 bytes**; skipped (< 50 GB free): 0; partial: 0.

## Deviations

1. The prompt's sq224 definition ("the interpolation the evaluation uses") and idea-2's R50sq code differ: idea-2 trained and clustered at 224x224 with bicubic (`T.Resize((h, w), interpolation=3)` with `--input-size 224 224`), evaluation bilinear. This phase follows the prompt's definition (training and clustering Resize = the evaluation's bilinear / antialias Resize); C0-SQ is therefore not an exact port of idea-2's R50sq (addendum 1, section 1). The clustering / memory-initialisation feature loader moves with the flag, as `--input-size` does in idea-2.
2. G-sup was run as a full-length extra run (SKY-256 at train-seed 0, arm GSUP, ~18 GPU-h): no text log of the 63.06 run survives, so the "epoch-0 losses against any saved log" alternative does not exist (addendum 1, section 4). The run is a gate, not an arm: it enters no reading; SKY-256's seed 0 is the existing 63.06 run as the prompt says.
3. The VRAM peak used for launch decisions is max(16,680 MiB, the arm's own smoke peak) for the sq224 arms, and 16,680 MiB for every 256x128 run (addendum 1, section 5); the sq224 gate runs used 18,000 MiB before any smoke peak existed.
4. Extra small jobs, not arms: four re-extractions of Phase W's Q30 seeds 0-3 final-model features (`embq30.sh`, read-only on Phase W's checkpoint, outputs under `feats_old/`) for the R1-removed comparator; two full-supervision smoke runs (`gsmk_sky`, `gsmk_skysq`) before the SKY arms, because the resume path and `--save-state` had never run on `--full-supervision`.
5. The frozen run tree was moved from da0ca6f to f4b87eb about 4 minutes after the first gate launch to add tools only (collect / labelq / r1 / embq30 / scheduler jobs); `git diff da0ca6f f4b87eb -- train_al.py infra spcl scripts sampling` is empty and no gate or run had loaded any file that changed.
6. ~~`g_off_q30` strict comparator FAIL~~ -> addendum 2 (wall-clock `_seconds` keys ignored), regenerated check PASS; scheduler stopped (own PID) and restarted. See Gates.
7. ~~`g_share` FAIL~~ was a crash of the check code (record-epoch loop) -> addendum 3, re-run PASS; the scheduler had exited at the gate stop and was restarted.
8. The owner's prompt was updated mid-phase: "re-read free memory before EVERY launch, including serial jobs inside one script" (addendum 4). Audit: the scheduler and the wrapper's restart gate already complied; the gap was the post-training `embed.py` step inside `run_job.sh`, fixed by a VRAM gate in `embed.py` (min 18,728 MiB free; effective for wrappers already running). The first four seed-0 arms and the four Q30 re-extractions were launched before the clause existed.
9. The finalizer exited at 15:29 on 2026-11-18 because of a stale `ENDED` marker from the scheduler's first exit (g_share stop); markers renamed, finalizer restarted. No result affected.
10. **VRAM footprint above the launch rule's peak (found while reviewing the per-run table).** The launch rule used 16,680 MiB per job. The sampled footprint (nvidia-smi, process tree, 30 s) was 16,680 MiB (or 16,678) in most runs but **29,442-31,016 MiB in five runs** (C0-cut30 s3, Q45 s3, FRONT30 s2 and s3, and Phase Q's Q30 s1), for 0.3-6.8 h each (C0-cut30 s3 2.8 h, Q45 s3 6.8 h, FRONT30 s3 2.4 h, FRONT30 s2 0.3 h; counted from `vram.csv`). 31,016 - 16,680 = 14,336 MiB = 14 GiB, the size of the `OOM_GUARD_BALLAST_GB=14` ballast (inference from the numbers; I did not trace the allocator). In the same stretches the logs show `[oom-guard] out of memory in the re-ranking call (try N)` retry loops, so the job held more memory exactly when the card was tight. This is inherited from Phase Q (same guard, same Q30 s1 figure). Cards were not overcommitted by my launches by the rule as written, but my per-job peak was understated during those periods; it may have contributed to the exit-134 restarts (below) of other jobs on the same cards. No run was stopped, per the rule.
11. **Retries.** 14 of the 27 arm runs had more than one attempt (list under GPU-hours); the causes seen in the attempt logs are `Faiss assertion 'blasStatus == CUBLAS_STATUS_SUCCESS' failed ... initializeForDevice` (exit 134) at the pseudo-label step while the card was full, plus the 24 h SIGTERM and one exit 1; every retry resumed from the newest resume file and every run finished. The determinism of a resumed run to an uninterrupted one on the new paths was not tested (see Not measured).
12. **Leaked processes of crashed attempts (cleaned up after the last job finished).** After every job was `done`, 150 processes of my own run tree (cwd = the run tree) were still alive: 15 orphaned wrapper / `gawk` log-pipe subshells and about 120 `multiprocessing` forkserver, resource-tracker and DataLoader-worker processes left behind by attempts that aborted (exit 134), about 77 GB of resident memory summed (shared pages counted per process, so an upper bound), none of them using the GPU. They were stopped by explicit PID (SIGTERM, all gone), selected by the run-tree working directory, not by name; other phases' processes were not touched. During the phase they held host RAM, not VRAM; the wrapper does not reap an aborted attempt's worker tree (a fix would be a process group per attempt; not done, nothing else changed).

## Not measured, and why

- **Whether the sq224 gain is about the size or about the interpolation.** The prompt's flag moves both the input size (256x128 to 224x224) and the interpolation of the training / clustering resize (bicubic to bilinear); no arm varies one without the other, and idea-2's R50sq (bicubic at 224x224) is a different repo.
- **Whether the cluster-feature extractor (clustering and memory initialisation) at 224x224 matters separately from the training images.** The flag moves both together, as idea-2's `--input-size` does.
- **eps and every other hyper-parameter at sq224.** The repo default eps (0.6) is the eps* idea-2 found for R50sq; nothing was retuned, and nothing else (lr, schedule, batch) was changed for the 224x224 recipe.
- **Why Q30 does (or does not) close more of the C0-to-SKY gap in one recipe than the other, and which datasets carry it:** the per-dataset table shows where, with 4 seeds and per-dataset sds of 1-3 pp no per-dataset test was run.
- **The SKY ceiling is a ceiling of this training recipe at 50 epochs on the pool only (L0), with one seed pair of recipes per cell; it is not a ceiling of the architecture.** SKY-256's seed 0 is the old 63.06 run (code 4306b10, same flags); its seeds 1-3 are new.
- **Q45 / FRONT30 against C0 or in combination:** only Q45 - Q30 and FRONT30 - Q30 are read; a combination (larger Q with front-loaded rounds), other shares, other Q, yield-based stopping are later phases.
- **Bit-identity of resumed runs to uninterrupted ones** on the new paths (sq224, shares, full supervision) beyond what the smoke runs show (resume file at epoch 2, second attempt); a run with attempts > 1 is flagged in the per-run table.
- **Anything about other datasets, other splits (`--split-seed 0` only), other backbones, or levels above L0.**
- **Per-run peak memory above the 30-s sampling of `vram.csv`.**
- **The R1-removed macro for SKY-256 seed 0** (no saved features of the old run).

## Reproduce

```
source /bhallukah/dd25007/phaseV/env.sh
cd /storage/dd25007/AAS-ideas-r-run && nohup setsid $PY tools/partner_r/sched.py &       # gates, smokes, 27 runs + G-sup run + Q30 re-extractions (adopts running wrappers)
$PY tools/partner_r/monitor.py                                                           # read-only status
cd /storage/dd25007/AAS-ideas-r && $PY tools/partner_r/collect.py && $PY tools/partner_r/labelq.py && $PY tools/partner_r/r1.py && $PY tools/partner_r/build_report.py
# one run by hand (what the wrapper does):  bash tools/partner_r/run_job.sh <C0CUT|SKY256|SKYSQ|C0SQ|Q30SQ|Q45|FRONT30> <seed> <gpu>
# the per-run command lines are in /bhallukah/dd25007/phaseR/runs/<ARM>/s<S>/cmd.txt
```
