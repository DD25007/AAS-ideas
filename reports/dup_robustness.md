# Duplicate robustness: do the C0 and M_FU results depend on the byte-identical images in CatIndividualImages?

Branch `e3-scorer-fix` (HEAD at the start `66a5998`). Preregistration: `reports/dup_robustness_prereg.md` (sha256 in `reports/dup_robustness_prereg.sha256.txt`, written before the first GPU job). Code: `tools/dup_robustness/`; outputs `/bhallukah/dd25007/dupeval/` (`C0_s*.json`, `M_FU_s*.json`, `removal_info.json`, `dup_summary.json`). Read-only on all runs.

## Result

**Removing the affected Cat query images does not change the M_FU − C0 comparison.** Macro mAP difference **+3.14 pp both as-is and with the images removed**, exact p = 0.0286 (the smallest p the 4 + 4 test can give) in both, M_FU above C0 on all 4 seeds in both. Cat mAP rises by **+0.65 pp for C0 and +0.66 pp for M_FU** when the 219 query images are removed, i.e. the duplicates cost both arms about the same, so the M_FU − C0 Cat difference moves from +3.80 to +3.82 pp. Macro rises by 0.05 pp for both arms (the removal only touches Cat, 1 of 13 datasets), micro by 0.03 / 0.04 pp.

## Setup

- **Models**: `checkpoint_50.pth.tar` of C0 seeds 0–3 and M_FU seeds 0–3. In all 8 runs it is tensor-identical to `model_best.pth.tar` (the file the run's final test used).
- **Evaluation**: `utils.get_evaluation_results`, unmodified, called with the training run's determinism switches, resnet50, `DeepFeatures(batch_size=32, num_workers=6)`, split-seed 0, the repo's gallery cache. Two calls per model on the same process: **as-is**, and **removed** = the same function on a copy of the dataset object whose `default_query` and `default_closed_query` have the removal set deleted (gallery object shared, unchanged).
- **Removal set** (219 of 7,626 query images, all CatIndividualImages; 8.4 % of Cat's 2,622 query images): the Cat query members of byte-identical groups (sha256, `dupcheck`) that carry more than one identity (**217** images) or carry one identity but span splits (**2** images; of the 13 such groups only 2 have a query member, the others are pool–gallery). Of the 219, **100 are in the closed query** (4,664 images, 1,662 in Cat) that mAP is computed on; the other 119 have identities that are not in the gallery and affect only the open-set metrics (not reported here). Set sha256 `c7d67c72…`.
- **Gate (as-is must reproduce the log): passed for all 8 models, max |diff| = 0.** M_FU: micro mAP and all 13 per-dataset mAPs equal to the run's own `evaluation_metrics_52.json` / `micro_metrics_52.json` as float64. C0: equal at the 4 decimals the C0 logs print (`phaseA/final_map_per_dataset.json`; that table is the only record of the C0 final results, so the C0 gate is at 4 decimals, not bit level). The as-is macro, micro and Cat numbers below equal the E1 report's (C0 56.19 ± 0.25 macro, 58.90 micro; M_FU 59.33 ± 0.28, 62.98).
- **Cost**: 0.98 GPU-h of card time on one card (GPU 6, slot lock, 16 GiB gate), under the 3 GPU-h cap: 0.86 h for the successful run (8 models × 2 evaluations at about 3.2 min each) plus two attempts that crashed on bugs in my script (reading the per-dataset values from the wrong place; a wrong sanity assertion; 7.6 min together).

## Per seed and mean ± sd (mAP, %; macro = mean of the 13 per-dataset mAPs; micro = the global closed-query mAP; Cat = CatIndividualImages' own mAP; sd with ddof = 1)

| arm | metric | version | s0 | s1 | s2 | s3 | mean ± sd |
|---|---|---|---|---|---|---|---|
| C0 | macro mAP | as-is | 56.20 | 55.90 | 56.16 | 56.51 | 56.19 ± 0.25 |
| C0 | macro mAP | removed | 56.26 | 55.95 | 56.21 | 56.56 | 56.24 ± 0.25 |
| C0 | micro mAP | as-is | 58.86 | 58.45 | 58.65 | 59.64 | 58.90 ± 0.52 |
| C0 | micro mAP | removed | 58.89 | 58.47 | 58.66 | 59.69 | 58.93 ± 0.54 |
| C0 | Cat mAP | as-is | 68.12 | 67.36 | 68.40 | 67.52 | 67.85 ± 0.49 |
| C0 | Cat mAP | removed | 68.78 | 67.96 | 69.06 | 68.17 | 68.49 ± 0.52 |
| M_FU | macro mAP | as-is | 59.41 | 58.97 | 59.30 | 59.63 | 59.33 ± 0.28 |
| M_FU | macro mAP | removed | 59.46 | 59.02 | 59.36 | 59.68 | 59.38 ± 0.28 |
| M_FU | micro mAP | as-is | 63.50 | 62.39 | 63.29 | 62.74 | 62.98 ± 0.51 |
| M_FU | micro mAP | removed | 63.55 | 62.42 | 63.32 | 62.79 | 63.02 ± 0.51 |
| M_FU | Cat mAP | as-is | 71.43 | 71.44 | 72.22 | 71.51 | 71.65 ± 0.38 |
| M_FU | Cat mAP | removed | 72.06 | 72.10 | 72.88 | 72.21 | 72.31 ± 0.38 |

Effect of the removal (removed − as-is):

| arm | metric | removed − as-is, per seed (pp) | mean (pp) |
|---|---|---|---|
| C0 | macro | +0.05, +0.05, +0.05, +0.05 | +0.05 |
| C0 | micro | +0.03, +0.01, +0.01, +0.06 | +0.03 |
| C0 | Cat | +0.66, +0.60, +0.66, +0.66 | +0.65 |
| M_FU | macro | +0.05, +0.05, +0.05, +0.05 | +0.05 |
| M_FU | micro | +0.05, +0.02, +0.03, +0.05 | +0.04 |
| M_FU | Cat | +0.63, +0.66, +0.66, +0.70 | +0.66 |

M_FU − C0 (the exact two-sided permutation test on the difference of means over all 70 splits of the 8 values, as in E1; Hedges g with the pooled sd):

| metric | version | M_FU − C0 (pp), mean | per seed (pp) | exact p (70 splits) | Hedges g | M_FU above C0 on every seed |
|---|---|---|---|---|---|---|
| macro mAP | as-is | +3.14 | +3.21, +3.07, +3.15, +3.12 | 0.0286 | 10.36 | True |
| macro mAP | removed | +3.14 | +3.21, +3.07, +3.14, +3.13 | 0.0286 | 10.31 | True |
| micro mAP | as-is | +4.08 | +4.64, +3.94, +4.65, +3.11 | 0.0286 | 6.91 | True |
| micro mAP | removed | +4.09 | +4.66, +3.95, +4.66, +3.10 | 0.0286 | 6.77 | True |
| Cat mAP | as-is | +3.80 | +3.32, +4.09, +3.82, +3.99 | 0.0286 | 7.51 | True |
| Cat mAP | removed | +3.82 | +3.28, +4.14, +3.82, +4.04 | 0.0286 | 7.31 | True |

The as-is macro and micro differences equal those of the E1 report (M_FU vs C0: macro +3.14 pp, p = 0.0286). The Hedges g values here come from full-precision macro and micro values of a fresh evaluation, so they can differ slightly from any g computed from the 4-decimal log values; I did not compare them.

## Reading (descriptive)

- The removal raises Cat mAP by about 0.65 pp for every model of both arms (range +0.60 to +0.70). A plausible reading (not tested here) is that these queries have an identical file under another identity in the pool or gallery, which makes them hard or impossible to rank correctly; whatever the mechanism, the gain is the same for the two arms.
- All 12 non-Cat datasets are bit-identical between the two versions on all 8 models (max |removed − as-is| = 0.0), so the macro change is exactly one thirteenth of the Cat change.
- With p = 0.0286 in every row, the test cannot distinguish the versions; the descriptive per-seed differences (+3.07 to +3.21 pp macro, all positive) are the informative numbers. The difference of differences (removed − as-is, M_FU − C0) is +0.00 pp macro, +0.01 micro and +0.02 Cat.

## Not measured, and why

- **Which gallery images or pool images are duplicates of query images** was left unchanged on purpose (gallery unchanged by the task); duplicate pairs inside the gallery, and removing the duplicates from training (the pool) and retraining, were not done. This check bounds the evaluation-side effect only.
- **The C0 gate is at 4 decimals**, not bit level (no full-precision C0 final record exists on disk). The M_FU gate is at bit level.
- **Open-set metrics** (BAKS, BAUS, ROC AUC, top-k) were computed by the same call but are not reported.
- **Other arms** (M_DINO, M_FR, M_orc) were not re-evaluated.
- **Near-duplicates** are not in the removal set (only byte-identical files).
- **Statistical power**: n = 4 per arm; p = 0.0286 is the floor of this test. No claim about uncertainty beyond that.
