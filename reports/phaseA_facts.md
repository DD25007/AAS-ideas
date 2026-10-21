# Phase A: read-only facts (laterality, species-adaptive AL, learned/transferable AL)

No training was run; nothing in the repo was edited except this new file.

## 0. Provenance

- **git HEAD `ee820fa3b1816bff9a26edcf749cb611c446f810`**, branch `e1-oracle-merge`. At the end of the session `git status` shows ` M .gitignore` (adds `cleanup/`; **not made by me**, left as found) besides this new `reports/phaseA_facts.md`. At the start of the session the status was `?? cleanup/` only.
- Heavy outputs: `/bhallukah/dd25007/phaseA/` (133 MB: split tables, constraint sets, cached features, per-query CSVs, `scripts/`). `/bhallukah` was mounted and writable under `/bhallukah/dd25007` (the root `/bhallukah` is not listable by me, only traversable). On this node `/scratch/dd25007` does not exist; CLAUDE.md's `/scratch/dd25007/...` paths resolve to `/bhallukah/dd25007/...` (e.g. `P2b_full_gate`).
- GPU use: only A8 (feature extraction, 870 images x 2 views) on card 0 (35.8 GiB free), under a slot lock taken through `scripts/gpu_guard.sh` with `BECA_LOCK_DIR=/bhallukah/dd25007/gpu_locks` (the default lock path does not exist on this node; no live slot was on any card before the start). Everything else ran on CPU.
- Data definitions used throughout: **pool** = `sorted(dataset.train)` = 20,565 images (the AL pool, indices = ML/CL pair indices); **gallery** = 8,630-image representative gallery (5 per labelled identity, 2,015 ids, from the cached MegaDescriptor selection, `.cache/gallery`, not recomputed); **query** = test split, 7,626 images. The gallery images are *removed* from the pool. `species` is the `species` column of `metadata.csv`; note that **PrimFace carries two species (macaque 667, chimpanzee 130 pool images)**, so the 13 datasets contain **9 species**, not 13. "Closed" queries (those whose identity is in the gallery) are the only ones in mAP; queries without a gallery positive are skipped by `evaluation.eval_wildlife`.
- C0 = ConSam seeds 0-3 (`--deterministic --canonical-pairs --fast-rerank`). Seed 0 comes from `outputs/P2b_full_gate` (bit-identical to C0 s0 per CLAUDE.md) and the original C0 s0 weights/resume files in `archive/idea-1/runs/C0_consam_det/logs`; seeds 1-3 from the archived text logs and `resume_epoch*.pth` under `/bhallukah/dd25007/archive/idea-1/runs` (text logs from `idea1_archive_20261004.tar.xz`, extracted to `/bhallukah/dd25007/phaseA/tar_idea1`).

## Headline facts (each is derived in the section named)

- A1: training flips horizontally with p = 0.5 for all species, no rotation; evaluation never flips. Only turtles have an orientation column (left/right).
- A3: only SouthernProvinceTurtles has queries whose gallery positives are all on the opposite side (8 of 102 queries, 8 of the 57 that enter mAP); in the other three turtle sets none.
- A4: the pool is 40.7% cat, 14.5% dog, 23.5% cow; turtles are 1.5% (307 images). C0 per-dataset mAP ranges from 20.9 (Amvrakikos) to 82.7 (MPDD). AAS spends its questions unevenly: dog gets 24.4% of all pairs on 14.5% of the images (88% of them "different"), sea star 15.0% on 7.3%, cat 21.1% on 40.7%.
- A5: eps, min_samples, k1, k2 are single global values (0.6, 4, 30, 6) on one pooled matrix. At epoch 0 the per-species ARI of the raw DBSCAN ranges from 0.04 (chimpanzee, sea star) and 0.05 (dog) to 0.66 (cat); 2 clusters mix species.
- A6: constraints of all 5 arms x 4 seeds are saved. The ARI proxy correlates with final macro mAP at rho = 0.46 (p = 0.043) under the literal spec and 0.81 (p < 0.001) when each arm uses its own `--np3-per-cluster-skip`; within-arm (arm-demeaned) correlations are 0.15 (p = 0.53, literal spec) and 0.47 (p = 0.036, own flags) for species-macro ARI, 0.04 (p = 0.88) for dataset-macro with own flags.
- A7: 24 further datasets (103,667 images) are on disk; SeaTurtleID2022 is the one flagged as possibly sharing a population with ZakynthosTurtles (unverified).
- A8: model is nearly flip-invariant (mean cos(f(x), f(hflip x)) = 0.965); in 3 of 4 turtle sets cross-side AP exceeds within-side AP (single model, small n).

## A1. Augmentation

Training loader, `train_al.py:93-102` (`T` = `spcl.utils.data.transforms`, which star-imports torchvision, `RandomErasing` is the repo class at `spcl/utils/data/transforms.py:13`):

```
Resize((height,width), interpolation=3)      # bicubic; height,width = 256,128 (train_al.py:922-923 defaults)
RandomHorizontalFlip(p=0.5)                  # ON
Pad(10)
RandomCrop((height,width))
ToTensor()
Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
RandomErasing(probability=0.5, mean=[0.485,0.456,0.406])
```
- **RandomHorizontalFlip: on, p = 0.5, applied to every species including the four turtle sets, with no side-awareness.** No rotation, no vertical flip, no colour jitter in the AL training path.
- Test/feature transform used for the memory bank and clustering, `train_al.py:133-135` via `get_test_loader` (used at `train_al.py:340-347`): `Resize((256,128), interpolation=3)` + `ToTensor` + `Normalize`; no flip.
- Evaluation (the mAP that is reported) does *not* use that loader: `get_evaluation_results` (`utils.py:1132`, datasets built at `utils.py:1292-1319`) encodes with `dataset.test_transform`, `spcl/datasets/wildlife.py:67-73`: `Resize((224,224))` + `ToTensor` + `Normalize` (bilinear default, no flip), through `wildlife_tools.DeepFeatures`, cosine similarity.
- `Wildlife.train_transform` (`spcl/datasets/wildlife.py:57-66`: `RandomRotation(180)`, `RandomHorizontalFlip()`, `RandomVerticalFlip()`) is defined but **unused by `train_al.py`** (grep: `train_transform` is read only by `main.py:92,365` through `dataset/wildlife.py:38`, the baseline/skyline path).

## A2. Orientation metadata

`metadata.csv` columns: `identity, path, date, orientation, species, split, dataset, cluster_id`. The only viewpoint-like column is `orientation` (values over the whole file: left, right, top, down, topright, back, topleft, front, frontleft, backleft, frontright, backright; 64% NaN). **Within the 13 datasets only the 4 turtle sets have it, and only with the values left / right; the other 9 datasets are 100% NaN in train pool, gallery and query.**

| dataset | species | train_pool | gallery | query |
|---|---|---|---|---|
| AmvrakikosTurtles | sea turtle | left: 11, right: 10 | left: 63, right: 57 | right: 33, left: 26 |
| CatIndividualImages | cat | NaN: 8364 | NaN: 2035 | NaN: 2622 |
| Chicks4FreeID | chicken | NaN: 726 | NaN: 190 | NaN: 230 |
| CowDataset | cow | NaN: 979 | NaN: 40 | NaN: 466 |
| DogFaceNet | dog | NaN: 2295 | NaN: 4139 | NaN: 1929 |
| MPDD | dog | NaN: 683 | NaN: 642 | NaN: 332 |
| MultiCamCows2024 | cow | NaN: 3858 | NaN: 376 | NaN: 878 |
| PolarBearVidID | polar bear | NaN: 1064 | NaN: 50 | NaN: 277 |
| PrimFace | chimpanzee/macaque | NaN: 797 | NaN: 224 | NaN: 261 |
| ReunionTurtles | sea turtle | left: 26, right: 25 | right: 94, left: 92 | left: 50, right: 49 |
| SeaStarReID2023 | sea star | NaN: 1492 | NaN: 370 | NaN: 325 |
| SouthernProvinceTurtles | sea turtle | right: 129, left: 85 | left: 105, right: 60 | right: 59, left: 43 |
| ZakynthosTurtles | sea turtle | left: 12, right: 9 | left: 51, right: 42 | right: 29, left: 17 |

Other columns: among the turtle sets `date` is non-null for Amvrakikos, Reunion and Zakynthos (2007-2024) and entirely NaN for SouthernProvinceTurtles (not checked for the other datasets); `cluster_id` is not used by the pipeline.

## A3. Turtles

Train pool = the 20,565-image AL pool (gallery removed). "Train split" = pool + gallery (every `split == "train"` image, for reference). Query positives are taken in the representative gallery, the same gallery as in mAP.

| set | pool ids | pool imgs | pool ids with both sides | pool L / R | train-split ids / imgs / both-sided |
|---|---|---|---|---|---|
| AmvrakikosTurtles | 7 | 21 | 7 (100%) | 11 / 10 | 47 / 141 / 47 |
| ReunionTurtles | 17 | 51 | 17 (100%) | 26 / 25 | 79 / 237 / 79 |
| SouthernProvinceTurtles | 33 | 214 | 22 (67%) | 85 / 129 | 48 / 379 / 44 |
| ZakynthosTurtles | 7 | 21 | 7 (100%) | 12 / 9 | 38 / 114 / 38 |

| set | queries | no gallery positive (not in mAP) | closed queries (in mAP) | positives ONLY opposite side | positives only same side | positives on both sides | share only-opposite, of all queries | share only-opposite, of closed queries |
|---|---|---|---|---|---|---|---|---|
| AmvrakikosTurtles | 59 | 19 | 40 | 0 | 0 | 40 | 0.0% | 0.0% |
| ReunionTurtles | 99 | 37 | 62 | 0 | 0 | 62 | 0.0% | 0.0% |
| SouthernProvinceTurtles | 102 | 45 | 57 | 8 | 6 | 43 | 7.8% | 14.0% |
| ZakynthosTurtles | 46 | 15 | 31 | 0 | 0 | 31 | 0.0% | 0.0% |

Only SouthernProvinceTurtles has such queries (8 of 102; 8 of 57 that enter mAP). In the other three sets every closed query has a gallery positive on both sides.

## A4. Species structure of AAS (C0)

### A4a. Pool structure (pool images, identities, images per identity)

| species | pool imgs | pool ids | median imgs/id | mean imgs/id | share of pool |
|---|---|---|---|---|---|
| cat | 8364 | 482 | 12.0 | 17.4 | 40.7% |
| chicken | 726 | 47 | 13.0 | 15.4 | 3.5% |
| chimpanzee | 130 | 9 | 12.0 | 14.4 | 0.6% |
| cow | 4837 | 95 | 35.0 | 50.9 | 23.5% |
| dog | 2978 | 648 | 4.0 | 4.6 | 14.5% |
| macaque | 667 | 40 | 13.5 | 16.7 | 3.2% |
| polar bear | 1064 | 12 | 88.5 | 88.7 | 5.2% |
| sea star | 1492 | 91 | 17.0 | 16.4 | 7.3% |
| sea turtle | 307 | 64 | 3.0 | 4.8 | 1.5% |

| dataset | species | pool imgs | pool ids | median imgs/id | mean imgs/id | share of pool |
|---|---|---|---|---|---|---|
| AmvrakikosTurtles | sea turtle | 21 | 7 | 3.0 | 3.0 | 0.1% |
| CatIndividualImages | cat | 8364 | 482 | 12.0 | 17.4 | 40.7% |
| Chicks4FreeID | chicken | 726 | 47 | 13.0 | 15.4 | 3.5% |
| CowDataset | cow | 979 | 12 | 86.5 | 81.6 | 4.8% |
| DogFaceNet | dog | 2295 | 506 | 4.0 | 4.5 | 11.2% |
| MPDD | dog | 683 | 142 | 4.0 | 4.8 | 3.3% |
| MultiCamCows2024 | cow | 3858 | 83 | 30.0 | 46.5 | 18.8% |
| PolarBearVidID | polar bear | 1064 | 12 | 88.5 | 88.7 | 5.2% |
| PrimFace | chimpanzee/macaque | 797 | 49 | 13.0 | 16.3 | 3.9% |
| ReunionTurtles | sea turtle | 51 | 17 | 3.0 | 3.0 | 0.2% |
| SeaStarReID2023 | sea star | 1492 | 91 | 17.0 | 16.4 | 7.3% |
| SouthernProvinceTurtles | sea turtle | 214 | 33 | 5.0 | 6.5 | 1.0% |
| ZakynthosTurtles | sea turtle | 21 | 7 | 3.0 | 3.0 | 0.1% |

Gallery images (labelled, outside the pool): cat 2,035; dog 4,781; cow 416; sea turtle 564; others as in A2. The pool is 40.7% cat; turtles are 1.5% of it (307 images, 64 identities).

### A4b. C0 final mAP (per-dataset table of the last evaluation in the log of each run, the one after "Test with the best model"; for C0 s0 model_best = epoch 50), mean ± sd over seeds 0-3 (sd with ddof=1)

| dataset | species | s0 | s1 | s2 | s3 | mean ± sd |
|---|---|---|---|---|---|---|
| AmvrakikosTurtles | sea turtle | 22.12 | 20.15 | 22.85 | 18.59 | 20.93 ± 1.93 |
| CatIndividualImages | cat | 68.12 | 67.36 | 68.40 | 67.52 | 67.85 ± 0.49 |
| Chicks4FreeID | chicken | 72.85 | 73.53 | 70.64 | 71.56 | 72.14 ± 1.29 |
| CowDataset | cow | 80.89 | 81.66 | 82.88 | 83.90 | 82.33 ± 1.33 |
| DogFaceNet | dog | 40.97 | 40.39 | 39.87 | 41.44 | 40.67 ± 0.68 |
| MPDD | dog | 82.02 | 83.32 | 82.08 | 83.17 | 82.65 ± 0.69 |
| MultiCamCows2024 | cow | 59.84 | 58.17 | 58.67 | 63.06 | 59.94 ± 2.20 |
| PolarBearVidID | polar bear | 59.44 | 61.82 | 59.95 | 60.33 | 60.39 ± 1.02 |
| PrimFace | macaque+chimpanzee | 50.30 | 50.41 | 50.95 | 52.30 | 50.99 ± 0.92 |
| ReunionTurtles | sea turtle | 27.77 | 27.91 | 28.80 | 29.37 | 28.46 ± 0.76 |
| SeaStarReID2023 | sea star | 79.81 | 78.47 | 76.43 | 81.03 | 78.94 ± 1.97 |
| SouthernProvinceTurtles | sea turtle | 55.25 | 54.51 | 57.53 | 54.06 | 55.34 ± 1.54 |
| ZakynthosTurtles | sea turtle | 31.28 | 29.02 | 31.04 | 28.28 | 29.91 ± 1.48 |

Per species = mean of that species' dataset mAPs (cow: 2 datasets, dog: 2, sea turtle: 4). PrimFace is one dataset in the evaluation, so macaque and chimpanzee cannot be separated here.

| species | s0 | s1 | s2 | s3 | mean ± sd |
|---|---|---|---|---|---|
| cat | 68.12 | 67.36 | 68.40 | 67.52 | 67.85 ± 0.49 |
| chicken | 72.85 | 73.53 | 70.64 | 71.56 | 72.14 ± 1.29 |
| cow | 70.37 | 69.91 | 70.78 | 73.48 | 71.13 ± 1.60 |
| dog | 61.50 | 61.85 | 60.98 | 62.30 | 61.66 ± 0.56 |
| macaque+chimpanzee | 50.30 | 50.41 | 50.95 | 52.30 | 50.99 ± 0.92 |
| polar bear | 59.44 | 61.82 | 59.95 | 60.33 | 60.39 ± 1.02 |
| sea star | 79.81 | 78.47 | 76.43 | 81.03 | 78.94 ± 1.97 |
| sea turtle | 34.11 | 32.90 | 35.05 | 32.58 | 33.66 ± 1.14 |

Macro over the 13 datasets per seed: 56.20, 55.90, 56.16, 56.51; mean 56.19, sd 0.25 (matches CLAUDE.md: 56.19 ± 0.25). Micro: 58.86, 58.45, 58.65, 59.64.

### A4c. Are per-cycle pairs saved? Partly, and I derived them

- C0 was run without `--save-state`, so no per-cycle pair file with answers exists for any C0 seed. What exists: `resume_epoch{10,20,30,40}.pth` for every seed, holding the **cumulative** ML (answer "same") and CL ("different") lists after the cycles of epoch 0,10,20,30,40 (each cycle is a superset of the previous; checked). I took cycle k = cumulative(k) minus cumulative(k-1).
- Cycle 0 (epoch 0) is not separable from epoch 10 in the resume files; I took it from `HITL-ReID-idea2-outputs/b0_det_A/state/cycle1_pairs.npy` (ConSam, `--train-seed 0`, same args as C0 s0; 42,282 pairs, ML sha `1d026a59...`, CL sha `99ef8fc1...` = the epoch-0 `[record]` of C0 s0). Seeds 1-3: that set is a subset of their epoch-10 cumulative sets, and all four seeds log the same epoch-0 counts (13,593 ML, 28,689 CL), so I used it for all four (share sd = 0 in cycle 0 is therefore an assumption, not a measurement).
- Oracle check: in every C0 resume set 100.0% of ML pairs have equal GT identity and 100.0% of CL pairs different GT identity. Species of a pair = species of both endpoints; "cross-species" = endpoints in different species; "(self-pair)" = (i,i) entries (about 795 per run, all in the ML list; the sampler produces them, they carry no information).
- Pairs per cycle (cycles 0-4): s0 42,282 / 10,721 / 7,694 / 4,222 / 2,439 (total 67,358); s1 42,282 / 11,175 / 8,279 / 4,121 / 2,556 (68,413); s2 42,282 / 9,691 / 6,817 / 4,749 / 2,590 (66,129); s3 42,282 / 10,173 / 8,269 / 4,090 / 2,544 (67,358). Totals match the logged `consumed_total`.

Share of each cycle's pairs by species (mean ± sd over the 4 seeds):

| species | pool img share | cycle 0 | cycle 1 | cycle 2 | cycle 3 | cycle 4 | all cycles | pairs/img | "same" share (ML) |
|---|---|---|---|---|---|---|---|---|---|
| cat | 40.7% | 19.7% ± 0.0% | 27.3% ± 1.9% | 19.8% ± 2.1% | 20.6% ± 3.4% | 23.8% ± 1.6% | 21.1% ± 0.2% | 1.69 | 55.0% |
| chicken | 3.5% | 8.9% ± 0.0% | 2.9% ± 0.8% | 3.3% ± 0.8% | 3.5% ± 0.8% | 3.0% ± 0.5% | 6.8% ± 0.1% | 6.26 | 19.2% |
| chimpanzee | 0.6% | 0.8% ± 0.0% | 0.5% ± 0.3% | 0.7% ± 0.2% | 0.4% ± 0.3% | 0.8% ± 0.6% | 0.7% ± 0.0% | 3.70 | 28.5% |
| cow | 23.5% | 15.4% ± 0.0% | 20.1% ± 1.9% | 25.7% ± 6.5% | 17.3% ± 3.0% | 14.2% ± 2.0% | 17.4% ± 0.7% | 2.43 | 53.8% |
| dog | 14.5% | 23.3% ± 0.0% | 25.3% ± 2.0% | 24.2% ± 3.0% | 29.6% ± 2.9% | 31.8% ± 1.7% | 24.4% ± 0.2% | 5.52 | 12.4% |
| macaque | 3.2% | 5.1% ± 0.0% | 2.3% ± 0.4% | 3.6% ± 1.5% | 2.7% ± 0.9% | 2.4% ± 0.7% | 4.2% ± 0.2% | 4.25 | 26.4% |
| polar bear | 5.2% | 5.9% ± 0.0% | 2.5% ± 0.4% | 2.4% ± 0.1% | 5.4% ± 2.6% | 3.9% ± 0.7% | 4.9% ± 0.2% | 3.08 | 47.4% |
| sea star | 7.3% | 17.9% ± 0.0% | 10.2% ± 1.7% | 11.1% ± 2.6% | 9.5% ± 1.7% | 7.4% ± 1.2% | 15.0% ± 0.2% | 6.77 | 18.1% |
| sea turtle | 1.5% | 2.6% ± 0.0% | 2.6% ± 0.6% | 2.4% ± 0.4% | 3.4% ± 0.5% | 3.1% ± 0.4% | 2.7% ± 0.1% | 5.87 | 12.5% |
| cross-species |  | 0.1% ± 0.0% | 5.0% ± 2.4% | 4.3% ± 1.1% | 3.3% ± 0.2% | 3.8% ± 1.1% | 1.7% ± 0.4% |  | 0.0% |
| (self-pair) |  | 0.3% ± 0.0% | 1.3% ± 0.3% | 2.4% ± 0.1% | 4.1% ± 0.3% | 5.8% ± 0.4% | 1.2% ± 0.0% |  | 100.0% |

Same/different answers per species over all cycles (mean over seeds; `pairs/img` = pairs per pool image of that species):

| species | same (ML) | different (CL) | total | same share |
|---|---|---|---|---|
| cat | 7,792 | 6,384 | 14,176 | 55.0% |
| chicken | 874 | 3,674 | 4,547 | 19.2% |
| chimpanzee | 137 | 344 | 482 | 28.5% |
| cow | 6,320 | 5,427 | 11,747 | 53.8% |
| dog | 2,045 | 14,383 | 16,428 | 12.4% |
| macaque | 749 | 2,085 | 2,834 | 26.4% |
| polar bear | 1,555 | 1,726 | 3,281 | 47.4% |
| sea star | 1,828 | 8,276 | 10,104 | 18.1% |
| sea turtle | 225 | 1,576 | 1,801 | 12.5% |
| cross-species | 0 | 1,120 | 1,120 | 0.0% |
| (self-pair) | 795 | 0 | 795 | 100.0% |

The dataset-level version is in `/bhallukah/dd25007/phaseA/A4_c0_question_share_dataset.csv`.

## A5. Clustering configuration

**Yes: one global value set, all 13 datasets (9 species) are clustered together in a single DBSCAN on one 20,565 x 20,565 re-ranked Jaccard matrix.**

- `--eps` default 0.6, `train_al.py:937-939`; `--eps-gap` 0.02, `:940-945`; `--k1` 30, `:946-948`; `--k2` 6, `:949-951`; `--consam_eps` 0.6 (`:1013-1018`), `--consam_sim_thresh` 0.3 (`:1019-1024`), `--consam_k` 5 (`:1025-1030`). The ConSam sampler imported by `train_al.py` is `spcl/sampling/consistency.py` (the repo-root `sampling/consistency.py` is a different, unused copy). There, `consam_sim_thresh` is the similarity cut-off on pair probabilities (`:57, :266, :271, :323`), `consam_k` is read at `:58` but a literal `k_medoids = 5` is used at `:318`, and `consam_eps` (`:381`) is **not a clustering radius but the global cross-vs-within weight in the sampling distribution** `(1-eps)*p_y + eps*p_cross` (`:383`). All are single scalars shared by all species.
- Jaccard distance: one call for the whole pool, `rerank_dist = rerank_fn(features, k1=args.k1, k2=args.k2)` at `train_al.py:416`.
- DBSCAN for pseudo-labels: `eps=args.eps`, `min_samples=4` at `train_al.py:469` (tight/loose variants `eps ∓ eps_gap` at `:462-463`, `:470-475`), fitted at `:480` on the global matrix.
- The sampler gets the same numbers: `ConsistencySampling(thresh=args.eps, min_samples=4, metric="precomputed", ...)` at `train_al.py:291-298`; inside it the DBSCAN view is `DBSCAN(eps=self.thresh, min_samples=4, metric="precomputed")` (`spcl/sampling/consistency.py:67`, `self.thresh` set at `:46`), the same eps = 0.6, and the FINCH view has no eps.

### Epoch-0 clustering of C0 seed 0

Source: `HITL-ReID-idea2-outputs/b0_det_A/state/` (ConSam, `--train-seed 0`, `--stop-after-epoch 0 --save-state`, same args as C0 s0; its epoch-0 features are **bit-identical** to `epoch0_features.npy` of C4fix s0 and C5fix s0, and its cycle-0 ML/CL shas equal C0 s0's epoch-0 `[record]`). Three saved label sets: `dbscan_raw` (DBSCAN, outliers = -1; here outliers counted as singletons), `labels_pre` (after the R_indep/R_comp reliability filter, i.e. what enters constrained clustering), `labels_post` (after the epoch-0 ML/CL constraints, i.e. what trains the model). ARI/NMI vs GT identity are computed *within* each species (all pool images of that species, global cluster ids).

| labels | clusters (incl. singletons) | non-singleton | singletons | clusters mixing >1 species | ... mixing >1 dataset | images in species-mixed clusters | global ARI | global NMI |
|---|---|---|---|---|---|---|---|---|
| DBSCAN raw | 3516 | 812 | 2704 | 2 | 4 | 275 | 0.297 | 0.847 |
| pre-constraints (USL labels) | 6168 | 732 | 5436 | 2 | 3 | 248 | 0.377 | 0.860 |
| post-constraints | 6603 | 2277 | 4326 | 1 | 3 | 2 | 0.523 | 0.901 |

Species-mixing clusters in the raw DBSCAN: one {dog + polar bear} and one {chimpanzee + macaque} (the latter is inside PrimFace). Dataset-mixing: {Amvrakikos+Reunion+SouthernProvince+Zakynthos} (all four turtle sets in one cluster), {DogFaceNet+MPDD}, {MPDD+PolarBearVidID}, {Reunion+SouthernProvince}. After constraints one cluster mixes species (2 images).

| species | pool imgs | ARI raw | ARI pre | ARI post | NMI raw | NMI pre | NMI post |
|---|---|---|---|---|---|---|---|
| cat | 8364 | 0.656 | 0.665 | 0.718 | 0.913 | 0.913 | 0.929 |
| chicken | 726 | 0.074 | 0.177 | 0.490 | 0.495 | 0.682 | 0.818 |
| chimpanzee | 130 | 0.036 | 0.026 | 0.365 | 0.264 | 0.258 | 0.673 |
| cow | 4837 | 0.406 | 0.391 | 0.423 | 0.754 | 0.758 | 0.793 |
| dog | 2978 | 0.052 | 0.139 | 0.477 | 0.744 | 0.844 | 0.915 |
| macaque | 667 | 0.132 | 0.132 | 0.448 | 0.501 | 0.508 | 0.802 |
| polar bear | 1064 | 0.291 | 0.241 | 0.390 | 0.554 | 0.553 | 0.666 |
| sea star | 1492 | 0.039 | 0.044 | 0.245 | 0.490 | 0.578 | 0.807 |
| sea turtle | 307 | 0.070 | 0.069 | 0.533 | 0.381 | 0.417 | 0.854 |

Per-dataset ARI/NMI (13 rows) are in `/bhallukah/dd25007/phaseA/A5_per_species.csv` (rows prefixed `DS:`). The per-species spread of raw ARI (0.04 sea star to 0.66 cat) at one global eps is the quantity of interest for species-adaptive AL.

## A6. Proxy check against real mAP

Summary: constraints are saved for all arms; rho(proxy, final macro mAP) = 0.46 (p = 0.043, literal spec) or 0.81 (p < 0.001, own flags), n = 20, mostly between-arm. Details and caveats follow.

Constraints **are saved** for all five arms x 4 seeds: the full (epoch-40, cumulative) ML/CL lists of `resume_epoch40.pth` (C0: archive `C0_consam_det`; C2: `C2_farthest` s0 + `C2C3_seeds/C2_s1-3`; C3: `C3_consam_matched` s0 + `C2C3_seeds/C3_s1-3`; C4fix, C5fix: `C4fix_consam_lf/s0-3`, `C5fix_consam_c4fixbudget/s0-3`). Extracted to `/bhallukah/dd25007/phaseA/constraints/`. The sha256 of each loaded set equals the ML/CL sha in that run's last logged `[record]` for all 20 epoch-40 sets (29 of 32 sets checked in total; the 3 unchecked ones are C0 s0 epochs 10/20/30, whose old log has no record lines, and are not used by A6). Indices were checked against the pool ordering (ML GT-same 100% / CL GT-different 100% for C0, C2, C3, C5fix; **C4fix: 99.60-99.63% / 99.97-100%**, i.e. about 0.4% wrong ML pairs, so C4fix's answers are not all oracle-correct).

Method: C0 s0 epoch-0 rerank matrix (`epoch0_rerank.npy`, from the same features) and `labels_pre`; apply `spcl.utils.constrained_clustering.constrained_clustering(labels_pre, rerank, "~DBSCAN", min_samples=4, ml, cl)` (repo HEAD code, `CANONICAL_PAIRS=True`) with the run's full constraint set; ARI vs GT per species (9) and macro mean. **Check: with the epoch-0 sets this call reproduces `epoch0_labels_post.npy` of `b0_det_A` exactly (array_equal).** Target = the run's final macro mAP (13 datasets) from the same final tables as A4. No-constraint baseline: species-macro ARI 0.209, dataset-macro 0.192.

**The result depends on one flag that the arms did not share.** C4fix and C5fix were run with `--np3-per-cluster-skip` (argv in their logs), C0/C2/C3 were not. "same code" for all runs (flag off) and "each arm's own flag" give different answers I report both; I did not preregister either choice. For the 16 runs whose constraints are all oracle-correct (C0, C2, C3, C5fix) the flag changes nothing (identical ARI to 4 decimals); it matters only for C4fix, whose ML lists contain wrong pairs. The code comment on the flag (`spcl/utils/constrained_clustering.py`, `NP3_PER_CLUSTER_SKIP`) says that with it off the repair loop stops at the first contradictory cluster and skips all later ones; I did not isolate this further as the cause.

| run | pairs (ML+CL) | ARI species-macro, flag off | ARI species-macro, own flag | ARI dataset-macro, own flag | final macro mAP |
|---|---|---|---|---|---|
| C0_s0 | 67358 | 0.7197 | 0.7197 | 0.6916 | 56.20 |
| C0_s1 | 68413 | 0.6960 | 0.6960 | 0.6771 | 55.90 |
| C0_s2 | 66129 | 0.7100 | 0.7100 | 0.6956 | 56.16 |
| C0_s3 | 67358 | 0.7187 | 0.7187 | 0.6863 | 56.51 |
| C2_s0 | 22710 | 0.5409 | 0.5409 | 0.4763 | 50.28 |
| C2_s1 | 22732 | 0.5727 | 0.5727 | 0.4876 | 50.79 |
| C2_s2 | 22767 | 0.5524 | 0.5524 | 0.4823 | 50.47 |
| C2_s3 | 22737 | 0.5465 | 0.5465 | 0.4778 | 50.67 |
| C3_s0 | 22002 | 0.4813 | 0.4813 | 0.5031 | 51.16 |
| C3_s1 | 21987 | 0.4635 | 0.4635 | 0.5066 | 51.33 |
| C3_s2 | 22013 | 0.4550 | 0.4550 | 0.4699 | 51.67 |
| C3_s3 | 21986 | 0.4689 | 0.4689 | 0.4547 | 52.19 |
| C4fix_s0 | 67017 | 0.1966 | 0.6921 | 0.6714 | 55.99 |
| C4fix_s1 | 68291 | 0.1339 | 0.7070 | 0.6730 | 55.78 |
| C4fix_s2 | 67767 | 0.1313 | 0.6586 | 0.6548 | 54.49 |
| C4fix_s3 | 67899 | 0.2761 | 0.6636 | 0.6414 | 54.63 |
| C5fix_s0 | 59940 | 0.7117 | 0.7117 | 0.6871 | 54.91 |
| C5fix_s1 | 60783 | 0.6707 | 0.6707 | 0.6458 | 54.94 |
| C5fix_s2 | 60422 | 0.6942 | 0.6942 | 0.6540 | 56.29 |
| C5fix_s3 | 60518 | 0.7049 | 0.7049 | 0.6778 | 56.15 |

Spearman rho between the proxy and final macro mAP, n = 20 runs, two-sided Monte-Carlo permutation p (200,000 permutations, (hits+1)/(N+1)):

| proxy | rho | p |
|---|---|---|
| species-macro ARI, flag off for all (the literal spec) | 0.460 | 0.0429 |
| dataset-macro ARI, flag off for all | 0.477 | 0.0353 |
| species-macro ARI, each arm's own flag | 0.809 | 0.00004 |
| dataset-macro ARI, each arm's own flag | 0.811 | 0.00006 |
| global ARI (not macro), flag off | -0.149 | 0.531 |
| number of pairs (control) | 0.621 | 0.0041 |
| species-macro ARI, flag off, C4fix excluded (n=16; post hoc) | 0.706 | 0.0032 |

Caveat on what these correlations can say: the 20 runs are 5 arms x 4 seeds, so the rank correlation is mostly *between-arm*. With each arm's own flag: correlation of the 5 arm means = 0.90 (species) / 1.00 (dataset); **within arm** (arm-demeaned, n = 20, permutation p): species-macro rho = 0.474 (p = 0.036), dataset-macro rho = 0.038 (p = 0.88). With the flag off the within-arm rho is 0.150 (p = 0.53) / -0.084 (p = 0.72). The arms with the fewest pairs (C2, C3: about 22k) are also the arms with the lowest mAP, and the pair count alone gives rho = 0.62 (p = 0.004).

Mean species-macro ARI by arm (flag off / own flag) vs mean macro mAP: C0 0.711 / 0.711 vs 56.19; C2 0.553 / 0.553 vs 50.55; C3 0.467 / 0.467 vs 51.59; C4fix 0.185 / 0.680 vs 55.22; C5fix 0.695 / 0.695 vs 55.57.

## A7. Meta-training pool: WildlifeReID-10k datasets on disk, not among the 13

All 37 datasets of `metadata.csv` are on disk with images (first 200 files of each of the 24 below were found; the folder `images/` lists all 37). 24 are not in the 13 (103,667 images, 8,125 identities in `metadata.csv`, train+test):

| dataset | species | images | identities | train imgs | test imgs |
|---|---|---|---|---|---|
| AAUZebraFish | fish | 336 | 6 | 236 | 100 |
| ATRW | tiger | 5415 | 182 | 4325 | 1090 |
| AerialCattle2017 | cow | 2329 | 23 | 1865 | 464 |
| BelugaID | whale | 8559 | 788 | 6909 | 1650 |
| BirdIndividualID | bird | 2629 | 50 | 2100 | 529 |
| CTai | chimpanzee | 4662 | 71 | 3722 | 940 |
| CZoo | chimpanzee | 2109 | 24 | 1687 | 422 |
| Cows2021 | cow | 8670 | 179 | 7031 | 1639 |
| FriesianCattle2015 | cow | 193 | 25 | 153 | 40 |
| FriesianCattle2017 | cow | 940 | 89 | 738 | 202 |
| GiraffeZebraID | giraffe/zebra | 6898 | 2051 | 5290 | 1608 |
| Giraffes | giraffe | 1368 | 178 | 906 | 462 |
| HyenaID2022 | hyena | 3129 | 256 | 2497 | 632 |
| IPanda50 | panda | 6874 | 50 | 5499 | 1375 |
| LeopardID2022 | leopard | 6806 | 430 | 5342 | 1464 |
| NDD20 | dolphin | 2657 | 82 | 2123 | 534 |
| NyalaData | nyala | 1942 | 237 | 1498 | 444 |
| OpenCows2020 | cow | 4736 | 46 | 3785 | 951 |
| SMALST | zebra | 1290 | 10 | 1035 | 255 |
| SeaTurtleID2022 | sea turtle | 8729 | 438 | 6107 | 2622 |
| SealID | seal | 2080 | 57 | 1668 | 412 |
| StripeSpotter | zebra | 820 | 45 | 655 | 165 |
| WhaleSharkID | whaleshark | 7693 | 543 | 6071 | 1622 |
| ZindiTurtleRecall | sea turtle | 12803 | 2265 | 9490 | 3313 |

Shared-population flags (what I could check from disk, and what I could not):
- **SeaTurtleID2022 vs ZakynthosTurtles**: my recollection of the published dataset descriptions is that both were photographed at Zakynthos (Greece); I could not verify that from the files here (only a `citation` folder). On disk: identities are named differently (`SeaTurtleID2022_t001...` vs `ZakynthosTurtles_G16-25`, `..._t551`), capture dates overlap in time (SeaTurtleID2022 2010-07 to 2022-07; ZakynthosTurtles 2018-06 to 2024-06), and a byte-level check found **0 exact duplicate files** between the 160 Zakynthos images and any image of SeaTurtleID2022, ReunionTurtles, SouthernProvinceTurtles, AmvrakikosTurtles, ZindiTurtleRecall (resized or re-cropped copies would not be caught). Treat as possibly sharing individuals until checked.
- Other turtle sets (AmvrakikosTurtles, ReunionTurtles, SouthernProvinceTurtles in the 13; ZindiTurtleRecall outside): names indicate different sites; no check done.
- Same species as a member of the 13, different collection (matters for a leave-species-out protocol, not for population leakage): `cow` (AerialCattle2017, Cows2021, FriesianCattle2015, FriesianCattle2017, OpenCows2020 vs CowDataset, MultiCamCows2024), `chimpanzee` (CTai, CZoo vs PrimFace), `sea turtle` (SeaTurtleID2022, ZindiTurtleRecall). Some of the cattle sets may come from one research group or herd; not checked.
- `BECA-D` / `BECA-L` (cattle) sit beside `wildlifereid-10k` under `dataroot/wildlife` but are not part of WildlifeReID-10k, so they are not listed above.

## A8. Laterality of the C0 seed-0 final model on the four turtle sets

Model: `P2b_full_gate/logs/model_best.pth.tar` (epoch 50; **tensor-equal to `checkpoint_50.pth.tar`**; P2b is bit-identical to C0 s0). Features: ResNet-50 output, L2-normalised, test transform of A1 (224x224, no flip); flipped view = `RandomHorizontalFlip(p=1)` before the same transform. Features for the 306 query and 564 gallery images of the 4 sets cached in `/bhallukah/dd25007/phaseA/a8_feats.npz` (query/gallery, plain and flipped). **Check: the standard mAP computed from these features reproduces the logged per-dataset mAP in all four sets to 4 decimals** (0.2212, 0.2777, 0.5525, 0.3128).

| set | part | n | mean cos(f(x), f(hflip x)) | sd | min | left-side imgs | right-side imgs |
|---|---|---|---|---|---|---|---|
| AmvrakikosTurtles | query | 59 | 0.9584 | 0.0080 | 0.9375 | 0.9565 | 0.9599 |
| AmvrakikosTurtles | gallery | 120 | 0.9575 | 0.0073 | 0.9394 | 0.9575 | 0.9574 |
| ReunionTurtles | query | 99 | 0.9720 | 0.0089 | 0.9451 | 0.9714 | 0.9726 |
| ReunionTurtles | gallery | 186 | 0.9716 | 0.0079 | 0.9424 | 0.9710 | 0.9722 |
| SouthernProvinceTurtles | query | 102 | 0.9652 | 0.0115 | 0.9264 | 0.9656 | 0.9649 |
| SouthernProvinceTurtles | gallery | 165 | 0.9649 | 0.0122 | 0.9259 | 0.9635 | 0.9673 |
| ZakynthosTurtles | query | 46 | 0.9609 | 0.0087 | 0.9404 | 0.9589 | 0.9621 |
| ZakynthosTurtles | gallery | 93 | 0.9619 | 0.0080 | 0.9416 | 0.9607 | 0.9633 |
| ALL | query | 306 | 0.9654 | 0.0110 | 0.9264 | 0.9651 | 0.9657 |
| ALL | gallery | 564 | 0.9650 | 0.0107 | 0.9259 | 0.9641 | 0.9662 |

Within-side vs cross-side retrieval. For each query: *within-side* = the gallery restricted to images with the query's own side, positives = same-identity images there; *cross-side* = gallery restricted to the opposite side. AP per query with `evaluation.eval_wildlife` (a query counts only if it has a positive in the restricted gallery); `n` = such queries. *Paired* = only queries with a positive in both restricted galleries.

| set | queries | mAP all-gallery (n) | within-side mAP (n) | cross-side mAP (n) | paired: within / cross (n) |
|---|---|---|---|---|---|
| AmvrakikosTurtles | 59 | 0.2212 (40) | 0.1164 (40) | 0.3772 (40) | 0.1164 / 0.3772 (40) |
| ReunionTurtles | 99 | 0.2777 (62) | 0.1297 (62) | 0.4090 (62) | 0.1297 / 0.4090 (62) |
| SouthernProvinceTurtles | 102 | 0.5525 (57) | 0.6317 (49) | 0.5378 (51) | 0.6062 / 0.5422 (43) |
| ZakynthosTurtles | 46 | 0.3128 (31) | 0.1886 (31) | 0.4503 (31) | 0.1886 / 0.4503 (31) |
| ALL | 306 | 0.3540 (190) | 0.2720 (182) | 0.4448 (184) | 0.2535 / 0.4416 (176) |

Macro over the 4 sets: all-gallery 0.3411, within-side 0.2666, cross-side 0.4436; paired 0.2602 / 0.4447. (The `ALL` row pools all 306 queries and the 4 galleries are *not* mixed; it is the mean over queries of the per-set APs.)

Context, mean query-gallery cosine by (identity, side) relation:

|  | same_id_same_side | same_id_opp_side | diff_id_same_side | diff_id_opp_side |
|---|---|---|---|---|
| AmvrakikosTurtles | 0.561 | 0.6145 | 0.5374 | 0.5344 |
| ReunionTurtles | 0.4677 | 0.5737 | 0.3788 | 0.3773 |
| SouthernProvinceTurtles | 0.6165 | 0.5648 | 0.2576 | 0.251 |
| ZakynthosTurtles | 0.5354 | 0.598 | 0.4798 | 0.4775 |

Reading with care: in three of the four sets cross-side AP is *higher* than within-side AP and same-identity opposite-side pairs are *more* similar than same-identity same-side pairs; only SouthernProvinceTurtles (the set with a real training pool) shows the expected side effect (within 0.63 vs cross 0.54, and same-id same-side cosine 0.617 vs 0.565 opposite). The within and cross galleries differ in size and in number of positives per query, so the two APs are not on the same footing; the paired columns remove only the query-selection difference. The flip cosine is 0.958-0.972, i.e. the model is nearly invariant to a mirror image of a turtle head, consistent with training under `RandomHorizontalFlip(p=0.5)` (A1); mean cosines between *different* identities are 0.25-0.54, so a flip changes a feature far less than a change of identity does. n per cell is 31-62 queries and a single model (seed 0) was used. For scale, the seed sd of the mAP of a turtle dataset in A4b is 0.8-1.9 points, against within/cross gaps of 9-28 points; no significance test was done.

## Not measured, and why

- **A4, macaque vs chimpanzee mAP**: PrimFace is one dataset in the evaluation protocol; per-species mAP would need a re-evaluation of the four C0 models with a species split of the queries. Not done (the task said no new runs beyond A8). Species-level mAP in A4b is therefore the mean of the dataset mAPs.
- **A4, per-cycle pairs of C0 as saved by the runs**: no per-cycle pair file with answers exists for C0 (no `--save-state`). I derived cycles 1-4 as set differences of the cumulative lists in `resume_epoch10..40.pth` and took cycle 0 from `b0_det_A` for all seeds (verified as a subset of each seed's epoch-10 set and equal in size, not compared element by element for seeds 1-3 in cycle 0 alone).
- **A4, original C0 s0 text log**: the archived `C0_consam_det/logs/log.txt` carries a `[record]` line only for the epoch-40 cycle (the run was resumed), so the sha check of the epoch 10/20/30 lists against a log could not be done. Epoch-40 sha matches; the resume lists of epochs 10-30 are internally consistent (nested), and P2b (bit-identical) agrees.
- **A5, any state other than epoch 0**: only epoch-0 labels exist (`b0_det_A` was stopped after epoch 0). Clusterings of later epochs would need the C0 model's features at those epochs, which were not saved (only weights, checkpoints and resume files; recomputing features is possible but not a "saved state"). The state comes from a different checkout (`HITL-ReID-idea2`), not from `outputs/P2b_full_gate`; equivalence rests on identical epoch-0 features across other runs and equal ML/CL shas.
- **A6, the proxy as specified is ambiguous on one flag** (`--np3-per-cluster-skip`), see the table; both variants are given. The 20 runs are not independent (5 arms x 4 seeds), so the permutation p-values are for a naive exchangeability null and overstate the evidence; the within-arm correlations are the more honest ones. C4fix constraints contain about 0.4% wrong ML pairs by construction. A6 uses only the final (epoch-40) constraint sets, not per-cycle ones, and only C0 s0's epoch-0 features/labels, as specified.
- **A6, C2/C3 arms are not AAS-pair-comparable in count** (about 22k pairs vs 67k), which confounds the proxy with the number of pairs (rho 0.62 for pair count alone).
- **A7, population overlap**: not verifiable from disk (no identity cross-walk, only a byte-level duplicate check, 0 hits). Statements about where datasets were collected are from memory of the dataset papers, not from the files, and are flagged as such.
- **A8, single model, small n**: one seed (C0 s0), 31-62 closed queries per set. No test of whether within-vs-cross differences exceed seed variation (needs the other three C0 seeds' weights, which exist under `archive/idea-1/runs/C0_consam_det/s{1,2,3}/logs/model_best.pth.tar`; a repeat is cheap if wanted).
- **Per-seed final tables**: parsed from the last per-dataset table in each run's text log (`model_best` evaluation); the C2 logs contain only 4 tables each (I did not investigate why); only the last table of each log is used. C0 s0 macro here is 56.2046 (4-decimal table) vs 56.2043 in CLAUDE.md (JSON); rounding.

## Artifacts

`/bhallukah/dd25007/phaseA/`: `splits.csv` (pool/gallery/query with orientation, species), `pool_sorted.csv` (pool in AL index order), `constraints/*.npz` (ML/CL per run/epoch, `extract_log.json`), `final_map_per_dataset.json`, `A3_turtles.csv`, `A4_*.csv`, `A5_*.{csv,json}`, `A6_*.{csv,json}`, `A7_other_datasets.csv`, `A8_*.csv`, `a8_feats.npz`, `scripts/` (all scripts that produced the numbers above), `tar_idea1/` (extracted text logs of the archived runs).
