# Duplicate-file check: byte-identical images in the 13-dataset combined subset, and C0 seed 0's constraints

Read-only, CPU only; no run was started. Branch `e3-scorer-fix` (HEAD `66a5998`, unchanged by the analysis); code `tools/dup_check/`, data under `/bhallukah/dd25007/dupcheck/` (`splits.json`, `sha256.json`, `dup_check.json`).

## Summary

- **471 of the 36,821 image files are byte-for-byte copies of another file** (36,350 distinct sha256 values). They form **469 groups** (467 of size 2, 2 of size 3; 940 files). **Only two datasets have any: CatIndividualImages 466 groups (934 files) and PrimFace 3 groups (6 files).** The other 11 datasets have none.
- **399 of the 469 groups (85 %) carry more than one identity**: the same file is filed under two or three different identities. All 399 are in CatIndividualImages (466 groups there, so 86 % of Cat's groups). PrimFace's 3 groups are the same identity twice inside one split.
- **234 groups cross splits** (221 of them with more than one identity, 13 with a single identity, i.e. plain leakage of one identity): pool–gallery 67, pool–query 141, gallery–query 26 (no group has files in all three splits; a group is counted once per split pair it spans). The other 235 groups lie within one split.
- **C0 seed 0's final constraints (resume_epoch40, 22,524 ML + 44,834 CL) touch these files 654 + 729 times**: 654 ML pairs (2.9 % of ML; 623 without the self-pairs) and 729 CL pairs (1.6 % of CL) have an endpoint that is a pool file with an identical twin somewhere in pool, gallery or query. 6 ML pairs and 21 CL pairs connect two files that are identical to each other; all 6 ML are GT-same and all 21 CL are GT-different (an identical image shown to the oracle as two different individuals).

## Method

- **Splits** exactly as training builds them: `train_al.get_data("wildlife", dataroot, subset="combined", split_seed=0)` run on CPU (the representative-gallery selection is loaded from `.cache/gallery`, 8,630 images, so no model pass): **pool = `dataset.train`** (20,565 images; identical in content and order to `tools/fragment_sim/data/pool.npz` and to `sorted(dataset.train)`, which is the index space of the constraint pairs), **gallery** = `dataset.gallery` (8,630), **query** = `dataset.query` (7,626). Total 36,821 files, 36,821 distinct paths (no path appears in two splits).
- **Hash**: sha256 of the raw bytes of every file (`hash_all.py`). **Identity** of a file = its `identity` string in the split metadata (e.g. `CatIndividualImages_258`), which is the same label space in all three splits. **Dataset** = the folder under `images/`.
- **Groups**: files with equal sha256, group size ≥ 2. "More than one identity" = the group's files carry ≥ 2 distinct identity strings (including across splits). "Crosses a split pair" = the group has files in both splits of that pair.
- **Pairs**: `ml_pairs` / `cl_pairs` of `/bhallukah/dd25007/archive/idea-1/runs/C0_consam_det/logs/resume_epoch40.pth` (epoch 40, the final constraint sets, the same arrays as D1/E0 used), indices into the pool. "Touches" = at least one endpoint is a pool file belonging to a group of ≥ 2 identical files. Per-dataset rows use the first endpoint's dataset.

## Groups per dataset

| dataset | files pool / gallery / query | groups (≥ 2 identical files) | files in groups | largest group | groups with > 1 identity | pool–gallery | pool–query | gallery–query | in one split only |
|---|---|---|---|---|---|---|---|---|---|
| AmvrakikosTurtles | 21 / 120 / 59 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| CatIndividualImages | 8364 / 2035 / 2622 | 466 | 934 | 3 | 399 | 67 | 141 | 26 | 232 |
| Chicks4FreeID | 726 / 190 / 230 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| CowDataset | 979 / 40 / 466 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| DogFaceNet | 2295 / 4139 / 1929 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| MPDD | 683 / 642 / 332 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| MultiCamCows2024 | 3858 / 376 / 878 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| PolarBearVidID | 1064 / 50 / 277 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| PrimFace | 797 / 224 / 261 | 3 | 6 | 2 | 0 | 0 | 0 | 0 | 3 |
| ReunionTurtles | 51 / 186 / 99 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| SeaStarReID2023 | 1492 / 370 / 325 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| SouthernProvinceTurtles | 214 / 165 / 102 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| ZakynthosTurtles | 21 / 93 / 46 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| ALL | 20565 / 8630 / 7626 | 469 | 940 | 3 | 399 | 67 | 141 | 26 | 235 |

Group size: 466 + 3 groups, of which 3-file groups exist only in Cat. Of the 469 groups, 235 lie inside one split (178 with more than one identity, 57 with a single identity) and 234 cross splits (221 / 13).

Pattern in Cat (examples, 6 of 399 multi-identity groups; full list in `dup_check.json`): `0325_014` / `0326_016` / `0327_012` (identities 325, 326, 327, all in the pool, one file); `0258_070` (pool, id 258) = `0259_070` (query, id 259); `0235_002` (pool) = `0234_002` (query). The file names inside the identity folders are the same number in the neighbouring identity folders, which points to whole sub-folders copied into the next identity (an unverified guess; I did not inspect the dataset's origin).

## C0 seed 0 constraints touching duplicated files

| dataset | ML pairs | of which self-pairs (a = b) | ML touching a duplicated file | … in a multi-identity group | … in a cross-split group | CL pairs | CL touching a duplicated file | … in a multi-identity group | … in a cross-split group | ML between two identical files | CL between two identical files |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CatIndividualImages | 7953 | 220 | 649 | 442 | 240 | 6986 | 724 | 648 | 322 | 4 | 21 |
| PrimFace | 942 | 60 | 5 | 0 | 0 | 2504 | 5 | 0 | 0 | 2 | 0 |
| ALL | 22524 | 806 | 654 | 442 | 240 | 44834 | 729 | 648 | 322 | 6 | 21 |

Datasets not listed have 0 in every column. In Cat, 649 of 7953 ML pairs (8.2 %) and 724 of 6986 CL pairs (10.4 %) touch a duplicated file; 442 ML and 648 CL touch a file whose group has several identities. Pairs touching a cross-split group: 240 ML, 322 CL.

## Reading (descriptive)

- The duplicates are a Cat property: **596 pool images (2.9 % of the 20,565) are in a duplicated group, 592 of them in Cat** (7.1 % of Cat's 8,364 pool images) and 4 in PrimFace. For 389 of the 596 pool files the twin is also in the pool; for 207 it lies only in gallery or query. D1.5-style analyses of Cat (fragments, partner rank, R_LF) therefore contain pairs whose two images are the same file; LF0 found 6 such pairs with ≥ 2,000 inliers at the top of R_LF on seed 0 (not cross-checked against this list pair by pair).
- A pool file in a multi-identity group has, by construction of the GT, a twin that the labels call a different individual. If both twins are in the pool, any ranker that finds them ("same image") is scored as wrong by the oracle, and the oracle's CL answer on such a pair is a legitimate answer on the labels but not on the pixels. If the twin is in gallery or query, the file's label conflicts with an evaluation image of another identity (221 groups): evaluation then rewards an embedding that separates identical images.
- 13 groups put the same file with the same identity in two splits (pool–gallery or pool–query), i.e. an exact train/test leak; the number is small.

## Not measured, and why

- **Where the twin is, per constraint pair**: the 389 / 207 split of pool files by twin location is given above, but for the ML/CL pairs I counted only "touches a duplicated file" and "between two identical files", not whether the twin of the touched endpoint is in the pool or outside it.
- **Near-duplicates** (re-encoded, resized or cropped copies): not looked for; only byte-identical files.
- **Effect on any result**: mAP, merge recovery, the oracle or FUSE numbers were not recomputed without the duplicated files; nothing here says how much they matter.
- **Why the duplicates exist** (dataset construction vs. a preprocessing step of this pipeline): not investigated; I did not open the raw dataset or its documentation.
- **Other seeds and splits**: only C0 seed 0's constraints and split-seed 0 were examined. The pool and the gallery do not depend on the training seed, so the group table holds for every seed that uses split-seed 0 and this gallery cache; constraints of seeds 1–3 and of the merge arms were not counted.
- **ML self-pairs** (a = b, 806 of 22,524): counted as touching when the file is duplicated (31 of the 654); I did not investigate why ConSam's ML set contains them.
