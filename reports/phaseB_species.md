# Phase B: read-only checks for a species-adaptive AAS

No training, no GPU. Nothing in the repo was edited except this new file. Heavy outputs and scripts: `/bhallukah/dd25007/phaseB/` (`b1.py`, `b2b3.py`, `b2b3_an.py`, `b4.py`, `make_report.py`, CSVs). Phase A facts (pool, species, C0 tables, constraint sets): [phaseA_facts.md](phaseA_facts.md), data in `/bhallukah/dd25007/phaseA/`.

- **git HEAD `ee820fa3b1816bff9a26edcf749cb611c446f810`**, branch `e1-oracle-merge`. `git status`: ` M .gitignore` (adds `cleanup/`, not by me) and untracked `reports/` (Phase A file and this one).
- Inputs: pool = `sorted(dataset.train)`, 20,565 images, 13 datasets, 9 species (PrimFace = macaque 667 + chimpanzee 130 pool images). Epoch-0 state of C0 seed 0 = `HITL-ReID-idea2-outputs/b0_det_A/state/` (`epoch0_rerank.npy`, `epoch0_dbscan_raw.npy`, `cycle1_pairs.npy`), as in Phase A.

## B1. Headroom per dataset

**Per-dataset skyline numbers exist.** Each skyline run of `outputs_final/table1/resnet50_skyline_*/s{0..3}/pretrained_models/combined/r50/skyline/evaluation_metrics_0.json` holds the 13 per-dataset mAPs (same dataset order as the logs). The table uses the headline row of the README, **skyline 50 ep, zerobased** (`main.py --skyline`), mean of the 4 gallery splits (`--sample_seed 0..3`). USL = `outputs_final/al/USL/s1..s4/.../evaluation_metrics_52.json` (SpCL baseline, no sampler, best-model evaluation), mean of 4 training seeds. C0 = Phase A A4b (4 training seeds, gallery split 0). All values mAP in %.

| dataset | species | USL (4 seeds) | C0 (4 seeds) | skyline 50 ep (4 splits) | skyline − C0 | C0 − USL | share of USL→skyline gap closed by C0 | skyline s0 (same gallery as C0) | skyline s0 − C0 s0 | skyline 30 ep − C0 |
|---|---|---|---|---|---|---|---|---|---|---|
| AmvrakikosTurtles | sea turtle | 18.10 | 20.93 ± 1.93 | 36.90 | +15.97 | +2.83 | 15% | 37.85 | +15.73 | +10.76 |
| CatIndividualImages | cat | 62.10 | 67.85 ± 0.49 | 74.22 | +6.37 | +5.75 | 47% | 73.89 | +5.77 | +5.43 |
| Chicks4FreeID | chicken | 52.96 | 72.14 ± 1.29 | 86.37 | +14.23 | +19.18 | 57% | 87.71 | +14.86 | +11.43 |
| CowDataset | cow | 73.36 | 82.33 ± 1.33 | 92.04 | +9.71 | +8.97 | 48% | 91.25 | +10.36 | +8.30 |
| DogFaceNet | dog | 31.39 | 40.67 ± 0.68 | 60.63 | +19.96 | +9.28 | 32% | 60.56 | +19.59 | +19.91 |
| MPDD | dog | 76.46 | 82.65 ± 0.69 | 88.59 | +5.94 | +6.19 | 51% | 89.22 | +7.20 | +5.65 |
| MultiCamCows2024 | cow | 34.49 | 59.94 ± 2.20 | 79.23 | +19.30 | +25.45 | 57% | 80.75 | +20.91 | +14.24 |
| PolarBearVidID | polar bear | 56.16 | 60.38 ± 1.02 | 74.69 | +14.31 | +4.23 | 23% | 72.13 | +12.69 | +8.97 |
| PrimFace | macaque+chimpanzee | 35.05 | 50.99 ± 0.92 | 63.36 | +12.37 | +15.94 | 56% | 62.88 | +12.58 | +8.88 |
| ReunionTurtles | sea turtle | 20.40 | 28.46 ± 0.76 | 37.14 | +8.67 | +8.06 | 48% | 36.72 | +8.95 | +7.19 |
| SeaStarReID2023 | sea star | 44.81 | 78.94 ± 1.97 | 91.67 | +12.73 | +34.13 | 73% | 92.05 | +12.24 | +10.95 |
| SouthernProvinceTurtles | sea turtle | 44.83 | 55.34 ± 1.54 | 64.70 | +9.36 | +10.51 | 53% | 66.41 | +11.16 | +4.71 |
| ZakynthosTurtles | sea turtle | 20.71 | 29.91 ± 1.48 | 42.58 | +12.68 | +9.19 | 42% | 41.91 | +10.63 | +8.96 |
| MACRO |  | 43.91 | 56.19 | 68.62 | +12.43 | +12.28 | 50% | 68.72 | +12.51 | +9.64 |

Macro (row MACRO): USL 43.91, C0 56.19, skyline 68.62, skyline − C0 = +12.43, C0 − USL = +12.28, C0 closes 50% of the USL-to-skyline gap. The largest headroom (skyline − C0) is in DogFaceNet (+19.96), MultiCamCows2024 (+19.30), Amvrakikos (+15.97), PolarBearVidID (+14.31), Chicks4FreeID (+14.23); the smallest in MPDD (+5.94), CatIndividualImages (+6.37), ReunionTurtles (+8.67). Per-dataset 4-split sd of the skyline is 0.4-2.6 points and C0 seed sd 0.5-2.2 (A4b).

Caveats specific to B1:
- The skyline is **not the same pipeline as C0**: it runs through `main.py` / `dataset/wildlife.py` (224x224, `RandomRotation(180)`, h- and v-flip; `dataset/wildlife.py:38-47`) and not through `train_al.py` (256x128, flip only). The README calls the skyline path makeshift and indicative only (per-epoch re-clustering disabled, label mode, epoch budget: 30 ep gives 65.84 macro, 50 ep 68.62; the paper's own skyline is 64.29). Whether its training set is the pool only or pool plus gallery images was not checked.
- The skyline gallery splits 0-3 use the same split logic and gallery cache key as C0 (`dataset_split_seed = sample_seed`), so skyline s0 is on C0's gallery; I did not re-derive the gallery from the main.py class (it needs a GPU MegaDescriptor pass), so "same gallery" is by code reading.
- USL is from the old non-deterministic AAS reproduction (`outputs_final`, `--seed 1..4`, old code), not from this repo's deterministic code; there is no deterministic USL run under `AAS-ideas`. The C0 − USL column therefore mixes a code and protocol difference with the effect of AL.
- The MACRO row averages the 13 dataset means; sds are not meaningful for it and are omitted.

## B2. Per-species clustering setting (oracle eps)

Method: for each species, DBSCAN(`eps`, `min_samples=4`, `metric="precomputed"`) on the sub-matrix of `epoch0_rerank.npy` (the global Jaccard matrix of Phase A, restricted to that species' pool images; float64), `eps` in {0.40, 0.45, ..., 0.80}. ARI vs GT identity with DBSCAN noise points as singletons (as in A5 "raw"). **Raw DBSCAN only: no R_indep/R_comp reliability filter, no constraints**, i.e. the `dbscan_raw` stage, not the labels that train the model. ARI at the global default 0.6 computed per species is identical to the A5 "raw" ARI (the global DBSCAN restricted to the species) to 3 decimals for all 9 species (column `A5 raw`), so species do not interact in the clustering at eps 0.6 (cross-species clusters: 2).

| species | n | 0.40 | 0.45 | 0.50 | 0.55 | 0.60 | 0.65 | 0.70 | 0.75 | 0.80 | A5 raw | best eps | ARI best | ARI best − ARI@0.6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cat | 8364 | 0.642 | 0.655 | 0.671 | 0.677 | 0.656 | 0.527 | 0.168 | 0.047 | 0.005 | 0.656 | 0.55 | 0.677 | +0.021 |
| chicken | 726 | 0.406 | 0.422 | 0.411 | 0.223 | 0.074 | 0.020 | 0.020 | 0.007 | 0.007 | 0.074 | 0.45 | 0.422 | +0.348 |
| chimpanzee | 130 | 0.185 | 0.117 | 0.112 | 0.028 | 0.036 | -0.005 | -0.000 | -0.000 | -0.000 | 0.036 | 0.40* | 0.185 | +0.149 |
| cow | 4837 | 0.221 | 0.297 | 0.322 | 0.382 | 0.406 | 0.149 | 0.046 | 0.023 | 0.019 | 0.406 | 0.60 | 0.406 | +0.000 |
| dog | 2978 | 0.395 | 0.359 | 0.305 | 0.191 | 0.052 | 0.006 | 0.004 | 0.003 | 0.000 | 0.052 | 0.40* | 0.395 | +0.344 |
| macaque | 667 | 0.307 | 0.283 | 0.248 | 0.187 | 0.132 | 0.052 | 0.045 | 0.000 | 0.000 | 0.132 | 0.40* | 0.307 | +0.174 |
| polar bear | 1064 | 0.150 | 0.192 | 0.231 | 0.288 | 0.291 | 0.066 | 0.001 | 0.000 | 0.000 | 0.291 | 0.60 | 0.291 | +0.000 |
| sea star | 1492 | 0.110 | 0.127 | 0.114 | 0.105 | 0.039 | 0.031 | 0.029 | 0.024 | 0.023 | 0.039 | 0.45 | 0.127 | +0.088 |
| sea turtle | 307 | 0.120 | 0.107 | 0.078 | 0.081 | 0.070 | 0.056 | 0.054 | 0.054 | 0.054 | 0.070 | 0.40* | 0.120 | +0.050 |

`*` = best eps is the lower edge of the grid (0.40): for chimpanzee, dog, macaque and sea turtle (and for 6 of 13 datasets: DogFaceNet, MPDD, PrimFace, SouthernProvince, plus Reunion and Zakynthos where every eps gives ARI of about 0) the optimum may lie below the swept range; I did not extend the grid.

Macro ARI over the 9 species (unweighted): eps 0.40: 0.282, eps 0.45: 0.284, eps 0.50: 0.277, eps 0.55: 0.240, eps 0.60: 0.195, eps 0.65: 0.100, eps 0.70: 0.041, eps 0.75: 0.017, eps 0.80: 0.012. At the global 0.6: 0.195; best single constant eps (0.45): 0.284; **per-species oracle-best eps: 0.326** (an optimistic number, the maximum is taken on the same ARI it is scored on).

Reading: the best eps differs by species: 0.55 (cat), 0.60 (cow, polar bear) versus 0.40-0.45 (chicken, dog, macaque, chimpanzee, sea star, sea turtle). At 0.6, ARI is below 0.08 for chicken, dog, chimpanzee, sea star and sea turtle, and at eps >= 0.75 it is at most 0.054 for every species (clusters merge into 1-3 groups). For the four turtle sets, DBSCAN with `min_samples=4` cannot recover identities at any eps (per-dataset ARI 0.00-0.18; Amvrakikos, Reunion and Zakynthos have 3 pool images per identity, fewer than `min_samples`; per-dataset grid in `B2_ari_dataset.csv`). ARI is a raw-clustering score; its effect on final mAP is not measured here (Phase A A6 gives the only link, rho 0.46-0.81 at the run level).

## B3. Choosing eps from the answers alone

Method: only the pairs of **cycle 0** of C0 seed 0 (`b0_det_A/state/cycle1_pairs.npy`, 42,282 pairs; ML = answer "same", CL = "different", verified oracle-correct in Phase A) with **both endpoints in the species** and not a self-pair (i,i). For each eps of B2, the species' clustering satisfies an ML pair if both images share a cluster (noise = own singleton, so a noise endpoint violates ML) and a CL pair if they are in different clusters. **Pick = eps with the most satisfied constraints (ML + CL count)**; ties go to the eps closest to 0.6, then the smaller. Ground truth enters only through these answers. A second rule, **balanced** (mean of ML-satisfied fraction and CL-satisfied fraction), is shown because the count is dominated by the larger class (88% of dog answers are CL).

| species | cycle-0 ML / CL answers | oracle eps | ARI oracle | eps (count) | ARI (count) | eps (balanced) | ARI (balanced) | ARI @0.6 |
|---|---|---|---|---|---|---|---|---|
| cat | 5919 / 2396 | 0.55 | 0.677 | 0.50 | 0.671 | 0.40 | 0.642 | 0.656 |
| chicken | 467 / 3286 | 0.45 | 0.422 | 0.40 | 0.406 | 0.50 | 0.411 | 0.074 |
| chimpanzee | 65 / 274 | 0.40 | 0.185 | 0.40 | 0.185 | 0.40 | 0.185 | 0.036 |
| cow | 4149 / 2374 | 0.60 | 0.406 | 0.55 | 0.382 | 0.45 | 0.297 | 0.406 |
| dog | 739 / 9103 | 0.40 | 0.395 | 0.40 | 0.395 | 0.50 | 0.305 | 0.052 |
| macaque | 353 / 1794 | 0.40 | 0.307 | 0.40 | 0.307 | 0.45 | 0.283 | 0.132 |
| polar bear | 1145 / 1357 | 0.60 | 0.291 | 0.45 | 0.192 | 0.45 | 0.192 | 0.291 |
| sea star | 513 / 7058 | 0.45 | 0.127 | 0.40 | 0.110 | 0.55 | 0.105 | 0.039 |
| sea turtle | 97 / 1023 | 0.40 | 0.120 | 0.40 | 0.120 | 0.45 | 0.107 | 0.070 |
| macro (9) |  |  | 0.326 |  | 0.308 |  | 0.281 | 0.195 |

Result: the count rule recovers 0.308 macro ARI against 0.326 for the oracle and 0.195 at 0.6 (it closes 86% of the oracle gain); it picks the oracle eps for 4 of 9 species and misses most on polar bear (picks 0.45, ARI 0.192 vs 0.291 at 0.6), cow (0.55 vs 0.60, -0.024) and sea star (0.40 vs 0.45, -0.017). The balanced rule is worse (macro 0.281). **A single constant eps = 0.45 for all species gives 0.284, i.e. the answer-based per-species pick beats the best constant by only 0.023 macro ARI (oracle: 0.041), which is the part attributable to species adaptivity as opposed to simply lowering eps.**

Satisfied fraction of the cycle-0 answers (ML + CL) by eps, as used for the count rule:

| group | 0.40 | 0.45 | 0.50 | 0.55 | 0.60 | 0.65 | 0.70 | 0.75 | 0.80 |
|---|---|---|---|---|---|---|---|---|---|
| cat | 0.796 | 0.803 | 0.806 | 0.788 | 0.75 | 0.754 | 0.744 | 0.737 | 0.721 |
| chicken | 0.861 | 0.844 | 0.822 | 0.562 | 0.129 | 0.128 | 0.128 | 0.127 | 0.124 |
| chimpanzee | 0.625 | 0.44 | 0.44 | 0.183 | 0.183 | 0.189 | 0.192 | 0.192 | 0.192 |
| cow | 0.642 | 0.721 | 0.727 | 0.769 | 0.699 | 0.685 | 0.67 | 0.65 | 0.639 |
| dog | 0.911 | 0.888 | 0.848 | 0.71 | 0.096 | 0.094 | 0.088 | 0.081 | 0.075 |
| macaque | 0.832 | 0.765 | 0.656 | 0.328 | 0.166 | 0.164 | 0.164 | 0.163 | 0.164 |
| polar bear | 0.624 | 0.637 | 0.617 | 0.598 | 0.46 | 0.464 | 0.463 | 0.458 | 0.458 |
| sea star | 0.894 | 0.877 | 0.818 | 0.736 | 0.073 | 0.072 | 0.069 | 0.069 | 0.068 |
| sea turtle | 0.639 | 0.554 | 0.367 | 0.204 | 0.088 | 0.088 | 0.087 | 0.087 | 0.087 |

Balanced score (mean of ML and CL satisfied fractions):

| group | 0.40 | 0.45 | 0.50 | 0.55 | 0.60 | 0.65 | 0.70 | 0.75 | 0.80 |
|---|---|---|---|---|---|---|---|---|---|
| cat | 0.81 | 0.8 | 0.773 | 0.712 | 0.611 | 0.603 | 0.574 | 0.556 | 0.517 |
| chicken | 0.688 | 0.731 | 0.764 | 0.695 | 0.486 | 0.493 | 0.498 | 0.499 | 0.5 |
| chimpanzee | 0.622 | 0.518 | 0.518 | 0.471 | 0.471 | 0.492 | 0.5 | 0.5 | 0.5 |
| cow | 0.713 | 0.766 | 0.752 | 0.756 | 0.619 | 0.586 | 0.555 | 0.522 | 0.504 |
| dog | 0.644 | 0.659 | 0.686 | 0.655 | 0.366 | 0.438 | 0.471 | 0.488 | 0.496 |
| macaque | 0.678 | 0.697 | 0.683 | 0.553 | 0.485 | 0.495 | 0.497 | 0.497 | 0.5 |
| polar bear | 0.595 | 0.613 | 0.605 | 0.601 | 0.494 | 0.502 | 0.504 | 0.501 | 0.501 |
| sea star | 0.533 | 0.546 | 0.56 | 0.567 | 0.421 | 0.458 | 0.485 | 0.5 | 0.5 |
| sea turtle | 0.541 | 0.541 | 0.523 | 0.522 | 0.496 | 0.496 | 0.5 | 0.5 | 0.5 |

Dataset-level version of B2/B3 (13 rows, same method): macro ARI at 0.6 0.177, best constant eps 0.45 0.250, count rule 0.279, oracle 0.292; tables in `B3_dataset.csv`, `B2_ari_dataset.csv`.

## B4. Pair-space limits per dataset

Possible pairs = n(n-1)/2 over the dataset's pool images (a pair of images of different datasets is not counted here; its answer is always CL). Asked = within-dataset entries of C0's cumulative ML+CL lists over all 5 cycles (cycle 0 from `b0_det_A`, cycles 1-4 as set differences, Phase A A4c), mean over seeds 0-3; self-pairs (i,i) are excluded. `same-id pairs` = GT-positive pairs in the pool, so `ML asked / same-id` is the fraction of the positive pair space that was answered; likewise CL.

| dataset | species | images | identities | possible pairs | same-id pairs | asked (mean ± sd) | ML / CL asked | asked / possible | ML asked / same-id | CL asked / diff-id | asked per image |
|---|---|---|---|---|---|---|---|---|---|---|---|
| AmvrakikosTurtles | sea turtle | 21 | 7 | 210 | 21 | 77 ± 13 | 11 / 66 | 36.548% | 52.4% | 34.788% | 3.65 |
| CatIndividualImages | cat | 8364 | 482 | 34,974,066 | 129,373 | 14,176 ± 327 | 7,792 / 6,384 | 0.041% | 6.0% | 0.018% | 1.69 |
| Chicks4FreeID | chicken | 726 | 47 | 263,175 | 6,793 | 4,547 ± 56 | 874 / 3,674 | 1.728% | 12.9% | 1.433% | 6.26 |
| CowDataset | cow | 979 | 12 | 478,731 | 45,961 | 2,233 ± 156 | 1,405 / 828 | 0.466% | 3.1% | 0.191% | 2.28 |
| DogFaceNet | dog | 2295 | 506 | 2,632,365 | 7,521 | 13,712 ± 278 | 1,591 / 12,121 | 0.521% | 21.2% | 0.462% | 5.97 |
| MPDD | dog | 683 | 142 | 232,903 | 1,963 | 2,509 ± 33 | 454 / 2,055 | 1.077% | 23.2% | 0.890% | 3.67 |
| MultiCamCows2024 | cow | 3858 | 83 | 7,440,153 | 180,161 | 9,513 ± 546 | 4,915 / 4,598 | 0.128% | 2.7% | 0.063% | 2.47 |
| PolarBearVidID | polar bear | 1064 | 12 | 565,516 | 46,813 | 3,281 ± 124 | 1,555 / 1,726 | 0.580% | 3.3% | 0.333% | 3.08 |
| PrimFace | chimpanzee/macaque | 797 | 49 | 317,206 | 10,335 | 3,364 ± 143 | 886 / 2,478 | 1.060% | 8.6% | 0.807% | 4.22 |
| ReunionTurtles | sea turtle | 51 | 17 | 1,275 | 51 | 198 ± 7 | 20 / 178 | 15.529% | 38.7% | 14.563% | 3.88 |
| SeaStarReID2023 | sea star | 1492 | 91 | 1,112,286 | 12,374 | 10,104 ± 159 | 1,828 / 8,276 | 0.908% | 14.8% | 0.752% | 6.77 |
| SouthernProvinceTurtles | sea turtle | 214 | 33 | 22,791 | 1,205 | 1,012 ± 65 | 186 / 825 | 4.439% | 15.5% | 3.823% | 4.73 |
| ZakynthosTurtles | sea turtle | 21 | 7 | 210 | 21 | 59 ± 13 | 8 / 51 | 27.976% | 38.1% | 26.852% | 2.80 |

Totals: all pool pairs 211,449,330; within-dataset possible 48,040,887 (22.7% of all pairs); C0 asks 64,784 within-dataset pairs, 1,736 cross-dataset pairs (all CL) and 795 self-pairs per run on average, 67,314.5 in total (CLAUDE.md figure).

Reading: the pair space is very large for cat (35.0M pairs, 0.04% asked), DogFaceNet (2.6M, 0.5%) and MultiCamCows (7.4M, 0.13%); it is small for the turtle sets: Amvrakikos and Zakynthos have 210 possible pairs each and C0 asks 77 and 59 (37% and 28%; 52% and 38% of their same-id pairs), Reunion 1,275 possible and 198 asked (15.5%), SouthernProvince 22,791 and 1,012 (4.4%). Pairs asked per image lie between 2.3 and 6.8 for every dataset except cat (1.7), while the number of possible partners per image ranges from 10 (Zakynthos) to about 4,200 (cat).

## Not measured, and why

- **B1, like-for-like skyline.** The skyline comes from a different training script and augmentation (see caveats); a skyline under `train_al.py` (`--full-supervision`) does not exist in `AAS-ideas`, and running one is training, which Phase B excludes. The per-dataset skyline numbers of the 30-epoch and offset variants exist in the same JSON files and were only summarised (`skyline 30 ep − C0` column).
- **B1, deterministic USL.** No USL run exists under the deterministic protocol; the USL column is from the old reproduction (see caveat).
- **B2, optimum below eps 0.40.** The best eps is at the grid edge for 4 species (6 datasets, 2 of them uninformative); extending the grid below 0.40 is cheap but outside the specified range.
- **B2/B3, effect on mAP.** ARI of the raw DBSCAN is not training labels (reliability filter and constraints follow in `train_al.py`) and not mAP. Whether a per-species eps would change final mAP needs a training run.
- **B3, selection bias of the answers.** The cycle-0 pairs were chosen by ConSam from disagreements between its DBSCAN (eps 0.6) and FINCH views, so they are not a random sample of pairs; this favours or penalises particular eps values in a way I did not quantify. Only C0 seed 0's cycle 0 was used (one draw, no seed spread). The oracle-best ARI is an upper bound taken on the same scores. The answer-based eps never saw pairs outside cycle 0, so it is available at epoch 0 at the cost of the cycle-0 budget (42,282 pairs), which is spent anyway.
- **B3, species with almost no answers.** Chimpanzee has 65 ML and 274 CL answers; the three small turtle datasets 0-7 ML answers (Zakynthos: 0; SouthernProvince has 88), so their count-based picks rest on very few constraints (dataset-level table). The species-level sea turtle pool pools the four turtle sets.
- **B4, answered pairs vs human pairs.** "Asked" counts entries of the cumulative ML/CL lists (the same count as CLAUDE.md's 67,314.5); I did not check whether some entries are implied by transitivity rather than directly asked.
