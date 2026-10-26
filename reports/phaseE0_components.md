# Phase E0 — offline kill tests for the method components (no training)

Branch `e0-components` (from `2afb936`). Heavy outputs: `/bhallukah/dd25007/phaseE0/` (`out/`, `logs/`, `rerank_s*.npy`). Code: `tools/partner_e0/`. **Offline results can only kill a component, never promote one.**

## Provenance

- **State.** D1 seed 0–3 epoch-50 states (`/bhallukah/dd25007/phaseD1/out/`): pool features `feat_s*.npy` (20,565 × 2,048, L2-normalised), final labels `P_s*.npy` (units: 2,809 / 2,904 / 2,889 / 2,904), and the C0 epoch-40 constraints (`/bhallukah/dd25007/phaseA/constraints/C0_s*_e40.npz`). Species of each image from `/bhallukah/dd25007/phaseA/pool_sorted.csv` (9 species: cat, chicken, chimpanzee, cow, dog, macaque, polar bear, sea star, sea turtle; a unit's species is its majority species). Needed merges per seed: 1,840 / 1,902 / 1,903 / 1,890.
- **DINOv2 pool cache** (D3): `/bhallukah/dd25007/phaseD3/dino_pool.npy`, sha256 `5775d02b0de7d6f6e27447f2f90fac8a0f7217147e36a5f44a6bfa5f2377396c` (identical to D1's `dino_feat.npy`).
- **As-implemented D3 rules** throughout: every unit generates its own 20 nearest same-dataset units (by memory-bank centroid for B and FUSE, by DINOv2 centroid for R_DINO's order within the same list), medoid inside the unit's majority dataset, transitive closure, the loop of `infra/merge_oracle.ask`. My loop (`tools/partner_e0/e0lib.py:DynLoop`) is a copy that lets the order of the not-yet-asked pairs be re-planned; **with a fixed order it reproduces `infra/merge_oracle.ask` answer for answer (B = centroid20, R_DINO = dino20, ORACLE = oracle20), checked at Q = 5,000 for all 4 seeds** (`same_as_ask` = True in `out/e0_s*.json`).
- **One new GPU step:** the memory-bank rerank (Jaccard) distance matrix of each state, for the min-linkage feature (`tools/partner_e0/rerank_gpu.py`, GPU 4, 3.9 minutes, 0.07 GPU-h of the 5 GPU-h cap). It was recomputed in a new process, and the GPU result is not bit-identical to the one behind D1's saved labels: re-running D1's label pipeline (`tools/partner_d1/common.final_labels`) on it gives the saved `P` for 99.96 / 99.63 / 99.93 / 99.94 % of the images (ARI 0.9998 / 0.9966 / 0.9994 / 0.9996; same number of units in all four seeds). This affects only the min-linkage feature (E0.2) and the E0.4 part (b) experiment; everything else uses the saved features, labels and constraints. Not measured: the size of the effect on the FUSE numbers of this small difference.
- Seeds are run separately; all numbers are mean ± sd (ddof = 1) over the 4 seeds unless stated.

## E0.1 candidate recall (fragments with a partner in their dataset; mean ± sd over seeds of the share with a true partner in the list)

| dataset | fragments (mean) | (a) mem-20 | (b) DINO-20 | (c) union | (d) mem-40 | (c) − (d) pp | union size per unit |
|---|---|---|---|---|---|---|---|
| ALL | 1881 | 79.4 ± 0.7 | 82.7 ± 0.7 | 90.7 ± 0.8 | 86.7 ± 0.3 | +4.0 | 33.6 |
| AmvrakikosTurtles | 5 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | +0.0 | 11.0 |
| CatIndividualImages | 644 | 75.8 ± 0.7 | 81.1 ± 0.6 | 89.4 ± 0.7 | 83.6 ± 1.1 | +5.8 | 35.6 |
| Chicks4FreeID | 66 | 96.3 ± 2.5 | 90.5 ± 3.7 | 97.4 ± 2.2 | 97.6 ± 2.2 | -0.2 | 30.5 |
| CowDataset | 41 | 96.7 ± 1.8 | 96.3 ± 1.5 | 98.2 ± 1.3 | 98.2 ± 1.3 | +0.0 | 29.1 |
| DogFaceNet | 465 | 66.1 ± 2.8 | 85.0 ± 3.2 | 88.4 ± 2.7 | 77.1 ± 1.4 | +11.3 | 35.1 |
| MPDD | 60 | 84.3 ± 4.1 | 91.5 ± 2.2 | 93.2 ± 2.0 | 91.0 ± 2.7 | +2.2 | 33.2 |
| MultiCamCows2024 | 190 | 95.3 ± 0.3 | 80.4 ± 2.6 | 97.3 ± 0.7 | 98.3 ± 0.4 | -1.1 | 32.9 |
| PolarBearVidID | 110 | 98.9 ± 0.8 | 99.6 ± 0.5 | 99.8 ± 0.4 | 100.0 ± 0.0 | -0.2 | 31.5 |
| PrimFace | 63 | 94.6 ± 2.7 | 97.8 ± 2.4 | 98.9 ± 1.4 | 98.1 ± 1.8 | +0.8 | 29.0 |
| ReunionTurtles | 18 | 84.4 ± 3.9 | 86.9 ± 6.8 | 89.5 ± 4.3 | 95.4 ± 3.3 | -5.9 | 26.1 |
| SeaStarReID2023 | 172 | 76.5 ± 2.3 | 58.5 ± 1.4 | 79.4 ± 2.6 | 86.9 ± 2.0 | -7.6 | 31.9 |
| SouthernProvinceTurtles | 40 | 93.7 ± 5.5 | 81.9 ± 7.8 | 95.0 ± 4.2 | 97.4 ± 3.6 | -2.3 | 28.5 |
| ZakynthosTurtles | 7 | 92.9 ± 14.3 | 92.9 ± 14.3 | 92.9 ± 14.3 | 92.9 ± 14.3 | +0.0 | 12.2 |

(Symmetric as-implemented candidate rule, a pair counts if either unit lists the other: ALL (a) 82.0 ± 0.7, (b) 85.7 ± 0.5, (c) 92.7 ± 0.4, (d) 88.4 ± 0.4.)

| candidate pairs (mean over seeds) | (a) mem-20 | (b) DINO-20 | (c) union | (d) mem-40 |
|---|---|---|---|---|
| pairs | 36178 | 41300 | 64456 | 69054 |

## E0.2 recovery (merges recovered / needed merges, pooled over the 13 datasets) and wasted share (answers 'different' / questions), mean ± sd over 4 seeds, %

| method | Q=1,250 | Q=2,500 | Q=3,750 | Q=5,000 | wasted @1,250 | @2,500 | @3,750 | @5,000 |
|---|---|---|---|---|---|---|---|---|
| B | 30.7 ± 0.7 | 38.8 ± 0.7 | 43.3 ± 0.8 | 46.5 ± 1.0 | 54.9 ± 1.4 | 71.4 ± 0.7 | 78.7 ± 0.6 | 82.9 ± 0.5 |
| R_DINO | 22.6 ± 0.7 | 37.6 ± 0.8 | 48.5 ± 0.7 | 55.5 ± 0.8 | 67.2 ± 0.9 | 72.5 ± 0.6 | 76.1 ± 0.5 | 79.5 ± 0.5 |
| FUSE | 22.6 ± 0.7 | 50.5 ± 0.9 | 59.2 ± 1.1 | 61.6 ± 0.4 | 67.2 ± 0.9 | 62.7 ± 0.7 | 70.8 ± 0.9 | 77.2 ± 0.4 |
| FUSE_U | 22.6 ± 0.7 | 51.7 ± 2.1 | 65.9 ± 0.6 | 69.0 ± 0.5 | 67.2 ± 0.9 | 61.8 ± 1.3 | 67.4 ± 0.7 | 74.4 ± 0.5 |
| ORACLE | 57.0 ± 1.0 | 65.0 ± 1.2 | 65.0 ± 1.2 | 65.0 ± 1.2 | 15.9 ± 1.1 | 51.8 ± 1.5 | 67.9 ± 1.0 | 75.9 ± 0.7 |

Per seed at Q=5,000 (recovery %): B 45.4, 46.0, 47.7, 47.0; R_DINO 54.8, 55.6, 55.2, 56.6; FUSE 61.4, 61.2, 61.6, 62.2; FUSE_U 68.3, 69.2, 69.3, 69.4; ORACLE 63.3, 65.4, 65.2, 66.3

### Per dataset, recovery % at Q=5,000 (mean over seeds; needed merges = mean per dataset)

| dataset | needed | B | R_DINO | FUSE | FUSE_U | ORACLE | FUSE_U − R_DINO pp |
|---|---|---|---|---|---|---|---|
| AmvrakikosTurtles | 5 | 45.8 | 95.0 | 95.0 | 95.0 | 95.0 | +0.0 |
| CatIndividualImages | 644 | 39.4 | 51.4 | 54.2 | 66.4 | 55.9 | +15.0 |
| Chicks4FreeID | 66 | 70.8 | 65.1 | 81.2 | 79.0 | 81.6 | +13.9 |
| CowDataset | 41 | 90.2 | 92.0 | 92.0 | 92.0 | 92.0 | +0.0 |
| DogFaceNet | 466 | 28.5 | 34.5 | 49.1 | 65.1 | 51.7 | +30.7 |
| MPDD | 61 | 49.0 | 42.3 | 64.9 | 67.5 | 66.9 | +25.2 |
| MultiCamCows2024 | 190 | 70.6 | 69.3 | 84.2 | 83.2 | 84.5 | +13.9 |
| PolarBearVidID | 110 | 85.1 | 88.9 | 93.5 | 93.7 | 93.5 | +4.8 |
| PrimFace | 63 | 64.9 | 84.7 | 82.8 | 80.8 | 84.7 | -3.9 |
| ReunionTurtles | 18 | 25.3 | 84.4 | 84.4 | 86.9 | 84.4 | +2.5 |
| SeaStarReID2023 | 172 | 41.7 | 65.1 | 43.4 | 36.8 | 65.6 | -28.3 |
| SouthernProvinceTurtles | 40 | 63.7 | 68.0 | 88.3 | 91.1 | 89.1 | +23.0 |
| ZakynthosTurtles | 7 | 33.8 | 86.6 | 86.6 | 86.6 | 86.6 | +0.0 |

### Per dataset, wasted share % at Q=5,000 (answers 'different' / questions asked in that dataset; mean over seeds)

| dataset | R_DINO | FUSE | FUSE_U | questions FUSE_U |
|---|---|---|---|---|
| AmvrakikosTurtles | 60.0 | 60.0 | 60.0 | 14 |
| CatIndividualImages | 81.9 | 79.9 | 78.0 | 1871 |
| Chicks4FreeID | 78.1 | 76.9 | 70.2 | 174 |
| CowDataset | 63.7 | 60.6 | 59.3 | 93 |
| DogFaceNet | 39.7 | 67.5 | 63.3 | 830 |
| MPDD | 13.7 | 70.4 | 63.3 | 111 |
| MultiCamCows2024 | 86.2 | 82.6 | 79.8 | 792 |
| PolarBearVidID | 39.9 | 38.4 | 38.4 | 164 |
| PrimFace | 81.4 | 70.6 | 67.5 | 156 |
| ReunionTurtles | 87.5 | 87.5 | 87.2 | 118 |
| SeaStarReID2023 | 88.6 | 85.8 | 85.2 | 427 |
| SouthernProvinceTurtles | 79.4 | 83.3 | 82.6 | 228 |
| ZakynthosTurtles | 71.8 | 71.8 | 71.8 | 22 |


### Reading of E0.1
- Over all fragments with a partner in their dataset (1,881 per seed), a true partner is in the memory-bank 20-list for 79.4 %, in the DINOv2 20-list for 82.7 %, in the union (mean 33.6 units per unit) for **90.7 %**, and in the memory-bank 40-list (the list-size control) for 86.7 %. The union beats the longer single list by +4.0 pp overall, but not everywhere: **CatIndividualImages** (644 fragments, 34 % of the total) 75.8 / 81.1 / **89.4** / 83.6 % (union +5.8 over the 40-list); **MultiCamCows2024** (190) 95.3 / 80.4 / **97.3** / 98.3 % (union −1.1 below the 40-list: the DINOv2 list is the weaker one there); DogFaceNet +11.3 for the union; SeaStarReID2023 −7.6 (86.9 % for the 40-list against 79.4 % for the union, the DINOv2 list reaches only 58.5 %), ReunionTurtles −5.9.
- The union has 64,456 candidate pairs on average against 36,178 for the memory-bank 20-list and 69,054 for the 40-list.


## E0.3 Decision (pre-registered rule, applied mechanically)

Rule: FUSE component ALIVE only if, at Q = 5,000, max(FUSE, FUSE_U) recovery ≥ R_DINO + 3.0 pp on the 4-seed mean **and** above R_DINO on every seed; otherwise KILLED.

| quantity | value |
|---|---|
| R_DINO recovery @5,000 (mean over seeds) | 55.5 % |
| FUSE (list a) | 61.6 %  (+6.0 pp; per seed +6.6, +5.6, +6.4, +5.6; above R_DINO on every seed: True) |
| FUSE_U (union c) | 69.0 %  (+13.5 pp; per seed +13.5, +13.6, +14.1, +12.8; above R_DINO on every seed: True) |
| max(FUSE, FUSE_U) | FUSE_U, +13.5 pp ≥ +3.0 pp |
| **verdict** | **FUSE component ALIVE** (earns an end-to-end run; FUSE alone also passes the rule: +6.0 pp, every seed) |

Descriptive (not part of the rule), recovery at Q = 5,000, R_DINO → FUSE → FUSE_U (ORACLE on list a): **CatIndividualImages** 51.4 → 54.2 → 66.4 % (ORACLE 55.9 %); **MultiCamCows2024** 69.3 → 84.2 → 83.2 % (ORACLE 84.5 %).

What the data say beyond the rule, and what they do not:
- **Where FUSE helps and hurts (per dataset, Q = 5,000, FUSE_U − R_DINO):** DogFaceNet +30.7 pp, MPDD +25.2, SouthernProvinceTurtles +23.0, Cat +15.0, Chicks4FreeID +13.9, MultiCamCows2024 +13.9, PolarBearVidID +4.8; **SeaStarReID2023 −28.3 pp (FUSE −21.7)** and PrimFace −3.9 (FUSE −1.9). So the pooled gain hides a clear loss on one dataset (172 needed merges per seed on average, 9 % of the total) where R_DINO order already recovered 65.1 %, the same as the list-(a) ORACLE (65.6 %). I did not investigate why; one candidate is that the SeaStar model is trained on 54 'same' / 317 'different' answers from the R_DINO prefix and the learned score then re-ranks away from the DINOv2 order that works there.
- **Ceiling.** The ground-truth-ordered ceiling on list (a) (the D3 / D1.6 ORACLE) is **65.0 %**; on the union list (c) it is **75.7 %** (`tools/partner_e0/oracle_union.py`, extra computation for interpretation: it reaches 56.9 / 75.7 / 75.7 / 75.7 % at Q = 1,250 / 2,500 / 3,750 / 5,000, wasted 71.9 % at 5,000). FUSE_U (69.0 %) is above the list-(a) ORACLE only because its candidate list is larger; it reaches 91 % of the union ceiling, FUSE 95 % of the list-(a) ceiling.
- **Wasted share at Q = 5,000** is high for every method (74–83 %): the extra recovery of FUSE_U costs fewer wasted answers than R_DINO (74.4 % vs 79.5 %) but the questions are still mostly 'different'.
- **Training data and leakage check.** FUSE's only supervision is the answers it received (first 1,250 answers in R_DINO order, then refits every 250). Tests on seed 0 (`out/e0_s0.json`, key `permtest`): (i) `Fuse.fit`, `Fuse.scores` and `build_features` have no ground-truth parameter (signatures `fit(ids, y)`, `scores(idx)`, `build_features(st, pairs, R_mem, R_dino, minlink)`); (ii) with the GT labels replaced by a random permutation (3 permutations) and the real run's answers fed in, **all 5,000 questions of FUSE are identical** (teacher-forced); (iii) with the permuted GT and free answers the number of 'same' answers falls from 1,113 to 8–14 and the question sequence is identical through the first changed answer (index 1) and diverges at index 6, as in D3.1 (the closure skips different pairs once an answer differs). Not run on seeds 1–3.
- **Why this cannot promote the component.** (a) One static epoch-50 state per seed, 5,000 questions asked in one go, with no retraining between question batches; in-run the questions come in cycles of 1,250 on shifting states, and the first 1,250 answers would be the ones the method got after the first merge cycle. (b) The fitted scorer is trained on answers from the top of the R_DINO order, a selected sample; the simulator's answers are noiseless. (c) The gain over the in-run D3 arms in mAP is not measured; the recovered merges are a proxy (D3: M_B recovered about 46 %, M_DINO about 55 % in this simulator and gained +1.9 / +2.5 pp mAP over C0).

### FUSE coefficients, seed 0 (standardised features; first fit after 1,250 answers and the last, after 4,750 answers)

Feature order: cos_mem, cos_dino, log_rank_mem, log_rank_dino, log_size_min, log_size_max, minlink_rerank. A species with fewer than 30 answers of either class uses the pooled model (with species indicators); the pooled coefficients are also listed.

```
FUSE fit after 1250 answers: 
   cat {"model": "species", "n_same": 143, "n_diff": 41, "coef": {"cos_mem": 0.248, "cos_dino": -0.153, "log_rank_mem": -0.269, "log_rank_dino": 0.365, "log_size_min": -0.682, "log_size_max": 0.054, "minlink_rerank": -0.08}, "intercept": 1.495}
   chicken {"model": "pooled", "n_same": 14, "n_diff": 3}
   chimpanzee {"model": "pooled", "n_same": 16, "n_diff": 5}
   cow {"model": "species", "n_same": 45, "n_diff": 238, "coef": {"cos_mem": 1.667, "cos_dino": 0.13, "log_rank_mem": -0.106, "log_rank_dino": -0.018, "log_size_min": -1.252, "log_size_max": -0.555, "minlink_rerank": -0.779}, "intercept": -3.133}
   dog {"model": "pooled", "n_same": 13, "n_diff": 0}
   macaque {"model": "species", "n_same": 40, "n_diff": 75, "coef": {"cos_mem": 0.856, "cos_dino": 1.241, "log_rank_mem": 0.504, "log_rank_dino": -0.547, "log_size_min": -1.104, "log_size_max": -0.819, "minlink_rerank": -0.871}, "intercept": -1.327}
   polar bear {"model": "pooled", "n_same": 47, "n_diff": 26}
   sea star {"model": "species", "n_same": 54, "n_diff": 317, "coef": {"cos_mem": 0.712, "cos_dino": 1.341, "log_rank_mem": -0.455, "log_rank_dino": -0.534, "log_size_min": -1.235, "log_size_max": -0.107, "minlink_rerank": -0.227}, "intercept": -3.159}
   sea turtle {"model": "species", "n_same": 37, "n_diff": 136, "coef": {"cos_mem": 1.146, "cos_dino": -0.472, "log_rank_mem": -0.218, "log_rank_dino": -0.235, "log_size_min": -0.97, "log_size_max": -0.486, "minlink_rerank": -0.042}, "intercept": -1.917}
   pooled {"cos_mem": 0.615, "cos_dino": 0.215, "log_rank_mem": -0.472, "log_rank_dino": -0.584, "log_size_min": -0.907, "log_size_max": -0.264, "minlink_rerank": -0.247, "sp=cat": 0.571, "sp=chicken": 0.235, "sp=chimpanzee": 0.464, "sp=cow": -0.072, "sp=dog": 0.544, "sp=macaque": -0.312, "sp=polar bear": 0.974, "sp=sea star": -1.197, "sp=sea turtle": -1.375}
FUSE fit after 4750 answers: 
   cat {"model": "species", "n_same": 311, "n_diff": 1117, "coef": {"cos_mem": 0.479, "cos_dino": 1.458, "log_rank_mem": -0.281, "log_rank_dino": -2.328, "log_size_min": -0.689, "log_size_max": -0.746, "minlink_rerank": -0.176}, "intercept": -3.015}
   chicken {"model": "species", "n_same": 48, "n_diff": 150, "coef": {"cos_mem": -0.056, "cos_dino": -0.162, "log_rank_mem": -1.133, "log_rank_dino": -1.21, "log_size_min": -0.613, "log_size_max": -0.445, "minlink_rerank": -0.576}, "intercept": -1.934}
   chimpanzee {"model": "pooled", "n_same": 17, "n_diff": 11}
   cow {"model": "species", "n_same": 188, "n_diff": 808, "coef": {"cos_mem": 1.483, "cos_dino": -0.2, "log_rank_mem": -0.139, "log_rank_dino": -0.324, "log_size_min": -0.737, "log_size_max": -0.257, "minlink_rerank": -0.351}, "intercept": -2.047}
   dog {"model": "species", "n_same": 250, "n_diff": 615, "coef": {"cos_mem": 0.286, "cos_dino": 0.903, "log_rank_mem": -0.426, "log_rank_dino": -1.182, "log_size_min": -0.781, "log_size_max": -0.468, "minlink_rerank": 0.196}, "intercept": -1.429}
   macaque {"model": "species", "n_same": 41, "n_diff": 90, "coef": {"cos_mem": 0.862, "cos_dino": 1.242, "log_rank_mem": 0.272, "log_rank_dino": -0.758, "log_size_min": -1.153, "log_size_max": -0.932, "minlink_rerank": -0.746}, "intercept": -1.622}
   polar bear {"model": "species", "n_same": 96, "n_diff": 65, "coef": {"cos_mem": -0.336, "cos_dino": 0.211, "log_rank_mem": -0.292, "log_rank_dino": -0.6, "log_size_min": -0.183, "log_size_max": -0.561, "minlink_rerank": -0.998}, "intercept": 0.526}
   sea star {"model": "species", "n_same": 89, "n_diff": 523, "coef": {"cos_mem": 1.05, "cos_dino": 0.339, "log_rank_mem": -0.479, "log_rank_dino": -0.237, "log_size_min": -1.098, "log_size_max": 0.232, "minlink_rerank": 0.322}, "intercept": -2.371}
   sea turtle {"model": "species", "n_same": 61, "n_diff": 270, "coef": {"cos_mem": 0.979, "cos_dino": 0.031, "log_rank_mem": -0.357, "log_rank_dino": -0.173, "log_size_min": -0.328, "log_size_max": -0.291, "minlink_rerank": -0.127}, "intercept": -2.029}
   pooled {"cos_mem": 0.7, "cos_dino": 0.715, "log_rank_mem": -0.323, "log_rank_dino": -0.967, "log_size_min": -0.76, "log_size_max": -0.459, "minlink_rerank": -0.075, "sp=cat": -0.273, "sp=chicken": -0.079, "sp=chimpanzee": 0.484, "sp=cow": 0.489, "sp=dog": -0.431, "sp=macaque": -0.381, "sp=polar bear": 1.185, "sp=sea star": -1.037, "sp=sea turtle": -0.963}
FUSE_U fit after 1250 answers: 
   cat {"model": "species", "n_same": 143, "n_diff": 41, "coef": {"cos_mem": 0.248, "cos_dino": -0.153, "log_rank_mem": -0.269, "log_rank_dino": 0.365, "log_size_min": -0.682, "log_size_max": 0.054, "minlink_rerank": -0.08}, "intercept": 1.495}
   chicken {"model": "pooled", "n_same": 14, "n_diff": 3}
   chimpanzee {"model": "pooled", "n_same": 16, "n_diff": 5}
   cow {"model": "species", "n_same": 45, "n_diff": 238, "coef": {"cos_mem": 1.667, "cos_dino": 0.13, "log_rank_mem": -0.106, "log_rank_dino": -0.018, "log_size_min": -1.252, "log_size_max": -0.555, "minlink_rerank": -0.779}, "intercept": -3.133}
   dog {"model": "pooled", "n_same": 13, "n_diff": 0}
   macaque {"model": "species", "n_same": 40, "n_diff": 75, "coef": {"cos_mem": 0.856, "cos_dino": 1.241, "log_rank_mem": 0.504, "log_rank_dino": -0.547, "log_size_min": -1.104, "log_size_max": -0.819, "minlink_rerank": -0.871}, "intercept": -1.327}
   polar bear {"model": "pooled", "n_same": 47, "n_diff": 26}
   sea star {"model": "species", "n_same": 54, "n_diff": 317, "coef": {"cos_mem": 0.712, "cos_dino": 1.341, "log_rank_mem": -0.455, "log_rank_dino": -0.534, "log_size_min": -1.235, "log_size_max": -0.107, "minlink_rerank": -0.227}, "intercept": -3.159}
   sea turtle {"model": "species", "n_same": 37, "n_diff": 136, "coef": {"cos_mem": 1.146, "cos_dino": -0.472, "log_rank_mem": -0.218, "log_rank_dino": -0.235, "log_size_min": -0.97, "log_size_max": -0.486, "minlink_rerank": -0.042}, "intercept": -1.917}
   pooled {"cos_mem": 0.615, "cos_dino": 0.215, "log_rank_mem": -0.472, "log_rank_dino": -0.584, "log_size_min": -0.907, "log_size_max": -0.264, "minlink_rerank": -0.247, "sp=cat": 0.571, "sp=chicken": 0.235, "sp=chimpanzee": 0.464, "sp=cow": -0.072, "sp=dog": 0.544, "sp=macaque": -0.312, "sp=polar bear": 0.974, "sp=sea star": -1.197, "sp=sea turtle": -1.375}
FUSE_U fit after 4750 answers: 
   cat {"model": "species", "n_same": 391, "n_diff": 1306, "coef": {"cos_mem": 0.632, "cos_dino": 1.211, "log_rank_mem": -0.327, "log_rank_dino": -2.7, "log_size_min": -0.637, "log_size_max": -0.838, "minlink_rerank": -0.185}, "intercept": -2.712}
   chicken {"model": "species", "n_same": 47, "n_diff": 83, "coef": {"cos_mem": 0.093, "cos_dino": -0.134, "log_rank_mem": -1.192, "log_rank_dino": -1.107, "log_size_min": -0.643, "log_size_max": -0.418, "minlink_rerank": -0.444}, "intercept": -0.884}
   chimpanzee {"model": "pooled", "n_same": 17, "n_diff": 5}
   cow {"model": "species", "n_same": 187, "n_diff": 714, "coef": {"cos_mem": 1.454, "cos_dino": -0.188, "log_rank_mem": -0.137, "log_rank_dino": -0.362, "log_size_min": -0.716, "log_size_max": -0.318, "minlink_rerank": -0.374}, "intercept": -1.838}
   dog {"model": "species", "n_same": 335, "n_diff": 654, "coef": {"cos_mem": -0.008, "cos_dino": 0.918, "log_rank_mem": -0.558, "log_rank_dino": -1.129, "log_size_min": -0.621, "log_size_max": -0.591, "minlink_rerank": -0.023}, "intercept": -0.965}
   macaque {"model": "species", "n_same": 42, "n_diff": 96, "coef": {"cos_mem": 0.912, "cos_dino": 1.181, "log_rank_mem": 0.188, "log_rank_dino": -0.646, "log_size_min": -1.28, "log_size_max": -0.73, "minlink_rerank": -0.627}, "intercept": -1.619}
   polar bear {"model": "species", "n_same": 97, "n_diff": 78, "coef": {"cos_mem": -0.163, "cos_dino": 0.121, "log_rank_mem": -0.652, "log_rank_dino": -0.409, "log_size_min": -0.264, "log_size_max": -0.294, "minlink_rerank": -0.722}, "intercept": 0.335}
   sea star {"model": "species", "n_same": 56, "n_diff": 329, "coef": {"cos_mem": 0.989, "cos_dino": 1.157, "log_rank_mem": -0.407, "log_rank_dino": -0.637, "log_size_min": -1.229, "log_size_max": -0.076, "minlink_rerank": -0.174}, "intercept": -3.141}
   sea turtle {"model": "species", "n_same": 62, "n_diff": 251, "coef": {"cos_mem": 0.919, "cos_dino": -0.006, "log_rank_mem": -0.341, "log_rank_dino": -0.202, "log_size_min": -0.319, "log_size_max": -0.305, "minlink_rerank": -0.128}, "intercept": -1.853}
   pooled {"cos_mem": 0.755, "cos_dino": 0.58, "log_rank_mem": -0.134, "log_rank_dino": -1.215, "log_size_min": -0.695, "log_size_max": -0.545, "minlink_rerank": -0.209, "sp=cat": -0.099, "sp=chicken": -0.003, "sp=chimpanzee": 0.449, "sp=cow": 0.686, "sp=dog": -0.24, "sp=macaque": -0.349, "sp=polar bear": 1.079, "sp=sea star": -1.397, "sp=sea turtle": -1.031}
```

Notes: at the first fit four of nine species (chicken, chimpanzee, dog, polar bear) use the pooled model; at 4,750 answers only chimpanzee (17 'same' / 5 'different' in FUSE_U, 17 / 11 in FUSE), which never gets more than 28 answers. The sign of the DINOv2 coefficients varies by species (negative for cat at the first fit, positive after 4,750 answers; ≈ 0 or negative for cow, sea turtle and chicken), and log-size is negative everywhere (larger units merge less often). With 4 seeds and one fit trajectory shown, I did not test the stability of the individual coefficients.

## E0.4 Facts for the routing design (CPU, existing D3/D4 logs, no new runs)

### E0.4.1 budget headroom

Per seed: cap (= the C0 total), final consumed_total, unused (cap − final). `planned` = the ConSam budget of the cycle after the cap rule (`sampler_budget` of `[human-pair-cap]`), `ConSam` = pairs ConSam produced, `unused` = planned − ConSam.

| arm | seed | cap | final consumed | unused total | unused % of cap |
|---|---|---|---|---|---|
| C0 | 0 | 67358 | 67358 | 0 | 0.0 |
| C0 | 1 | 68413 | 68413 | 0 | 0.0 |
| C0 | 2 | 66129 | 66129 | 0 | 0.0 |
| C0 | 3 | 67358 | 67358 | 0 | 0.0 |
| C_cut | 0 | 67358 | 62101 | 5257 | 7.8 |
| C_cut | 1 | 68413 | 62646 | 5767 | 8.4 |
| C_cut | 2 | 66129 | 62082 | 4047 | 6.1 |
| C_cut | 3 | 67358 | 63002 | 4356 | 6.5 |
| M_B | 0 | 67358 | 63800 | 3558 | 5.3 |
| M_B | 1 | 68413 | 64609 | 3804 | 5.6 |
| M_B | 2 | 66129 | 65330 | 799 | 1.2 |
| M_B | 3 | 67358 | 65687 | 1671 | 2.5 |
| M_DINO | 0 | 67358 | 64155 | 3203 | 4.8 |
| M_DINO | 1 | 68413 | 64315 | 4098 | 6.0 |
| M_DINO | 2 | 66129 | 65333 | 796 | 1.2 |
| M_DINO | 3 | 67358 | 63811 | 3547 | 5.3 |

Mean over seeds per cycle (planned budget → ConSam pairs → unused vs planned):

| arm | cycle 0 (ep 0) | cycle 1 (ep 10) | cycle 2 (ep 20) | cycle 3 (ep 30) | cycle 4 (ep 40) |
|---|---|---|---|---|---|
| C_cut | 42289 → 37282 → 5007 | 30032 → 10457 → 19575 | 19575 → 7694 → 11882 | 11882 → 4302 → 7580 | 7580 → 2723 → 4857 |
| M_B | 42289 → 37282 → 5007 | 25032 → 10457 → 14575 | 14575 → 6816 → 7759 | 7759 → 3384 → 4374 | 4374 → 1916 → 2458 |
| M_DINO | 42289 → 37282 → 5007 | 25032 → 10457 → 14575 | 14575 → 6614 → 7961 | 7961 → 3106 → 4855 | 4855 → 1944 → 2911 |

Per seed, unused vs planned per cycle (M_B / M_DINO): 
- M_B s0: ep0: 5007, ep10: 15196, ep20: 8581, ep30: 5278, ep40: 3558; cap − final = 3558
- M_B s1: ep0: 5007, ep10: 15917, ep20: 9747, ep30: 5901, ep40: 3804; cap − final = 3804
- M_B s2: ep0: 5007, ep10: 12940, ep20: 5938, ep30: 2828, ep40: 799; cap − final = 799
- M_B s3: ep0: 5007, ep10: 14248, ep20: 6770, ep30: 3491, ep40: 1671; cap − final = 1671
- M_DINO s0: ep0: 5007, ep10: 15196, ep20: 8104, ep30: 5051, ep40: 3203; cap − final = 3203
- M_DINO s1: ep0: 5007, ep10: 15917, ep20: 9580, ep30: 6219, ep40: 4098; cap − final = 4098
- M_DINO s2: ep0: 5007, ep10: 12940, ep20: 5583, ep30: 2675, ep40: 796; cap − final = 796
- M_DINO s3: ep0: 5007, ep10: 14248, ep20: 8576, ep30: 5476, ep40: 3547; cap − final = 3547

### E0.4.2 same-rate of the merge questions

Per cycle (all 1,250 questions of the cycle), % same, per arm and seed (from the `[merge-queries]` lines):

| arm | seed | ep 10 | ep 20 | ep 30 | ep 40 |
|---|---|---|---|---|---|
| M_B | 0 | 46.9 | 66.0 | 48.5 | 31.0 |
| M_B | 1 | 36.2 | 62.6 | 52.4 | 34.9 |
| M_B | 2 | 45.0 | 68.6 | 48.2 | 34.1 |
| M_B | 3 | 48.0 | 68.5 | 48.9 | 30.6 |
| M_DINO | 0 | 66.9 | 43.1 | 32.0 | 25.1 |
| M_DINO | 1 | 67.3 | 49.5 | 35.0 | 25.5 |
| M_DINO | 2 | 69.6 | 48.6 | 34.9 | 28.9 |
| M_DINO | 3 | 69.0 | 46.2 | 36.0 | 35.0 |

Simulated, in batches of 250 questions on the D1 epoch-50 states (PROXY; as-implemented orders; mean over seeds, % same):

| order | 1–250 | 251–500 | 501–750 | 751–1000 | 1001–1250 | 1251–1500 | 1501–1750 | 1751–2000 | 2001–2250 | 2251–2500 | 2501–2750 | 2751–3000 | 3001–3250 | 3251–3500 | 3501–3750 | 3751–4000 | 4001–4250 | 4251–4500 | 4501–4750 | 4751–5000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B | 85 | 58 | 40 | 24 | 18 | 16 | 13 | 12 | 12 | 8 | 8 | 7 | 6 | 7 | 6 | 5 | 5 | 4 | 4 | 5 |
| R_DINO | 55 | 32 | 28 | 25 | 24 | 24 | 23 | 22 | 23 | 20 | 19 | 17 | 16 | 15 | 16 | 11 | 13 | 11 | 10 | 7 |
| ORACLE | 90 | 91 | 86 | 78 | 76 | 61 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### E0.4.3 ConSam's own answers per cycle

% of ConSam's pairs answered 'same' (ML), mean ± sd over 4 seeds, and the mean number of pairs:

| arm | cycle 0 (ep 0) | cycle 1 (ep 10) | cycle 2 (ep 20) | cycle 3 (ep 30) | cycle 4 (ep 40) |
|---|---|---|---|---|---|
| C0 | 32.1 ± 0.0 (n≈42282) | 28.0 ± 2.6 (n≈10440) | 36.2 ± 2.7 (n≈7765) | 44.3 ± 3.8 (n≈4296) | 43.2 ± 0.5 (n≈2532) |
| C_cut | 32.4 ± 0.0 (n≈37282) | 29.4 ± 1.2 (n≈10457) | 36.3 ± 2.1 (n≈7694) | 43.5 ± 1.8 (n≈4302) | 40.5 ± 5.4 (n≈2723) |
| M_B | 32.4 ± 0.0 (n≈37282) | 29.4 ± 1.2 (n≈10457) | 37.3 ± 1.9 (n≈6816) | 38.6 ± 1.1 (n≈3384) | 37.7 ± 2.4 (n≈1916) |
| M_DINO | 32.4 ± 0.0 (n≈37282) | 29.4 ± 1.2 (n≈10457) | 33.2 ± 2.5 (n≈6614) | 38.9 ± 1.8 (n≈3106) | 39.5 ± 4.2 (n≈1944) |

Redundant ConSam pairs: share of the cycle's ConSam pairs already implied by the answers of EARLIER cycles (ML: endpoints already in one ML component; CL: the two components already separated by an earlier CL), mean ± sd %, pooled ML+CL:

| arm | cycle 1 (ep 10) | cycle 2 (ep 20) | cycle 3 (ep 30) | cycle 4 (ep 40) |
|---|---|---|---|---|
| C0 | 0.39 ± 0.11 | 1.29 ± 0.08 | 2.26 ± 0.30 | 3.23 ± 0.34 |
| C_cut | 0.41 ± 0.04 | 1.36 ± 0.15 | 2.50 ± 0.42 | 3.13 ± 0.42 |
| M_B | 0.41 ± 0.04 | 1.61 ± 0.23 | 3.30 ± 0.31 | 5.24 ± 0.29 |
| M_DINO | 0.41 ± 0.04 | 2.26 ± 0.10 | 4.24 ± 0.18 | 4.78 ± 0.37 |

Same, ML pairs only (implied same / ML pairs of the cycle), mean %:

| arm | ep 10 | ep 20 | ep 30 | ep 40 |
|---|---|---|---|---|
| C0 | 0.62 | 1.56 | 1.54 | 1.88 |
| C_cut | 0.78 | 1.73 | 1.83 | 1.35 |
| M_B | 0.78 | 2.17 | 2.92 | 4.13 |
| M_DINO | 0.78 | 2.87 | 3.37 | 2.99 |

Proxy: share of the cycle's ConSam pairs whose endpoints carried the same pseudo-label in the labels saved 10 epochs EARLIER (epochs 20–40 only; the labels at the cycle itself, before the answers, were not saved), ML / CL, mean %:

| arm | ep 20 ML | ep 20 CL | ep 30 ML | ep 30 CL | ep 40 ML | ep 40 CL |
|---|---|---|---|---|---|---|
| C0 | 31.7 | 2.7 | 34.1 | 3.8 | 46.9 | 5.2 |
| C_cut | 30.5 | 2.7 | 35.7 | 4.3 | 48.2 | 4.7 |
| M_B | 32.7 | 3.0 | 41.3 | 3.5 | 63.3 | 4.5 |
| M_DINO | 35.3 | 2.4 | 44.3 | 4.3 | 57.4 | 6.3 |

### E0.4.4 effective merges per question

Merge questions in M_B / M_DINO: units before → after the merge step (after the CL repair), per question asked and per 'same' answer; mean ± sd over seeds:

| arm | cycle | asked | same | units removed | per question | per 'same' answer |
|---|---|---|---|---|---|---|
| M_B | ep 10 | 1250 | 550 | 315 ± 54 | 0.252 ± 0.043 | 0.572 ± 0.068 |
| M_B | ep 20 | 1250 | 830 | 583 ± 38 | 0.466 ± 0.031 | 0.702 ± 0.023 |
| M_B | ep 30 | 1250 | 619 | 411 ± 34 | 0.329 ± 0.027 | 0.664 ± 0.048 |
| M_B | ep 40 | 1250 | 408 | 270 ± 34 | 0.216 ± 0.027 | 0.660 ± 0.041 |
| M_DINO | ep 10 | 1250 | 852 | 660 ± 25 | 0.528 ± 0.020 | 0.775 ± 0.026 |
| M_DINO | ep 20 | 1250 | 586 | 454 ± 43 | 0.363 ± 0.035 | 0.774 ± 0.030 |
| M_DINO | ep 30 | 1250 | 431 | 315 ± 14 | 0.252 ± 0.011 | 0.732 ± 0.021 |
| M_DINO | ep 40 | 1250 | 358 | 271 ± 67 | 0.217 ± 0.054 | 0.749 ± 0.067 |

ConSam's questions (C0 constraints cut at the cycle boundaries, applied at the D1 epoch-50 state with the same pre-constraint clustering; units after NP3 / CL repair without vs with the cycle's answers; mean ± sd over seeds):

| cycle | questions | ML | net units removed | per question | units merged (joined) | per question | units split | per question |
|---|---|---|---|---|---|---|---|---|
| 0 (ep 0) | 42282 | 13593 | -288 ± 25 | -0.007 ± 0.001 | 388 ± 15 | 0.009 ± 0.000 | 676 ± 26 | 0.016 ± 0.001 |
| 1 (ep 10) | 10440 | 2918 | 2 ± 42 | 0.000 ± 0.004 | 384 ± 37 | 0.037 ± 0.004 | 381 ± 17 | 0.037 ± 0.003 |
| 2 (ep 20) | 7765 | 2808 | -11 ± 16 | -0.001 ± 0.002 | 318 ± 9 | 0.041 ± 0.004 | 329 ± 19 | 0.043 ± 0.003 |
| 3 (ep 30) | 4296 | 1907 | 6 ± 30 | 0.001 ± 0.007 | 288 ± 19 | 0.067 ± 0.006 | 282 ± 18 | 0.066 ± 0.004 |
| 4 (ep 40) | 2532 | 1093 | -47 ± 18 | -0.019 ± 0.007 | 248 ± 12 | 0.098 ± 0.004 | 296 ± 26 | 0.117 ± 0.009 |

units with no constraints at all: [2553, 2520, 2534, 2547]

M_B / M_DINO logs, approximate (units at epoch e−1 [clusters + un-clustered] minus the units right after ConSam's answers [`units_before` of the merge step]; includes one epoch of feature drift), mean over seeds:

| arm | cycle | ConSam pairs | ML | approx. units removed | per ConSam pair |
|---|---|---|---|---|---|
| M_B | ep 10 | 10457 | 3078 | -220 ± 167 | -0.021 |
| M_B | ep 20 | 6816 | 2538 | 281 ± 127 | 0.042 |
| M_B | ep 30 | 3384 | 1308 | 128 ± 91 | 0.038 |
| M_B | ep 40 | 1916 | 723 | -44 ± 60 | -0.021 |
| M_DINO | ep 10 | 10457 | 3078 | -220 ± 167 | -0.021 |
| M_DINO | ep 20 | 6614 | 2192 | 116 ± 90 | 0.018 |
| M_DINO | ep 30 | 3106 | 1210 | -4 ± 67 | -0.002 |
| M_DINO | ep 40 | 1944 | 768 | -95 ± 84 | -0.049 |


### Reading of E0.4 (descriptive)
1. **Headroom.** M_B and M_DINO leave 0.8–4.1 k pairs unused in total (1.2–6.0 % of the cap; seeds 2 almost none), C_cut 4.0–5.8 k. Per cycle the cap-limited ConSam budget is far above what ConSam produces (cycle 1: planned 25,032, produced 10,457, i.e. 14.6 k unused; cycle 4: 4.4–4.9 k planned, 1.9 k produced): the limit is what ConSam can select, not the cap.
2. **Same-rate.** Per cycle the share of 'same' among the 1,250 merge questions is M_B 44 / 66 / 50 / 33 % and M_DINO 68 / 47 / 35 / 29 % over the four cycles. **The within-cycle decay in batches of 250 cannot be read from the logs:** the merge answers are stored as an ML tail and a CL tail, their interleaving (the question order) is not logged, and the pre-merge state was not saved. The simulator proxy (D1 epoch-50 states, as-implemented orders) shows, in batches of 250: B 85 → 58 → 40 → 24 → 18 % over the first 1,250 (and 4–5 % by 5,000), R_DINO 55 → 32 → 28 → 25 → 24 % (and 7 % by 5,000), ORACLE 90 → 76 % until its identity-sharing candidates run out after about 1,500 questions (then 0 %). So in the proxy the rate does decay within a cycle's 1,250 questions for B and R_DINO.
3. **ConSam's answers.** The 'same' share of ConSam's pairs is 28–44 % and rises with the cycle (C0 32 / 28 / 36 / 44 / 43 %), with no clear difference between arms apart from slightly lower later cycles in the merge arms. Pairs implied by answers of earlier cycles are rare: 0.4 % in cycle 1 to 3.1–5.2 % in cycle 4 (ML pairs 0.6–4.1 %). The proxy with labels saved 10 epochs earlier shows that a large and growing share of ConSam's ML pairs already sat inside one unit: 32–35 % at epoch 20, 34–44 % at epoch 30, **47–48 % (C0, C_cut), 57 % (M_DINO) and 63 % (M_B)** at epoch 40, against 2–6 % of CL pairs. This is only a proxy (the labels are 10 epochs old; units merge and split in between); the exact 'unit before the answer' labels were not saved.
4. **Effective merges.** One merge question removes 0.22–0.53 units net after the CL repair (0.57–0.78 per 'same' answer), highest in the first cycle of M_DINO (0.53) and the second of M_B (0.47). ConSam's questions, measured offline on C0 prefixes at the epoch-50 state, join 0.04–0.10 units per question in cycles 1–4 and split about as many (0.04–0.12), so the **net change is about 0 units per question** (cycle 4: −0.02, i.e. 47 more units); the in-log proxy for M_B / M_DINO is within ± 0.05 per pair and noisy (it includes a one-epoch feature drift). These two measurements have different bases (in-run net per cycle vs offline gross and net at one fixed state) and should not be divided into each other.

## Decision table

| item | rule | result | status |
|---|---|---|---|
| FUSE component (E0.3) | max(FUSE, FUSE_U) ≥ R_DINO + 3.0 pp at Q = 5,000 (4-seed mean) and above R_DINO on every seed | FUSE_U +13.5 pp, FUSE +6.0 pp, 4/4 seeds above for both | **ALIVE** (offline: earns an end-to-end run, nothing more) |
| union candidates (E0.1, descriptive) | – | union recall 90.7 % vs 79.4 % / 82.7 % single lists and 86.7 % for the 40-list; worse than the 40-list on MultiCamCows2024, SeaStarReID2023 and ReunionTurtles | list-size control passed on Cat (+5.8) and DogFaceNet (+11.3) |
| caution | – | FUSE loses on SeaStarReID2023 (−21.7 / −28.3 pp) and PrimFace (−1.9 / −3.9 pp) against R_DINO order | open |
| routing facts (E0.4) | – | tables above; within-cycle decay and exact pre-answer redundancy not available from the logs | design inputs only |

## Not measured, and why

- FUSE / FUSE_U **in a run** (retraining between cycles, 1,250 questions per cycle, noisy features at the cycle epochs) and their mAP effect: out of scope for E0 (no training); the offline numbers are recovered merges on one fixed state.
- The within-cycle same-rate **of the actual in-run merge answers** in batches of 250: the question order is not in any log (ML and CL tails are stored separately), the pre-merge labels and memory bank were not saved (no `--save-state` in D3/D4). The simulator proxy is given instead.
- ConSam pairs "already in one unit **before the answer**" with the exact pre-answer pseudo-labels: not saved; given instead (i) the exact count of pairs implied by earlier cycles' answers and (ii) a proxy with labels from 10 epochs earlier (cycles 2–4 only).
- The effective merges of **ConSam's questions inside M_B**: needs the pre-NP3 labels of each cycle; measured instead on C0's constraints at the D1 epoch-50 state, and approximately from the logs.
- FUSE's per-species coefficients on seeds 1–3, the stability of the coefficients, and the permuted-GT test on seeds 1–3.
- The effect on FUSE of the rerank matrix being recomputed on another card (ARI 0.9966–0.9998 against D1's saved labels).
- Statistical tests: none were specified for E0; all comparisons are mean ± sd over 4 seeds.
- Any ranker beyond centroid cosine and DINOv2-large CLS cosine, a candidate list other than 20/40 nearest, and species-specific list sizes.
- GPU use: 0.07 GPU-h of the 5 GPU-h cap (rerank matrices for the 4 states); everything else is CPU.
