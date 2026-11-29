# Phase E2 — diagnosing the E1 result from the logs and saved states (CPU only)

Branch `e2-diagnose` (from `d7cfff7`). Code: `tools/partner_e2/`. Outputs: `/bhallukah/dd25007/phaseE2/{out,cache,rerank,logs}/` (every table below has its source JSON/TXT in `out/`). No GPU was used (`CUDA_VISIBLE_DEVICES` empty, single-threaded BLAS), no GPU lock was taken, and nothing of Phase LF0 was touched.
Ground truth is used throughout as a measuring stick, not in any method. Nothing was re-run in the training loop; every number is a recomputation from the E1 logs and states.

## Provenance

| item | where |
|---|---|
| per-question logs (cycle, batch, unit ids, medoid images, dataset, species, scorer, P(same), answer) | `/bhallukah/dd25007/phaseE1/runs/{M_FU,M_FR}/s{0..3}/logs/merge_fuse/questions_epoch{10,20,30,40}.jsonl` |
| accumulated feature rows of every answered pair (7 features, species, answer, cycle) | `…/merge_fuse/hist_epoch{E}.npz` |
| refit log (every refit: answers, per-species model, coefficients), end-of-cycle fitted models | `/bhallukah/dd25007/phaseE1/state/<arm>_s<seed>/epoch{E}/{fits.json, models.pkl}` |
| pre-merge state: labels the merge step received (after the cycle's ConSam re-clustering), memory bank (float16) | same directory, `labels_pre_merge.npy`, `memory_bank_f16.npy` |
| ML / CL lists after the cycle's merge answers, labels after the merge step | `resume_epoch{E}.pth` of each run (extracted once to `phaseE2/cache/`) |
| DINOv2 pool cache, species cache | `/bhallukah/dd25007/phaseD3/dino_pool.npy` (sha `5775d02b…`), `/bhallukah/dd25007/phaseE1/pool_species.npy` |
| M_DINO (D3), M_B (D3), C0 | `/bhallukah/dd25007/phaseD3/runs/{M_DINO,M_B}`, `phaseA/final_map_per_dataset.json` |

Two limits of the saved material, both used below:
- `models.pkl` holds the **end-of-cycle** fit, not the models that scored the questions (a refit happens every 250 answers). The models of the questions are therefore **replayed**: refit on the stored history rows the run had at that boundary (E2.1 shows the replay is exact).
- **The run's rerank matrix is not saved** (computed on a GPU), so `minlink_rerank` of pairs that were *not* asked cannot be read. Where it is needed (E2.2 parts 2 and 5) it comes from a **CPU recomputation** of the k-reciprocal Jaccard distance from the float16 bank (`rerank_cpu.py`, k1 = 30, k2 = 6), an approximation: against the run's own stored `minlink_rerank` of the asked pairs of the six states used, mean abs diff 2·10⁻⁶ to 2·10⁻⁴, max 0.135, correlation 0.9999 or more on the two states where it was computed. The memory bank is float16, so recomputed cosines differ from the in-run float32 ones by up to 2.6·10⁻⁵ (E2.1).

## Summary

- **E2.1: no bug found.** All 32 merge cycles (38,326 questions) pass: answers equal ground truth, the logged order equals the ML/CL tails, and the replayed scorer reproduces the logged P(same) of all 28,139 scored questions to 1.1·10⁻¹⁶. **The E1 verdicts stand.**
- **E2.2: all six M_FR cliffs are mis-ranking, none is exhaustion** (416–3,009 merges were still obtainable at the start of each cliff batch). In all six the scorer in use was a species model **in its first refit** (minority class 30–38, the threshold is 30), which gave P(same) ≈ 1.000 to a 250-pair block of one dataset that was answered "different" throughout; the pooled model of the same refit would have put 81–96 % "same" into the top 250 in five of the six states. Across all 356 species-windows of the 8 runs, 11 of 35 first-species-model windows are cliffs against 5 of 224 later species-model windows and 0 of 97 pooled-model windows.
- **E2.3: M_FU shows the same collapse and recovers from it.** In cycle 2 the first batch of M_FU has same-rate 0.22 / 0.10 / 0.004 (seeds 0–2); the next batches have 0.77–0.94. The questions M_FR's rule would not have asked in cycle 2 were 82 % "same" (2,654 of 3,250); in cycle 4 they were 22 % "same" (390 of 1,750).
- **E2.4: from cycle 2 on the fused arms ask 3–4 % of their questions on SeaStar (M_DINO: 21–40 %).** They are 98–100 % "same" at cycle 2 but few (30–59 per seed), and recover 9–25 % of SeaStar's needed merges per cycle (M_FU). On the next-250 windows the fitted model's AUC on SeaStar is 0.53 / 0.64 (M_FU / M_FR), below the memory-bank cosine alone (0.70 / 0.80); only 6–7 windows (biased sample, see below).
- **E2.5: the unused pairs are all left in the last cycle.** M_FR leaves exactly its unasked cycle-4 merge allowance (2,317–6,185 pairs); M_FU and M_DINO leave ConSam's cycle-4 shortfall (460–4,656 / 796–4,098).
- **E2.6 (post hoc, not pre-registered): M_FU vs M_B +1.24 pp macro (exact p = 0.0286), +1.61 pp micro (p = 0.0286).**

## E2.1 Bug check

Run for all 8 runs × 4 cycles = 32 cycles (`e2_1.py`, `e2_1_table.py`; summary `out/e2_1_summary.txt`). The saved `models.pkl` is the end-of-cycle fit, so the literal "reload the saved model and rescore the asked questions" cannot reproduce the logged P(same) (the questions were scored by the refits at the 250-answer boundaries); I replayed those refits from the stored history instead (check C) and recomputed the features from the saved pre-merge state separately (check D).

| check | result over 32 cycles |
|---|---|
| A. logged answers vs ground truth (`gt[img_a] == gt[img_b]`) | **0 mismatches** of 38,326; also 0 against the history `y`; all questions in the candidate pool |
| B. logged order = order of the ML/CL tails | for all 32 cycles the "same" pairs, in order, are exactly the tail of `ml_pairs` and the "different" pairs the tail of `cl_pairs` of `resume_epoch{E}.pth`; `len(ml)+len(cl)` = the record's `consumed_total`; asked / same counts = the record's |
| C. replay of the scorer from the stored history (114 refits) | refit coefficients equal `fits.json` (max diff 0); **logged P(same) of 28,139 scored questions: max abs diff 1.1·10⁻¹⁶, 0 differ by more than 10⁻⁶**; the `scorer` field equals the replayed model's kind for every question (0 mismatches); the first scored question is where the replay says (every cycle); within a refit's batch the P(same) of the asked pairs is non-increasing (0 violations); the end-of-cycle fit refitted from the history equals `models.pkl` (max abs diff 0.0) |
| D. features recomputed from the saved state (6 of 7 features; units, medoids, candidate pool, ranks) | units: equal to the logged `units_before` in 32 of 32; asked pairs absent from the recomputed pool: 0; dataset and species of the asked units: 0 mismatches. **Not exact, as expected from the float16 bank:** `cos_mem` max abs diff 2.6·10⁻⁵ (30,992 rows differ by more than 10⁻⁶), `cos_dino`, `log_rank_dino`, `log_size_min/max`: 0 differences; `log_rank_mem` differs in 50 rows (a near-tie in the neighbour order; max 0.693 = ln 2, e.g. rank 1 vs 2); candidate pool size differs from the log by 1–2 pairs in 12 of 32 cycles. P(same) from the replayed models on the recomputed features (minlink from the stored rows): max abs diff 0.016, mean 4.5·10⁻⁶, 8,074 values above 10⁻⁶, 21 above 10⁻³ |
| D′. medoid images | 4,772 of 76,652 asked medoid images differ from the medoid recomputed from the float16 bank; **4,762 of them are in size-2 units** (an exact tie of the two members' distance to the centroid, 48 % of the 9,981 asked size-2 medoids) and 10 in larger units (`out/e2_1b_medoid.txt`); the logged image is what the run asked and what the answers used |
| E. the first 1,250 answers of a run are in R_DINO order | the R_DINO-phase questions (10,187) are a subsequence of the R_DINO order recomputed from the saved state: 0 missing, 0 order violations |

**Verdict: no mismatch. The E1 verdicts do not need a rerun.** What this does not cover: `minlink_rerank` (no rerank matrix) is taken from the stored rows in C and D; the float32 bank and the in-run closure state are not saved, so D tests the pipeline up to float16 rounding and not bit for bit.

## E2.2 The yield cliffs in M_FR

**Cliff** = an M_FR batch with same-rate < 0.10 (250 questions; the partial last batch counts, seed 0 cycle 1 has 119 questions). There are six: s0 cycle 1 (partial, 0.050), s0 cycle 2 (0.000), s0 cycle 4 (0.040), s1 cycle 1 (0.096), s2 cycle 2 (0.008), s3 cycle 2 (0.000).

**Classification rule, written before the numbers were looked at** (`e2_2.py`): at the start of the batch, count the merges still obtainable from the pool = the units still askable (not yet in one component, not blocked by a CL answer, medoid images not already connected), grouped by the pairs whose medoid images share a ground-truth identity (a question there would be answered "same"). **EXHAUSTION** if that number is < 25 (25 = 10 % of a batch: even asking every remaining "same" pair in that batch could not reach the 0.10 line); **MIS-RANKING** if ≥ 25. The unit-level count (pairs whose two units share any identity) is a robustness check.

### Classification table

| run | cycle | batch | same-rate (n) | datasets of the 250 questions | species | scorer | mean logged P(same) | merges still obtainable at the batch start: medoid / unit level | previous batch: same-rate, mean P, merges obtainable (medoid) | class |
|---|---|---|---|---|---|---|---|---|---|---|
| M_FR s0 | 1 (ep 10) | 5 (partial) | 0.050 (119) | SouthernProvinceTurtles 119 | sea turtle 119 | full 119 | 1.000 | 3009 / 3465 | 0.508, –, 3136 | MIS-RANKING |
| M_FR s0 | 2 (ep 20) | 2 | 0.000 (250) | CatIndividualImages 250 | cat 250 | full 250 | 1.000 | 2080 / 2394 | 0.908, 0.959, 2307 | MIS-RANKING |
| M_FR s0 | 4 (ep 40) | 2 | 0.040 (250) | Chicks4FreeID 221, CatIndividualImages 14, MultiCamCows2024 7 | chicken 221, cat 14, cow 7, polar bear 6, chimpanzee 1, dog 1 | full 249, pooled 1 | 0.532 | 416 / 548 | 0.532, 0.534, 549 | MIS-RANKING |
| M_FR s1 | 1 (ep 10) | 5 | 0.096 (250) | SouthernProvinceTurtles 250 | sea turtle 250 | full 250 | 1.000 | 2983 / 3473 | 0.508, –, 3110 | MIS-RANKING |
| M_FR s2 | 2 (ep 20) | 2 | 0.008 (250) | CatIndividualImages 250 | cat 250 | full 250 | 1.000 | 2454 / 2726 | 0.488, –, 2576 | MIS-RANKING |
| M_FR s3 | 2 (ep 20) | 1 | 0.000 (250) | CatIndividualImages 250 | cat 250 | full 250 | 1.000 | 2515 / 2783 | 0.760, –, 2705 | MIS-RANKING |

(In the "previous batch" column "–" means the previous batch was in R_DINO order and has no P(same). "full" = a species model, "pooled" = the pooled model with a species indicator.)

**Counts: 0 exhaustion, 6 mis-ranking** (medoid-level and unit-level agree in all six). The previous batch had a similar number of merges left (2,307 vs 2,080, …), so the pool did not run dry between the two batches; the batch changed only because the scorer's top changed.

### Where the remaining "same" pairs were ranked (mis-ranking part)

Rank = position among the still-askable pool pairs under the scorer of the batch (1 = asked next). The scorer is the replayed refit; `minlink_rerank` of unasked pairs is the CPU approximation, so ranks are approximate: of the cliff batch's asked pairs, 72–97 % lie inside the replayed top-n (n = batch size) and 81–100 % inside the top n+50, and the replayed P(same) of the asked pairs has the same mean as the logged one to three decimals (`out/e2_2b.json`, `fidelity`).

| run | pool pairs still askable | of them "same" (medoid) | rank of those: min / median | within top 1,000 / 5,000 | top-250 of the remaining: share "same" | pairs with P ≥ 0.99 (share "same") | asked pairs inside the replayed top-n / top-(n+50) |
|---|---|---|---|---|---|---|---|
| s0 ep10 b5 | 116,358 | 9,659 | 34 / 16,136 | 370 / 2,485 | 0.068 | 365 (0.074) | 103 / 119 of 119 |
| s0 ep20 b2 | 87,906 | 6,005 | 2,825 / 30,863 | 0 / 4 | 0.000 | 24,693 (0.037) | 236 / 250 of 250 |
| s0 ep40 b2 | 38,198 | 694 | 138 / 5,982 | 122 / 316 | 0.044 | 0 (–) | 242 / 250 of 250 |
| s1 ep10 b5 | 117,278 | 8,629 | 14 / 15,592 | 296 / 2,278 | 0.068 | 546 (0.077) | 181 / 203 of 250 |
| s2 ep20 b2 | 92,024 | 7,055 | 160 / 31,692 | 3 / 12 | 0.008 | 27,431 (0.055) | 224 / 250 of 250 |
| s3 ep20 b1 | 92,747 | 6,912 | 623 / 32,322 | 3 / 11 | 0.000 | 28,014 (0.050) | 236 / 250 of 250 |

The scorer's top block is a block of near-certain pairs (P ≥ 0.99) of **one dataset**: in the three Cat cliffs it gives P ≥ 0.99 to 24,693–28,014 askable pairs; almost all of the pairs with P ≥ 0.99 are Cat (25,408 of 25,414, 28,149 of 28,184 and 28,857 of 28,858, counted before the askability filter), against 26,661–28,077 askable Cat pairs; 4–6 % of the P ≥ 0.99 pairs would be answered "same". The cliff batch's own pairs share an identity at unit level in 0–10 % of cases (`cliff_batch.unit_share`); their mean DINOv2 cosine is low (−0.02 to 0.34 in the Cat cliffs, against 0.93–0.97 in the batch before) and the mean `log_rank_dino` is high (5.6–6.3, i.e. a DINOv2 rank of about 280–550).

### The model that produced each cliff (replayed refit at the batch start, `fits.json`)

| run | species | model at the batch start: answers, same / different | DINOv2-cosine coefficient | refit after the batch: same / different, DINOv2 coefficient |
|---|---|---|---|---|
| s0 ep10 b5 | sea turtle (SouthernProvinceTurtles) | 1,250: 31 / 90 | −0.199 | 37 / 203, +0.777 |
| s0 ep20 b2 | cat (CatIndividualImages) | 1,869: 323 / 35 | −0.406 | 323 / 285, +2.371 |
| s0 ep40 b2 | chicken (Chicks4FreeID) | 4,369: 117 / 30 | +0.661 | 118 / 250, +0.375 |
| s1 ep10 b5 | sea turtle (SouthernProvinceTurtles) | 1,250: 32 / 113 | −0.310 | 56 / 339, −0.517 |
| s2 ep20 b2 | cat (CatIndividualImages) | 1,305: 283 / 38 | −0.722 | 285 / 286, +2.217 |
| s3 ep20 b1 | cat (CatIndividualImages) | 1,382: 270 / 37 | −0.777 | 270 / 287, +2.514 |

In all six the species had a species model **for the first time in the run** (it was pooled before: the gate is `min_per_class = 30`), with a minority class of 30 to 38 answers, taken from a sample chosen by R_DINO's order. In five of six the DINOv2-cosine coefficient is negative (the pair with the lowest DINOv2 similarity gets the highest P). After the all-"different" batch is added the next refit's coefficient is positive in five of six (the table's last column; seed 1's stays negative). This is an **association measured on the replayed models**; no run was made with a different gate.

### What other orderings of the same remaining pairs would have put first

Share of the top 250 of the still-askable pairs (whole pool, all datasets) whose question would be answered "same" (`e2_2e.py`; GT as a measuring stick):

| run | as used (species model) | pooled model of the same refit | DINOv2 cosine | memory-bank cosine | R_DINO order |
|---|---|---|---|---|---|
| s0 ep10 b5 (SouthernProvinceTurtles) | 0.068 | 0.960 | 0.120 | 0.244 | 0.452 |
| s0 ep20 b2 (CatIndividualImages) | 0.000 | 0.812 | 0.324 | 0.656 | 0.432 |
| s0 ep40 b2 (Chicks4FreeID) | 0.044 | 0.252 | 0.012 | 0.200 | 0.044 |
| s1 ep10 b5 (SouthernProvinceTurtles) | 0.068 | 0.944 | 0.112 | 0.396 | 0.412 |
| s2 ep20 b2 (CatIndividualImages) | 0.008 | 0.924 | 0.124 | 0.812 | 0.464 |
| s3 ep20 b1 (CatIndividualImages) | 0.000 | 0.948 | 0.256 | 0.876 | 0.508 |

Read as a one-step comparison, not a replay of the loop: pairs counted "same" here are pairs, and several of them can lead to the same merge (a question after the first of them would be free), so the share overstates the number of merges; and the pooled model's top 250 lie mostly in other datasets (0–16 % in the cliff's dataset). The pooled model's top is not good everywhere either (s0 cycle 4: 0.252).

### How common the mechanism is (all 8 runs, `e2_2d.py`)

Species-windows (the questions of one species in one 250-answer window, ≥ 20 questions): 356. Cliff windows (same-rate < 0.10): 16.

| group | windows | cliff windows |
|---|---|---|
| pooled model | 97 | 0 (0 %) |
| species model, not new | 224 | 5 (2 %) |
| **species model, first in the run ("new")** | **35** | **11 (31 %)** |
| species model, DINOv2 coefficient < 0 | 13 | 8 (62 %) |
| species model, DINOv2 coefficient ≥ 0 | 246 | 8 (3 %) |
| species model, minority class < 40 | 42 | 11 (26 %) |
| species model, minority class ≥ 40 | 217 | 5 (2 %) |
| Cat, new species model | 8 | 5 (62 %) |
| SeaStar's species (sea star) | 6 | 0 |

The 5 cliff windows of older species models are all Cat windows of 38–85 questions (M_FU cycle 4 in all four seeds; M_FR s2 cycle 3), with 439–722 answers in the model's minority class. The 11 windows of new models include the 6 M_FR cliffs and 5 more in M_FU (s0 cycle 2 sea turtle, s0 cycle 4 chicken, s2 cycle 2 cat, s3 cycle 2 cat, s3 cycle 3 dog). Full list in `out/e2_2d.txt`.

## E2.3 What M_FU's late questions were

M_FU asks 1,250 per cycle with no stopping rule. The yield rule of M_FR was applied to its question stream afterwards: s_k = share of "same" among ConSam's own answers of the cycle (from the run records, as the routing computes it; the cycle-1 values equal M_FR's), j\* = the first batch of 250 with same-rate < s_k, **late = the questions after batch j\*** (the batch j\* itself is asked by the rule, its rate is seen afterwards). The routing budget B_k is not applied.

| seed | cycle | s_k | M_FU batch same-rates (250 each) | first batch below s_k | late questions | late "different" (share) | next-state CL pairs inside one cluster (all / late) |
|---|---|---|---|---|---|---|---|
| 0 | 1 | 0.307 | .904 .788 .600 .544 .508 | none | 0 | – | 0 / 0 |
| 0 | 2 | 0.357 | .220 .768 .856 .904 .268 | 0 | 1,000 | 301 (0.30) | 0 / 0 |
| 0 | 3 | 0.414 | .948 .812 .752 .660 .508 | none | 0 | – | 0 / 0 |
| 0 | 4 | 0.277 | .872 .472 .316 .184 .212 | 3 | 250 | 197 (0.79) | n/a |
| 1 | 1 | 0.281 | .908 .724 .676 .548 .508 | none | 0 | – | 1 / 0 |
| 1 | 2 | 0.337 | .100 .840 .932 .844 .856 | 0 | 1,000 | 132 (0.13) | 0 / 0 |
| 1 | 3 | 0.369 | .912 .816 .728 .696 .520 | none | 0 | – | 0 / 0 |
| 1 | 4 | 0.390 | .900 .424 .308 .288 .176 | 2 | 500 | 384 (0.77) | n/a |
| 2 | 1 | 0.299 | .888 .804 .684 .572 .532 | none | 0 | – | 1 / 0 |
| 2 | 2 | 0.297 | .004 .908 .944 .892 .884 | 0 | 1,000 | 93 (0.09) | 0 / 0 |
| 2 | 3 | 0.322 | .952 .836 .660 .472 .548 | none | 0 | – | 0 / 0 |
| 2 | 4 | 0.431 | .868 .452 .300 .228 .192 | 2 | 500 | 395 (0.79) | n/a |
| 3 | 1 | 0.290 | .876 .788 .688 .536 .560 | none | 0 | – | 0 / 0 |
| 3 | 2 | 0.339 | .960 .952 .892 .000 .720 | 3 | 250 | 70 (0.28) | 0 / 0 |
| 3 | 3 | 0.407 | .932 .784 .000 .704 .640 | 2 | 500 | 164 (0.33) | 0 / 0 |
| 3 | 4 | 0.475 | .820 .500 .248 .264 .200 | 2 | 500 | 384 (0.77) | n/a |

**Totals: 5,500 of 20,000 M_FU questions are late (27.5 %), in 9 of 16 seed-cycles; 2,120 of them "different" (38.5 %), 3,380 "same".** By cycle (late / different / same): cycle 2: 3,250 / 596 / 2,654 (82 % "same"); cycle 3: 500 / 164 / 336 (67 %); cycle 4: 1,750 / 1,360 / 390 (22 %); cycle 1: none. The late questions of cycle 2 are those after the first-batch collapse of three seeds (0.22, 0.10, 0.004) and the 0.000 batch of seed 3 (batch 3); the batches that followed were 0.77–0.94 in the three first-batch cases (except the last batch of seed 0, 0.27).

**Late questions by dataset** (late "same" / late "different"): CatIndividualImages 1,003 / 889; DogFaceNet 826 / 436; MultiCamCows2024 487 / 355; PolarBearVidID 218 / 77; PrimFace 196 / 67; Chicks4FreeID 154 / 85; SeaStarReID2023 174 / 55; MPDD 156 / 51; CowDataset 140 / 36; SouthernProvinceTurtles 14 / 39; ReunionTurtles 6 / 17; AmvrakikosTurtles 3 / 9; ZakynthosTurtles 3 / 4. Cat (1,892) and Dog (1,262) take 57 % of them.

**Are the late "different" answers look-alikes?** Candidate statistics from the stored feature rows (partner's rank in the unit's same-dataset neighbour list, cosines of the unit centroids), medians:

| answers | n | memory-bank rank | DINOv2 rank | memory-bank cosine | DINOv2 cosine | share with memory-bank rank ≤ 3 / ≤ 20 | share with DINOv2 rank ≤ 3 | min re-ranking distance |
|---|---|---|---|---|---|---|---|---|
| late "different" | 2,120 | 5 | 2 | 0.387 | 0.811 | 0.40 / 0.75 | 0.69 | 0.907 |
| early "different" (before j\*, or in cycles without late questions) | 5,509 | 7 | 2 | 0.426 | 0.846 | 0.34 / 0.86 | 0.58 | 0.826 |
| all "same" | 12,371 | 1 | 1 | 0.604 | 0.924 | 0.73 / 0.93 | 0.94 | 0.426 |

The late "different" pairs are close in DINOv2 (median rank 2, cosine 0.81; 69 % are within the partner's top 3 in DINOv2), less close in the memory bank (median rank 5, cosine 0.39) and far in the re-ranking distance (0.91 against 0.43 for the "same" answers); the early "different" pairs look alike (ranks 7 and 2, cosines 0.43 and 0.85).

**CL constraints added:** one per late "different" answer, 2,120 in total (cycle 2: 596; cycle 3: 164; cycle 4: 1,360). **Whether the next NP3 call used them cannot be measured from the saved material:** the labels before NP3 (the clustering before constraints) are not saved, and the saved labels of the next cycle are *after* NP3, in which a CL pair is never inside one cluster by construction. I counted CL pairs whose two images share a label in the next cycle's saved labels (all CL pairs / the late ones): 0 / 0 in 10 of the 12 seed-cycles for which a next state exists, 1 / 0 in the other two (seed 1 and seed 2, cycle 1; one old ConSam pair): that count is zero because the repair has been applied, and says nothing about how many repairs it needed.

## E2.4 SeaStarReID2023

### Questions, same-rate and recovery per cycle (4 seeds, in seed order 0–3)

"Needed merges" = sum over SeaStar ground-truth identities of (number of distinct labels holding the identity − 1). needed_pre is read from the labels the merge step received, needed_post from the labels after the merge step and re-clustering (`resume_epoch{E}.pth`). **M_DINO has no saved state; its row has counts only.** Cycle 1 is the same stream in M_DINO, M_FU and M_FR (R_DINO order) in all seeds except M_FR seeds 2 and 3, which stopped after fewer questions.

| arm | cycle | SeaStar questions (share of the cycle's questions) | "same" | same-rate % | needed_pre | needed_post | share of needed merges recovered % |
|---|---|---|---|---|---|---|---|
| M_DINO | 1 | 567, 495, 483, 528 (mean 518; 41.5 %) | 310, 253, 276, 310 | 55, 51, 57, 59 | – | – | – |
| M_DINO | 2 | 483, 522, 465, 533 (mean 501; 40.1 %) | 140, 183, 136, 137 | 29, 35, 29, 26 | – | – | – |
| M_DINO | 3 | 332, 365, 323, 323 (mean 336; 26.9 %) | 37, 41, 35, 42 | 11, 11, 11, 13 | – | – | – |
| M_DINO | 4 | 225, 329, 264, 218 (mean 259; 20.7 %) | 25, 23, 36, 37 | 11, 7, 14, 17 | – | – | – |
| M_FU | 1 | 567, 495, 483, 528 (mean 518; 41.5 %) | 310, 253, 276, 310 | 55, 51, 57, 59 | 607, 638, 573, 637 | 326, 409, 332, 351 | 46.3, 35.9, 42.1, 44.9 |
| M_FU | 2 | 35, 47, 59, 30 (mean 43; 3.4 %) | 35, 46, 58, 30 | 100, 98, 98, 100 | 287, 346, 278, 291 | 252, 302, 223, 263 | 12.2, 12.7, 19.8, 9.6 |
| M_FU | 3 | 35, 49, 64, 44 (mean 48; 3.8 %) | 24, 36, 49, 36 | 69, 73, 77, 82 | 171, 193, 188, 187 | 152, 159, 142, 153 | 11.1, 17.6, 24.5, 18.2 |
| M_FU | 4 | 31, 45, 31, 46 (mean 38; 3.1 %) | 12, 20, 13, 20 | 39, 44, 42, 43 | 128, 130, 112, 122 | 117, 114, 99, 103 | 8.6, 12.3, 11.6, 15.6 |
| M_FR | 1 | 567, 495, 306, 477 (mean 461; 38.6 %) | 310, 253, 209, 287 | 55, 51, 68, 60 | 607, 638, 573, 637 | 326, 409, 396, 374 | 46.3, 35.9, 30.9, 41.3 |
| M_FR | 2 | 21, 141, 210, 77 (mean 112; 13.2 %) | 21, 126, 97, 52 | 100, 89, 46, 68 | 281, 346, 320, 294 | 262, 224, 235, 250 | 6.8, 35.3, 26.6, 15.0 |
| M_FR | 3 | 65, 52, 69, 79 (mean 66; 4.0 %) | 45, 37, 45, 44 | 69, 71, 65, 56 | 193, 180, 180, 160 | 153, 146, 137, 119 | 20.7, 18.9, 23.9, 25.6 |
| M_FR | 4 | 14, 17, 9, 7 (mean 12; 2.0 %) | 7, 10, 6, 5 | 50, 59, 67, 71 | 122, 119, 108, 97 | 115, 112, 104, 93 | 5.7, 5.9, 3.7, 4.1 |

What the counts show: after cycle 1 the fused arms send 3–4 % of their questions to SeaStar (M_FR cycle 2: 13 % mean, 21–210 per seed) where M_DINO sends 21–40 %, and the questions they do ask there are almost all "same" at cycle 2 (98–100 % in M_FU) and 39–82 % in cycles 3–4. In cycle 2 M_DINO obtained 136–183 "same" answers on SeaStar, M_FU 30–58 and M_FR 21–126. The SeaStar needed-merge count falls from 573–638 (cycle 1) to 278–346, 171–193 and 112–130 in M_FU, i.e. the pool of fragments is still large when the questions stop: the recovered share of the cycle's needed merges is 9–25 % per cycle for M_FU (4–35 % for M_FR). I cannot give the corresponding share for M_DINO (no state).

### Prospective scorer quality: AUC on the next answers, per species (`e2_4.py`)

For every refit of every run (the replayed refits at each 250-answer boundary, and at the start of each cycle) the AUC on the **next answers of that species** (the window asked with that refit: 250 questions, fewer at the end of a cycle) of the fitted model (= the logged P(same)), the DINOv2 centroid cosine and the memory-bank centroid cosine. A window counts only with ≥ 5 "same" and ≥ 5 "different" answers of the species. Mean ± sd over windows (the windows of all seeds and cycles).

**Bias, stated as required:** the answers of a window were chosen by the fused order itself, i.e. they are the pairs the model scored highest among those still askable (cycle 1 of M_FU/M_FR is R_DINO order and has no windows). The model is therefore evaluated on its own top picks (range-restricted), the cosines on that same selected sample; none of this is a random sample of the pool and an AUC here is not the AUC of the scorer on the whole pool. Windows are few for SeaStar because few SeaStar questions are asked after cycle 1.

| arm | species | windows (median n per window) | fitted model | DINOv2 cosine | memory-bank cosine |
|---|---|---|---|---|---|
| M_FU | **sea star** | 7 (15) | 0.525 ± 0.164 | 0.445 ± 0.182 | 0.698 ± 0.162 |
| M_FU | **cat** | 47 (101) | 0.571 ± 0.095 | 0.472 ± 0.152 | 0.523 ± 0.121 |
| M_FU | dog | 42 (70) | 0.578 ± 0.128 | 0.561 ± 0.168 | 0.485 ± 0.146 |
| M_FU | cow | 28 (45) | 0.592 ± 0.103 | 0.502 ± 0.133 | 0.710 ± 0.120 |
| M_FU | polar bear | 21 (22) | 0.517 ± 0.149 | 0.525 ± 0.200 | 0.645 ± 0.141 |
| M_FU | chicken | 7 (18) | 0.636 ± 0.076 | 0.480 ± 0.246 | 0.644 ± 0.073 |
| M_FU | sea turtle | 6 (43) | 0.571 ± 0.116 | 0.573 ± 0.192 | 0.557 ± 0.181 |
| M_FU | macaque | 2 (14) | 0.552 ± 0.162 | 0.671 ± 0.183 | 0.628 ± 0.181 |
| M_FR | **sea star** | 6 (17) | 0.640 ± 0.127 | 0.491 ± 0.081 | 0.796 ± 0.145 |
| M_FR | **cat** | 42 (94) | 0.590 ± 0.120 | 0.478 ± 0.131 | 0.519 ± 0.128 |
| M_FR | dog | 38 (67) | 0.593 ± 0.097 | 0.566 ± 0.175 | 0.465 ± 0.140 |
| M_FR | cow | 29 (41) | 0.608 ± 0.096 | 0.499 ± 0.163 | 0.709 ± 0.127 |
| M_FR | polar bear | 20 (30) | 0.581 ± 0.136 | 0.488 ± 0.163 | 0.639 ± 0.106 |
| M_FR | chicken | 6 (17) | 0.558 ± 0.253 | 0.588 ± 0.215 | 0.677 ± 0.110 |
| M_FR | sea turtle | 3 (119) | 0.470 ± 0.037 | 0.605 ± 0.044 | 0.612 ± 0.103 |
| M_FR | macaque | 2 (18) | 0.729 ± 0.101 | 0.710 ± 0.108 | 0.655 ± 0.125 |

All species together: 160 windows in M_FU, 146 in M_FR; the fitted model's AUC is above the DINOv2 cosine's in 109 (M_FU) and 99 (M_FR) of them and above the memory-bank cosine's in 85 and 73; means 0.570 / 0.593 (model), 0.513 / 0.517 (DINOv2), 0.578 / 0.581 (memory bank). On the next-250 windows the fitted model is a weak ranker (AUC 0.52–0.64 for the species the question is about), and on SeaStar it is below the memory-bank cosine alone in both arms; on Cat it is above both cosines. These numbers do not say how the scorer ranks the whole pool (the selection bias above) and the SeaStar rows rest on 6–7 windows.

## E2.5 Budget spent

Per arm and seed: cap = the C0 total; final = pairs used at the end; unused = cap − final. "Shortfall" per cycle = the sampler's budget for the cycle minus the pairs ConSam itself selected (the record's `shortfall`, checked as `sampler_budget − ConSam used` in every cycle); it is carried into the next cycle's allowance, so what is *left* is the shortfall of the last cycle. "Merge budget / asked" per cycle is the reserved 1,250 (M_FU, M_DINO) or B_k (M_FR), against the questions asked.

| arm | seed | cap | final | **unused** | shortfall at cycles 1 / 2 / 3 / 4 | merge budget/asked at cycles 1 / 2 / 3 / 4 |
|---|---|---|---|---|---|---|
| M_DINO | 0 | 67,358 | 64,155 | 3,203 | 15,196 / 8,104 / 5,051 / 3,203 | 1,250/1,250 each |
| M_DINO | 1 | 68,413 | 64,315 | 4,098 | 15,917 / 9,580 / 6,219 / 4,098 | 1,250/1,250 each |
| M_DINO | 2 | 66,129 | 65,333 | 796 | 12,940 / 5,583 / 2,675 / 796 | 1,250/1,250 each |
| M_DINO | 3 | 67,358 | 63,811 | 3,547 | 14,248 / 8,576 / 5,476 / 3,547 | 1,250/1,250 each |
| M_FU | 0 | 67,358 | 65,011 | 2,347 | 15,196 / 8,104 / 4,971 / 2,347 | 1,250/1,250 each |
| M_FU | 1 | 68,413 | 63,757 | 4,656 | 15,917 / 9,580 / 6,055 / 4,656 | 1,250/1,250 each |
| M_FU | 2 | 66,129 | 65,669 | 460 | 12,940 / 5,583 / 1,357 / 460 | 1,250/1,250 each |
| M_FU | 3 | 67,358 | 63,436 | 3,922 | 14,248 / 8,576 / 5,343 / 3,922 | 1,250/1,250 each |
| M_FR | 0 | 67,358 | 62,304 | 5,054 | 20,196 / 13,056 / 8,983 / 5,804 | 1,369/1,369; 2,010/750; 3,130/1,750; 5,804/750 |
| M_FR | 1 | 68,413 | 62,228 | 6,185 | 20,917 / 13,296 / 8,912 / 6,685 | 1,549/1,500; 2,090/2,090; 3,094/1,000; 6,685/500 |
| M_FR | 2 | 66,129 | 63,812 | 2,317 | 17,940 / 10,553 / 6,583 / 3,067 | 805/805; 1,176/750; 1,930/1,930; 3,067/750 |
| M_FR | 3 | 67,358 | 63,689 | 3,669 | 19,248 / 11,961 / 7,970 / 4,169 | 1,132/1,132; 1,645/500; 2,623/2,250; 4,169/500 |

Unused pairs, mean over seeds: M_DINO 2,911; M_FU 2,846; M_FR 4,306 (C0 mean total 67,314.5).

**Where they are left: in the last cycle (epoch 40), in all three arms.** For M_FU and M_DINO the unused pairs equal ConSam's cycle-4 shortfall (it used 897–2,624 / 1,848–2,121 of an allowance that excludes the 1,250 reserved for the merge questions, which were all asked). For M_FR the unused pairs are the **cycle-4 merge allowance that was not asked**: B_4 − asked = 5,804 − 750, 6,685 − 500, 3,067 − 750, 4,169 − 500 = 5,054, 6,185, 2,317, 3,669, exactly the unused pairs of each seed; ConSam's own selection in cycle 4 (1,227–1,586 pairs) is not the cause. The allowance of earlier cycles that M_FR did not ask is added to the next cycle's allowance (B_k is recomputed from `cap − consumed`) and ConSam does not spend it either (its shortfall in M_FR is 10,553–13,296 pairs in cycle 2 and 6,583–8,983 in cycle 3), so it also ends in cycle 4 — M_FR's B_4 is 3,067–6,685 pairs, of which the yield rule used 500–750. Why ConSam leaves part of its allowance unspent in every arm (its shortfall in cycle 1 is already 12,940–20,917) is not examined here.

## E2.6 Post-hoc comparison: M_FU vs M_B (D3) — **not pre-registered**

*Caption: this comparison was **not pre-registered** and is **post hoc**, chosen after the E1 result had been seen. It is descriptive: n = 4 + 4 seeds, exact two-sided permutation test over the 70 splits, no correction for having looked at other comparisons.*

| | M_FU | M_B (D3) | difference | exact p (70 splits) | Hedges g |
|---|---|---|---|---|---|
| macro mAP, mean ± sd | 59.33 ± 0.28 | 58.09 ± 0.59 | **+1.24 pp** | 0.0286 | 2.34 |
| micro mAP, mean ± sd | 62.98 ± 0.51 | 61.37 ± 0.49 | **+1.61 pp** | 0.0286 | 2.79 |

Per-seed macro (seeds 0–3): M_FU 59.41 / 58.97 / 59.30 / 59.63; M_B 57.60 / 58.39 / 58.78 / 57.60. Per-seed micro: M_FU 63.50 / 62.39 / 63.29 / 62.74; M_B 61.41 / 61.62 / 61.79 / 60.67. All four M_FU seeds lie above all four M_B seeds in both metrics, which is why p is at its floor of 2/70. Total pairs: M_FU 65,011 / 63,757 / 65,669 / 63,436; M_B 63,800 / 64,609 / 65,330 / 65,687 (both below the C0 totals; M_FU uses more pairs than M_B on seeds 0 and 2, fewer on seeds 1 and 3).

Per dataset, mean mAP (descriptive only, no test): M_FU − M_B in pp — ZakynthosTurtles +2.54, DogFaceNet +2.52, AmvrakikosTurtles +2.31, SouthernProvinceTurtles +2.22, PrimFace +1.97, CatIndividualImages +1.69, CowDataset +1.39, MPDD +0.93, SeaStarReID2023 +0.71, ReunionTurtles +0.39, PolarBearVidID +0.19, Chicks4FreeID −0.14, MultiCamCows2024 −0.63. (The comparison M_FU vs M_DINO of the E1 report was +0.64 pp, p = 0.057; M_DINO vs M_B in D3 was +0.60 pp, p = 0.17. The three arms are ordered M_FU > M_DINO > M_B in macro mAP.)

## Not measured, and why

- **Whether a different design would change the mAP.** No run was made with a different species-model gate (`min_per_class`), the pooled model for young species models, a yield rule that ignores the first batch after a refit, or a routing that gives unspent pairs back. The comparisons in E2.2 (top-250 shares) are one-step measurements on the state at the cliff, not replays of the question loop, and count pairs (not distinct merges).
- **Whether the cliffs cost M_FR its macro result against M_FU.** M_FR also asks fewer questions (18,326 vs 20,000) and leaves more pairs unused (E2.5). The effects are not separated; no experiment varies one of them.
- **Why the first species model behaves like this** (the negative DINOv2 coefficient, P ≈ 1 for a whole dataset block): measured as an association (E2.2), mechanism not isolated. The explanation "30–38 answers in the minority class from a selected sample" is a description of what the fit had, not a tested cause.
- **How many of the late CL constraints NP3 used.** The pre-NP3 labels are not saved; see E2.3.
- **SeaStar share of needed merges recovered for M_DINO** (no saved state), and whether the fused arms' SeaStar loss comes from the ordering of the SeaStar pairs or from the number of SeaStar questions (E2.4 shows both are different from M_DINO's; the runs do not separate them). The AUC windows are a biased sample and SeaStar has 6–7 of them.
- **The in-run rerank matrix and float32 bank.** Not saved. `minlink_rerank` of unasked pairs is a CPU approximation (checked on asked pairs: mean abs diff ≤ 2·10⁻⁴), cosines come from a float16 bank (max diff 2.6·10⁻⁵), 4,762 medoids of size-2 units cannot be recovered (exact ties), the candidate pool of 12 cycles differs from the in-run pool by 1–2 pairs. E2.1 shows the logged questions and scores are internally consistent; it cannot show that the in-run float32 features equal the recomputed ones bit for bit.
- **Anything about the D3 runs** (M_DINO, M_B): no per-question logs or states exist for them; their rows are record counts only.
- **Cycle 4 of the saved labels:** the labels after the last cycle's re-clustering are in `resume_epoch40.pth`, but there is no next saved state, so the E2.3 "inside one cluster" count has no cycle-4 rows.
