# Phase V1 — a lighter second view (offline) and LF0 end-to-end gates (no Part B launched)

Branch `v-validate` (from `cre-macro-order` 44e3a03). Numbers: `/bhallukah/dd25007/phaseV/v1_result.json`.
Prereg `reports/phaseV_prereg.md` (sha256 `03980f51…`) and addendum 1 `reports/phaseV_prereg_addendum1.md` (sha256 `cda52346…`, the plan change for Part A and the Part B framing): both re-verified with `sha256sum -c` immediately before this report was written (OK, OK).
"M_FU" = the frozen UNFIXED M_FU (4-seed macro 59.33). **Part B was not launched and nothing is queued to launch it.**

## Summary
1. **Part A.** Two label-free views clear the rule: **DINOv2-S (d)** and **DINOv2-B (e)**. **ImageNet R50 (a) and OSNet-ImageNet (b) are NOT VIABLE** (prediction for (a) held). MiewID (f) passes the numbers but uses labels and cannot be nominated. **Nominated for an end-to-end test: (d) DINOv2-S** (lowest peak memory among viable label-free views). (d) passes by a thin margin (91.3% of the DINOv2-L gain against a 90% bar, about 30 merges of 2,393) and is the weakest viable view on the secondary measures, see the caveats. This nominates it for an end-to-end test only; offline never promotes.
2. **Part B-prep.** G-off **PASS** (bit-identical to the original M_FU, no floating-point nondeterminism, so no control rerun is needed). G-on **PASS** (in-run question list, answers and P equal an independent replay, max |ΔP| = 0.0). Matcher reproduces LF0 exactly on 500/500 sampled pairs.
3. **Projection for a Part B launch (4 seeds): about 70 GPU-h (74 without cross-seed pair sharing), far above the 20 GPU-h threshold. It needs your approval under the cost-table rule.** The MDE is 0.80 pp, above the 0.5 pp bar, so a non-FALSE-KILL outcome would have to read "underpowered: cannot exclude effects up to 0.80 pp".

## Part A

### A0 facts
- DINOv2-L is **never loaded during M_FU training**. The code only reads a cached feature file (`/bhallukah/dd25007/phaseD3/dino_pool.npy`, 20,565 rows × 1024, fp32, 80.3 MiB). `infra/merge_oracle.py` checks the row count and the sha256 of both the array and the path list against the sidecar before use.
- Measured DINOv2-L extraction (HF `facebook/dinov2-large`, CLS, 224², H200, shared card): 304.4 M parameters, peak **2.12 GiB** torch allocated / **3.06 GiB** nvidia-smi (process), 334 s wall for 20,565 images, 80 MiB cache.
- Our re-ID ResNet-50 is initialised from torchvision `IMAGENET1K_V1` (`spcl/models/resnet.py`: `_w = "IMAGENET1K_V1"`). View (a) uses the same weights enum, at 224² with the standard pooled feature, which is not the re-ID network's own forward path. No (a2) (V2 weights) was run: the prereg only asked for it if V2 were the init, and it is not.

### Views and verification
| view | source | check |
|---|---|---|
| (a) ImageNet R50 `IMAGENET1K_V1` @224 | idea-2 cache | sha256 + row order verified; my own re-extraction of the first 2,048 rows agrees (max abs diff 3e-8, min row cos 0.9999998) |
| (b) torchreid `osnet_x1_0_imagenet` (not MSMT17) | my extraction | checkpoint sha256 verified; 567/567 keys loaded, none skipped |
| (d) DINOv2-S/14, (e) DINOv2-B/14 CLS | my extraction | HF repo IDs `facebook/dinov2-small`, `facebook/dinov2-base` verified before use |
| (f) MiewID-msv3 @440 | idea-2 cache | sha256 + row order verified; **trained on labelled re-ID data, so not label-free and not nominable** |
| (c) memory bank only | – | lower control |
| DINOv2-L CLS | D3 cache | upper control |

### Harness checks
The DINOv2-L arm reproduces the logged K-R control on all 12 states: candidate pairs, candidate features, history features, questions, answers and P (max |ΔP| = 0.0), and the history recomputed under the swapped-in view equals the logged history when the view is DINOv2-L. The view is swapped into the candidate list (top 20), scorer features 2 and 4 (including the history of earlier answers) and the warm-up order.

### Main table (12 K-R states = 4 seeds × epochs 20/30/40; 1,250 questions per round, refit every 250 answers, union-find, GT answers)
| view | label-free | params | peak GiB (torch / nvidia-smi) | extraction time | merges | merges − (c) | share of DINOv2-L gain | states ≥ (c) | verdict |
|---|---|---|---|---|---|---|---|---|---|
| DINOv2-L (upper) | yes | 304.4 M | 2.12 / 3.06 | 334 s | 8,619 | +2,393 | – | – | upper control |
| (a) ImageNet R50 V1 @224 | yes | 23.5 M | 0.78 / 1.60 | 610 s (extrapolated from the first 2,048 images) | 7,240 | +1,014 | 0.424 | 12/12 | **NOT VIABLE** |
| (b) OSNet-ImageNet | yes | 2.7 M | 0.81 / 1.64 | 226 s | 7,381 | +1,155 | 0.483 | 12/12 | **NOT VIABLE** |
| (d) DINOv2-S/14 | yes | 22.1 M | **0.51** / 1.31 | 244 s | 8,411 | +2,185 | 0.913 | 12/12 | **VIABLE** |
| (e) DINOv2-B/14 | yes | 86.6 M | 1.09 / 1.99 | 275 s | 8,592 | +2,366 | 0.989 | 12/12 | **VIABLE** |
| (f) MiewID-msv3 @440 | **no** | not measured | not measured | not measured | 9,603 | +3,377 | 1.411 | 12/12 | VIABLE by numbers, **not nominable** |
| (c) memory bank only (lower) | yes | – | – | – | 6,226 | 0 | – | – | lower control |

The bar is 0.90 × 2,393 = 2,153.7 merges over (c). (d) clears it with 2,185. Peak memory and times are from a shared H200 (other projects were running), so times are indicative. The (a) time is extrapolated, not measured on all images; (f)'s cost was not measured because its extraction was done in idea-2 and (f) cannot be nominated anyway.

### Per epoch, macro pair recovery, wrong joins (sum / mean over the 12 states)
| view | ep 20 | ep 30 | ep 40 | macro pair recovery | wrong joins |
|---|---|---|---|---|---|
| DINOv2-L | 3,348 | 3,302 | 1,969 | 0.3094 | 19,862 |
| (a) | 3,191 | 2,640 | 1,409 | 0.2398 | 16,859 |
| (b) | 3,216 | 2,704 | 1,461 | 0.2469 | 19,784 |
| (d) | 3,544 | 3,123 | 1,744 | 0.2712 | 22,696 |
| (e) | 3,384 | 3,315 | 1,893 | 0.2779 | 19,644 |
| (f) | 3,953 | 3,643 | 2,007 | 0.4052 | 19,409 |
| (c) | 2,883 | 2,149 | 1,194 | 0.2223 | 15,361 |

### Per dataset (merges recovered, sum over the 12 states)
| dataset | DINOv2-L | a | b | d | e | f | c |
|---|---|---|---|---|---|---|---|
| AmvrakikosTurtles | 6 | 1 | 2 | 4 | 3 | 16 | 0 |
| CatIndividualImages | 2,688 | 1,721 | 1,762 | 2,310 | 2,412 | 1,505 | 1,381 |
| Chicks4FreeID | 399 | 443 | 438 | 416 | 452 | 375 | 448 |
| CowDataset | 319 | 360 | 333 | 357 | 367 | 414 | 323 |
| DogFaceNet | 2,159 | 1,416 | 1,519 | 1,841 | 2,056 | 3,232 | 666 |
| MPDD | 352 | 302 | 291 | 317 | 335 | 253 | 241 |
| MultiCamCows2024 | 1,172 | 1,340 | 1,517 | 1,399 | 1,337 | 2,284 | 1,407 |
| PolarBearVidID | 658 | 695 | 652 | 713 | 679 | 471 | 700 |
| PrimFace | 372 | 341 | 328 | 348 | 369 | 395 | 365 |
| ReunionTurtles | 9 | 1 | 4 | 6 | 5 | 71 | 1 |
| SeaStarReID2023 | 379 | 598 | 509 | 662 | 534 | 463 | 680 |
| SouthernProvinceTurtles | 102 | 22 | 25 | 37 | 43 | 113 | 14 |
| ZakynthosTurtles | 4 | 0 | 1 | 1 | 0 | 11 | 0 |

The DINOv2-L gain is concentrated in CatIndividualImages and DogFaceNet; on MultiCamCows2024, PolarBearVidID, Chicks4Free and SeaStar the memory bank alone does as well as or better than DINOv2-L. Part of why the lighter views "keep" 91–99% of the gain is that most of the gain sits in two datasets.

### SeaStarReID2023 share (pooled over the 12 states)
| view | SeaStar merges | share of merges | SeaStar questions | share of questions |
|---|---|---|---|---|
| DINOv2-L | 379 | 0.044 | 516 | 0.034 |
| (a) | 598 | 0.083 | 1,067 | 0.071 |
| (b) | 509 | 0.069 | 911 | 0.061 |
| (d) | 662 | 0.079 | 1,181 | 0.079 |
| (e) | 534 | 0.062 | 983 | 0.066 |
| (f) | 463 | 0.048 | 826 | 0.055 |
| (c) | 680 | 0.109 | 1,276 | 0.085 |

DINOv2-L spends the fewest questions and recovers the fewest merges on SeaStar; every other view, and (c), spends more there. Whether those SeaStar merges are good for the final mAP was not tested.

### R1 (descriptive, outside the rule)
Simulated from each seed's epoch-10 state (labels and a float16 bank from the E1 state directory, the ML/CL before R1 from the resume tail), in the static warm-up order:

| view | merges (4 seeds) | macro pair recovery | share of DINOv2-L gain over (c) |
|---|---|---|---|
| DINOv2-L | 3,331 | 0.2868 | 1.000 |
| (a) | 3,315 | 0.1825 | 0.987 |
| (b) | 3,054 | 0.1324 | 0.772 |
| (d) | 2,762 | 0.1000 | **0.532** |
| (e) | 3,126 | 0.1824 | 0.832 |
| (f) | 4,267 | 0.2035 | 1.769 |
| (c) | 2,114 | 0.0991 | 0 |

### Caveats on the Part A verdicts
1. **DINOv2-chosen history.** The epoch-20/30/40 dumps carry questions that DINOv2-L chose, so the test is biased toward DINOv2-L: it is the view whose history the scorer is refit on. The true shortfall of the other views in a live run is probably larger.
2. **(d) is a thin pass.** 91.3% against 90%, about 30 merges out of 2,393. Its macro pair recovery (0.271) is below DINOv2-L's (0.309) and it makes more wrong joins than DINOv2-L (22,696 vs 19,862). In R1, the warm-up round, which uses the view alone (no refit scorer yet), it recovers only 53% of the DINOv2-L gain (DINOv2-B: 83%). The rule says "lowest peak memory among VIABLE" and that picks (d), but (e) is the more robust of the two if the end-to-end test is run on one view.
3. **R1 simulation is not bit-exact.** The float16 bank of the E1 state differs from the float32 bank used in the live R1, and the DINOv2-L simulated R1 sequence differs from the logged one in position (same set of pairs for 1,235–1,238 of 1,250). R1 numbers are descriptive only.
4. **Merges, not mAP.** Nothing here shows a change in the final macro mAP; the rule is on merges recovered, as pre-registered.
5. **(a) is the same weights, a different forward path.** It is the `IMAGENET1K_V1` enum at 224² with the standard pooled feature, not the re-ID network's forward path.

## Part B-prep

### B0 facts
- `resume_epoch10.pth` exists for all four seeds in `/bhallukah/dd25007/phaseE1/runs/M_FU/s{0..3}/logs/`:

| seed | size (bytes) | sha256 | hours resume10 → checkpoint 50 (E1 log) |
|---|---|---|---|
| 0 | 452,447,942 | `8689fd4bc2359599b761da410acbf9bec3828e9e1b3fbd376e1f49c3af8e1097` | 12.39 |
| 1 | 452,455,942 | `5f520d51b87f2c22a1683237039dd38a78433ffc27736253f8a06072fd11a108` | 15.26 |
| 2 | 452,472,582 | `b71e8932957474805149acf26694c70420e5cb9dde801e05c070e9e7b8ac1f61` | 12.45 |
| 3 | 452,470,598 | `4f417bbd1d0861145ed083a03cad31354eb3101566510de04e40e86616ff74b3` | 14.34 |

- Saved **after** the R1 questions: the merge round runs at the top of epoch 10 and `_resume.save` runs at the end of that epoch (`train_al.py`, resume call after the eval), so the file already holds R1's answers in its ML/CL (the epoch-10 history and question files sit beside it). Consequences: the segment from resume_epoch10 does not re-ask R1; R1 is the shared M_FU R1 for both arms, and the paired design shares it. Part A's R1 simulation therefore rebuilds the pre-R1 ML/CL by removing the R1 tail from the resume file's lists.
- R1 ordering ignores the scorer (`infra/merge_fuse.py`: R1's 1,250 questions are all asked in R_DINO order), so the LF feature cannot act at R1. Answered R1 pairs still get the feature for the refits that follow.
- Seed-level SD of M_FU macro mAP: 0.277 pp (per-seed 59.41, 58.97, 59.30, 59.63). **MDE at 80% power for the exact two-sided permutation test, 4+4: 0.80 pp** (Monte Carlo, 40,000 draws per delta, grid 0.01 pp; the minimum attainable p is 0.0286). Power at +0.5 pp is 0.41 and at +1.0 pp is 0.94. **MDE > 0.5, so a non-FALSE-KILL result would have to be reported as "underpowered: cannot exclude effects up to 0.80 pp".**

### Gates (seed 0, resume_epoch10 → epoch 20, NVIDIA H200)
| gate | result |
|---|---|
| **G-off** (flag off) vs original M_FU | **PASS.** 1,250 questions identical in all fields, answers identical, P exactly equal; NP3 labels before and after merging identical; float16 bank identical; `resume_epoch20.pth` identical in all **230,910 tensor leaves** (0 mismatches, incl. model, optimizer, RNG states, memory features). Bit-identical, so **no floating-point nondeterminism on this card type and no M_FU control rerun is needed** (control cost = 0 in the projection) |
| **G-on** (flag on) vs an independent offline replay on the K-R s0 ep20 dump | **PASS.** In-run candidate matrix with the 8th column equals the replay; the first 7 columns equal the dump; 1,250/1,250 questions and answers identical; **max |ΔP| = 0.0** (bar 1e-12); 0 NaNs in the LF column; all 96,418 lookups served from the cache (0 computed in-run); 1,227 of 1,250 questions differ from the logged M_FU questions at their position (the feature changes the order, as it should); pre-merge labels and bank equal M_FU's |
| **Matcher check** vs LF0's stored counts | 500/500 pairs equal in matches and inliers (max abs diff 0) at 6.24 pairs/s; so the cache was seeded with LF0's 210,982 stored pairs |

### Matching and projection
Measured matcher throughput: three shards on three shared H200s, 7.28 / 7.51 / 7.60 pairs/s (mean **7.46 pairs/s per card**; 24,200 pairs per shard); single-card check 6.24 pairs/s. Peak GPU memory of the matcher: 0.20 GiB torch allocated, 0.9 GiB nvidia-smi.
The cache now holds 283,580 pairs (LF0's 210,982 + 72,598 matched in this phase: seed 0's R1 and R2 candidates and answered pairs).

Pairs needed per seed (candidate unit pairs at R2–R4 plus all answered pairs, R1 included, de-duplicated by image pair), from the M_FU states:

| seed | R1 | R2 | R3 | R4 | unique pairs | not in LF0 | already matched here | still to match | matching h @7.46/s | training h (E1, ep 10→50) | total GPU-h |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 1,250 | 95,127 | 58,317 | 38,808 | 193,502 | 147,750 | 72,598 | 75,152 | 2.80 | 12.39 | 15.19 |
| 1 | 1,250 | 102,101 | 60,225 | 38,834 | 202,410 | 155,931 | 0 | 155,931 | 5.81 | 15.26 | 21.07 |
| 2 | 1,250 | 97,891 | 58,220 | 39,284 | 196,645 | 150,585 | 0 | 150,585 | 5.61 | 12.45 | 18.06 |
| 3 | 1,250 | 99,100 | 57,333 | 38,287 | 195,970 | 149,362 | 0 | 149,362 | 5.56 | 14.34 | 19.91 |
| **sum** | | | | | | | | 531,030 | **19.78** | **54.44** | **74.22** |
| **deduplicated across seeds** | | | | | 604,686 unique | 502,278 | 72,598 | 429,680 | **16.01** | 54.44 | **70.44** |

- "new" counts are the pairs not already counted in an earlier round of the same seed. The columns R1–R4 show the new ones per round.
- **R3 and R4 are estimates.** They are taken from the M_FU states; the LF run diverges after R2 (1,227/1,250 questions differ at epoch 20), so its R3/R4 candidate sets will differ somewhat.
- Matching runs inside the training process (lazy fill at the refit), so the GPU hours add. Wall-clock per seed is training plus matching, about 15–21 h on one card, 4 seeds on 4 cards in parallel.
- **Control rerun of M_FU: not needed** (G-off passed bit-identically), 0 h.
- Training hours are the E1 logs' (shared cards); this phase's gate segments ran 2.66 h (G-off) and 3.87 h (G-on) for 10 epochs on contended cards, which brackets the E1 figure (2.9–4.5 h for resume10 → resume20) rather than contradicting it.
- **Total: about 70 GPU-h (74 with no cross-seed sharing), 4 runs × about 17.6 h × 1 card.** This exceeds the 20 GPU-h threshold, so it needs approval before any launch. Part B is not launched.

## Deviations from the prereg (all mine; none changes a rule)
1. **Part A was changed by your mid-turn message** (addendum 1): cached features for (a), (f); extraction only for (b), (d), (e) and DINOv2-L; no own extraction of (a)/(a2). Hashed before any result.
2. **First pipeline run failed in both gate segments** (30 attempts each) because my cache redirect left `BVRA/MegaDescriptor-L-224` out of the Hugging Face cache and the hub is offline. I copied the model (1.8 GB) and the missing torch checkpoints into the phaseV cache and ran only the two gate segments again, on two cards in parallel (`tools/partner_v/pipeline_b2.sh`). The failed attempts are kept in `/bhallukah/dd25007/phaseV/failed_first_attempt/`. The matching of that first run was valid and is reused (the cache is keyed by image pair and was verified against LF0 first).
3. **Two double-bookings of a card** by my own pipeline (two of my jobs on one card) in earlier launches, before the pipeline claimed cards explicitly. Both were caught, the partial output removed and the jobs restarted with claims. One broad `pkill` was attempted and refused by the permission check before anything ran; only my own PIDs (identified by working directory) were stopped afterwards.
4. **VRAM gate.** The pipeline started a job only on a card with at least the measured CR-E peak (31,010 MiB) + 2 GiB free, for the gates. No lock directory was used.
5. The extraction wall times and speeds are from shared cards; the (a) time is extrapolated from 2,048 images.

## Not measured, and why
- **Peak memory of the gate segments.** `measured_peak_gates.json` shows 16,674 MiB (nvidia-smi) and 14,416 MiB reserved for both G-off and G-on, identical to the MiB. The run is launched with `OOM_GUARD_BALLAST_GB=14`, so these numbers reflect the ballast and not the job's real peak; I do not use them. CR-E's measured peak for the same job (31,010 MiB) stays the figure for a launch gate.
- **Extraction peak, time or parameters of (f).** Extracted in idea-2, not recorded there; (f) is not label-free and cannot be nominated, so it was not re-measured.
- **Any mAP.** Part A is on merges recovered; Part B-prep has no training beyond a 10-epoch gate. No claim about final mAP of any view or of LF0 is made.
- **R3/R4 matching counts of a real LF run.** Only estimable from the M_FU states (above).
- **G-on across seeds.** The gates ran on seed 0 only, as specified. Seeds 1–3 were not gated.
- **The B verdict.** By design: M_FU stays frozen; Part B can only check the offline method (rule below).

## Pre-registered rule for the later Part B (from addendum 1, unchanged)
Exact two-sided permutation on per-seed macro mAP, 4+4 (minimum p = 0.0286), plus the paired per-seed Δ. NO FALSE KILL DETECTED iff M_LF − M_FU < +0.5 (if MDE > 0.5: "underpowered: cannot exclude effects up to 0.80 pp"). FALSE KILL iff Δ ≥ +0.5 and p < 0.05, in which case LF0 is reported as an optional add-on and the offline bars of the other killed ideas are re-examined. Otherwise INCONCLUSIVE. M_FU stays the frozen method for the paper whatever the result.

## Reproduce
```
source /bhallukah/dd25007/phaseV/env.sh        # caches under /bhallukah, PYTHONHASHSEED=0, CUBLAS_WORKSPACE_CONFIG=:4096:8
cd /storage/dd25007/AAS-ideas-v
$PY tools/partner_v/mde.py                      # -> mde.json
tools/partner_v/extract_all.sh                  # views b, dinos, dinob, dino (queue; --limit 2048 for in224)
bash tools/partner_v/run_simA.sh                # Part A simulation on the 12 K-R states + R1
$PY tools/partner_v/aggregate_A.py              # -> simA_summary.json, simA_tables.md (rule applied mechanically)
$PY tools/partner_v/b0_facts.py                 # -> b0.json
$PY tools/partner_v/pairs_per_round.py          # -> pairs_per_round.json
bash tools/partner_v/pipeline_b.sh              # matcher check, matching, gate segments (first run; matching reused)
bash tools/partner_v/pipeline_b2.sh             # the two gate segments again + checks (g_off_check, g_on_offline, g_on_check)
```
Gate segments: `tools/partner_v/run_segment.sh gate_off|gate_on <gpu> 0`; outputs under `/bhallukah/dd25007/phaseV/gates/g_{off,on}_s0_ep20/` (`g_off.json`, `g_on.json`). Flag: `train_al.py --merge-lf DIR` (`infra/lf_feature.py`, `infra/merge_fuse.py`); off = unchanged code path.
