# Phase E1.1 — the full method (FUSE\* ordering + yield routing), end to end: E1.0 selection test, gates, launch

Branch `e1-method` (from `0a28aef`). Code: `infra/merge_fuse.py` (new, default off), `tools/partner_e1/`. Heavy outputs: `/bhallukah/dd25007/phaseE1/` (`out/`, `gates/`, `logs/`, `runs/`, `state/`). Result of the runs: `reports/phaseE1_2_result.md` (written after the 8 runs finish).

## Pre-registered decision rules (verbatim, unchanged)

Macro mAP over 13 datasets, seeds 0–3, exact two-sided permutation test (70 splits). The pairs condition is that every seed's total pairs ≤ its C0 seed's total. For each comparison:
- **POSITIVE** if the difference ≥ +1.0 pp, p < 0.05 and the pairs condition holds;
- **NEGATIVE** if the difference < +0.5 pp;
- otherwise **inconclusive**.

Comparisons:
1. **M_FR vs C0:** does the method beat AAS?
2. **M_FR vs M_DINO (D3):** does the full method beat the best simple ranker? This is the main novelty claim.
3. **M_FU vs M_DINO:** the fusion effect.
4. **M_FR vs M_FU:** the routing effect.

Also report: the captured share of the D2 bound; micro mAP; per-dataset mAP for C0, M_DINO, M_FU and M_FR, with turtles listed individually; per-cycle merge counts and same-rates; for M_FR, per-cycle routing (B_k, s_k, batches, stop reason) and total pairs per seed.

E1.0 adoption rule (pre-registered): use FUSE_U-SEL in E1 if, at Q = 5,000, its pooled recovery ≥ FUSE_U − 1.0 pp (4-seed mean) **and** its SeaStarReID2023 recovery ≥ R_DINO − 5.0 pp; otherwise use FUSE_U.

## Summary

- **E1.0: FUSE_U-SEL is not adopted. FUSE\* = FUSE_U.** Its pooled recovery is fine (68.95 % vs 69.05 %, −0.09 pp) but its SeaStarReID2023 recovery is 36.6 %, **28.4 pp below R_DINO** (65.1 %); the safeguard never switched SeaStar away from the full model, so it did not help (below).
- **E1.3 gates 1, 2, 4 pass; gate 3 (smoke) passes** for both arms (one scope caveat on the smoke, below). 
- **E1.4: the 8 runs are launched** (see the status at the end of this report).

## E1.0 FUSE_U-SEL on the E0 setup (CPU)

Setup as E0: D1 epoch-50 states, seeds 0–3, the E0 simulator `DynLoop` (a copy of the `ask` loop with a re-plannable order), candidates = union of the 20 nearest same-dataset units by memory-bank and by DINOv2 centroid, the first 1,250 questions in R_DINO order, refit every 250 answers. `tools/partner_e1/e10.py`, tables `tools/partner_e1/e10_tables.py`.

FUSE_U-SEL, at every refit and for each species with ≥ 30 answers of each class: 5-fold out-of-fold AUC (`StratifiedKFold(5, shuffle=True, random_state=0)`) of the full logistic model on that species' own answers, and AUC of the DINOv2 cosine and of the memory-bank cosine (these have no fitted parameter: AUC computed directly on the species' answers); the scorer with the highest AUC (a tie goes to full, then dino) is used for that species until the next refit. A species that is not selected as "full" is scored by a one-feature logistic calibration of the chosen cosine, fitted on the species' answers (so that P(same) is comparable across species in the global order; my choice, the prompt did not specify it). Species below the threshold use the pooled logistic model with a species indicator, as in E0. The scorer functions take no ground truth: only feature rows, species and the answers.

**Regression.** The scorer classes now live in `infra/merge_fuse.py` (the in-run code). Run in E0's own loop with selection "full" they reproduce E0's FUSE_U exactly (recovered and wasted at Q = 1,250 / 2,500 / 3,750 / 5,000, all 4 seeds). Getting there needed one fix, which is a finding in itself: **the question order depends on the BLAS thread count.** The float32 centroid-cosine matrix product gives different last bits with 1 and 4 threads and the order has near-ties; on seed 1 the static R_DINO order recovers 424 merges at Q = 1,250 with 1 thread and 425 with 4 or 8 threads (seed 2 also differed). Everything E1 compares (E1.0 and the in-run code) is therefore computed single-threaded (`threadpool_limits(1)` inside `ask_fuse`, `OMP_NUM_THREADS=1` for the offline scripts), which reproduces E0's results exactly on all 4 seeds (I did not check what thread setting E0 ran with). The D3 runs were not single-threaded; their orders may differ in a few near-tie positions from a single-threaded recomputation, and I did not measure by how much.

### Recovery (merges recovered / needed merges) and wasted share, pooled, mean ± sd over 4 seeds, %

| method | Q=1,250 | Q=2,500 | Q=3,750 | Q=5,000 | wasted @1,250 | @2,500 | @3,750 | @5,000 |
|---|---|---|---|---|---|---|---|---|
| R_DINO | 22.6 ± 0.7 | 37.6 ± 0.8 | 48.5 ± 0.7 | 55.5 ± 0.8 | 67.2 ± 0.9 | 72.5 ± 0.6 | 76.1 ± 0.5 | 79.5 ± 0.5 |
| FUSE_U | 22.6 ± 0.7 | 51.7 ± 2.1 | 65.9 ± 0.6 | 69.0 ± 0.5 | 67.2 ± 0.9 | 61.8 ± 1.3 | 67.4 ± 0.7 | 74.4 ± 0.5 |
| FUSE_U_SEL | 22.6 ± 0.7 | 51.4 ± 1.6 | 65.8 ± 0.4 | 69.0 ± 0.6 | 67.2 ± 0.9 | 62.0 ± 1.1 | 67.5 ± 0.6 | 74.4 ± 0.5 |

Per seed at Q=5,000 (recovery %): R_DINO 54.8, 55.6, 55.2, 56.6; FUSE_U 68.3, 69.2, 69.3, 69.4; FUSE_U_SEL 68.2, 69.2, 69.0, 69.4

### Per dataset at Q=5,000: recovery % (mean over seeds) and wasted share %

| dataset | needed | R_DINO | FUSE_U | FUSE_U_SEL | SEL − FUSE_U pp | SEL − R_DINO pp | wasted R_DINO | wasted FUSE_U | wasted SEL | questions SEL |
|---|---|---|---|---|---|---|---|---|---|---|
| AmvrakikosTurtles | 5 | 95.0 | 95.0 | 95.0 | +0.0 | +0.0 | 60.0 | 60.0 | 60.0 | 14 |
| CatIndividualImages | 644 | 51.4 | 66.4 | 66.3 | -0.1 | +14.9 | 81.9 | 78.0 | 77.2 | 1800 |
| Chicks4FreeID | 66 | 65.1 | 79.0 | 79.9 | +0.9 | +14.8 | 78.1 | 70.2 | 79.6 | 290 |
| CowDataset | 41 | 92.0 | 92.0 | 92.0 | +0.0 | +0.0 | 63.7 | 59.3 | 59.1 | 92 |
| DogFaceNet | 466 | 34.5 | 65.1 | 64.9 | -0.2 | +30.5 | 39.7 | 63.3 | 62.5 | 811 |
| MPDD | 61 | 42.3 | 67.5 | 67.5 | +0.0 | +25.2 | 13.7 | 63.3 | 61.5 | 106 |
| MultiCamCows2024 | 190 | 69.3 | 83.2 | 82.8 | -0.4 | +13.6 | 86.2 | 79.8 | 79.2 | 766 |
| PolarBearVidID | 110 | 88.9 | 93.7 | 93.7 | +0.0 | +4.8 | 39.9 | 38.4 | 39.4 | 167 |
| PrimFace | 63 | 84.7 | 80.8 | 80.8 | +0.0 | -3.9 | 81.4 | 67.5 | 67.3 | 156 |
| ReunionTurtles | 18 | 84.4 | 86.9 | 86.9 | +0.0 | +2.5 | 87.5 | 87.2 | 87.2 | 119 |
| SeaStarReID2023 | 172 | 65.1 | 36.8 | 36.6 | -0.2 | -28.4 | 88.6 | 85.2 | 85.1 | 425 |
| SouthernProvinceTurtles | 40 | 68.0 | 91.1 | 91.1 | +0.0 | +23.0 | 79.4 | 82.6 | 83.0 | 231 |
| ZakynthosTurtles | 7 | 86.6 | 86.6 | 86.6 | +0.0 | +0.0 | 71.8 | 71.8 | 71.8 | 22 |

### Adoption rule (pre-registered), computed

{
 "R_DINO": 0.5554951508683761,
 "FUSE_U": 0.6904564935418532,
 "FUSE_U_SEL": 0.6895233987715821,
 "sel_minus_fuseu_pp": -0.09330947702711478,
 "cond1_pooled_ge_fuseu_minus_1": true,
 "seastar": {
  "R_DINO": 0.6506135993775062,
  "FUSE_U": 0.36782862063609745,
  "FUSE_U_SEL": 0.3663225965397119,
  "sel_minus_rdino_pp": -28.42910028377943
 },
 "cond2_seastar_ge_rdino_minus_5": false,
 "ADOPT_SEL": false,
 "FUSE_STAR": "FUSE_U",
 "per_seed_sel_minus_fuseu_pp": [
  -0.1630434782608714,
  0.0,
  -0.21019442984760994,
  0.0
 ]
}


**Reading.** (descriptive)
- Pooled, SEL and FUSE_U are indistinguishable (−0.09 pp; per seed −0.16 / 0.00 / −0.21 / 0.00). Per dataset the largest difference is +0.9 (Chicks4FreeID) and −0.4 (MultiCamCows2024).
- The condition that fails is SeaStarReID2023: R_DINO 65.1 %, FUSE_U 36.8 %, SEL 36.6 %. The out-of-fold AUC on the sea-star answers (those that R_DINO's order chose to ask) favours the full model in all 60 refits of the 4 seeds (full ≈ 0.92, memory-bank cosine ≈ 0.86, DINOv2 cosine 0.75–0.78), so the safeguard has nothing to switch: **AUC on the answered pairs does not predict the quality of the ordering over the whole candidate pool for this species.** Why is not tested here; one candidate explanation is that the answered pairs are the top of R_DINO's order (a selected sample), so a scorer that is good at separating inside that sample can still rank the unasked pairs worse. This is a hypothesis; no measurement in this phase tests it.
- Consequence for E1: **FUSE\* = FUSE_U**, which loses to R_DINO on SeaStarReID2023 (−28.4 pp offline) and on PrimFace (−3.9 pp) and is far ahead on DogFaceNet (+30.5), MPDD (+25.2), SouthernProvinceTurtles (+23.0), CatIndividualImages (+14.9), Chicks4FreeID (+14.8) and MultiCamCows2024 (+13.6). In the in-run arms SeaStar may be hurt the same way; D3's M_DINO is strongest exactly there (86.13 vs C0 78.94), so the M_FR vs M_DINO comparison can lose on SeaStar. This is stated before the runs, not after.

### Selected scorer per species per refit, seed 0 (FUSE_U-SEL)

'full' = the species' own logistic model; 'pooled' = species has fewer than 30 answers of one class (the number of answers per species is in `/bhallukah/dd25007/phaseE1/out/e10_s0.json`, key `FUSE_U_SEL_fits`; AUCs in `e10_tables.md`).

| refit after n answers | cat | chicken | chimpanzee | cow | dog | macaque | polar bear | sea star | sea turtle |
|---|---|---|---|---|---|---|---|---|---|
| 1250 | full | pooled | pooled | full | pooled | full | pooled | full | full |
| 1500 | full | pooled | pooled | full | pooled | full | pooled | full | full |
| 1750 | full | pooled | pooled | full | pooled | full | full | full | full |
| 2000 | full | pooled | pooled | full | dino | full | full | full | full |
| 2250 | full | pooled | pooled | full | full | full | full | full | full |
| 2500 | full | pooled | pooled | full | full | full | full | full | full |
| 2750 | full | pooled | pooled | full | full | full | full | full | full |
| 3000 | full | full | pooled | full | full | full | full | full | full |
| 3250 | full | full | pooled | full | full | full | full | full | full |
| 3500 | full | full | pooled | full | full | full | full | full | mem |
| 3750 | full | full | pooled | full | full | full | full | full | mem |
| 4000 | full | full | pooled | full | full | full | full | full | full |
| 4250 | full | full | pooled | full | full | full | full | full | full |
| 4500 | full | full | pooled | full | full | full | full | full | mem |
| 4750 | full | full | pooled | full | full | full | full | full | mem |

Over all refits of all 4 seeds: cat full 60/60; cow full 59, mem 1; macaque full 60; sea star full 60/60; sea turtle full 52, mem 4, pooled 4; dog pooled 13, full 46, dino 1; polar bear pooled 13, full 46, mem 1; chicken pooled 30, full 27, mem 3; chimpanzee pooled 60/60. A cosine-alone scorer was chosen in 10 of 540 species-refits (9 species × 15 refits × 4 seeds).

**Permuted-GT test (FUSE_U-SEL), all 4 seeds × 3 permutations = 12 runs:** with the real answers forced, the question sequence is identical to the unpermuted one in all 12; with free permuted-GT answers it is identical up to and including the first changed answer in all 12 (first divergence at question 6–14, first changed answer at question 1–5). The `fit` / `scores` signatures contain no ground-truth parameter.

## E1.1 Arms as built (pre-registered design, with the choices the prompt left open)

Both arms: cycle-0 cut 5,000; merge questions at cycles 1–4; medoid questions inside the unit's majority dataset; transitive closure over images and over units; per-seed hard cap = the C0 total (67,358 / 68,413 / 66,129 / 67,358); candidates = union of each unit's 20 nearest same-dataset units by memory-bank centroid and by DINOv2 centroid; ordering FUSE\* = FUSE_U. `--merge-queries fuse_u`; M_FR adds `--merge-routing yield`.

- **First 1,250 answers of a run are in R_DINO order** (the D3 `dino20` order: memory-bank 20-nearest candidates by DINOv2 cosine, as in E0), then the scorer is refitted on all answers the run has received so far (feature rows stored at asking time, accumulated across cycles in `logs/merge_fuse/hist_epoch*.npz`) and every 250 answers within a cycle; at later cycles the scorer is fitted at the start of the cycle. **Consequence to keep in mind: M_FU's cycle 1 has exactly 1,250 questions, so it is entirely R_DINO order; the fusion scorer first acts in M_FU's cycle 2.** In M_FR it acts in cycle 1 only if cycle 1 asks more than 1,250 questions.
- **Species of a unit** = majority species of its images (as E0; `pool_species.npy`, built from the pool metadata in the training pool order and checked by a path-list sha, sidecar like the DINO cache).
- If the candidate pool were exhausted the loop continues with the D3 tail (all other same-dataset pairs, centroid order); it was not used in any gate (`asked_outside_pool` = 0).
- **M_FR budget.** B_k = floor((cap − consumed − R_k)/(5 − k)) with R_1..R_4 = 14,719 / 7,025 / 2,723 / 0 (and 25,176 for the smoke test's cycle 0 only: the C_cut mean of cycle 1, 10,457, added to R_1); `consumed` = all human pairs including this cycle's ConSam answers and earlier merge answers. Batches of 250, the first always asked, continue while the last batch's same-rate ≥ s_k = share of "same" among ConSam's own answers of this cycle (ML / (ML + CL) of the pairs ConSam produced in the cycle); stop at B_k, or when a batch's rate < s_k. If ConSam produced no pairs s_k = 0. Under routing the ConSam budget of later cycles does **not** reserve 1,250 questions per remaining merge cycle (`reserve_after` returns 0), since R_k is the reserve; the hard cap still binds.
- **Logging (E1.2).** Per cycle `logs/merge_fuse/questions_epoch{E}.jsonl` (cycle, batch, unit ids, medoid images, dataset, species, scorer, P(same) or null in the R_DINO phase, answer), the `[merge-queries]` record with the routing decisions (B_k, s_k, R_k, batch same-rates, a partial last batch, stop reason), and the fitted per-species models of every refit; per cycle in `/bhallukah/dd25007/phaseE1/state/<arm>_s<seed>/epoch{E}/`: `labels_pre_merge.npy` (labels after ConSam's answers, before the merge answers), `memory_bank_f16.npy`, `models.pkl` (scorer after the last fit of the cycle, history included), `fits.json`.
- OOM guard (ballast 14 GiB, retry of the re-ranking call; resource handling, no effect on any number, tested in D4.1) is on from the first attempt; the 16 GiB gate, slot locks and "never a beca-al card" are unchanged.

## E1.3 Gates

1. **Offline equivalence — PASS, all 4 seeds.** `ask_fuse` (the in-run code: own feature builder, own question loop `Questioner`) is fed each E0 state (labels, features, C0 epoch-40 constraints, the state's rerank matrix, DINO cache, species) with the E1.0 FUSE_U answer stream forced. Its 5,000 questions (medoid image pairs, in order) are identical to E1.0's simulation (E0's `DynLoop`, E0's feature builder): seed 0 True, seeds 1–3 [True, True, True]; also with free ground-truth answers (answers and questions identical, 4/4), and its first 1,250 equal `infra/merge_oracle.ask(dino20)` (4/4).
2. **Permuted-GT — PASS, all 4 seeds × 3 permutations.** Forced real answers with permuted ground truth: question sequence identical to the unpermuted run (12/12); free permuted answers: identical through the first changed answer (12/12).
3. **Smoke test — PASS** (merge step forced at cycle 0, `--merge-cycles 0`, seed 0, stopped right after the merge step; `gates/smoke_M_FU`, `gates/smoke_M_FR`; 0.40 GPU-h of the 2 GPU-h cap, two cards of about 15 min each).

| | M_FU | M_FR |
|---|---|---|
| questions asked | 1,250 | 980 |
| same / different | 893 / 357 | 754 / 226 |
| cross-dataset / self / implied / repeated | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| answers equal ground truth | 1,250 / 1,250 | 980 / 980 |
| consumed after the merge step (cap 67,358) | 38,532 | 38,262 |
| units before → after | 6,637 → 5,885 | 6,637 → 6,004 |
| candidate pairs (union / memory-bank-20 only) | 171,075 / 105,506 | 171,075 / 105,506 |
| scorer used for the questions | R_DINO for all 1,250 | R_DINO for all 980 |
| scorer per species after the last fit of the cycle | sea star, sea turtle: full (species model); other 7 species: pooled | same |
| order uses GT | False | False |

M_FR routing log (cycle 0, smoke-only R_0 = 25,176): consumed before = 37,282 (12,078 ML + 25,204 CL), B_0 = floor((67,358 − 37,282 − 25,176)/5) = 980, s_0 = 0.3240; batch same-rates 0.908 / 0.828 / 0.688, a partial last batch of 230 with rate 0.6435; stop reason = B_k reached. M_FR's 980 questions are exactly the first 980 of M_FU's (same order, same answers). The monitor checks were run by `tools/partner_e1/smoke_check.py`, which rebuilds ConSam's cycle-0 pairs from M_B seed 0's epoch-10 resume file (accepted because their sha256 equals the smoke run's pre-merge `[record]` sha) since a smoke run writes no resume file.

**Scope of the smoke test.** With only one cycle and fewer than 1,250 answers in the history, both arms ask in R_DINO order throughout, so the smoke test does not exercise the scorer-ordered path inside `train_al.py`. That path is covered by gate 1 (same code, offline) and by `tools/partner_e1/cycle_test.py`: `cycle_step` (the function `train_al.py` calls) run for two consecutive cycles (epochs 10, 20) on the E0 seed-0 state, with and without routing: the history file written at epoch 10 is read at epoch 20, the scorer is used from the first question of cycle 2 (`first_scorer` = full), B_k follows the formula (3,909 at consumed 37,000; 7,277 at consumed 38,500), the question log has as many lines as questions asked, the state files are written, and the cap assertion holds. The first real use of the scorer inside a training run is therefore at epoch 20 of M_FU and M_FR (earlier in M_FR if cycle 1 exceeds 1,250 questions); an error there would show as a crashed attempt.

4. **D3 path unchanged — PASS.** `git diff 05253b6 -- infra/merge_oracle.py` changes three places and none is in `order_pairs`, `ask` or the `oracle20` / `centroid20` / `dino20` code: `MODES` gains `fuse_u`, `fuse_sel`; `check_args` validates `--merge-routing`; `reserve_after` returns 0 only when `--merge-routing yield`. `infra/resume.py`: `merge_routing`, `merge_species_cache` added to the key arguments. `train_al.py`: new flags (`--merge-routing`, `--merge-species-cache`, `--merge-state-dir`), the DINO cache is also loaded for the fuse modes, and a dispatch to `cycle_step` for the fuse modes; with the flags off nothing runs differently (`python train_al.py --help` works; I did not re-run a C0 gate for this commit).

## Launch (E1.4)

Commit `3f6f491` launched with `tools/partner_e1/launch_e1.sh` (M_FU and M_FR × seeds 0–3, interleaved in the queue, detached, resumable, slot-locked, 16 GiB gate), `tools/partner_e1/relaunch_failed.sh` (continues any run whose wrapper died or gave up, without a round limit, from its newest resume file) and `tools/partner_e1/watch.sh` (monitor every 20 min; exits on a kill flag, a stalled attempt log, 230 GPU-h of card-held time, or all eight runs done). Monitor: `tools/partner_e1/monitor.py` → `reports/phaseE1_monitor.md`; kill conditions are D3's (invalid / implied / repeated / self pair, consumed over cap, order reading ground truth, wrong mode, DINO sha, merge count ≠ 1,250 for M_FU without exhausted candidates) plus: total pairs ≤ cap, M_FR's questions never above B_k, B_k equal to the formula from the logged `consumed_before`, and the per-question log length equal to the questions asked. Load-driven cost is not a kill reason.

**Status at 2026-10-26 18:16 (+05:30): all 8 runs launched, attempt 0 of each running, no crash yet.** Launch times and cards: M_FU s0 18:02 GPU 0; M_FR s0 18:04 GPU 1; M_FU s1 18:05 GPU 2; M_FR s1 18:07 GPU 3; M_FU s2 18:09 GPU 4; M_FR s2 18:10 GPU 5; M_FU s3 18:12 GPU 6; M_FR s3 18:13 GPU 7. Run dirs `/bhallukah/dd25007/phaseE1/runs/{M_FU,M_FR}/s{0..3}`; launcher, relauncher and watcher logs in `/bhallukah/dd25007/phaseE1/logs/`. GPU-h so far: smoke tests 0.40 (the phase budget counts the 8 runs' card-held time against the 230 GPU-h stop rule; the smoke tests are reported separately). D3's 8 runs took 205 GPU-h under heavy card sharing; the first merge cycle (epoch 10) is the first point at which M_FU / M_FR run their merge step.

## Not measured, and why

- In-run performance of the scorer: that is what the 8 runs measure; E1.0 is offline and cannot promote anything.
- Why FUSE_U loses on SeaStarReID2023 and PrimFace (and why out-of-fold AUC on the answered pairs does not flag it): not isolated, no experiment varies one factor. The selected-sample explanation above is a hypothesis.
- Variants not run because the prompt fixes the arms: FUSE_U-SEL in-run, other thresholds for the safeguard, other R_k or s_k rules, the candidate union without the R_DINO start, more than 4 seeds.
- The effect of the BLAS thread count on the D3 runs' question order (single-threaded recomputation vs the multi-threaded runs): not measured.
- `scripts/test_gpu_locks.py` cannot run (it creates its test directory under `/scratch/dd25007`, which no longer exists on this node); slot locks are used through `BECA_LOCK_DIR=/bhallukah/dd25007/gpu_locks` as in D3 and D4. Not related to this phase's code.
- A C0 bit-identity gate for the E1 code with all flags off was not re-run; the changes are guarded by the new flags (see gate 4).
