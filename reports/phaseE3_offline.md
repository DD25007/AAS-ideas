# Phase E3 — the two measured scorer faults, tested offline on the real E1 states (CPU only)

Branch `e3-scorer-fix` (from `dfdbf88`). Code: `tools/partner_e3/` (`e3lib.py` test bed and variants, `run_state.py`, `e3_tables.py`, `diag_repro.py`). Outputs: `/bhallukah/dd25007/phaseE3/out/` (`state_s<seed>_ep<epoch>.json` per state, `tables.md`, `e3_summary.json`, `diag_repro.json`). No GPU was used, no GPU lock was taken, nothing of Phase LF0 was touched. All scorers and the question loop ran single-threaded (as in E1).
**Offline results can only kill a variant, never promote one.** Nothing here is a mAP.

## Provenance and test bed

- **States:** the 12 saved E1 **M_FU** merge states of cycles 2, 3 and 4 (epochs 20, 30, 40) of seeds 0–3: the labels the merge step received (`labels_pre_merge.npy`), the float16 memory bank, the ML/CL lists *before* the cycle's merge answers (from `resume_epoch{E}.pth` minus the cycle's tails), and the run's answer history of the earlier cycles as stored in `hist_epoch{E}.npz` (1,250 / 2,500 / 3,750 answers at cycles 2 / 3 / 4), available to the fit before the first question.
- **Same as the run:** M_FU candidate rule (union of each unit's 20 nearest same-dataset units by memory-bank and by DINOv2 centroid; D3 DINOv2 cache sha `5775d02b…`), features, closure over images and units (`infra.merge_fuse.Questioner`), medoids inside the unit's majority dataset, ground truth only in the answer step, refit every 250 answers.
- **Approximations (applied to every arm, so comparisons are internal):**
  - `minlink_rerank` comes from the E2 **CPU recomputation** of the rerank matrix (12 new matrices for the M_FU states; the run's own matrix was never saved); the cosines come from the **float16** bank.
  - The medoid image of every unit that the real run asked in that cycle is set to the **logged image** (a size-2 unit's medoid is an exact tie that float16 cannot resolve, E2.1); other size-2 units keep the recomputed choice.
  - Cycles are simulated **independently**, each from the real M_FU state of that cycle (the simulated answers do not feed the next cycle).
- **One simulated cycle = 1,250 questions answered by ground truth.** *Merges recovered* = the drop in the number of ground-truth fragments, i.e. Σ over GT identities of (number of distinct units holding the identity − 1), after joining the units that the ML pairs and the "same" answers connect (free merges by transitivity included); per species it is the same sum over the identities of the species' datasets. *Cliffs* = 250-question batches with same-rate < 0.10 (5 per simulated cycle).
- **Reference rows on the same states:** FUSE_U (= `infra.merge_fuse`, selection `full`), R_DINO order (`dino20`), memory-bank order B (`centroid20`), ORACLE (`oracle20`), all through the same closure.

### Variants and rule (pre-registered in the prompt; unchanged)

- **V1 POOL100:** FUSE_U, but a species model only when the species has ≥ 100 answers in its minority class; otherwise the pooled model with species indicators.
- **V2 PARTIAL:** one logistic model on all answers with species indicators and species × feature interactions; the interaction terms carry an extra L2 penalty C = 0.1 against the main effects' C = 1 (implemented by scaling the interaction columns by √0.1, the same as a 10× stronger penalty on their coefficients; solver and settings as FUSE_U: lbfgs, `max_iter` 2000, standardised features); no gate, no separate species models.
- **V3 ALLOC (on V1):** the 1,250 questions in batches of 50. Per species Beta(1 + same, 1 + different) from that species' merge answers so far in the run (history of all earlier cycles + this cycle); the batch goes to the species with the highest Thompson draw (a batch is completed from the next-highest draws if that species has no more askable pairs); only species with remaining candidates are eligible; inside a species by V1's P(same); `numpy.random.default_rng(train_seed)` re-created for every simulated cycle.
- **V4 ALLOC (on V2):** as V3, inside a species by V2's P(same).
- Every variant refits after every 250 answers (and once before the first question).

Adoption rule, verbatim: a variant **earns the end-to-end arm** only if all of these hold: (1) total merges recovered over cycles 2–4 are ≥ FUSE_U's **on every seed**, and the 4-seed mean is ≥ FUSE_U × 1.05; (2) SeaStar merges recovered (summed over cycles 2–4, mean over seeds) ≥ 0.8 × R_DINO's on the same states; (3) cliffs total over the 12 seed-cycles ≤ half of FUSE_U's. If more than one variant passes, take the one with the highest mean total recovery. If none passes, say so; M_FU stays the method.

## Result

**No variant passes. M_FU stays the method.** V1 passes conditions 1 and 3 and fails 2 (SeaStar); V2 passes 1 and fails 2 and 3; V3 and V4 fail all of 1 and 2.

## Checks

### Reproduction: does FUSE_U on this test bed reproduce the logged M_FU questions?

Not exactly. Same position in the question sequence: **11,227 of 15,000** (75 %); same *set* of pairs: **14,935 of 15,000** (99.6 %). **None of the 12 states is identical**; the first divergence is at question 65 at the earliest and 158 at the median. Wherever the pair is the same, the answer is the same (12 of 12 states). The batch same-rates of the simulated FUSE_U show the same collapses as the logged M_FU, and its three cliff batches (seed 2 cycle 2: 0.004; seed 3 cycle 2: batch 3, 0.0; seed 3 cycle 3: batch 2, 0.0) are exactly the three logged M_FU batches below 0.10.

| seed | cycle | positions equal (of 1,250) | first divergence | same unordered pairs (of 1,250) |
|---|---|---|---|---|
| 0 | 2 | 743 | 452 | 1,244 |
| 0 | 3 | 756 | 129 | 1,234 |
| 0 | 4 | 1,139 | 135 | 1,250 |
| 1 | 2 | 775 | 435 | 1,232 |
| 1 | 3 | 1,120 | 152 | 1,250 |
| 1 | 4 | 1,211 | 165 | 1,250 |
| 2 | 2 | 1,163 | 152 | 1,250 |
| 2 | 3 | 1,202 | 258 | 1,250 |
| 2 | 4 | 759 | 240 | 1,242 |
| 3 | 2 | 1,193 | 65 | 1,249 |
| 3 | 3 | 481 | 143 | 1,240 |
| 3 | 4 | 685 | 205 | 1,244 |

**Where the divergence comes from** (`diag_repro.py`, 4 states): replacing the CPU `minlink_rerank` of the pairs the real run asked by the run's stored value moves the first divergence later but does not remove it (seed 0 cycle 2: 452 → 537; seed 1 cycle 2: 435 → 728; seed 3 cycle 3: 143 → 143; seed 2 cycle 4: 240 → 489); replacing all seven stored features of the asked pairs gives an **exact reproduction (1,250 of 1,250, set 1,250) in 2 of 4 states** (seed 3 cycle 3 and seed 2 cycle 4) and first divergences at 625 and 728 in the other two (set overlap 1,244 and 1,233). So the divergence is the approximated features (float16 bank, CPU rerank), mostly in the order of near-tied pairs; it is not a different scoring rule. I did not remove it further.

### Same loop as the infrastructure; permuted GT (seed 0, cycles 2–4)

- The loop of this test bed (FUSE_U) gives the **identical** question and answer sequences as `infra.merge_fuse.ask_fuse` called with the same inputs (medoid override applied to both): 3 of 3 states.
- **Permuted ground truth under teacher forcing:** for FUSE_U and V1–V4, with the ground-truth labels permuted (two permutations) and the answers forced to the real stream, the question sequence is **identical** to the unpermuted run in all 3 states × 5 variants × 2 permutations (30 of 30). The ground truth enters only through the answer.

## Per variant (mean ± sd over the 12 seed-cycles)

| arm | merges recovered per cycle | "same" share % | cliffs (12 seed-cycles) | recovered per seed, cycles 2–4 summed (s0 / s1 / s2 / s3) | mean of the per-seed sums |
|---|---|---|---|---|---|
| FUSE_U | 756.8 ± 180.9 | 59.7 ± 14.4 | 3 | 2,215 / 2,370 / 2,315 / 2,182 | 2,270.5 |
| V1 POOL100 | 824.3 ± 237.2 | 64.9 ± 18.8 | **0** | 2,462 / 2,487 / 2,471 / 2,472 | **2,473.0** |
| V2 PARTIAL | 800.8 ± 208.4 | 63.2 ± 16.5 | 3 | 2,358 / 2,579 / 2,340 / 2,333 | 2,402.5 |
| V3 ALLOC (V1) | 723.3 ± 223.6 | 57.1 ± 17.6 | 0 | 2,089 / 2,313 / 2,155 / 2,123 | 2,170.0 |
| V4 ALLOC (V2) | 727.9 ± 224.1 | 57.5 ± 17.6 | 0 | 2,056 / 2,357 / 2,173 / 2,149 | 2,183.8 |
| R_DINO order | 426.5 ± 154.1 | 33.0 ± 12.0 | 0 | 1,217 / 1,339 / 1,289 / 1,273 | 1,279.5 |
| B (memory bank) | 596.1 ± 197.8 | 46.4 ± 15.4 | 4 | 1,732 / 1,852 / 1,799 / 1,770 | 1,788.2 |
| ORACLE | 989.2 ± 224.3 | 77.7 ± 17.5 | 5 | 2,927 / 2,983 / 2,974 / 2,987 | 2,967.8 |

Fragments to remove at the cycle start (all species): 2,986 / 3,303 / 3,102 / 3,142 (cycle 2, seeds 0–3), 1,939 / 2,066 / 1,956 / 1,910 (cycle 3), 1,065 / 1,127 / 1,116 / 1,108 (cycle 4). Mean merges recovered **by cycle** (4 seeds): FUSE_U 866.5 / 881.0 / 523.0; V1 1,068.2 / 882.8 / 522.0; V2 958.5 / 915.2 / 528.8; V3 984.5 / 709.5 / 476.0; V4 975.5 / 743.0 / 465.2; R_DINO 604.0 / 429.8 / 245.8; ORACLE 1,150.2 / 1,131.2 / 686.2. V1's advantage over FUSE_U is in **cycle 2** (+202 per state; positive in all four seeds: +281, +167, +156, +203 — exact per-state values in the last table); in cycles 3 and 4 it is equal to FUSE_U within 2 merges on average (cycle 3 per seed: −31, −47, −4, +89).
Cliffs: FUSE_U 3 (the three above), V2 3 (all three the **first batch of cycle 2** at same-rate 0.000, seeds 0, 2, 3), B 4, ORACLE 5, V1 / V3 / V4 / R_DINO 0. V1's lowest batch same-rate over all 12 states is 0.188 (FUSE_U: 0.000).

Per state (merges recovered / cliffs):

| seed | cycle | needed | FUSE_U | V1 | V2 | V3 | V4 | R_DINO | B | ORACLE |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2 | 2,986 | 761 / 0 | 1,042 / 0 | 899 / 1 | 931 / 0 | 924 / 0 | 564 / 0 | 754 / 0 | 1,151 / 0 |
| 0 | 3 | 1,939 | 931 / 0 | 900 / 0 | 918 / 0 | 687 / 0 | 691 / 0 | 420 / 0 | 618 / 0 | 1,117 / 0 |
| 0 | 4 | 1,065 | 523 / 0 | 520 / 0 | 541 / 0 | 471 / 0 | 441 / 0 | 233 / 0 | 360 / 0 | 659 / 2 |
| 1 | 2 | 3,303 | 905 / 0 | 1,072 / 0 | 1,103 / 0 | 976 / 0 | 982 / 0 | 639 / 0 | 854 / 0 | 1,158 / 0 |
| 1 | 3 | 2,066 | 937 / 0 | 890 / 0 | 946 / 0 | 841 / 0 | 880 / 0 | 452 / 0 | 644 / 0 | 1,138 / 0 |
| 1 | 4 | 1,127 | 528 / 0 | 525 / 0 | 530 / 0 | 496 / 0 | 495 / 0 | 248 / 0 | 354 / 1 | 687 / 1 |
| 2 | 2 | 3,102 | 916 / 1 | 1,072 / 0 | 910 / 1 | 1,037 / 0 | 1,003 / 0 | 622 / 0 | 820 / 0 | 1,142 / 0 |
| 2 | 3 | 1,956 | 877 / 0 | 873 / 0 | 905 / 0 | 632 / 0 | 707 / 0 | 414 / 0 | 621 / 0 | 1,139 / 0 |
| 2 | 4 | 1,116 | 522 / 0 | 526 / 0 | 525 / 0 | 486 / 0 | 463 / 0 | 253 / 0 | 358 / 2 | 693 / 1 |
| 3 | 2 | 3,142 | 884 / 1 | 1,087 / 0 | 922 / 1 | 994 / 0 | 993 / 0 | 591 / 0 | 820 / 0 | 1,150 / 0 |
| 3 | 3 | 1,910 | 779 / 1 | 868 / 0 | 892 / 0 | 678 / 0 | 694 / 0 | 433 / 0 | 607 / 0 | 1,131 / 0 |
| 3 | 4 | 1,108 | 519 / 0 | 517 / 0 | 519 / 0 | 451 / 0 | 462 / 0 | 249 / 0 | 343 / 1 | 706 / 1 |

## Per species (sum over cycles 2–4, mean over the 4 seeds)

**SeaStarReID2023 (sea star)** — 608 fragments to remove at the three cycle starts together (mean over seeds)

| arm | questions | same-rate % | merges recovered |
|---|---|---|---|
| FUSE_U | 129 | 73 | 94.5 |
| V1 | 182 | 76 | 138.8 |
| V2 | 245 | 61 | 149.5 |
| V3 | 25 | 22 | 5.5 |
| V4 | 12 | 36 | 4.5 |
| R_DINO | 1,333 | 19 | 251.2 |
| B | 310 | 54 | 167.0 |
| ORACLE | 347 | 89 | 310.2 |

Per cycle (mean of 4 seeds) SeaStar merges recovered: cycle 2: FUSE_U 41.8, V1 87.8, V2 79.2, V3 0.0, V4 0.0, R_DINO 149.0; cycle 3: 36.5 / 35.5 / 49.5 / 0.0 / 0.0 / 69.2; cycle 4: 16.2 / 15.5 / 20.8 / 5.5 / 4.5 / 33.0. V1's SeaStar sums per seed: 122 / 147 / 136 / 150 against R_DINO's 230 / 297 / 240 / 238 and FUSE_U's 72 / 100 / 120 / 86.

**CatIndividualImages (cat)** — 1,812 fragments

| arm | questions | same-rate % | merges recovered |
|---|---|---|---|
| FUSE_U | 1,441 | 53 | 791.5 |
| V1 | 1,251 | 60 | 783.2 |
| V2 | 1,390 | 53 | 761.8 |
| V3 | 792 | 72 | 594.0 |
| V4 | 754 | 71 | 555.8 |
| R_DINO | 553 | 77 | 463.5 |
| B | 1,313 | 37 | 518.8 |
| ORACLE | 1,094 | 65 | 754.5 |

**All species: merges recovered / questions**

| species | FUSE_U | V1 | V2 | V3 | V4 | R_DINO | B | ORACLE |
|---|---|---|---|---|---|---|---|---|
| cat | 792 / 1,441 | 783 / 1,251 | 762 / 1,390 | 594 / 792 | 556 / 754 | 464 / 553 | 519 / 1,313 | 754 / 1,094 |
| chicken | 99 / 172 | 117 / 164 | 100 / 131 | 139 / 302 | 138 / 290 | 46 / 60 | 107 / 168 | 154 / 174 |
| chimpanzee | 18 / 24 | 20 / 26 | 17 / 22 | 26 / 145 | 26 / 146 | 20 / 36 | 10 / 20 | 16 / 17 |
| cow | 371 / 534 | 406 / 681 | 390 / 544 | 322 / 640 | 330 / 655 | 189 / 890 | 520 / 839 | 848 / 969 |
| dog | 627 / 950 | 724 / 1,007 | 734 / 1,076 | 849 / 1,303 | 897 / 1,350 | 62 / 63 | 230 / 710 | 473 / 690 |
| macaque | 75 / 108 | 82 / 156 | 73 / 104 | 99 / 329 | 97 / 330 | 79 / 288 | 60 / 139 | 84 / 108 |
| polar bear | 164 / 224 | 184 / 245 | 157 / 199 | 134 / 215 | 136 / 211 | 111 / 198 | 155 / 210 | 246 / 267 |
| sea star | 94 / 129 | 139 / 182 | 150 / 245 | 6 / 25 | 4 / 12 | 251 / 1,333 | 167 / 310 | 310 / 347 |
| sea turtle (4 datasets) | 30 / 169 | 18 / 37 | 19 / 39 | 0 / 0 | 0 / 0 | 58 / 329 | 20 / 40 | 81 / 84 |

### Share of the cycle's 1,250 questions per species, against M_DINO's logged share for the same seed and cycle (mean over the 12 seed-cycles, %)

| species | M_DINO (logged) | FUSE_U | V1 | V2 | V3 | V4 | R_DINO | B | ORACLE |
|---|---|---|---|---|---|---|---|---|---|
| sea star | **29.2** | 3.4 | 4.9 | 6.5 | 0.7 | 0.3 | 35.6 | 8.3 | 9.2 |
| cat | 18.9 | 38.4 | 33.4 | 37.1 | 21.1 | 20.1 | 14.8 | 35.0 | 29.2 |
| cow | 27.8 | 14.2 | 18.2 | 14.5 | 17.1 | 17.5 | 23.7 | 22.4 | 25.8 |
| dog | 3.3 | 25.3 | 26.9 | 28.7 | 34.8 | 36.0 | 1.7 | 18.9 | 18.4 |
| chimpanzee | 8.1 | 0.6 | 0.7 | 0.6 | 3.9 | 3.9 | 1.0 | 0.5 | 0.5 |
| polar bear | 5.9 | 6.0 | 6.5 | 5.3 | 5.7 | 5.6 | 5.3 | 5.6 | 7.1 |
| sea turtle (4 datasets) | 4.9 | 4.5 | 1.0 | 1.0 | 0.0 | 0.0 | 8.8 | 1.1 | 2.2 |
| chicken | 1.9 | 4.6 | 4.4 | 3.5 | 8.0 | 7.7 | 1.6 | 4.5 | 4.6 |
| macaque | 0.0 | 2.9 | 4.1 | 2.8 | 8.8 | 8.8 | 7.7 | 3.7 | 2.9 |

(M_DINO's own questions and answers come from its logged per-dataset counts; the simulated arms are on the M_FU states, so the M_DINO column describes what M_DINO asked on its own states.)

## Decision table (adoption rule applied mechanically)

| variant | 1a. recovered ≥ FUSE_U on every seed (per-seed sums, variant vs FUSE_U) | 1b. mean ≥ 1.05 × FUSE_U | 2. SeaStar recovered ≥ 0.8 × R_DINO's | 3. cliffs ≤ half of FUSE_U's | earns the arm |
|---|---|---|---|---|---|
| V1 | **yes** (2,462 / 2,487 / 2,471 / 2,472 vs 2,215 / 2,370 / 2,315 / 2,182) | **yes** (2,473.0 vs 2,384.0) | **no** (138.8 vs 0.8 × 251.2 = 201.0) | **yes** (0 vs 3) | **no** |
| V2 | yes (2,358 / 2,579 / 2,340 / 2,333) | yes (2,402.5 vs 2,384.0) | **no** (149.5 vs 201.0) | **no** (3 vs 3) | **no** |
| V3 | **no** (2,089 / 2,313 / 2,155 / 2,123) | no (2,170.0 vs 2,384.0) | **no** (5.5 vs 201.0) | yes (0 vs 3) | **no** |
| V4 | **no** (2,056 / 2,357 / 2,173 / 2,149) | no (2,183.8 vs 2,384.0) | **no** (4.5 vs 201.0) | yes (0 vs 3) | **no** |

**Verdict: no variant passes; M_FU stays the method.** (V1 comes closest: +8.9 % total merges over FUSE_U on every seed and no cliff, but its SeaStar recovery is 55 % of R_DINO's, against the 80 % required.)

## What the numbers show (descriptive)

- **Fault 1 (young species models):** V1, which keeps the pooled model until a species has 100 minority answers, has no cliff in 12 simulated cycles (FUSE_U 3, V2 3) and recovers more merges than FUSE_U in cycle 2 on all four seeds. The gain is limited to cycle 2: in cycles 3 and 4 V1 and FUSE_U recover the same number of merges within a few (mean difference +1.8 and −1.0; per seed in cycle 3 from −47 to +89). Why is not examined. V2, with no gate, still has a cycle-2 first-batch cliff in 3 of 4 seeds, so shrinking the species effects with an extra L2 penalty did not remove that fault in this test.
- **Fault 2 (cross-species allocation):** the Thompson allocation on top of V1 / V2 did the opposite of what was intended for SeaStar: it asked 0.7 % / 0.3 % of the questions on SeaStar (FUSE_U 3.4 %, M_DINO 29.2 %). Measured on the same states, the species' posterior mean at the cycle start (history of all earlier cycles, cycle 1 in R_DINO order included) is 0.58 for sea star against 0.76 for cat, 0.81 cow, 0.88 dog, 0.88 chimpanzee, 0.89 chicken, 0.90 macaque and 0.22 for sea turtle; the draws followed these means (sea turtle got 0 questions in V3 / V4). The allocation raised dog, chicken, chimpanzee and macaque questions and lowered total recovery (V3 2,170, V4 2,184 vs FUSE_U 2,271).
- **SeaStar under ordering only:** R_DINO's order recovers the most SeaStar merges of the non-oracle arms (251 per seed over cycles 2–4, 1,333 questions) at a "same" rate of 19 %; the fused scorers with 129–245 questions recover 94–150 (same-rates 61–76 %); ORACLE recovers 310 with 347 questions. So on these states FUSE_U asks far fewer SeaStar questions (3.4 % of the budget) than R_DINO (35.6 %) and recovers fewer SeaStar merges (94.5 vs 251.2); this test does not say how much of that is the number of questions and how much their order.

## Not measured, and why

- **mAP.** Nothing was trained; merges recovered is a proxy, and the rule is on the proxy. An offline result cannot promote a variant.
- **Chained cycles.** Each cycle starts from the real M_FU state; V1's answers would change later states, labels and histories, which is not simulated.
- **Exactness of the test bed.** FUSE_U reproduces the logged questions in 75 % of positions and 99.6 % of pairs (above); the remaining difference is traced to the float16 bank and the CPU rerank (exact reproduction in 2 of 4 diagnosed states when the asked pairs' stored features are used). The comparisons are between arms on this same approximate bed.
- **Sampling variance of the Thompson allocation:** one draw stream per simulated cycle (seed = the train-seed), no repeats.
- **Other settings.** The gate 100, the interaction penalty C = 0.1, batches of 50, the Beta(1,1) prior and the 250-answer refit were fixed in advance and not varied; whether a different SeaStar-protecting rule (e.g. a floor on a species' share of the questions, or a prior built from earlier cycles' R_DINO phase) would pass condition 2 is not tested here and would need its own pre-registration.
- **Why V2's first batch still collapses**, and whether the SeaStar loss of the fused scorers is the ordering of SeaStar pairs or the number of SeaStar questions: not separated.
- **R_DINO as the SeaStar yardstick** is the order of M_DINO's first 1,250 on the M_FU states, not a run of M_DINO; M_DINO's own SeaStar recoveries (D3) have no saved states.
