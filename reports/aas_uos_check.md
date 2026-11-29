# AAS over-segmentation pool (U_os): what the code does, and what it covers (C0 seed 0, M_FU seed 0)

CPU only, nothing in any run directory was written. Code: `tools/aas_uos/` (`c0_cycle.py`, `mfu_cover.py`, `tables.py`); raw JSON in `/bhallukah/dd25007/aas_uos/`. Sampler = `spcl/sampling/consistency.py` (the file `train_al.py:43` imports).

## Read this first

- **Parts 1 and 2 are read from the code** and are exact (the U_os lines of the sampler were also re-derived and equal the sampler's own list in all 4 cycles).
- **Part 3 is measured on a proxy state, not on the exact state of the run.** The run saves no state at the *start* of epochs 10/20/30/40 (where `select` ran, `train_al.py:431-461`); `resume_epoch<e>.pth` holds the memory bank at the *end* of epoch `e`, i.e. after one epoch of training on the cycle's own answers. I used that bank (plus the ML/CL prefix that was in force at the start of the cycle, checked against the logged `ml_sha256`/`cl_sha256` of the previous cycle) and recomputed the Jaccard rerank on the CPU (`tools/partner_e2/rerank_cpu.py`). The real `ConsistencySampling.select` (text-patched only to stash its locals at the return, as `tools/fragment_sim/common.make_probe` does) ran on it with the run's budget n = 42,289.
- **How good is the proxy?** Aggregates agree with the run's own logged numbers (T1: regions 1019/1286/1109/996 vs logged 1021/1386/1074/969; images in regions within 2.1% in every cycle; size of U_os 618/822/655/500 vs logged 650/978/621/512; size of U_us 7-14% below logged). **Pair identity does not carry over:** only 10-13% of the pairs the run actually asked lie in the pairs my recomputed pool would ask (T4). So every "recomputed" number below is the statistic of a state equivalent to the real one in aggregate, not the real pools. Where the log gives an exact number, I give it and mark it *exact*. A second proxy (bank of epoch `e-10`) fits worse (regions 1444/1284/1043 vs logged 1386/1074/969; overlap 236-620 pairs) and is used only as a sensitivity check (end of Part 3).
- The CLAUDE.md note that `cycle`/`consumed_this_cycle` in `[record]` restart after a resume applies: I use `epoch` and the differences of `ml_total + cl_total`.

## 1. How regions are formed (consistency.py)

| question | answer | where |
|---|---|---|
| What is a region? | A connected component of the bipartite graph whose nodes are DBSCAN clusters (`labels_dbscan`) and FINCH clusters, with an edge for every (DBSCAN, FINCH) pair whose IoU is neither 0 nor 1. S_k = the union of the *DBSCAN* clusters of the component. | graph 123-131, components 133-143, S_k 147-152 |
| Is a cluster on which DBSCAN and FINCH agree exactly (IoU = 1) part of a region? | **No.** Pairs with `iou == 0 or iou == 1` are skipped (line 127), so an identical cluster pair never becomes a node (a node exists only if some edge with 0 < IoU < 1 touches it; an IoU-1 cluster has IoU 0 with every other cluster of the other partition). It is in no region and gets no medoid. | 126-131 |
| Does a region have a medoid? | One per region, never per cluster: `argmin` of the summed rerank distance to all images of S_k. | 302-307 |
| Singletons? | DBSCAN noise is turned into singleton clusters (line 80), so a singleton is a cluster like any other. It is left out iff FINCH also has it as a singleton (IoU 1); T1 shows left-out DBSCAN and FINCH clusters are the same number and the same singletons (297/548/569/525 = 297/548/569/525). If FINCH merges it into a larger cluster it is in a region, but it is not the medoid unless it happens to minimise the summed distance (T1: 481-706 medoids per cycle do sit in a DBSCAN singleton). | 80, 105-112, 302-307 |

T1 (recomputed state; "left out" = in no region, hence unreachable for U_os *and* for U_us, which is built from region members only):

| epoch | regions (recomp / logged) | images in regions (recomp / logged) | DBSCAN clusters | DBSCAN left out of every region (singletons + size>=2) | FINCH clusters | FINCH left out | images left out | medoid is a DBSCAN singleton |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | 1019 / 1021 | 18945 / 18981 | 4597 | 473 (297 + 176) | 2921 | 473 (297 + 176) | 1620 | 603 of 1019 |
| 20 | 1286 / 1386 | 16816 / 16669 | 4999 | 894 (548 + 346) | 3004 | 894 (548 + 346) | 3749 | 706 of 1286 |
| 30 | 1109 / 1074 | 14879 / 15197 | 4132 | 1088 (569 + 519) | 2773 | 1088 (569 + 519) | 5686 | 554 of 1109 |
| 40 | 996 / 969 | 12546 / 12733 | 3490 | 1174 (525 + 649) | 2646 | 1174 (525 + 649) | 8019 | 481 of 996 |

Left-out clusters grow as the model trains: 1,620 images (7.9%) at epoch 10, 8,019 (39%) at epoch 40.

## 2. How U_os pairs are made

| question | answer | where |
|---|---|---|
| Neighbours from medoids only or from all images? | **Medoids only**: the candidate list for region i is the rerank distance from medoid i to the medoids of the other regions. | 311-318 |
| Is k_max the hard-coded 5? | **Yes.** `k_medoids = self.args.consam_k` (line 59) is overwritten by the literal `k_medoids = 5` at line 319 and never read afterwards, so `--consam_k` (`train_al.py:1081`, default 5) has no effect. (Runs use the default 5, so no number changes; the argument is dead.) | 59, 319-321 |
| Is s_min (`consam_sim_thresh`, 0.3) applied? | **For U_os yes**: `if sim < sim_thresh: continue` on the pair that is actually formed. **For U_us no**: lines 267 and 272 (`prob[mask][prob[mask] < sim_thresh] = 0`) assign into the *copy* returned by boolean indexing, so they change nothing (checked on a toy array: the array is unchanged). Of the U_us entries with positive probability, 27-53% have sim < 0.3 (T3, recomputed). | 322-325; 267, 272 |
| Where do the self-pairs come from? | `distances_to_other_medoids` is built **without** medoid i (313-318), so list position p stands for medoid p if p < i and p+1 if p >= i. Lines 321-322 look up `medoids[closest_k[j]]`, i.e. medoid `p` with no shift. For p < i that is right; for p == i it is medoid i itself (the **self-pair**, sim = 1, always passes s_min); for p > i it is medoid p, one index below the intended neighbour (a **shifted** pair, an arbitrary region, near only by chance). The last region is never a partner (checked, all 4 cycles). | 313-326 |

T2 (recomputed; "intended" = what the loop would keep with the shift corrected):

| epoch | regions | candidate pairs (5 per region) | self-pairs | 'correct' partner | 'shifted' partner | kept after s_min = 0.3 (self / correct / shifted) | intended (no shift) kept | unique non-self pairs | GT-same in kept (self + non-self) | logged size of U_os (pos+neg) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | 1019 | 5095 | 147 | 2351 | 2597 | 618 (147 / 386 / 85) | 789 | 394 | 216 (147 + 69) | 650 |
| 20 | 1286 | 6430 | 182 | 2902 | 3346 | 822 (182 / 561 / 79) | 1132 | 562 | 314 (182 + 132) | 978 |
| 30 | 1109 | 5545 | 181 | 2515 | 2849 | 655 (181 / 402 / 72) | 800 | 402 | 262 (181 + 81) | 621 |
| 40 | 996 | 4980 | 164 | 2183 | 2633 | 500 (164 / 289 / 47) | 579 | 289 | 212 (164 + 48) | 512 |

- Only 10-13% of the 5-per-region candidates survive s_min (the nearest *medoids* are usually far in rerank distance). Of the kept pairs, **22-33% are self-pairs** (147 of 618, 182 of 822, 181 of 655, 164 of 500), and 9-14% are shifted, so only 289-561 pairs per cycle are the intended medoid-to-medoid neighbours. Correcting the shift would keep 579-1,132 pairs instead of 500-822.
- **Self-pairs reach the annotators (exact, from the run's ML list):** 161 / 185 / 159 / 155 pairs (a, a) were asked at epochs 10 / 20 / 30 / 40 (1.5% / 2.4% / 3.8% / 6.4% of the cycle's questions); 806 of the 22,524 ML pairs of the whole run (cycle 0 included) are self-pairs. They are trivially "same" and carry no information.
- **The budget is not binding after cycle 0, so ε and the sampling probabilities do not change *which* pairs are asked.** `np.random.choice(len(all_pairs), min(n, #p>0), replace=False)` (line 396) draws every pair with positive probability when n >= #p>0: n = 42,289 per cycle against 3-11k positive entries (T3, and the run's own `Budget not completely utilized! 31568 / 34595 / 38067 / 39850`, *exact*). The only filter left is the repeat check (404-406: 530 / 1096 / 929 / 831 `continue...` lines, *exact*). ε = 0.6 and the similarity weights only affect the draw order.

## 3. Measurements, C0 seed 0, cycles 1-4 (epochs 10-40)

Pools and asked pairs. "logged" columns are *exact* (the run's `pairs pos, neg` / `cross_pairs pos, neg` prints; the entries include dups and pairs asked before); "recomp" is the proxy state. "Same share" = GT-same / entries.

| epoch | logged size of U_us (same share) | recomp size of U_us (same share) | logged size of U_os (same share) | recomp size of U_os (same share) | U_us entries with p>0 and sim<s_min (recomp) | budget n | entries with p>0 (recomp) | asked this cycle (exact) | of which self-pairs (exact) | ML / CL asked (exact) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | 15707 (21.1%) | 14551 (25.2%) | 650 (37.7%) | 618 (35.0%) | 5619 of 10635 (52.8%) | 42289 | 11253 | 10721 | 161 (1.5%) | 3116 / 7605 |
| 20 | 8692 (41.8%) | 8053 (47.2%) | 978 (40.2%) | 822 (38.2%) | 3277 of 7529 (43.5%) | 42289 | 8351 | 7694 | 185 (2.4%) | 3047 / 4647 |
| 30 | 4877 (47.0%) | 4383 (52.5%) | 621 (41.2%) | 655 (40.0%) | 1434 of 4218 (34.0%) | 42289 | 4873 | 4222 | 159 (3.8%) | 1709 / 2513 |
| 40 | 3112 (51.1%) | 2689 (58.8%) | 512 (43.0%) | 500 (42.4%) | 719 of 2655 (27.1%) | 42289 | 3155 | 2439 | 155 (6.4%) | 1059 / 1380 |

**U_os vs U_us among the asked pairs.** Exact bounds from the log: U_os contributes at least the self-pairs (161 / 185 / 159 / 155; they exist only in U_os) and at most its logged size (650 / 978 / 621 / 512), i.e. between 1.5-6.1% (epoch 10), 2.4-12.7%, 3.8-14.7% and 6.4-21.0% (epoch 40) of the cycle's 10,721 / 7,694 / 4,222 / 2,439 questions. The same share of U_os entries is 38-43% (logged, self-pairs count as "same"); U_us 21% -> 51%. Reproduced draw on the proxy state (first-draw origin; U_os and U_us share no pair in any cycle):

| epoch | asked from U_os (same share) | asked from U_us (same share) | U_os share of asked | asked-set overlap with the run's actual pairs (both / actual / reproduced) |
| --- | --- | --- | --- | --- |
| 10 | 520 (38.7%) | 10228 (31.7%) | 4.8% | 1200 / 10721 / 10748 |
| 20 | 694 (40.8%) | 6696 (43.9%) | 9.4% | 1001 / 7694 / 7390 |
| 30 | 517 (45.1%) | 3395 (43.7%) | 13.2% | 534 / 4222 / 3912 |
| 40 | 376 (48.7%) | 1931 (44.3%) | 16.3% | 253 / 2439 / 2307 |

The classification of the run's *actual* asked pairs by membership in my recomputed pools is not usable (90% of them are in neither pool, see the overlap column): this is the proxy's limit, not a property of the sampler.

**Coverage.** D1 definition (`tools/partner_d1/frag.py::fragment_rows`): units = labels of the final pseudo-labels (`final_labels`, constraints of the previous cycle = state at the start of the cycle), a *fragment* = for each GT identity split over m units of its dataset every unit except the largest; needed merges = number of fragments (= sum over identities of units - 1); each fragment has `partners` = the other units of its dataset holding the identity. A fragment is **covered** by a pool if some pool pair (a, b) has a in the fragment's unit and b in one of its partners (or the reverse), whatever the GT identity of a and b. "Cannot be in U_os by construction" = the fragment's unit, or every one of its partner units, holds no region medoid (U_os pairs consist of medoids only). "In no region" = the unit has no image in any region's S_k.

| epoch | units | needed merges (fragments) | fragments covered by >=1 U_os pair | by U_us | by U_os or U_us | fragment-partner pairs covered by U_os / all | merges U_os delivers if answered per GT | fragments that cannot be in U_os by construction (no medoid in the fragment unit, or in any partner) | fragment unit in no region | all partners in no region | either |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | 5373 | 5176 | 96 (1.9%) | 2012 (38.9%) | 2076 (40.1%) | 116 / 55353 | 47 (U_us: 1272) | 4471 (86.4%) | 409 (7.9%) | 30 (0.6%) | 425 (8.2%) |
| 20 | 4646 | 4008 | 168 (4.2%) | 1215 (30.3%) | 1335 (33.3%) | 216 / 33140 | 95 (U_us: 852) | 3161 (78.9%) | 736 (18.4%) | 101 (2.5%) | 773 (19.3%) |
| 30 | 3667 | 2892 | 119 (4.1%) | 693 (24.0%) | 785 (27.1%) | 142 / 20056 | 56 (U_us: 491) | 2291 (79.2%) | 767 (26.5%) | 178 (6.2%) | 847 (29.3%) |
| 40 | 2993 | 2156 | 86 (4.0%) | 270 (12.5%) | 345 (16.0%) | 108 / 10749 | 35 (U_us: 206) | 1623 (75.3%) | 793 (36.8%) | 215 (10.0%) | 895 (41.5%) |

- **U_os covers 1.9% / 4.2% / 4.1% / 4.0% of the needed merges**; U_us 39% / 30% / 24% / 12.5%. 75-86% of the needed merges cannot be reached by a medoid-to-medoid pair at all. At the level of fragment-partner pairs the coverage is 116 of 55,353 ... 108 of 10,749 (0.2-1.0%).
- If every U_os pair were answered per GT it would deliver 47 / 95 / 56 / 35 merges (graph rank of its GT-same cross-unit pairs per identity; U_us: 1272 / 852 / 491 / 206).
- **Needed merges whose fragment sits in a unit that belongs to no region: 7.9% / 18.4% / 26.5% / 36.8%;** whose every partner is in no region: 0.6% / 2.5% / 6.2% / 10.0%; either: 8.2% / 19.3% / 29.3% / 41.5%.

## 4. M_FU seed 0 vs C0 U_os at the same cycles

M_FU: `phaseE1/runs/M_FU/s0/logs/merge_fuse/questions_epoch<e>.jsonl` (1,250 GT-answered questions per cycle) on the state the merge step received (`phaseE1/state/M_FU_s0/epoch<e>/labels_pre_merge.npy`: labels after the cycle's ConSam answers, before the merge answers); same fragment definition and the same "covered" rule. The log's unit ids were verified against the images (all 5,000 questions). **M_FU's state is its own trajectory** (fewer needed merges at cycles 2-4 than C0's), so the columns are not like-for-like on the denominator; the C0 "after" state (after the cycle's own answers) is the analogue of the state the merge step sees.

| epoch | C0 needed merges (before / after) | C0 U_os pairs | C0 fragments covered by U_os (before / after) | C0 U_os merges deliverable (before / after) | M_FU needed merges at merge step | M_FU questions (same) | M_FU fragments covered | M_FU fragments covered with a 'same' answer | M_FU merges delivered |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | 5176 / 4528 | 618 | 96 / 45 | 47 / 23 | 4701 | 1250 (836) | 1041 (22.1%) | 979 | 836 |
| 20 | 4008 / 3350 | 822 | 168 / 113 | 95 / 54 | 2986 | 1250 (754) | 971 (32.5%) | 920 | 754 |
| 30 | 2892 / 2535 | 655 | 119 / 83 | 56 / 38 | 1939 | 1250 (920) | 1054 (54.4%) | 1031 | 920 |
| 40 | 2156 / 1997 | 500 | 86 / 63 | 35 / 26 | 1065 | 1250 (514) | 587 (55.1%) | 548 | 514 |

Per cycle, M_FU's 1,250 questions cover 22% / 33% / 54% / 55% of its needed merges and deliver 836 / 754 / 920 / 514 merges (every "same" answer is a distinct merge); the C0 U_os pool covers 45 / 113 / 83 / 63 fragments in the matching state and would deliver 23 / 54 / 38 / 26.

## Caveats

- Proxy state, see top. Direction of the likely bias: the saved bank has already trained on the cycle's answers, so pairs the run asked are the ones least likely to be inconsistent in it; the U_os statistics (sizes, self-pair share, coverage) agree with the exact logged sizes to 5-15%, the pair identities do not.
- Sensitivity, bank of epoch e-10 instead (epochs 20/30/40, `c0_e<e>_f<e-10>.json`): fragments covered by U_os 214 / 148 / 83 (vs 168 / 119 / 86), "cannot be in U_os by construction" 3563 / 2600 / 2063 of 4528 / 3350 / 2535 (79% / 78% / 81%, vs 79% / 79% / 75%), self-pairs kept 166 / 171 / 179. Same picture; that variant fits the logged aggregates worse.
- CPU rerank vs the run's GPU rerank: equal up to float rounding and near-ties of the neighbour search (D1.2 measured 2 labels of 20,565 differing); not re-verified at epochs 10-40 because those matrices were not saved.
- Coverage counts a fragment once if it has one pair to any partner; a pair between two fragments of the same identity covers both rows, so "covered fragments" can exceed "merges deliverable" (the latter is the graph rank).
- The pair "answer" in this report is always GT (`gt[a] == gt[b]`); the answers in the run's lists were checked equal to that GT for all cycle pairs (assert in `c0_cycle.py`).
