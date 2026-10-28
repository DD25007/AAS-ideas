# FUSE_U-NOMETA: does the merge method need dataset/species metadata? (offline, E3 test bed)

Written for: the project owner deciding whether the merge-question method depends on dataset and species labels. CPU only; no run directory was written to; no mAP was measured. Code: `tools/partner_e3/nometa.py` (arm), `tools/partner_e3/nometa_tables.py` (tables); per-state JSON in `/bhallukah/dd25007/nometa/`. Nothing in `infra/` or the existing E3 files was edited.

**Offline results can only kill a variant, never promote one** (same standing as `reports/phaseE3_offline.md`). Read the caveats at the end before quoting a number.

## 1. Every read of dataset or species metadata in `infra/merge_oracle.py` and `infra/merge_fuse.py` (listed before any code was written)

`infra/merge_oracle.py` (no species anywhere in this file)

| line | what is read | effect |
|---|---|---|
| 137-145 (`unit_geometry(labels, feats, ds)`) | `ds` (dataset index per image); `udom` = majority dataset of each unit | defines the unit's dataset, used by everything below |
| 148-151 | medoid = member closest to the centroid **among the unit's majority-dataset images** (`dom`, line 150) | medoid depends on dataset |
| 163, 166 (`order_pairs`) | `keep = udom[iu[0]] == udom[iu[1]]` | the universe of unit pairs (centroid order `oB`, line 168, and the D3/R_DINO tail) is same-dataset only |
| 169-175 | candidates = each unit's k_nn nearest units **in the same dataset** (`same = ... udom == udom[u]`, line 174) | candidate rule restricted by dataset |
| 225-231 (`ask`) | `ds` argument, `udom` unpacked | passes dataset into `unit_geometry`/`order_pairs` |
| 301, 306, 314 | `ds[a]`, `ds[x] != ds[y]` | per-dataset statistics and the `cross_dataset` check counter: reporting only, does not change which pair is asked |

`infra/merge_fuse.py`

| line | what is read | effect |
|---|---|---|
| 39, 43-50 (`load_species`), 53-54 (`unit_species`) | per-image species file; unit species = majority species | source of every species use below |
| 58-65 (`neighbours`, dataset test at 63) | `udom` | k nearest units restricted to the same dataset |
| 68-75 (`full_ranks`, test at 73) | `udom` | the two rank features (log rank in the memory-bank list / the DINOv2 list) are ranks **within the dataset** |
| 128-159 (`Fuse.fit`) | `sp` | line 132-133: pooled model gets one-hot species columns; lines 135-157: one model per species with >= `min_per_class` answers of each class |
| 161-175 (`Fuse.scores`) | `sp` | each candidate scored by its species' model, else the pooled model |
| 185-204 (`History`) | stores `sp` with every feature row | history is species-tagged |
| 268 (`_ask_fuse`) | `MO.unit_geometry(labels, feats, ds)` | dataset-dependent `udom` and medoid (above) |
| 270, 284, 286 | `usp = unit_species(...)`, `sp_pair = usp[pairs[:, 0]]`, `sp_list` | species of every candidate pair |
| 274-275 | `MO.order_pairs(g, k_nn, "dino20", ...)` | the static R_DINO order and the tail use the same-dataset universe |
| 278-279 | `neighbours(cm, udom, k_nn)`, `neighbours(cd, udom, k_nn)` | the candidate pool (union of the two 20-nearest lists) is same-dataset |
| 283 | `full_ranks(cm, udom)`, `full_ranks(cd, udom)` | rank features within the dataset |
| 298 | `history.sp` | species of the earlier answers into the refit |
| 309-312 (`tail`) | same-dataset pairs of the static order | only if the candidate pool is exhausted |
| 335, 337 | `model.kind.get(usp[A])`, `dataset=ds_names[udom[A]]`, `species=usp[A]` | logging only |
| 361, 371-372 | `ds[a]`, `ds[x] != ds[y]` | statistics and the `cross_dataset` check: reporting only |
| 387, 412, 426 (`cycle_step`) | `ds`, `ds_names`, `species_img`; `scorer_per_species_last_fit` | plumbing and logging. (`train_al.py:382-384` loads the species file and `:748` passes it in; outside the two files.) |

The test-bed code the arm is built on reads the same metadata in `tools/partner_e2/e2lib.py:69-90` (`rebuild`) and `tools/partner_e3/e3lib.py` (`State.__init__`, `make_model`); `nometa.py` does not use those parts for NOMETA (it uses `E.State` only for the saved state, the history, the ML/CL lists and the FUSE_U reference).

## 2. The variant

FUSE_U-NOMETA = FUSE_U with all of the above removed from the *deciding* path:

1. **Candidates** = union of each unit's 20 nearest units by memory-bank centroid cosine and by DINOv2 centroid cosine over **all** units (`MF.neighbours` / `MF.full_ranks` called with one constant `udom`); the two rank features are ranks over all units.
2. **Medoid** = the unit's member closest to its centroid, ignoring dataset (`MO.unit_geometry` called with a constant dataset index). Where the logged medoid image of the real run ties with it (cosine to the centroid within 1e-5), the logged image is used, as E3 does for size-2 units.
3. **One pooled logistic scorer** on the 7 features (cos mem, cos DINO, log rank mem, log rank DINO, log min size, log max size, min-linkage rerank), standardised, C = 1, lbfgs, `max_iter` 2000 as FUSE_U; no species indicator, no per-species model. Same history (the stored feature rows of the earlier cycles), fitted before the first question and refitted after every 250 answers; ordering by score, 1,250 questions answered by GT. Same question loop (`MF.Questioner`).

Metadata is used only to *count* (cross-dataset, cross-species questions; the per-species split inside `S.metrics`, whose total is the number of GT fragments removed).

**Sensitivity arm NOMETA-RH.** The history rows were stored with within-dataset ranks, while NOMETA scores with all-unit ranks. NOMETA-RH recomputes the two rank columns of every history row over all units of that earlier cycle's own state (`labels_pre_merge` + bank of that cycle; cos, sizes and min-linkage unchanged and checked against the stored columns).

Test bed: the 12 saved M_FU states of cycles 2-4, seeds 0-3, exactly as E3 (CPU rerank, float16 bank, cycles independent, ground truth only in the answer). **The FUSE_U re-run through E3's loop equals E3's saved FUSE_U (merges recovered and "same" count) on all 12 of 12 states.** *Merges recovered* = drop in the number of GT fragments after joining units by the ML pairs and the "same" answers (free merges by transitivity included), as in E3.

## 3. Results

Per seed-cycle (cell = merges recovered / "same" answers of 1,250 / cross-dataset questions / cross-species questions):

| seed | cycle | needed merges | FUSE_U | FUSE_U-NOMETA | NOMETA − FUSE_U (recovered) | NOMETA-RH (sensitivity) | NOMETA candidate pairs (cross-dataset / cross-species) | FUSE_U candidate pairs |
|---|---|---|---|---|---|---|---|---|
| 0 | 2 | 2986 | 761 / 752 / 0 / 0 | 994 / 975 / 1 / 0 | +233 | 996 / 977 / 1 / 0 | 96625 (6654 / 4810) | 95168 |
| 0 | 3 | 1939 | 931 / 919 / 0 / 0 | 829 / 816 / 1 / 0 | -102 | 829 / 816 / 1 / 0 | 71753 (5341 / 3814) | 70317 |
| 0 | 4 | 1065 | 523 / 514 / 0 / 0 | 461 / 451 / 8 / 0 | -62 | 461 / 451 / 7 / 0 | 50447 (4795 / 3366) | 48756 |
| 1 | 2 | 3303 | 905 / 894 / 0 / 0 | 1050 / 1035 / 0 / 0 | +145 | 1049 / 1034 / 0 / 0 | 103893 (7286 / 5101) | 102173 |
| 1 | 3 | 2066 | 937 / 918 / 0 / 0 | 869 / 851 / 0 / 0 | -68 | 867 / 849 / 0 / 0 | 75022 (6035 / 4336) | 73393 |
| 1 | 4 | 1127 | 528 / 524 / 0 / 0 | 489 / 484 / 9 / 2 | -39 | 488 / 483 / 9 / 2 | 52025 (5413 / 3991) | 50332 |
| 2 | 2 | 3102 | 916 / 908 / 0 / 0 | 1040 / 1029 / 1 / 0 | +124 | 1041 / 1030 / 1 / 0 | 99396 (6685 / 4827) | 97935 |
| 2 | 3 | 1956 | 877 / 867 / 0 / 0 | 840 / 831 / 3 / 2 | -37 | 841 / 832 / 3 / 2 | 71742 (5717 / 4119) | 70172 |
| 2 | 4 | 1116 | 522 / 511 / 0 / 0 | 494 / 484 / 7 / 0 | -28 | 495 / 485 / 7 / 0 | 51397 (5282 / 3813) | 49505 |
| 3 | 2 | 3142 | 884 / 881 / 0 / 0 | 1047 / 1036 / 0 / 0 | +163 | 1046 / 1033 / 0 / 0 | 100744 (6715 / 4884) | 99155 |
| 3 | 3 | 1910 | 779 / 763 / 0 / 0 | 822 / 808 / 3 / 0 | +43 | 822 / 808 / 3 / 0 | 71420 (5897 / 4193) | 69781 |
| 3 | 4 | 1108 | 519 / 508 / 0 / 0 | 466 / 458 / 14 / 0 | -53 | 466 / 458 / 14 / 0 | 51207 (5098 / 3676) | 49414 |

Mean ± sd over the 12 seed-cycles (n = 12, not independent: the three cycles of a seed share a run):

| arm | merges recovered | 'same' share % | cross-dataset questions | cross-species questions | total cross-dataset / cross-species (12 states) |
|---|---|---|---|---|---|
| FUSE_U | 756.8 ± 180.9 | 59.7 ± 14.4 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0 / 0 |
| FUSE_U-NOMETA | 783.4 ± 241.2 | 61.7 ± 19.1 | 3.9 ± 4.5 | 0.3 ± 0.8 | 47 / 4 |
| FUSE_U-NOMETA-RH | 783.4 ± 241.2 | 61.7 ± 19.1 | 3.8 ± 4.5 | 0.3 ± 0.8 | 46 / 4 |

Paired difference over the 12 seed-cycles:

| quantity | NOMETA − FUSE_U | NOMETA-RH − FUSE_U |
|---|---|---|
| merges recovered | 26.6 ± 111.2 (min -102, max +233, positive in 5 of 12) | 26.6 ± 111.5 (min -102, max +235, positive in 5 of 12) |
| 'same' answers | 24.9 ± 107.9 (min -103, max +223, positive in 5 of 12) | 24.8 ± 108.0 (min -103, max +225, positive in 5 of 12) |
| 'same' share, pp | 2.0 ± 8.6 | 2.0 ± 8.6 |

By cycle (mean of 4 seeds) and per seed, cycles 2-4 summed:

| cycle | FUSE_U | NOMETA | NOMETA-RH |
|---|---|---|---|
| 2 | 866.5 | 1032.8 | 1033.0 |
| 3 | 881.0 | 840.0 | 839.8 |
| 4 | 523.0 | 477.5 | 477.5 |

| arm | s0 / s1 / s2 / s3 | mean |
|---|---|---|
| FUSE_U | 2215 / 2370 / 2315 / 2182 | 2270.5 |
| FUSE_U-NOMETA | 2284 / 2408 / 2374 / 2335 | 2350.2 |
| FUSE_U-NOMETA-RH | 2286 / 2404 / 2377 / 2334 | 2350.2 |

Reading, descriptive only:
- **NOMETA − FUSE_U = +26.6 ± 111.2 merges per seed-cycle (+3.5% of FUSE_U, 756.8)**, positive in 5 of 12. It is not a uniform shift: **cycle 2 +166 (positive in 4 of 4 seeds), cycle 3 -41 (lower in 3 of 4), cycle 4 -45 (lower in 4 of 4)**. Summed over cycles 2-4 NOMETA is ahead on all four seeds (+69 / +38 / +59 / +153).
- FUSE_U has three batches with same-rate below 0.10 in the 12 states (seed 2 cycle 2: first batch 0.004; seed 3 cycle 2: fourth batch 0.0; seed 3 cycle 3: third batch 0.0), and its first batch of cycle 2 is also low for seeds 0 and 1 (0.22, 0.10). NOMETA's lowest batch anywhere is 0.14 (0 such batches of 12 states). The cycle-2 gain coincides with those low first batches; I did not test the cause.
- **Cross-metadata questions NOMETA asks: 47 cross-dataset in 15,000 (0.31%), of which 4 are also cross-species; none was answered "same"** (a GT identity does not span datasets). They sit mostly in cycle 4 (8 / 9 / 7 / 14 per state) and cycle 3 (1 / 0 / 3 / 3), while 6.7-10.4% of NOMETA's candidate pairs are cross-dataset (4.8-7.7% cross-species; e.g. 4,795 of 50,447 at seed 0 cycle 4): the pooled scorer mostly avoids them on its own, but when real fragments run out (cycle 4) it spends up to 14 of 1,250 questions on them. FUSE_U asks 0 by construction.
- NOMETA-RH (all-unit ranks in the history) differs from NOMETA by at most 2 merges on any state (mean 783.4 both): the rank mismatch of the stored history is immaterial here.

## 4. C0 seed 0: cross-dataset and cross-species pairs in the final ML/CL lists

`resume_epoch40.pth` of `archive/idea-1/runs/C0_consam_det/logs` (`sampler_ml`, `sampler_cl`; the pool's dataset array from `tools/partner_d1` `pool_meta`, species from `phaseE1/pool_species.npy`; 13 datasets, 9 species):

| list | pairs | self-pairs (a, a) | cross-dataset | cross-species | cross-dataset, same species |
|---|---|---|---|---|---|
| ML | 22524 | 806 | 0 | 0 | 0 |
| CL | 44834 | 0 | 1582 | 964 | 641 |
| ML + CL | 67358 | 806 | 1582 (2.35%) | 964 (1.43%) | 641 |

- **All 1,582 cross-dataset pairs are cannot-links** (3.5% of the 44,834 CL pairs, 2.35% of all 67,358 pairs); the count equals the run's logged `[record] cross_dataset_pairs` at epoch 40 (1,582), which checks the dataset array. ML pairs cross neither dataset nor species (a GT identity belongs to one dataset).
- 964 pairs are cross-species; 23 of them lie inside one dataset (PrimFace holds chimpanzee and macaque), the other 941 are cross-dataset. 641 cross-dataset pairs join two datasets of the same species.
- The 806 ML pairs that are self-pairs (a, a) are the U_os artefact of `reports/aas_uos_check.md`.

## Caveats

- Offline, GT-answered test bed; no training and no mAP. E3's own reproduction check applies: the test bed's FUSE_U reproduces the logged M_FU question sequence at 75% of positions and 99.6% of pairs, not exactly.
- **The history is the real M_FU history**, i.e. gathered by the dataset-restricted FUSE_U/R_DINO in the earlier cycles. A full NOMETA run would build its own history (its cycle-1 questions would also differ), and its states would differ from the saved ones. Cycles are simulated independently.
- n = 12 seed-cycles of 4 seeds; the paired sd (111) is larger than the mean difference (27); the sign changes with the cycle. No significance test is reported; the adoption rule of E3 was not applied (a different question).
- The medoid tie rule (logged image where it ties) is applied identically to FUSE_U and NOMETA; where the logged image is not tied, the NOMETA medoid is the computed one.
