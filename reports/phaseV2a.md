# Phase V2a — launch report: LF0 end-to-end (B), DINOv2-S / -B second view (S, Bv), diverse-member matching stage 1 (D)

Written for: the owner deciding what to do with Phase V after the launch. Branch `v-validate`; the launch report was written 8 Nov 02:5x IST, the training results were added on 9 Nov (next section). Numbers: `/bhallukah/dd25007/phaseV2/v2a_result.json`. Preregistration: `reports/phaseV2_prereg.md`, `reports/phaseV2_cost_table.md`, addendum 1 and addendum 2 (all four hashed before the result they concern; `sha256sum -c` of all four re-run immediately before this report: OK).


## Results of the training arms (added 9 Nov 22:0x; everything below this heading supersedes the "queued" / "pending" statements further down, which describe the state at the launch)

All 8 + 4 runs finished on one attempt each (no crash, no restart); G-pre passed for all four seeds (R1 question list identical, 197,542–201,650 tensor leaves of `resume_epoch10.pth` bit-identical, 0 mismatches); the post-hoc gate of M_LF seeds 1–3 passed (max |ΔP| = 0.0; the run matched 67–73k pairs in-run, 2.0–2.9 card-hours each); M_LF seed 0 continued from the V1 G-on segment's `resume_epoch20.pth` (sha256 `5bd32ce6…`) in the tree at `d0b191c`, started 8 Nov 06:18. Comparators: C0 per-seed 56.205 / 55.902 / 56.161 / 56.508 (mean 56.193); M_FU 59.412 / 58.968 / 59.304 / 59.632 (mean 59.329). Test: exact two-sided permutation, 4+4 (minimum p = 0.0286). Pairs used are below the C0 cap for every seed of every arm. Source: `/bhallukah/dd25007/phaseV2/out/collect.json` (`tools/partner_v2/collect.py`, rules applied mechanically).

| arm | per-seed macro mAP | mean | vs C0 (diff, p, g) | vs M_FU (diff, p, g) | paired Δ vs M_FU per seed | pairs used (s0–s3) | verdict vs C0 | verdict vs M_FU |
|---|---|---|---|---|---|---|---|---|
| M_S (DINOv2-S as second view) | 58.252 / 58.382 / 58.167 / 57.722 | **58.131** | +1.94, 0.0286, 6.28 | **−1.20**, 0.0286, −3.70 | −1.16 / −0.59 / −1.14 / −1.91 | 63,274 / 63,736 / 65,702 / 63,968 | does not beat AAS (needs ≥ +2.5) | **WORSE** |
| M_B (DINOv2-B) | 58.675 / 57.596 / 58.019 / 58.506 | **58.199** | +2.01, 0.0286, 4.50 | **−1.13**, 0.0286, −2.47 | −0.74 / −1.37 / −1.29 / −1.13 | 63,022 / 63,290 / 65,352 / 64,603 | does not beat AAS | **WORSE** |
| M_LF (LF0 end-to-end) | 58.482 / 59.104 / 59.122 / 58.663 | **58.843** | +2.65, 0.0286, 8.02 | **−0.49**, 0.0857, −1.41 | −0.93 / +0.14 / −0.18 / −0.97 | 63,532 / 63,497 / 64,709 / 63,530 | beats AAS (≥ +2.5, p = 0.0286) | **NO FALSE KILL DETECTED**: underpowered, cannot exclude effects up to 0.80 pp |

- **S / Bv.** Both lighter views are significantly worse than the DINOv2-L M_FU (−1.2 and −1.1 pp, every seed below M_FU, p = 0.0286 = the smallest the test can give) and both stay below the +2.5 pp bar against C0 (+1.9, +2.0). The offline Part A nomination of DINOv2-S (91.3% of the merge gain, a thin pass) did not carry over to mAP: the lighter views lose about a third of M_FU's +3.1 pp advantage over C0. The largest per-dataset losses against M_FU are on the small turtle datasets (M_S: Amvrakikos −3.4, Zakynthos −2.1, Cow −1.7 pp; M_B: Zakynthos −3.2, Southern Province −3.0, Amvrakikos −2.8); DogFaceNet is −0.7 (M_S) and +0.4 (M_B), SeaStar +1.0 for M_B. These are 4-seed means on datasets with few identities, so individual datasets are noisy. M_FU is not changed by this; nothing here argues for a lighter view except memory.
- **M_LF.** −0.49 pp against M_FU (p = 0.086): not better, the point estimate leans slightly worse, three of four seeds are below M_FU, none significantly. The preregistered rule gives **NO FALSE KILL DETECTED**, which with an MDE of 0.80 pp reads "underpowered: cannot exclude effects up to 0.80 pp"; the offline kill of LF0 stands as far as this test can say. Per dataset it is flat on Cat (+0.07) and DogFaceNet (−0.04) and negative on the small turtle datasets and Cow (−0.9). Part D's finding (stage 1: extra members help the pairwise AP but not enough) is consistent with LF0 doing nothing useful end-to-end; no D scheme was run end-to-end.
- **Deviation / caveats of these runs.** Each run logs two harmless `multiprocessing` temp-dir cleanup tracebacks (`Directory not empty`, NFS) at start and exit; no other traceback. Run times differ from the E1 logs because the cards were shared. M_LF seed 0's first 20 epochs are the V1 G-on segment (G-off/G-on gates, V1 report). The mAP of an arm is the final-table macro of its last attempt log with `checkpoint_50` present and the final micro asserted equal to the last evaluation block, the same extraction as E1.

## Status in one table

| part | state at the time of writing | result |
|---|---|---|
| **D** (diverse members, stage 1) | **finished** | **no scheme ALIVE** (the best is N, +0.0152 pooled AP over M; the bar is +0.02). See below |
| **B** (M_LF, 4 seeds) | queued, **0 of 4 started** (waiting for cards) | none yet |
| **S / Bv** (M_S, M_B; 4 seeds each) | queued behind PRE and G-pre; **PRE0 and PRE1 running** | none yet; **G-pre not yet run for any seed** |

No training arm has produced a number. Nothing below about B, S or Bv is a result.

## Cost table (before launch; `reports/phaseV2_cost_table.md`)

| job | seed 0 | seed 1 | seed 2 | seed 3 | total GPU-h |
|---|---|---|---|---|---|
| PRE (M_FU epochs 0–9 → pre_r1) | 2.96 | 3.49 | 3.64 | 3.61 | 13.69 |
| GPRE (G-pre, pre_r1 → end of epoch 10) | 0.52 | 0.67 | 0.60 | 0.60 | 2.39 |
| M_S (pre_r1 → epoch 50) | 12.81 | 15.83 | 12.95 | 14.84 | 56.43 |
| M_B | 12.81 | 15.83 | 12.95 | 14.84 | 56.43 |
| M_LF training (seed 0 from epoch 20) | 9.54 | 15.36 | 12.55 | 14.44 | 51.89 |
| M_LF matching (in-run, pairs not in the starting cache) | 2.80 | 5.39 | 5.21 | 5.13 | 18.53 |
| **M_LF total** | 12.34 | 20.75 | 17.76 | 19.58 | **70.42** |

**B + S + Bv: 199.4 GPU-h; with D (below) about 201.** These are E1 timings. PRE0's epochs run about 1.5× slower than E1 (3.0–3.4 s/iteration against 1.98; the card is shared), PRE1's at E1 speed (1.5–1.9 s/iteration), so the real figure may be higher; nothing is stopped for an overrun.

## What is running and queued

- Scheduler `tools/partner_v2/sched.py` (detached, started 01:11 IST, state `/bhallukah/dd25007/phaseV2/sched/state.json`, log `.../sched/sched.log`). Rules: card eligible iff free memory ≥ need (training 33,058 MiB, matcher 3,072 MiB), no live claim, no process of any `/storage/dd25007/AAS-ideas*` tree on it; best fit; one launch per 120 s; no lock directory; claims in `/bhallukah/dd25007/phaseV2/claims/<card>` (`<wrapper pid> <job>`).
- Frozen code trees: `/storage/dd25007/AAS-ideas-v2a-r` at `c12b26b` (PRE, GPRE, M_S, M_B, D shards) and `/storage/dd25007/AAS-ideas-v2a-b` at `d0b191c` (all M_LF jobs). Training-path diff between the two: `infra/resume.py` only (+4 −1 lines: the resume check accepts a different `--merge-dino-cache` iff the file's epoch is before the first merge epoch). Verified with `git diff d0b191c c12b26b --stat -- spcl infra train_al.py scripts`.
- **Running** (card claims at the time of writing):

| job | card | wrapper PID | run dir (`cmd.txt` holds commit, flags, card, start; `attempt_<n>.log`, `wrapper.log`, `vram.csv`) |
|---|---|---|---|
| PRE0 | 5 | 4083229 | `/bhallukah/dd25007/phaseV2/runs/PRE/s0` (started 01:17) |
| PRE1 | 6 | 4088243 | `/bhallukah/dd25007/phaseV2/runs/PRE/s1` (started 01:20) |

  The D shards ran on cards 2, 4, 1 and have finished and released them.
- **Queued (pending, in this order)**: PRE2, PRE3, B0, B1, B2, B3, then GPRE0–3 (each after its PRE), then S0, Bv0, S1, Bv1, S2, Bv2, S3, Bv3 (each after its seed's G-pre passed). They start as cards with ≥ 33,058 MiB free appear; at the time of writing only the two cards above were available, so everything else waits. A job's start time will be in its `cmd.txt`.
- **G-pre results: none yet.** PRE0 will finish epoch 9 around 06:00 at the current speed; its GPRE then takes about an hour; the seed-0 arms start after the G-pre check passes. If G-pre fails for any seed the scheduler marks all S/Bv arms `blocked` and stops running ones by their own wrapper's process group; B and D are not affected.
- **Seed-0 reuse (B0).** The conditions are met on paper: the V1 G-on segment (`/bhallukah/dd25007/phaseV/gates/g_on_s0_ep20`, `run.done` = GATE_SEGMENT_DONE) ran at `d0b191c` with `--merge-lf`, the same M_FU arguments and `--resume-save-epochs 20 --exit-after-epoch 20`, and saved `logs/resume_epoch20.pth` (452,648,966 bytes, sha256 `5bd32ce6305c242b2c25901bbb17f1e63311a0c5b799595eef3d5d78dc466b3c`). B0 will copy that run dir (the G-on directory itself is not touched), continue from that file in the `d0b191c` tree with `--resume-save-epochs 30,40` and without `--exit-after-epoch` or `--dump-merge-state` (none is a key argument of the resume check), and a hard-linked copy of the V1 cache. **B0 has not started yet, so "it did" cannot be stated yet**; the report of that run will.
- Post-hoc gate for seeds 1–3: started automatically when a run's epoch-20 dump is written; result in `runs/M_LF/s<S>/posthoc_g_on.json`; none yet.

## D — diverse-member matching, stage 1 (complete)

**Question.** Does matching more diverse photos per group add evidence beyond the 7 scorer features, compared with the medoid only (M = LF0) and the medoid + 2 nearest (N = LF1.a)?

**Setup** (as preregistered, with two documented changes): the K-R ep20 dumps of seeds 0–3; per state 3,000 not-yet-answered candidate pairs (2,000 from ranks 1–2,500, 1,000 from ranks 2,501–10,000 of the round's final frozen scorer); 12,000 pairs, 4,800 of them same-identity among the 11,898 tested; schemes M, N, U, F; 51,986 unique image pairs, 10,463 already in the V1 cache, **41,523 matched** with LF0's exact matcher; features log1p(max), log1p(median) of the inlier counts and the fraction of cross pairs with ≥ **20** inliers (**τ = 20**: LF0 defines no inlier threshold); the M_FU scorer recipe (`Fuse`); grouped 5-fold CV. Duplicate-file images were never used as non-medoid members (as in LF1.a).

**Result (rule applied mechanically): no scheme is ALIVE.**

| model | pooled AP | ΔAP vs 7 features | pooled AUC | ΔAUC | AP s0 | AP s1 | AP s2 | AP s3 | same in top 40% (s0/s1/s2/s3) |
|---|---|---|---|---|---|---|---|---|---|
| 7 features | 0.6982 | | 0.7890 | | 0.6489 | 0.7140 | 0.7226 | 0.6955 | 736 / 789 / 791 / 787 |
| 7 + M (LF0) | 0.7207 | +0.0225 | 0.8021 | +0.0130 | 0.7029 | 0.7435 | 0.7296 | 0.7049 | 768 / 806 / 808 / 807 |
| 7 + N (LF1.a) | 0.7358 | +0.0376 | 0.8088 | +0.0198 | 0.7221 | 0.7579 | 0.7413 | 0.7238 | 773 / 804 / 819 / 813 |
| 7 + U | 0.7354 | +0.0372 | 0.8094 | +0.0203 | 0.7262 | 0.7556 | 0.7415 | 0.7200 | 786 / 807 / 818 / 816 |
| 7 + F | 0.7345 | +0.0363 | 0.8083 | +0.0192 | 0.7269 | 0.7528 | 0.7382 | 0.7216 | 782 / 801 / 818 / 820 |

| scheme | ΔAP(X) | ΔAP(X) − ΔAP(M) | states where AP(X) > AP(M) | ΔAP(X) ≥ +0.03 | diff ≥ +0.02 | ≥ 3/4 states | ALIVE |
|---|---|---|---|---|---|---|---|
| N | +0.0376 | **+0.0152** | 4/4 | yes | **no** | yes | **no** |
| U | +0.0372 | **+0.0147** | 4/4 | yes | **no** | yes | **no** |
| F | +0.0363 | **+0.0139** | 4/4 | yes | **no** | yes | **no** |

- Every extended scheme beats M in all four states and clears the +0.03 bar, but the margin over M is +0.014 to +0.015 against the required +0.02. The verdict is "not ALIVE" on one of the three conditions. No scheme is nominated for stage 2.
- Descriptive, **not preregistered** (cluster bootstrap over the Louvain communities, 1,000 draws, `tools/partner_v2/d_boot.py`): the margin over M has a 95% interval of [+0.010, +0.021] for N, [+0.009, +0.020] for U, [+0.009, +0.020] for F; +0.02 is reached in 4.8%, 3.7% and 2.2% of the draws. So the margin is below the bar but not far from it for N.
- Among N, U and F there is no gain from diversity: U − N = −0.0004, F − N = −0.0013 pooled AP. What the extra images buy is "more than one image per group", not "diverse ones".
- Descriptive: even the medoid-only feature (M, LF0) adds +0.0225 AP to the 7 features on this slice (the top-ranked, not-yet-answered pairs: the margin of the questions). That is a different quantity from the offline merge recovery that killed LF0 (+0.93 pp), and nothing here says whether it would move merges or mAP; stage 2 would measure that.

**Per dataset (ΔAP vs the 7 features, pooled over the 4 states; blank = no negatives or no positives).** The gains are concentrated in a few datasets; the two largest, Cat and DogFaceNet, gain nothing:

| dataset | pairs | same | base AP | ΔAP M | ΔAP N | ΔAP U | ΔAP F |
|---|---|---|---|---|---|---|---|
| AmvrakikosTurtles | 11 | 1 | 0.500 | −0.167 | −0.167 | −0.167 | −0.167 |
| CatIndividualImages | 4270 | 1615 | 0.637 | +0.001 | +0.002 | +0.001 | +0.000 |
| Chicks4FreeID | 760 | 245 | 0.444 | +0.105 | +0.160 | +0.194 | +0.191 |
| CowDataset | 331 | 182 | 0.768 | +0.103 | +0.127 | +0.136 | +0.136 |
| DogFaceNet | 2289 | 1078 | 0.739 | −0.002 | +0.003 | +0.001 | +0.001 |
| MPDD | 292 | 120 | 0.727 | +0.000 | −0.013 | −0.013 | −0.014 |
| MultiCamCows2024 | 989 | 506 | 0.867 | +0.046 | +0.056 | +0.052 | +0.051 |
| PolarBearVidID | 1160 | 517 | 0.649 | −0.010 | +0.004 | +0.001 | −0.000 |
| PrimFace | 1172 | 282 | 0.652 | +0.000 | +0.004 | +0.009 | −0.002 |
| ReunionTurtles | 13 | 1 | 0.333 | −0.167 | −0.083 | +0.167 | +0.167 |
| SeaStarReID2023 | 526 | 240 | 0.639 | +0.058 | +0.150 | +0.136 | +0.140 |
| SouthernProvinceTurtles | 82 | 13 | 0.604 | +0.050 | +0.050 | +0.096 | +0.085 |
| ZakynthosTurtles | 3 | 0 | | | | | |

The turtle datasets other than Southern Province have 3–13 sampled pairs; their numbers are noise.

**Coverage.** Both groups have ≥ 3 usable images in only **12.6%** of the sampled pairs overall (Cat 14.5%, DogFaceNet 4.8%, Cow 18.1%, MultiCamCows2024 15.4%, PolarBear 13.6%, PrimFace 15.0%, SeaStar 13.3%, Chicks 13.8%, MPDD 15.4%, Southern Province 2.4%, the three small turtle datasets 0%). Groups are small. N differs from M (some group has a second image) in 66–85% of the pairs of the datasets with more than 80 sampled pairs; **U and F differ from N in only 20–61%** (DogFaceNet 20%, MPDD 25%, Cat 37%, MultiCamCows 41–43%, SeaStar 47–49%, Chicks 57–58%, PolarBear 58–59%, Cow 58%, PrimFace 59–61%), because with 2–3 usable members the three schemes pick the same images. The full table is in `/bhallukah/dd25007/phaseV2/D/d_tables.md`. This limits what diversity could show on this sample.

**Cost.** Projection: 41,523 / 7.46 / 3600 = **1.55 card-hours**. Actual: **2.45 card-hours** (three shards, 3,775 / 2,881 / 2,158 s, 3.67 / 4.80 / 6.41 pairs/s on shared cards; the 7.46 of V1 was an uncontended-ish figure). Peak per shard 0.9 GiB (nvidia-smi).

**Folds (addendum 1).** The graph of every state is very modular: 377–497 communities, 98.3–99.7% of the pairs fall inside one fold and are tested (11,898 of 12,000), five folds with 2,377–2,407 training pairs each.

## Deviations from the preregistration (all before any real D result unless stated)

1. **D, folds (addendum 1).** Item 15's connected-component folds cannot work on a connected graph (seed 2 as first sampled: one component). Replaced by Louvain communities; test pairs have both units in the test fold, training pairs have neither. Found with the plumbing test (made-up inlier counts), which read the labels and printed the 7-feature AP of seeds 0 and 1 (0.824, 0.847); no scheme feature was real, so nothing about the question was learnt.
2. **D, which scorer ranks the sample (addendum 2).** The start-of-round scorer is saturated in the seed-2 state (27,654 candidates with P > 0.99; the real run's first 250 questions in that order had 1 "same"). Replaced by the round's final frozen scorer and "not asked in round 1 and not in round 2 itself". The first sample's three matcher shards (01:04–01:09) were stopped by me by their own process groups before any chunk was written; nothing from them is used.
3. **pre_r1 is `resume_epoch9.pth`**, not a new flag (the existing resume file already holds the whole state at an epoch end; G-pre tests the equivalence).
4. **Per-run LF caches** (hard links of the V1 cache, new chunks in the run's own directory) instead of one shared cache: a shared directory would let two runs write the same pair twice, which the cache loader rejects. Cost about +3.7 GPU-h, in the cost table.
5. **B trees.** M_LF runs in a tree frozen at `d0b191c`, not at the launch commit, so that seed 0 continues at exactly the commit of the G-on segment.
6. `sched.py` was edited once after the launch commit (wrappers are called from the frozen tree: a path fix, committed after `c12b26b`); the running scheduler is that version.
7. The descriptive bootstrap of D is not preregistered and is labelled so.

## Not measured, and why

- **Any mAP, merge count or pair count of B, S or Bv**: the runs have not got past epoch 4. **G-pre**: not run (needs PRE to finish). **The post-hoc gate** of B seeds 1–3: needs the epoch-20 dump.
- **The peak memory of the real runs** on the shared cards: sampled in each run's `vram.csv` as the runs go; the 33,058 MiB gate is CR-E's measured 31,010 MiB + 2 GiB, not re-measured.
- **Whether D's AP gain moves merges or mAP**: stage 1 is a pairwise AP test on one slice; stage 2 (the K-harness simulation) is earned by no scheme.
- **D at other rounds or with other sampling**: only the ep20 states, 3,000 pairs each.
- **Wall-clock of the training runs**: depends on how soon more cards with ≥ 33 GiB free appear.

## Monitor and collect commands

```
source /bhallukah/dd25007/phaseV/env.sh
cd /storage/dd25007/AAS-ideas-v
$PY tools/partner_v2/monitor.py                       # one line per job, G-pre / post-hoc results, claims (read-only)
tail -f /bhallukah/dd25007/phaseV2/sched/sched.log    # launches, endings, G-pre and post-hoc verdicts
cat /bhallukah/dd25007/phaseV2/runs/<PRE|GPRE|M_S|M_B|M_LF>/s<S>/{cmd.txt,wrapper.log}
grep "Epoch: \[" /bhallukah/dd25007/phaseV2/runs/<ARM>/s<S>/attempt_*.log | tail -1
cat /bhallukah/dd25007/phaseV2/runs/GPRE/s<S>/gpre_check.json          # G-pre (key G_pre_pass)
cat /bhallukah/dd25007/phaseV2/runs/M_LF/s<S>/posthoc_g_on.json        # post-hoc gate, seeds 1-3 (key G_on_pass)
$PY tools/partner_v2/collect.py                       # verdicts of M_S, M_B, M_LF once their seeds are finished (skips unfinished arms)
```
`collect.py` applies the preregistered rules mechanically (macro of the final table, exact permutation over the 70 splits, Hedges g, paired per-seed Δ, pairs against the C0 cap, per-dataset Δ) and writes `/bhallukah/dd25007/phaseV2/out/collect.json`. A run's directory is its own: stopping the scheduler does not stop a running job; if the scheduler is stopped, `nohup setsid $PY tools/partner_v2/sched.py` from the live tree restarts it and it adopts the running wrappers from its state file. D: `tools/partner_v2/d_prep.py`, `d_eval.py`, `d_boot.py` (outputs in `/bhallukah/dd25007/phaseV2/D/`).

## Reproduce D
```
$PY tools/partner_v2/d_prep.py                                   # sample, schemes, image pairs, 3 shard files
(3 shards) tools/partner_v2/run_dmatch.sh <shard> <gpu>          # LF0 matcher into D/lf_cache (hard links of the V1 cache + new chunks)
$PY tools/partner_v2/d_eval.py && $PY tools/partner_v2/d_boot.py
```
