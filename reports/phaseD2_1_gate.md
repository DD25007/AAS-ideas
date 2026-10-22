# Phase D2.1: bounded-oracle merge arm (M_orc): implementation and gates

**Status: gate 1 PASS, gate 3 PASS, gate 2 PASS EXCEPT one validity check (1 of 1,250 merge questions was cross-dataset). I fixed that in the code and verified the property offline, but the fixed code has not been through a real run. The conditional 4-seed launch condition ('gates 1, 2 and 3 all pass') is therefore not met and I did NOT launch. Nothing is running. Launching is one command (below) once you accept the offline verification, or after a ~3.8 GPU-h re-gate.**

## Provenance

- Branch `d2-merge-bound` from `d97cf11`; commits `8855d2c` (implementation), `1cff41e` (scripts; also adds the untracked `reports/phaseA_facts.md`, `reports/phaseB_species.md` as you asked), `594d2bc` (medoid fix). Gates 1 and 2 ran at `8855d2c` plus the then-uncommitted `ask(cand_units=)` replay option (a parameter used only offline); the medoid fix came after them. `.gitignore` untouched and uncommitted.
- Heavy outputs under `/bhallukah/dd25007/phaseD2/` (`gates/`, `out/`, `logs/`). GPUs: 0, 1, 3 (16 GiB gate checked at launch, slot lock via `scripts/run_resumable.sh` → `gpu_guard.sh`, `BECA_LOCK_DIR=/bhallukah/dd25007/gpu_locks`); no beca-al card used (beca-al processes were on 2, 5, 7 when I looked).
- GPU-h of this phase: smoke test 0.44 h (stopped by me after its merge step), gate 1 3.90 h, gate 2 3.81 h = **8.14 GPU-h** (wall-clock of each job, one card each). This is above the original 8 GPU-h cap and within the **10 GPU-h cap you approved when I asked**; gates 1 and 2 had to run to epoch 10 on a node where an epoch takes ~19 min.
- `scripts/test_gpu_locks.py` cannot run on this node (it creates `/scratch/dd25007/...`, which does not exist here; pre-existing, not touched). `python train_al.py --help` works and lists the new flags.

## Design as implemented (pre-registered; unchanged)

All behind new flags, default off (`--merge-queries off|oracle20`, `--merge-q-per-cycle 1250`, `--merge-cycles 1,2,3,4`, `--consam-cycle0-cut 5000`, `--human-pair-cap N`); with them off the code paths are no-ops (gate 1).

| piece | where |
|---|---|
| flags, arg checks (ConSam only; exclusive with `--al-cycle-cap(s)`, `--full-supervision`, `--oracle-merge`) | `train_al.py:1115-1127`, `infra/merge_oracle.py:44-61` (`check_args`), called at `train_al.py:218` |
| merge epochs = `al_offset + k * eval_step` for k in `--merge-cycles` (10, 20, 30, 40) | `infra/merge_oracle.py:28-36` |
| hard pair cap: ConSam's per-cycle budget = `min(budget, cap - consumed - merge questions still to come)` | `infra/merge_oracle.py:64-82` (`limit_budget`), applied before `sampler.select` at `train_al.py:439` |
| ConSam bookkeeping of its production order (no behaviour change) | `spcl/sampling/consistency.py:57, 410` |
| cycle-0 cut: drop the last 5,000 pairs ConSam produced, in production order, from the ML/CL lists and from the selected set | `infra/merge_oracle.py:85-107` (`cut_last`), applied right after `select` at `train_al.py:448-450` |
| merge step: after the cycle's ConSam answers and the NP3 re-clustering, units = pseudo-labels (singletons included) on the memory bank; 20 nearest same-dataset units per unit by centroid cosine; ORACLE order (candidates sharing a GT identity first, centroid order inside, then every other same-dataset pair); medoid of each unit (inside the unit's majority dataset); query loop = `sim_d3.simulate`'s loop with transitive closure (implied pairs skipped / merged for free, not counted) | `infra/merge_oracle.py:122-241` (`unit_geometry`, `ask`), called at `train_al.py:727-734` |
| answers appended to the sampler's ML/CL lists and selected set (so ConSam's later cycles see them), then `constrained_clustering` re-run on the same pre-NP3 labels with the extended lists | `infra/merge_oracle.py:244-248` (`add_answers`), `train_al.py:736-745` |
| per-cycle record: asked, same / different, per dataset, units before / after, `consumed_total`, `_pairs_sha` of ML and CL; printed as a second `[record]` line with `"stage": "after_merge"` and written into `run_record.json` | `infra/merge_oracle.py:251-269` (`update_record`), `train_al.py:750`; `[merge-queries]` line at `train_al.py:749` |
| resume refuses a mismatched merge configuration | `infra/resume.py:38` |

No random number generator is used by any of this code.

## The C5fix budget mechanism (equal-budget choice)

C5fix (`C5fix_consam_c4fixbudget`, log args) capped ConSam with `--al-cycle-caps 40251,9778,6263,3740,2454`: `train_al.py:430-437` sets `sampler.n = min(sampler._base_n, caps[k])` before `select`, and ConSam then draws `min(n, #pairs with non-zero probability)` pairs by weighted sampling without replacement (`spcl/sampling/consistency.py:396`, `np.random.choice(..., p=all_probs, replace=False)`). It lowers the *plan*, i.e. makes a smaller fresh draw. I tested whether that cuts cycle 0 'in ConSam's own selection order' (real `ConsistencySampling.select` on the saved `b0_det_A` epoch-0 state, same numpy seed, `n` = 42,289 vs 37,289; `tools/partner_d2/c5fix_prefix_test.py`):

| numpy seed | pairs produced, full draw | pairs produced, n − 5,000 | smaller draw is a prefix of the full draw | overlap of the smaller draw with the full draw's first 37,282 |
|---|---|---|---|---|
| 0 | 42282 | 37282 | False | 31589 of 37282 (84.7%) |
| 1 | 42282 | 37282 | False | 31428 of 37282 (84.3%) |

The count comes out right (37,282) but the pairs are a different sample, not ConSam's own order. So the C5fix mechanism does **not** satisfy the stated condition and I used the fallback: run ConSam's cycle 0 exactly as C0 does (same RNG consumption), then drop the **last 5,000 pairs it produced, in its production order** (`cut_last`; 1,515 of them were must-link, 3,485 cannot-link in the gate run). The dropped pairs are removed from the selected set too, so ConSam may pick them later. M_orc's cycle 0 is thus a strict subset of C0's cycle 0.

## Gate 1: flag-off identity (C0 s0 command, new code, through the epoch-10 cycle)

Command = the P2b / C0 s0 command (`-d wildlife --subset combined -s ConSam --seed 1 --split-seed 0 --canonical-pairs -j 6 --deterministic --train-seed 0 --fast-rerank`) plus `--exit-after-epoch 10`, GPU 0, vs the archived `C0_consam_det/logs/resume_epoch10.pth` (`tools/partner_d2/gate1_compare.py`).

| list | n (new) | n (C0 s0) | identical element for element, same order | `_pairs_sha` (first 16) |
|---|---|---|---|---|
| ml_pairs | 16709 | 16709 | True | 4a688947a4f57a45 |
| cl_pairs | 36294 | 36294 | True | 73e7e68fd938d1a3 |
| sampler_ml | 16709 | 16709 | True | 4a688947a4f57a45 |
| sampler_cl | 36294 | 36294 | True | 73e7e68fd938d1a3 |

| model tensor group | tensors | max abs diff | tensors not bit-equal |
|---|---|---|---|
| module.base.0 | 1 | 0.0 | 0 |
| module.base.1 | 5 | 0.0 | 0 |
| module.base.4 | 60 | 0.0 | 0 |
| module.base.5 | 78 | 0.0 | 0 |
| module.base.6 | 114 | 0.0 | 0 |
| module.base.7 | 60 | 0.0 | 0 |
| module.feat_bn.bias | 1 | 0.0 | 0 |
| module.feat_bn.num_batches_tracked | 1 | 0.0 | 0 |
| module.feat_bn.running_mean | 1 | 0.0 | 0 |
| module.feat_bn.running_var | 1 | 0.0 | 0 |
| module.feat_bn.weight | 1 | 0.0 | 0 |

Memory bank features bit-equal: True, labels: True; optimizer True, LR scheduler True, torch / CUDA / numpy / python RNG states True / True / True / True. **Verdict: PASS** (all 323 model tensors bit-equal, max abs diff 0.0).

## Gate 2: flag-on, seed 0, through the epoch-10 cycle (cycle 1)

Same command with `--merge-queries oracle20 --merge-q-per-cycle 1250 --merge-cycles 1,2,3,4 --consam-cycle0-cut 5000 --human-pair-cap 67358 --exit-after-epoch 10 --save-state ...`, GPU 3. (An epoch-0-only smoke test of the same flags with `--merge-cycles 0`, GPU 1, was run first to exercise the code path: cut 5,000, merge step 4.3 s, 1,250 questions; I stopped it after the merge step.)

| item | value |
|---|---|
| ConSam cycle-0 pairs after the cut (must be 42,282 − 5,000 = 37,282) | **37282** (ML 12078 / CL 25204); cut: 1515 ML + 3485 CL; `shortfall` 7 as in C0 |
| ConSam cycle 1 (epoch 10) pairs | 9880 (C0 s0: 10,721); cumulative before the merge step 47162 |
| merge questions asked at cycle 1 | **1250**, all from the identity-sharing candidates (1250); candidates 75639 of which sharing a GT identity 9537; free merges 0; skipped as implied-different 206 |
| same / different | **1119 / 131** (10.5% wasted) |
| units before / after the merge step | 5405 → 4568 (837 fewer for 1119 'same' answers; re-splitting by the CL repair, below) |
| cumulative after the merge step | ML 16234, CL 32178, `consumed_total` **48412** = 47162 + 1250; ML sha `99a15b5a08d9f504`, CL sha `2bfdf4d352ccc488` (in the `[record]` line, `stage: after_merge`) |
| pair cap at cycle 1 | cap 67,358 − consumed 37282 − reserved merge questions 5000 = ConSam budget 25076; ConSam produced only 9880 (its pool is smaller than the budget), so **the cap did not remove a single pair**. The log field `cap_binds: true` only says the budget was lowered below ConSam's 42,289; it does not mean pairs were cut (misleading name, left as is) |
| merge step wall-clock | 5.2 s (candidates, query loop, extra `constrained_clustering`) |

Per-dataset breakdown of the 1,250 merge questions (cycle 1):

| dataset | same | different | questions | share |
|---|---|---|---|---|
| AmvrakikosTurtles (turtle) | 1 | 0 | 1 | 0.1% |
| CatIndividualImages | 321 | 45 | 366 | 29.3% |
| Chicks4FreeID | 97 | 5 | 102 | 8.2% |
| CowDataset | 98 | 7 | 105 | 8.4% |
| DogFaceNet | 84 | 10 | 94 | 7.5% |
| MPDD | 43 | 3 | 46 | 3.7% |
| MultiCamCows2024 | 185 | 26 | 211 | 16.9% |
| PolarBearVidID | 86 | 11 | 97 | 7.8% |
| PrimFace | 64 | 7 | 71 | 5.7% |
| ReunionTurtles (turtle) | 1 | 0 | 1 | 0.1% |
| SeaStarReID2023 | 125 | 16 | 141 | 11.3% |
| SouthernProvinceTurtles (turtle) | 12 | 1 | 13 | 1.0% |
| ZakynthosTurtles (turtle) | 2 | 0 | 2 | 0.2% |

**Validity of the merge questions** (recomputed from the run's `resume_epoch10.pth`: the last 1,119 ML and 131 CL entries are the merge answers; `gate2_check.py`):

| check | count (of 1,250) |
|---|---|
| self-pair (a = b) | 0 |
| **cross-dataset (endpoints in different datasets)** | **1** |
| answer already implied 'same' by the earlier ML/CL | 0 |
| answer already implied 'different' | 0 |
| pair already asked | 0 |
| duplicate among the merge questions | 0 |
| oracle answer equals GT | 1250 |

**The one failure.** Image 6651 (CatIndividualImages) was the medoid of a 6-image unit made of 4 DogFaceNet and 2 Cat images; the unit's majority dataset is Dog, so it was paired with a Dog unit, and the pair of medoids crossed datasets (answer 'different'). 19 of the 5,405 units at that state mix datasets. Cause: the medoid was the member closest to the centroid among *all* images. **Fix** (`594d2bc`, `unit_geometry`): the medoid is chosen among the images of the unit's majority dataset, so a question about two same-dataset units is always within one dataset. Verification: on the run's exact pre-merge labels every one of the 5,405 medoids is now in its unit's majority dataset (property holds for any features; image 6651's unit now has a Dog medoid), and an offline replay of the epoch-10 step gives 0 cross-dataset questions. **Not verified:** a real training run with the fix. The exact bank the run had at the merge step was not saved, so the replay (features = the epoch-10 bank after training) re-asks only 499 of the 1,250 logged questions and cannot reproduce the original violation (the old code also gives 0 cross-dataset in the replay); it checks the invariant, not the original case.

**Merged unit sizes: does the D1.1 behaviour show up?** From the two NP3 calls of epoch 10 saved by `--save-state` (identical inputs: True). All 1119 'same' answers between two different units end with both endpoints in one unit (the ML constraint is always honoured); the merge is *whole* (every image of both units in one unit afterwards) for 826 of them:

| kind of 'same' answer | answers | whole merge | share |
|---|---|---|---|
| cluster-cluster | 362 | 168 | 46% |
| cluster-singleton | 479 | 380 | 79% |
| singleton-singleton | 278 | 278 | 100% |

The remainder are merges that the cannot-link repair re-split (the merged cluster contained a CL pair, so it was split along its ML components; 280 of the 5405 before-units ended up spread over more than one after-unit). Examples of merged sizes (parts → result): 5+1→6; 3+1→4; 1+1→2; 1+1→2; 1+1→2; 1+1→2; 1+1→2; 3+2→5. 520 after-units were formed from two or more before-units. So D1.1's whole-cluster merge holds when no CL pair sits inside the merged cluster (all singleton–singleton merges, 79% of cluster–singleton, 46% of cluster–cluster) and is partly undone otherwise; D1.1 had no CL constraints.

**Gate 2 verdict:** every numeric requirement met (cycle-0 count 37,282; questions asked 1,250; split, per-dataset counts, units before/after, merge behaviour reported; no self-pair, none implied, none repeated) **except 1 of 1,250 questions cross-dataset**, fixed afterwards and verified offline only.

## Gate 3: offline consistency with D1.6 (seed 0, D1 epoch-50 state)

The same `ask` routine applied to the D1 seed-0 state (`P_s0.npy`, fresh epoch-50 features, epoch-40 constraints), next to D1.6's ORACLE simulator on that state (`sim_d1.simulate`, budgets 1,250 / 2,500 / 5,000; `gate3_offline.py`). 'Replay of D1' = `ask(..., cand_units = fragment units)`, i.e. D1's candidate rule; 'as implemented' = every unit generates its 20-nearest candidates (the D2.1 design). Recovered = merges recovered pooled over all 13 datasets (1,840 needed); wasted = 'different' answers.

| Q | D1.6 ORACLE simulator (recovered / wasted) | replay of D1's candidate rule | as implemented (all-unit candidates) | as implemented − D1.6 |
|---|---|---|---|---|
| 1250 | 1070 / 196 | 1070 / 196 | 1062 / 204 | -8 / +8 |
| 2500 | 1150 / 1366 | 1150 / 1366 | 1165 / 1351 | +15 / -15 |
| 5000 | 1150 / 3866 | 1150 / 3866 | 1165 / 3851 | +15 / -15 |

- D1.6's stored ORACLE row for s0 at 5,000: 1150 / 1840 recovered, 3866 wasted: the simulator column reproduces it exactly; the replay of D1's rule reproduces the simulator **exactly at all three budgets**; the 1,250 answers are the first 1,250 of the 5,000 (prefix property: True).
- The as-implemented rule differs by −8 / +15 / +15 recovered merges (0.4-0.8% of the 1,840) and by ≤ 15 wasted answers. Cause, measured: the all-unit rule has 35,318 candidate pairs, 2747 sharing an identity, against 26,399 / 2698 for D1 (D1 let only the fragment units generate candidate lists, and keyed the list by the identity's dataset rather than the unit's majority dataset: 35 of the 1,687 generating units differ), so a few more sharing pairs enter the first block and change the centroid order inside it. Memory bank vs fresh features is not involved here (both use the same features). The medoid fix changed nothing on this state (identical rows before and after: `gate3_offline_before_medoid_fix.json`).
**Gate 3 verdict: PASS** (exact on D1's rule; ≤ 0.8% of needed merges and ≤ 15 wasted answers apart under the as-implemented rule, cause identified).

## Cost table for the launch (no runs)

Measured in gate 2 (seed 0, GPU 3, a shared node: every GPU carries other tenants; load average 85-96 on 224 cores when this report was written, ~125 during D1): plain epoch (rerank + DBSCAN + 400 iterations, epochs 2-9) **19.13 min**; start-up to the epoch-0 constraints 10.9 min; evaluation after epochs 9, 19, ... 5.7 min each; an AL epoch's select at epoch 10 2.9 min; **merge step 5.2 s per cycle** (included in the select figure); final best-model test evaluation assumed 8 min (H0 measured 4.4 min unloaded; not measured here).

| item | per seed | 4 seeds |
|---|---|---|
| start-up | 0.18 h | 0.7 h |
| 50 plain epochs | 15.94 h | 63.8 h |
| 4 AL selects (epochs 10-40, merge included) | 0.19 h | 0.8 h |
| 5 evaluations | 0.48 h | 1.9 h |
| final test evaluation | 0.13 h | 0.5 h |
| **total** | **16.9 h** | **67.7 GPU-h** |

Projection **67.7 GPU-h ≤ 70** at this load (margin 2.3 GPU-h, i.e. 3-4%; the C0 seeds 1-3 took 15.5-16.1 h each under the earlier load, so the margin is thin and moves with the node's load; an unloaded node would be ~35 GPU-h by the P2b timing). The extra time of the merge arm itself is ~20 s per run.

GPU status at 2026-10-22 09:25 (snapshot): **7 card(s) pass** (≥ 16 GiB free, no live slot, no beca-al process).

| GPU | free GiB | ≥ 16 GiB | note | slot lock | usable |
|---|---|---|---|---|---|
| 0 | 57.9 | yes |  | none | **passes** |
| 1 | 40.6 | yes |  | none | **passes** |
| 2 | 34.5 | yes |  | none | **passes** |
| 3 | 57.0 | yes |  | none | **passes** |
| 4 | 15.5 | no |  | none | no |
| 5 | 61.6 | yes |  | none | **passes** |
| 6 | 38.8 | yes |  | none | **passes** |
| 7 | 34.4 | yes |  | none | **passes** |

## Launch status

**Not launched.** The launch conditions were (a) gates 1, 2, 3 all pass, (b) projected total ≤ 70 GPU-h, (c) ≥ 4 non-beca-al cards pass the gate. Status: (a) gate 2 had one failed validity check, fixed in code but not re-run → **not met**; (b) 67.7 GPU-h → met; (c) 7 card(s) right now → met. I stopped on (a) rather than start ~68 GPU-h on code that no real run has exercised.

Everything for the launch is ready and committed:

```
cd /storage/dd25007/AAS-ideas
setsid nohup tools/partner_d2/launch_morc.sh > /bhallukah/dd25007/phaseD2/logs/launch_morc.log 2>&1 &
tools/partner_d2/status.sh      # per seed: epoch, last AL cycle, consumed_total, GPU, alive
```

`launch_morc.sh` starts seeds 0-3 (`--train-seed s`, `--human-pair-cap` 67358 / 68413 / 66129 / 67358 = the C0 totals of Phase A A4c) through `scripts/run_resumable.sh` (detached, resumable at epochs 10/20/30/40, slot-locked) into `/bhallukah/dd25007/phaseD2/runs/M_orc/s{0..3}/`, picking for each seed a card that passes the gate (never one with a beca-al process, never one with a live slot) and waiting 5 min between retries if none does. `tools/partner_d2/evaluate.py` (written, not run on real runs; its `--selftest` only checks the code path with C0 as both arms) applies the decision rule below to the finished runs. Expected finish if launched now: ~17 h per seed under the present load, i.e. about 17-20 h after the last seed starts.

Options: **(1)** say go and I launch now (fix verified offline); **(2)** re-gate first: the same gate-2 command with the fixed code costs ~3.8 GPU-h and would put this phase at ~12 GPU-h, above the 10 you approved.

## Pre-registered decision rule for the later 4-seed launch (verbatim)

Compare M_orc (seeds 0–3) with C0 (seeds 0–3, existing runs), macro mAP over the 13 datasets:
- **BOUND PASSES** if mean(M_orc) − mean(C0) ≥ +1.0 pp **and** the exact two-sided permutation p < 0.05 (70 splits, 4 + 4) **and** every M_orc seed's total pairs ≤ its C0 seed's total.
- **DIRECTION CLOSED** if mean(M_orc) − mean(C0) < +0.5 pp.
- **Otherwise inconclusive**: report and decide; no extra seeds without a new rule.
- Also report micro mAP, per-dataset mAP (mean ± sd), and the per-dataset share of merge questions and of "same" answers. Turtles must be reported individually.

## Not measured, and why

- **The fixed code in a real run.** Gate 2 ran before the medoid fix; the fix is verified by an invariant check on the run's exact labels and an offline replay, not by a training run (re-gate ≈ 3.8 GPU-h, above the approved cap).
- **The exact bank at the merge step.** The memory bank at the start of epoch 10 was not saved (`resume_epoch10.pth` holds the bank after epoch 10's training), so the replay is approximate and cannot reproduce the logged questions one for one.
- **Cycles 2-4 of the merge arm and the cap in anger.** Only cycle 1 was run. The hard pair cap did not bind at cycle 1 (ConSam produced 9,880 against a budget of 25,076); whether it binds at cycle 4 (C0 s0 spends only 2,439 pairs there) is unknown until the runs; if it binds, ConSam's draw at that cycle is simply smaller (`limit_budget`), and `[human-pair-cap]` lines record it.
- **M_orc's mAP.** No claim about accuracy is made; gate 2 stops at epoch 10, whose evaluation (epoch 9, 47.4% macro on seed 0 in this run) is not comparable to anything reported here.
- **Final-test evaluation time** (8 min assumed) and the node's load during the launch: the 4-seed projection moves with both.
- **Whether `shortfall` should be read as a cap effect.** In the gate-2 log `shortfall` at cycle 1 (15,196) is the unused part of the budget (pool smaller than the budget), as in C0, not a cap effect.
- **No p-values or effect sizes** are given for gates; they are checks, not tests.
