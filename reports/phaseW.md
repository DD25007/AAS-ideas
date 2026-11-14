# Phase W: more and earlier merge questions, end to end. Launch report

Written for: the project owner, who will message when the runs are done and needs the gates, the launch facts and the commands to collect the verdict. Branch `w-budget` (from `v-validate` 80b1045), worktree `/storage/dd25007/AAS-ideas-w`; numbers in `/bhallukah/dd25007/phaseW/w_result.json`. Prereg `reports/phaseW_prereg.md` and cost table `reports/phaseW_cost_table.md`: hashed (`reports/phaseW_prereg.sha256.txt`) before any result; `sha256sum -c` re-run immediately before this report: OK.

**State at the launch (10 Nov): Part 2 finished; G-off and the smoke test passed; Part 1 launched, 3 of 12 runs running, 9 queued; no arm had produced a number. ~~Nothing in this report is a result about E, Q15 or Q30.~~ Superseded: the results (15 Nov) are in the section "Results" below, after the launch sections.**

## Cost table (before launch; `reports/phaseW_cost_table.md`)

| job | GPU-h (E1 timings) |
|---|---|
| G-off (seed 0, epoch 0-10) | 3.5 (actual: 3 h 26 min wall on a shared card) |
| smoke test of the new flags | 1.0 (estimate; two runs were needed, see Deviations) |
| arms E, Q15, Q30: 4 seeds x 3 = 12 full runs, E1 wall-clock 15.70 / 19.22 / 16.51 / 18.35 h per seed | 209.3 |
| **Part 1 total** | **213.8** (range about 214-321 if cards are as slow as in V2a). Nothing is stopped for an overrun. |
| Part 2 (CPU) | about 0.2 CPU-h actual (budget 6) |

## G-off: PASS

The M_FU launch with every new flag absent, seed 0, epoch 0 to the end of epoch 10 (tree `/storage/dd25007/AAS-ideas-w-g` at `a95a392`, card 6, one attempt, 01:21 to 04:47 IST), against the original E1 M_FU seed 0 (`tools/partner_w/goff_check.py`, `runs/GOFF/s0/goff_check.json`): the 1,250 epoch-10 questions are identical in all fields and order (including the scorer probabilities), the answers, the labels the merge step received, the memory bank (float16) and the cycle-0 and cycle-10 run records (ML/CL sha256 and totals) are identical, and all **197,542 leaves** of `resume_epoch10.pth` (weights, optimizer, ML/CL lists, post-merge NP3 labels, RNG states) are bit-equal, 0 mismatches. CPU companion (`param_test.py`, K-R state seed 0 epoch 20): `ask_fuse` with `first_n/every` = None, = (1250, 250) gives identical questions and answers and reproduces the logged ones; a scaled call (2,526 / 505) runs.

The arms run in tree `/storage/dd25007/AAS-ideas-w-a` at `2b1d65c`. Its training path differs from the G-off tree by **one line** (initialisation of `_mlcl_before` / `_cap_log` before the epoch loop, found by the smoke test, below); a default-off flag path is otherwise identical.

## Smoke test of the new flags: PASS (second attempt)

Short epochs (`--iters 3`), merge rounds at epochs 0-4 (0 and 3 are AL cycles; 1, 2, 4 are between cycles) with uneven sizes 100/100/90/90/80, warm-up 100, refit 20, cut 400, cap 67,358; attempt B resumes from the epoch-1 file. The **first run failed in attempt B** (`UnboundLocalError: _mlcl_before`: after a resume, a merge round between AL cycles read a variable first assigned at an AL cycle), which a real arm-E run that crashed and resumed would have hit at epoch 5 or 15 and the wrapper would have looped on. Fixed in `5b91275`, smoke re-run on a new card: both attempts exit 0; 5 rounds at epochs 0-4 with asked = 100/100/90/90/80; no invalid question; the cut (400) and the reserve (460 at epoch 0, 170 at epoch 3) as planned; round 1 scored by the fitted scorer (warm-up 100 = round 0 only); refit batches every 20; the cycle index in the logs is the round's rank; the resumed attempt re-binds the sampler's ML/CL lists and the history of the off-cycle rounds is loaded. The first version of my `smoke_check.py` expected the run record of attempt B to hold all rounds; `RunRecord` is rebuilt on every resume (CLAUDE.md), so B's record holds only cycle 3 and rounds 2 and 4. The check was corrected to that and re-run; the scheduler's own verdict line therefore reads `smoke test: FAIL` (first version of the check) while `SMOKE_PASS` was written by the corrected check, run by me.

## Claims, PIDs, logs

- Scheduler `tools/partner_w/sched.py`: **PID 358916**, detached, state `/bhallukah/dd25007/phaseW/sched/state.json`, log `.../sched/sched.log`. Rules: card eligible iff free memory >= 33,058 MiB (31,010 + 2 GiB), no live claim and no process of any `/storage/dd25007/AAS-ideas*` tree on it, best fit, 120 s between launches; claims in `/bhallukah/dd25007/phaseW/claims/<card>` (`<wrapper pid> <job>`); no lock directory; one job per card; the scheduler only ever starts jobs, it kills nothing.
- Running at the time of writing (10 Nov about 10:35 IST):

| job | card | wrapper PID | run dir (`cmd.txt`, `attempt_<n>.log`, `wrapper.log`, `vram.csv`) |
|---|---|---|---|
| E_s0 | 4 | 2050931 | `/bhallukah/dd25007/phaseW/runs/E/s0` |
| Q15_s0 | 6 | 2056453 | `/bhallukah/dd25007/phaseW/runs/Q15/s0` |
| Q30_s0 | 3 | 2065750 | `/bhallukah/dd25007/phaseW/runs/Q30/s0` |

- **Queued** (in this order, launched as cards with >= 33,058 MiB free appear): E_s1, Q15_s1, Q30_s1, E_s2, Q15_s2, Q30_s2, E_s3, Q15_s3, Q30_s3. A crashed attempt is restarted by the job wrapper from the run's newest resume file once the card again has the memory; six attempts in a row that die within 5 minutes end the job (`GAVE_UP`) instead of looping.
- Resume files after epochs 4, 9, 10, 14, 15, 19, 20, 29, 30, 39, 40 (about 5 GB per run).

## Facts per arm

All arms: FUSE_U with the E1 scorer, candidates bank-20 U DINOv2-20, warm-up in R_DINO order, cap N_s (the C0 total of seed s: 67,358 / 68,413 / 66,129 / 67,358), paid for by cutting the last Q of AAS's cycle-0 pairs in production order.

| arm | seed | N (cap) | Q | questions per round | warm-up / refit | cycle-0 cut | cycle-0 pairs kept | merge epochs |
|---|---|---|---|---|---|---|---|---|
| E | 0 | 67,358 | 5,000 | 1250 / 1250 / 1250 / 1250 | 1,250 / 250 | 5,000 | 37,282 | 0,5,10,15 |
| E | 1 | 68,413 | 5,000 | 1250 / 1250 / 1250 / 1250 | 1,250 / 250 | 5,000 | 37,282 | 0,5,10,15 |
| E | 2 | 66,129 | 5,000 | 1250 / 1250 / 1250 / 1250 | 1,250 / 250 | 5,000 | 37,282 | 0,5,10,15 |
| E | 3 | 67,358 | 5,000 | 1250 / 1250 / 1250 / 1250 | 1,250 / 250 | 5,000 | 37,282 | 0,5,10,15 |
| Q15 | 0 | 67,358 | 10,104 | 2526 / 2526 / 2526 / 2526 | 2,526 / 505 | 10,104 | 32,178 | 10,20,30,40 |
| Q15 | 1 | 68,413 | 10,262 | 2566 / 2566 / 2565 / 2565 | 2,566 / 513 | 10,262 | 32,020 | 10,20,30,40 |
| Q15 | 2 | 66,129 | 9,919 | 2480 / 2480 / 2480 / 2479 | 2,480 / 496 | 9,919 | 32,363 | 10,20,30,40 |
| Q15 | 3 | 67,358 | 10,104 | 2526 / 2526 / 2526 / 2526 | 2,526 / 505 | 10,104 | 32,178 | 10,20,30,40 |
| Q30 | 0 | 67,358 | 20,207 | 5052 / 5052 / 5052 / 5051 | 5,052 / 1010 | 20,207 | 22,075 | 10,20,30,40 |
| Q30 | 1 | 68,413 | 20,524 | 5131 / 5131 / 5131 / 5131 | 5,131 / 1026 | 20,524 | 21,758 | 10,20,30,40 |
| Q30 | 2 | 66,129 | 19,839 | 4960 / 4960 / 4960 / 4959 | 4,960 / 992 | 19,839 | 22,443 | 10,20,30,40 |
| Q30 | 3 | 67,358 | 20,207 | 5052 / 5052 / 5052 / 5051 | 5,052 / 1010 | 20,207 | 22,075 | 10,20,30,40 |

- **Q.** Q15 = round_half_up(0.15 N_s), Q30 = round_half_up(0.30 N_s) per seed (15.000% / 14.999%, 29.999% / 30.000%). Arm E uses Q = 5,000 = M_FU's Q (0.0743 x mean N = 5,001.5 rounded as in E1; 7.31-7.56% of N_s); same cut, same cap as M_FU. Where Q is not a multiple of 4 the first Q mod 4 rounds get one more question (sums equal Q); warm-up = round_half_up(0.25 Q) = the first round in all twelve cases.
- **Cycle 0 asks at least Q pairs on every seed (checked from code and logs, no cut from cycle 1 needed).** ConSam's cycle-0 draw is 42,282 pairs on every seed (E1 logs of the four M_FU runs: 12,078 ML + 25,204 CL kept + 5,000 cut, identical across seeds because the draw happens before any training; the G-off run reproduced it for seed 0). The largest Q is 20,524, so 21,758-32,363 pairs remain at cycle 0 and the cap does not bind there for any arm (N_s - Q >= 42,289, the sampler's cycle-0 budget). The arm runs' own `[consam-cycle0-cut]` and `[human-pair-cap]` lines (epoch 0) confirm the cut amounts and ML/CL split; they were **not yet written when this report was closed** and are listed by the collect script (`rounds.<seed>.cut`).
- **LR schedule** (from `train_al.py`, the launch uses its defaults): Adam lr 3.5e-4, `StepLR(step_size=20, gamma=0.1)`, `lr_scheduler.step()` once at the end of each epoch: lr 3.5e-4 for epochs 0-19, 3.5e-5 for 20-39, 3.5e-6 for 40-49. First drop at epoch 20, so arm E merges at the four equally spaced epochs **0, 5, 10, 15** of [0, 20).
- **Round 0 of E** runs inside epoch 0 after AAS's cycle-0 selection, the cut and NP3, through the same code path (units = post-NP3 labels, candidates bank-20 U DINOv2-20, DINOv2 order for the warm-up). **Bank at epoch 0:** the L2-normalised features of the ImageNet-pretrained ResNet-50 (`IMAGENET1K_V1`), extracted before any training step; the bank is changed only by the momentum updates of training steps, so at epoch 0 it is untrained (a weaker neighbour finder than at epoch 10, which is what arm E tests). Rounds at epochs 5 and 15 lie between AL cycles; the answers join the sampler's ML/CL lists like all merge answers, and the epoch's own DBSCAN + NP3 uses them.
- Per run the collect script records: questions and "same" answers per round, pairs used against the cap, per-dataset mAP and macro.

## Part 2: small-group candidate diagnostic (complete)

Method: Phase CR's nested spanning-forest count on the 12 K-R states (seeds 0-3, epochs 20/30/40), emitting each needed merge (forest edge between two units holding the same identity) with dataset, size of the smaller unit, class (a) outside the union / (b) in the union, not asked / (c) asked (`tools/partner_w/part2_merges.py`, `part2_aggregate.py`; per-merge records `/bhallukah/dd25007/phaseW/part2/merges_s*_ep*.json`). The per-state (a)/(b)/(c) counts and the pooled totals (N = 23,831; 1,860 / 13,099 / 8,872) are asserted equal to CR0's stored results.

**Rule: NOT CANDIDATE-LIMITED for turtles.** Pooled over the four turtle datasets and 12 states, **23 of 610** needed merges (**3.8%**) lie outside the union against the 30% bar.

| dataset | N | outside union | in union, not asked | asked | outside % | recovered by the epoch-40 labels |
|---|---|---|---|---|---|---|
| AmvrakikosTurtles (turtle) | 45 | 0 | 39 | 6 | 0.0% | 44.4% |
| CatIndividualImages | 6258 | 567 | 2900 | 2791 | 9.1% | 68.9% |
| Chicks4FreeID | 903 | 36 | 443 | 424 | 4.0% | 79.2% |
| CowDataset | 623 | 9 | 288 | 326 | 1.4% | 74.6% |
| DogFaceNet | 5511 | 504 | 2790 | 2217 | 9.1% | 69.6% |
| MPDD | 754 | 53 | 340 | 361 | 7.0% | 68.2% |
| MultiCamCows2024 | 4810 | 130 | 3480 | 1200 | 2.7% | 62.8% |
| PolarBearVidID | 1323 | 5 | 645 | 673 | 0.4% | 90.9% |
| PrimFace | 606 | 18 | 214 | 374 | 3.0% | 81.2% |
| ReunionTurtles (turtle) | 133 | 10 | 114 | 9 | 7.5% | 21.8% |
| SeaStarReID2023 | 2433 | 515 | 1534 | 384 | 21.2% | 44.8% |
| SouthernProvinceTurtles (turtle) | 407 | 13 | 291 | 103 | 3.2% | 59.0% |
| ZakynthosTurtles (turtle) | 25 | 0 | 21 | 4 | 0.0% | 52.0% |
| **all 13** | 23831 | 1860 | 13099 | 8872 | 7.8% | 66.9% |
| **4 turtle datasets pooled** | 610 | 23 | 465 | 122 | **3.8%** | 49.5% |

| size of the smaller unit (images) | all: N | outside % | recovered | turtles: N | outside % | recovered |
|---|---|---|---|---|---|---|
| 1 | 13833 | 4.0% | 73.0% | 502 | 1.4% | 52.2% |
| 2 | 3340 | 11.6% | 65.4% | 58 | 8.6% | 31.0% |
| 3-5 | 3561 | 13.2% | 59.3% | 34 | 2.9% | 50.0% |
| 6+ | 3097 | 14.6% | 50.1% | 16 | 62.5% | 31.2% |

- 502 of the 610 turtle merges join a singleton (outside share 1.4%); the only turtle size class with a high outside share is 6+ images (10 of 16, all SouthernProvinceTurtles), too few merges to matter for the pooled share. Amvrakikos and Zakynthos (45 and 25 merges) have none outside. Reunion 7.5%, SouthernProvince 3.2%.
- Across all 13 datasets small units are not the candidate problem either: the outside share is **lowest** for singletons (4.0%) and highest for 6+ units (14.6%); the only large share is SeaStarReID2023 (21.2%), as in CR.
- **"Recovered by epoch 50" is not derivable.** The K-R dumps hold the labels after the last merge round (epoch 40, `post_np3_after`); the labels of epochs 41-49 and 50 were not saved. The column above is the proxy "the two units' images carry the same plurality label in the epoch-40 post-merge labels of the same seed's replay" (for the epoch-20 and 30 states it asks whether the merge was made during rounds 2-4). It is **not** a measurement at epoch 50. Turtles are recovered less often (49.5%) than the pool (66.9%), but this is mostly "not asked in the 1,250 questions", not "not a candidate".

## Deviations from the preregistration

1. **"WR10k"**: no such config in this repository; read as the frozen M_FU launch on WildlifeReID-10k (prereg section 0).
2. **Arm E uses Q = 5,000 for every seed** (M_FU's Q), not 0.0743 x N_s (4,914-5,083).
3. **Smoke test failed once** (found a real resume bug, fixed; second run passed), and the check was corrected after its first verdict (see above). The G-off gate ran in the earlier tree (`a95a392`); the arms run in `2b1d65c`, one line of initialisation later.
4. **Scheduler restarted once** by me (stopped by its PID, state edited to reset the smoke job to pending); the running G-off wrapper was adopted.
5. Part 2 "recovered" is the epoch-40 proxy, not epoch 50.
6. The scheduler's log line `smoke test: FAIL` is the first version of the smoke check (see above); the gates in `w_result.json` are the corrected ones.

## Not measured, and why

- **Any mAP, any per-round count, any pair count or cut amount of the arms**: the runs have not got past epoch 0.
- **The peak memory and wall-clock of the arms on the shared cards**: sampled in each run's `vram.csv`; the 33,058 MiB gate is CR-E's measured peak plus 2 GiB, not re-measured; E1 timings may be 1.0-1.5x low.
- **Bit-identity of a resumed run to an uninterrupted one for the new paths** (rounds between AL cycles): the smoke test shows the path works after a resume, not that the result equals an uninterrupted run; G-off tests only the flag-off path. If an arm crashes and resumes, its trajectory is a valid run of the same configuration but not shown to be bitwise the same.
- **Epoch-50 recovery of the needed merges** (Part 2) and anything about merges at other rounds or datasets than the K-R states.
- **Whether a merge-budget effect, if any, comes from Q or from fewer cycle-0 pairs**: the arms confound them by design (the cut pays for the questions).

## Monitor and collect commands

```
source /bhallukah/dd25007/phaseV/env.sh
cd /storage/dd25007/AAS-ideas-w
$PY tools/partner_w/monitor.py                     # read-only: gates, one line per job, claims, free memory
tail -f /bhallukah/dd25007/phaseW/sched/sched.log  # launches, endings
cat /bhallukah/dd25007/phaseW/runs/<E|Q15|Q30>/s<S>/{cmd.txt,wrapper.log}
grep -E "consam-cycle0-cut|merge-queries|record-off-cycle" /bhallukah/dd25007/phaseW/runs/<ARM>/s<S>/attempt_*.log | cut -c1-300
$PY tools/partner_w/collect.py                     # the rules of section 3 applied mechanically; arms with an unfinished seed are skipped; merges its output into w_result.json
```
`collect.py` computes the macro of the final table per run (checkpoint_50 present, final micro asserted equal to the epoch-49 micro), the exact permutation p over the 70 splits, Hedges g, the paired per-seed difference, pairs used against N_s, per-dataset differences, per-round questions and "same" answers, the cut, the ADOPT / WORSE / NO CHANGE verdict of each arm, the adoption choice (largest mean difference; arms within 0.2 pp: E, then Q15, then Q30) and the budget curve (macro against Q at about 7.4% (E1 M_FU), 15% and 30% of N). I checked its mechanics by running it on the four E1 M_FU runs as a stand-in arm: it reproduces 59.412 / 58.968 / 59.304 / 59.632. If the scheduler is stopped, `nohup setsid $PY tools/partner_w/sched.py` from `/storage/dd25007/AAS-ideas-w` restarts it and it adopts the running wrappers from its state file. If an arm is adopted, the reruns (sampler-fixed, LBAS, backbones, BECA-L) are a separate phase and are not started.

## Addendum 14 Nov 2026: /bhallukah hang (10-14 Nov), runs moved to /storage

(Everything above this heading describes the state at the launch on 10 Nov; the ETA in my chat message of 10 Nov was wrong.)

- **What happened.** From about 20:25 on 10 Nov to about 04:50 on 14 Nov every read of `/bhallukah` timed out (processes in uninterruptible I/O wait, node load 300-430). The training processes of the running arms were killed with exit 143 on 11 Nov (10:35-15:35; I did not send these signals: the scheduler never kills anything). On 14 Nov the filesystem answered again (500 MB write 110 MB/s, read 60 MB/s) and the wrappers resumed what they could. Files written during the outage: only orphan `attempt_0.log` lines (checked with `find -newermt`); no resume file or checkpoint is from the outage window, every resume used a pre-outage file (epoch 9, 15 or 19).
- **Finished before this addendum (5 runs, `run.done` = FINISHED, `checkpoint_50` present):** E s0, s1, s2, Q15 s1, Q30 s0, each resumed once or twice (attempts 2-3: a crash at epoch 9-10 on 10 Nov (CUBLAS / faiss assertion or worker error, exit 134 / 1), then the outage). A resumed run is a valid run of the same configuration but **not shown bit-identical to an uninterrupted run on the new between-cycle paths** (as already stated under "Not measured"). Whether to count them or re-run them is the owner's decision; `collect.py` reports `attempts` per run.
- **Moved to `/storage/dd25007/phaseW_runs/<arm>/s<S>` (14 Nov 11:20, by `tools/partner_w/move_to_storage.sh` + `/storage/dd25007/phaseW_runs/do_move.sh`):** my scheduler and the wrapper process groups of Q15 s0, Q15 s2, Q30 s2, Q30 s3, E s3, Q15 s3 were stopped by PID (cwd checked), then: Q15 s0 and Q15 s2 copied and resumed from `resume_epoch20.pth` / `resume_epoch15.pth`; the four runs that had started less than an hour before restarted from scratch. `/bhallukah/dd25007/phaseW/runs/<arm>/s<S>` is now a symlink to the `/storage` directory (so scheduler, monitor and collect work unchanged); the old directories are kept as `*.nfs_aborted_14nov`. The scheduler was restarted from tree `/storage/dd25007/AAS-ideas-w-b` at `7274cb1`, whose `run_job.sh` additionally sets `TMPDIR=/storage/dd25007/phaseW_runs/tmp`; `git diff 2b1d65c 7274cb1 -- train_al.py infra spcl scripts` is empty (training path identical).
- **Left on /bhallukah:** Q30 s1 (epoch 49 of 50 at the time, 4 attempts, resumed from epoch 15 on 14 Nov 04:50). The queue state is in `sched/state.json`; Q15 s0 and s2 are in their third and second resumed attempt respectively (attempt numbers continue across the move).
- **Lost compute:** about 1 GPU-h each for the four restarted runs, about 15 min for Q15 s2; the outage itself stalled all runs for about 3.5 days.
- **Card 4** is used by another phase of this repo (`AAS-ideas-g0`), so the one-job-per-card rule keeps my scheduler off it.

## Results (added 15 Nov 2026; supersedes the "State" line above, which describes the launch)

All 12 arm runs finished (50 epochs, `checkpoint_50` present, final micro = epoch-49 micro). `collect.py` applied the preregistered rules mechanically; numbers in `/bhallukah/dd25007/phaseW/w_result.json` (rules) and `w_extra.json` / `w_extra.md` (descriptive tables, `tools/partner_w/extra_tables.py`). Prereg hash re-verified before this section: OK.

**Verdict: no arm is adopted. E is WORSE than M_FU. Q15 and Q30 are NO CHANGE ("cannot exclude effects up to 0.80 pp"); Q30 is the only arm whose mean gain reaches the +0.80 pp bar, and it misses the p rule (0.0571 against the required 0.0286).**

| arm | per-seed macro (s0 / s1 / s2 / s3) | mean | vs M_FU (59.329): diff, exact p, Hedges g | paired diff per seed | vs C0 (56.194): diff, p | pairs <= C0 cap | all 4 above all 4 of M_FU | verdict |
|---|---|---|---|---|---|---|---|---|
| E | 57.678 / 57.962 / 58.246 / 58.055 | 57.985 | **-1.343**, 0.0286, -4.54 | -1.73 / -1.01 / -1.06 / -1.58 | +1.79, 0.0286 | yes | no (all below) | **WORSE** |
| Q15 | 60.133 / 60.173 / 60.087 / 59.157 | 59.888 | +0.559, 0.1143, +1.22 | +0.72 / +1.21 / +0.78 / -0.48 | +3.69, 0.0286 | yes | no | NO CHANGE |
| Q30 | 59.883 / 59.581 / 60.542 / 61.148 | 60.288 | **+0.960**, 0.0571, +1.57 | +0.47 / +0.61 / +1.24 / +1.52 | +4.09, 0.0286 | yes | **no: seed 1 (59.581) is below M_FU's best seed (59.632)** | NO CHANGE |

Decision rule output: `adopt = none`. Per rule, the reruns (sampler-fixed, LBAS, backbones, BECA-L) are not started.

### Budget curve (macro mAP against Q; 4-seed means)

| Q as share of N | arm | macro | merge questions per run | pairs used (mean of 4 seeds) |
|---|---|---|---|---|
| 7.4% (Q = 5,000) | M_FU (E1) | 59.33 | 5,000 | 64,468 |
| 15% | Q15 | 59.89 (+0.56) | about 10,100 | 63,611 |
| 30% | Q30 | 60.29 (+0.96) | about 20,200 | 65,320 |
| 7.4%, early | E | 57.99 (-1.34) | 5,000 | 59,888 |

The curve rises with Q but flattens: +0.56 pp for the first 7.6 points of N, +0.40 pp for the next 15 points. Q30 against Q15 is not distinguishable (+0.40, exact p = 0.40, 2 of 4 seeds positive). Total human pairs are about the same in M_FU, Q15 and Q30 (the cap binds by design: the merge questions are paid for by cutting cycle-0 ConSam pairs), so Q is a reallocation of the same budget, not an extra budget. Q30 seed 0 used 67,273 of 67,358 pairs.

### Descriptive paired tests (post hoc, NOT preregistered; n = 4 pairs, seeds share split and training seed)

| comparison | mean diff | sd of the 4 paired diffs | seeds positive | paired t (df 3) p | exact sign-flip p (minimum 0.125) |
|---|---|---|---|---|---|
| Q30 - M_FU | +0.960 | 0.50 | 4 / 4 | 0.031 | 0.125 |
| Q15 - M_FU | +0.559 | 0.72 | 3 / 4 | 0.219 | 0.25 |
| E - M_FU | -1.343 | 0.37 | 0 / 4 | 0.005 | 0.125 |
| Q30 - Q15 | +0.401 | 1.15 | 2 / 4 | 0.535 | 0.75 |
| Q15 - E | +1.902 | 0.59 | 4 / 4 | 0.008 | 0.125 |

The paired view says Q30 is consistently ahead of M_FU on every seed, which the unpaired permutation test cannot register with a 70-split floor and one overlapping pair. It is not a rule: with 4 pairs the exact test cannot go below p = 0.125, and the paired t-test leans on a normality assumption that 4 points cannot support.

### Per-dataset mAP (%, mean of 4 seeds; differences in pp; descriptive, no per-dataset test)

| dataset | C0 | M_FU | E | Q15 | Q30 | E - M_FU | Q15 - M_FU | Q30 - M_FU | Q30 sd |
|---|---|---|---|---|---|---|---|---|---|
| AmvrakikosTurtles (turtle) | 20.93 | 23.14 | 20.00 | 20.50 | 19.22 | -3.14 | -2.64 | -3.92 | 1.95 |
| CatIndividualImages | 67.85 | 71.65 | 70.05 | 74.59 | 76.45 | -1.60 | +2.94 | +4.80 | 0.66 |
| Chicks4FreeID | 72.14 | 74.87 | 74.25 | 76.00 | 76.42 | -0.62 | +1.13 | +1.55 | 1.43 |
| CowDataset | 82.33 | 83.94 | 82.58 | 84.35 | 85.06 | -1.36 | +0.41 | +1.11 | 1.64 |
| DogFaceNet | 40.67 | 43.95 | 43.86 | 43.68 | 43.12 | -0.09 | -0.27 | -0.83 | 1.02 |
| MPDD | 82.65 | 83.83 | 83.72 | 85.11 | 84.61 | -0.11 | +1.28 | +0.78 | 1.34 |
| MultiCamCows2024 | 59.94 | 65.91 | 62.93 | 68.36 | 70.53 | -2.98 | +2.46 | +4.63 | 0.95 |
| PolarBearVidID | 60.38 | 63.54 | 63.44 | 65.31 | 64.50 | -0.11 | +1.76 | +0.95 | 1.20 |
| PrimFace | 50.99 | 57.02 | 56.32 | 57.70 | 60.03 | -0.70 | +0.69 | +3.02 | 1.04 |
| ReunionTurtles (turtle) | 28.46 | 28.96 | 28.56 | 28.06 | 27.20 | -0.41 | -0.91 | -1.76 | 0.71 |
| SeaStarReID2023 | 78.94 | 83.42 | 83.48 | 85.96 | 85.69 | +0.06 | +2.54 | +2.27 | 1.38 |
| SouthernProvinceTurtles (turtle) | 55.34 | 59.07 | 56.19 | 59.24 | 59.55 | -2.88 | +0.18 | +0.48 | 0.91 |
| ZakynthosTurtles (turtle) | 29.90 | 31.97 | 28.44 | 29.68 | 31.37 | -3.53 | -2.29 | -0.60 | 2.27 |
| **macro (13)** | 56.19 | 59.33 | 57.99 | 59.89 | 60.29 | -1.34 | +0.56 | +0.96 | |
| turtles (4) mean | 33.66 | 35.78 | 33.30 | 34.37 | 34.34 | -2.49 | -1.41 | -1.45 | |
| other 9 datasets mean | 66.21 | 69.79 | 68.96 | 71.23 | 71.82 | -0.83 | +1.44 | +2.03 | |
| micro (mean of 4 seeds) | 58.90 | 62.98 | 61.56 | 64.58 | 65.38 | -1.42 | +1.60 | +2.40 | |

- **Where Q30 / Q15 gain:** the large datasets: Cat +4.8 / +2.9, MultiCamCows2024 +4.6 / +2.5, PrimFace +3.0 / +0.7, SeaStar +2.3 / +2.5, Chicks +1.6 / +1.1, Cow +1.1 / +0.4. Mean over the 9 non-turtle datasets: Q30 +2.03, Q15 +1.44 (micro mAP +2.40 and +1.60).
- **Where they lose:** the four turtle datasets, mean -1.45 (Q30) and -1.41 (Q15) against M_FU (Amvrakikos -3.9 / -2.6, Reunion -1.8 / -0.9, Zakynthos -0.6 / -2.3, SouthernProvince +0.5 / +0.2), and DogFaceNet (-0.8 / -0.3). Per-dataset seed sds are 0.7-2.3 pp (Q30 column), so the turtle differences are within one to two seed sds, but they have the same sign for both arms. **Why the turtles lose is not measured.** One candidate cause, untested: Q15 and Q30 cut 10-20k ConSam pairs at cycle 0 (ConSam pairs per run fall from about 59.5k in M_FU to about 53.5k in Q15 and 45k in Q30), and the small turtle datasets get relatively few merge questions (their share of questions falls from 6.0% in M_FU to 5.7% in Q15 and 3.7% in Q30). Part 2 found the turtle merges are inside the candidate union (3.8% outside), so a candidate limit does not explain it.
- **E** is below M_FU on 12 of 13 datasets (SeaStar +0.06); the largest losses are Amvrakikos -3.1, Zakynthos -3.5, MultiCamCows -3.0, SouthernProvince -2.9.
- The macro is a mean of datasets, so a policy that helps big datasets and hurts small ones shows a smaller macro gain than the micro gain; the preregistered verdict is on macro.

### Questions per round: yield falls with Q (4 seeds pooled; "same" = answered same identity)

| arm | round (epoch) | questions (4 seeds) | same | same-rate | units merged away (before - after, sum) |
|---|---|---|---|---|---|
| M_FU | 1 (10) | 5000 | 3409 | 68.2% | 2642 |
| M_FU | 2 (20) | 5000 | 3436 | 68.7% | 2879 |
| M_FU | 3 (30) | 5000 | 3470 | 69.4% | 2742 |
| M_FU | 4 (40) | 5000 | 2056 | 41.1% | 1570 |
| **M_FU** | all | 20000 | 12371 | 61.9% | 9833 |
| E | 1 (0) | 5000 | 3572 | 71.4% | 3008 |
| E | 2 (5) | 5000 | 4102 | 82.0% | 3899 |
| E | 3 (10) | 5000 | 3941 | 78.8% | 3132 |
| E | 4 (15) | 5000 | 3846 | 76.9% | 3285 |
| **E** | all | 20000 | 15461 | 77.3% | 13324 |
| Q15 | 1 (10) | 10098 | 5330 | 52.8% | 4013 |
| Q15 | 2 (20) | 10098 | 5937 | 58.8% | 5074 |
| Q15 | 3 (30) | 10097 | 3790 | 37.5% | 2746 |
| Q15 | 4 (40) | 10096 | 1384 | 13.7% | 1059 |
| **Q15** | all | 40389 | 16441 | 40.7% | 12892 |
| Q30 | 1 (10) | 20195 | 8223 | 40.7% | 6163 |
| Q30 | 2 (20) | 20195 | 8250 | 40.9% | 6465 |
| Q30 | 3 (30) | 20195 | 2984 | 14.8% | 2292 |
| Q30 | 4 (40) | 20192 | 861 | 4.3% | 622 |
| **Q30** | all | 80777 | 20318 | 25.2% | 15542 |

- Arm E's yield is high (77% same, 13,324 units merged away against 9,833 in M_FU) and still the result is worse: early merges at an untrained memory bank are accurate in the sense that the answers are "same" often, but they do not translate into better mAP. In E, round 1 at epoch 0 asks the same 893 / 1,250 "same" on every seed (the epoch-0 state is identical across seeds up to the pretrained bank). Why early merging costs 1.3 pp is not measured; E also left 3.9-11.0k pairs unspent (below), so it mixes timing with a smaller budget.
- In Q30, rounds 3 and 4 yield 14.8% and 4.3% same. The last 20k questions (round 4 over 4 seeds: 20,192 questions, 861 "same") produce 622 units merged away. Round 4 of Q15 yields 13.7%. So most of the larger Q is spent on late questions with a low yield. A schedule that front-loads (Q30 rounds 1-2 take 40.7% yield) or stops on yield was not tested here (M_FR, E1, was routing on yield and was below M_FU).

### Where the questions went (share of all questions, 4 seeds pooled)

| dataset | M_FU | E | Q15 | Q30 |
|---|---|---|---|---|
| CatIndividualImages | 34.0% | 30.4% | 35.3% | 32.4% |
| MultiCamCows2024 | 9.2% | 9.3% | 16.1% | 19.6% |
| SeaStarReID2023 | 12.9% | 15.3% | 13.3% | 15.4% |
| DogFaceNet | 17.2% | 17.2% | 12.8% | 13.6% |
| PrimFace | 5.8% | 7.6% | 4.2% | 4.2% |
| Chicks4FreeID | 4.1% | 4.5% | 3.3% | 3.9% |
| MPDD | 2.3% | 3.3% | 2.1% | 2.5% |
| SouthernProvinceTurtles (turtle) | 3.3% | 0.6% | 3.3% | 2.5% |
| PolarBearVidID | 5.1% | 5.2% | 4.0% | 2.5% |
| CowDataset | 3.5% | 4.0% | 3.3% | 2.2% |
| ReunionTurtles (turtle) | 1.7% | 1.5% | 1.7% | 0.9% |
| ZakynthosTurtles (turtle) | 0.6% | 0.7% | 0.4% | 0.2% |
| AmvrakikosTurtles (turtle) | 0.4% | 0.4% | 0.3% | 0.1% |
| total questions | 20000 | 20000 | 40389 | 80777 |

Cat and MultiCamCows take the extra questions (MultiCamCows 9.2% -> 19.6% in Q30), which matches their gains (+4.6 pp). DogFaceNet, the other large dataset, gets a smaller share under larger Q (17.2% -> 13.6%) and does not gain.

### Pairs and attempts per run

| arm | seed | pairs used | cap | unspent | merge questions | ConSam pairs | attempts (1 = uninterrupted) | macro |
|---|---|---|---|---|---|---|---|---|
| M_FU | 0 | 65011 | 67358 | 2347 | 5000 | 60011 | 1 | 59.412 |
| M_FU | 1 | 63757 | 68413 | 4656 | 5000 | 58757 | 1 | 58.968 |
| M_FU | 2 | 65669 | 66129 | 460 | 5000 | 60669 | 1 | 59.304 |
| M_FU | 3 | 63436 | 67358 | 3922 | 5000 | 58436 | 1 | 59.632 |
| E | 0 | 58561 | 67358 | 8797 | 5000 | 53561 | 3 | 57.678 |
| E | 1 | 57454 | 68413 | 10959 | 5000 | 52454 | 2 | 57.962 |
| E | 2 | 60128 | 66129 | 6001 | 5000 | 55128 | 2 | 58.246 |
| E | 3 | 63410 | 67358 | 3948 | 5000 | 58410 | 1 | 58.055 |
| Q15 | 0 | 62353 | 67358 | 5005 | 10104 | 52249 | 2 | 60.133 |
| Q15 | 1 | 64327 | 68413 | 4086 | 10262 | 54065 | 3 | 60.173 |
| Q15 | 2 | 64106 | 66129 | 2023 | 9919 | 54187 | 3 | 60.087 |
| Q15 | 3 | 63659 | 67358 | 3699 | 10104 | 53555 | 1 | 59.157 |
| Q30 | 0 | 67273 | 67358 | 85 | 20207 | 47066 | 2 | 59.883 |
| Q30 | 1 | 65308 | 68413 | 3105 | 20524 | 44784 | 3 | 59.581 |
| Q30 | 2 | 64969 | 66129 | 1160 | 19839 | 45130 | 1 | 60.542 |
| Q30 | 3 | 63729 | 67358 | 3629 | 20207 | 43522 | 1 | 61.148 |

- Every run is at or below its C0 cap. E and Q15 leave more of the cap unspent (E 3.9-11.0k, Q15 2.0-5.0k) than M_FU (0.5-4.7k); why ConSam's later cycles use fewer pairs after early or large merging is not measured.
- **Resumed runs.** 8 of 12 runs were resumed one or more times (attempts > 1; the crash at epoch 9-10 on 10 Nov and the outage). The uninterrupted runs are E s3, Q15 s3, Q30 s2, Q30 s3. Their macros: E s3 58.055 (the other E seeds 57.68 / 57.96 / 58.25), Q15 s3 59.157 (the others 60.13 / 60.17 / 60.09), Q30 s2 and s3 60.542 / 61.148 (the others 59.883 / 59.581). There is no consistent direction (uninterrupted is lowest for Q15 and highest for Q30), and each arm has 1-2 uninterrupted seeds, so this can neither show nor exclude a resume effect. For Q30, the two uninterrupted seeds give +1.24 and +1.52 pp over M_FU; the two resumed seeds give +0.47 and +0.61. For Q15, the uninterrupted seed gives -0.48, the three resumed +0.72 / +1.21 / +0.78. Any decision that rests on Q30 or Q15 mean gains rests on a mixed set of resumed and uninterrupted runs.

### Things that bear on the decision

1. **Under the registered rule the answer is NO CHANGE for Q30** (and for Q15); nothing in Part 1 qualifies for adoption. Q30's mean gain (+0.96) is above the MDE and all four paired differences are positive, but one of its seeds (s1) is below M_FU's best seed, so the p = 0.0286 condition fails.
2. **Q30 is a real candidate, not a null.** The simulation below uses the observed spreads (M_FU sd 0.28, Q30 sd 0.70; descriptive, assumes normal seeds): if the true Q30 gain were +0.96 pp, a new 4 + 4 comparison would satisfy "all 4 above all 4" with probability about 0.43-0.67 (sd 0.77 / 0.50); for a true +0.80 pp, 0.32-0.51; for +0.50 pp, 0.15-0.23. So a repeat of the same design would more likely miss than hit even if the effect is real. A confirmation would need either more seeds with a new pre-registered rule (not allowed by the current rule without one) or a design with a paired comparison, and about 4 x 17 GPU-h = 70 GPU-h per 4 Q30 seeds (E1 timings; the two uninterrupted Q30 runs of this phase took about 12-13 h each on the quieter cards of 14-15 Nov).
3. **The gain is concentrated in the big datasets and costs the turtles** (+2.0 on 9 datasets, -1.4 on the 4 turtles). If the target is macro over all 13 datasets this nets to +0.96; if small-identity datasets matter more, Q is not a free improvement.
4. **E should be dropped**: all four seeds below M_FU, 12 of 13 datasets lower, and the same-rate (77%) shows it is not a yield problem.
5. **Q15 vs Q30**: not distinguishable. Q30 spends 4 x the merge questions of M_FU for a gain of about 1 pp, with a last-round yield of 4%.
6. **Caveats that limit all of this:** n = 4 per arm; 8 of 12 runs resumed; the preregistered test cannot return p below 0.0286 and cannot register a one-seed overlap; Q is confounded with the cycle-0 cut by design (the questions are paid for by fewer ConSam pairs), so "more questions" and "fewer ConSam pairs" are not separated; the M_FU comparator was run uninterrupted on a quieter period.

### Not measured, and why (additions)

- Whether the resumed runs equal uninterrupted ones on the between-cycle paths (no paired rerun).
- Why the turtles lose under larger Q, and why E loses (no run varies one factor at a time).
- Any Q between 15% and 30%, any Q above 30%, other round timings, and the combination of larger Q with yield stopping.
- The effect of the 4 + 4 permutation test's floor: Q30's p = 0.0571 is one overlapping pair; no further seeds exist under the current rule.

