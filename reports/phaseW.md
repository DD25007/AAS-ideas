# Phase W: more and earlier merge questions, end to end. Launch report

Written for: the project owner, who will message when the runs are done and needs the gates, the launch facts and the commands to collect the verdict. Branch `w-budget` (from `v-validate` 80b1045), worktree `/storage/dd25007/AAS-ideas-w`; numbers in `/bhallukah/dd25007/phaseW/w_result.json`. Prereg `reports/phaseW_prereg.md` and cost table `reports/phaseW_cost_table.md`: hashed (`reports/phaseW_prereg.sha256.txt`) before any result; `sha256sum -c` re-run immediately before this report: OK.

**State: Part 2 finished; G-off and the smoke test passed; Part 1 launched, 3 of 12 runs running, 9 queued; no arm has produced a number.** Nothing in this report is a result about E, Q15 or Q30.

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
