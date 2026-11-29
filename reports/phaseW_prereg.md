# Phase W pre-registration: more and earlier merge questions, end to end (Part 1, GPU) and the small-group candidate diagnostic (Part 2, CPU)

Written 10 Nov 2026 on branch `w-budget` (from `v-validate` 80b1045), before any Phase W result, any G-off result and any run. Hashed in `reports/phaseW_prereg.sha256.txt` together with `reports/phaseW_cost_table.md`. Owner approved launching (10 Nov); the cost table is written first anyway.

## 0. Definitions used throughout

- **M_FU** = the frozen UNFIXED M_FU of Phase E1 (`/bhallukah/dd25007/phaseE1/runs/M_FU/s0..3`): per-seed macro mAP 59.412 / 58.968 / 59.304 / 59.632 (mean 59.329). **C0** = plain ConSam, per-seed 56.205 / 55.902 / 56.161 / 56.508 (mean 56.194; `phaseD2` C0 table). Comparators of every arm: these E1 runs and C0. (Numbers recomputed from the logs by `tools/partner_w/collect.py`; the rounded values above are for reading.)
- **N_s** = the C0 pair total of seed s = the human-pair cap of M_FU's seed s: 67,358 / 68,413 / 66,129 / 67,358 (mean 67,314.5). The "C0 cap" of the ADOPT rule is N_s.
- "WR10k frozen config": there is no file or flag of that name in this repository (the string occurs only in the idea-1 history, about a different setting). Read as **the frozen M_FU launch on the WildlifeReID-10k data** (`-d wildlife --subset combined -s ConSam --seed 1 --split-seed 0 --canonical-pairs -j 6 --deterministic --train-seed S --fast-rerank`, FUSE_U ordering, DINOv2-L second view, species cache, `tools/partner_e1/common.sh::arm_flags`, `train_al.py` defaults: ResNet-50, Adam lr 3.5e-4, StepLR step 20 gamma 0.1, 50 epochs, 400 iterations per epoch, AL cycles every 10 epochs). If the owner meant something else, this is the point to say so; nothing below depends on any other reading.
- round_half_up(x) = floor(x + 1/2); all budget arithmetic below is integer arithmetic.

## 1. Code (flags only; flag off = the M_FU launch path)

New flags in `train_al.py` / `infra/` (all default None; they need `--merge-queries fuse_u|fuse_sel`, `--merge-order p`, no routing, no LF): `--merge-epochs` (explicit epochs of the merge rounds, may lie between AL cycles), `--merge-q-list` (questions per round), `--merge-warmup`, `--merge-refit` (replace the hard-coded 1,250 / 250 of `infra/merge_fuse.py`). With `--merge-epochs`, a round at an epoch that is not an AL cycle is logged in `run_record.json` under `merge_rounds_off_cycle` and after a resume the loop re-binds `ml_pairs`/`cl_pairs` to the sampler's own lists. Resume files record the new keys only when given.

**Gate G-off** (seed 0, GPU): the M_FU launch (no new flag) from epoch 0 to the end of epoch 10 (`--resume-save-epochs 4,9,10 --exit-after-epoch 10`), compared with the original M_FU seed 0: the R1 question list (all fields, in order), answers, the labels the merge step received (`labels_pre_merge`), the post-NP3 labels, the memory bank (float16) and every tensor / array / list / RNG state of `resume_epoch10.pth` must be bit-identical (`tools/partner_w/goff_check.py`, same comparison as G-pre of V2a). If it fails, Part 1 stops (no arm is launched, running arms of this phase are not stopped by anything but their own wrappers) and the failure is reported. CPU companion test (`param_test.py`): on K-R state (seed 0, epoch 20), `ask_fuse` with `first_n/every` = None, = (1250, 250) gives identical questions and answers and reproduces the logged questions. A GPU smoke test of the new flags (`tools/partner_w/smoke.sh`, short epochs) is run before the arms; its result is in the launch report.

## 2. Part 1: arms (4 seeds each, full runs from epoch 0, M_FU configuration otherwise)

All three arms: FUSE_U ordering with the E1 scorer, candidates = memory-bank-20 ∪ DINOv2-20, first `warm-up` answers of the run in R_DINO order, refit every `refit` answers on all answers received so far, cap N_s on all human pairs, paid for by cutting the last Q of AAS's cycle-0 pairs in production order (`--consam-cycle0-cut Q`), ConSam's later cycles get what the cap leaves (`--human-pair-cap N_s`, the merge rounds still to come are reserved).

- **Arm Q15**: Q = round_half_up(0.15 N_s). 4 rounds at epochs 10 / 20 / 30 / 40 (Q/4 each; if Q is not a multiple of 4 the first Q mod 4 rounds get one more question, so the counts sum to Q), warm-up = round_half_up(0.25 Q) (= the first round in every case below), refit every round_half_up(0.05 Q).
- **Arm Q30**: as Q15 with 0.30 N_s.
- **Arm E (early)**: Q = 5,000 = M_FU's Q (0.0743 × mean N = 5,001.5, rounded to 5,000 as in E1; per seed 7.31–7.56% of N_s), 4 rounds of 1,250 at epochs 0 / 5 / 10 / 15, warm-up 1,250, refit 250, cut 5,000, cap N_s. The epochs are four equally spaced epochs of [0, 20): the first LR drop is at epoch 20 (`torch.optim.lr_scheduler.StepLR(step_size=20, gamma=0.1)`, `lr_scheduler.step()` once at the end of each epoch: lr 3.5e-4 for epochs 0–19, 3.5e-5 for 20–39, 3.5e-6 for 40–49). Round 0 runs inside epoch 0 after AAS's cycle-0 selection, the cycle-0 cut and NP3, from the same code path as the other rounds (units = the post-NP3 labels, candidates = bank-20 ∪ DINOv2-20, DINOv2 order for the warm-up). At epoch 0 the memory bank is the L2-normalised features of the ImageNet-pretrained ResNet-50 (`IMAGENET1K_V1`, extracted before any training step; the bank is updated only by the momentum updates of training steps, so at epoch 0 it is untrained). Rounds at epochs 5 and 15 are between AL cycles (ConSam draws pairs only at 0, 10, 20, 30, 40): the labels are the epoch's own DBSCAN + NP3 with all answers so far, the answers join the sampler's ML/CL lists like every merge answer.

Per-seed numbers (`tools/partner_w/plan.py`, `/bhallukah/dd25007/phaseW/plan.json`; AAS's cycle-0 draw is 42,282 pairs on every seed, E1 logs: 12,078 + 25,204 kept + 5,000 cut, so Q ≤ 20,524 is always available there; the cap does not bind at cycle 0 for any arm: N_s − Q ≥ 42,289 = the sampler's cycle-0 budget; if it did, the remainder would come from cycle 1):

| arm | seed | N | Q | Q/N | questions per round | warm-up | refit | cut | cycle-0 pairs kept | merge epochs |
|---|---|---|---|---|---|---|---|---|---|---|
| E | 0 | 67,358 | 5,000 | 7.423% | 1250 / 1250 / 1250 / 1250 | 1,250 | 250 | 5,000 | 37,282 | 0,5,10,15 |
| E | 1 | 68,413 | 5,000 | 7.309% | 1250 / 1250 / 1250 / 1250 | 1,250 | 250 | 5,000 | 37,282 | 0,5,10,15 |
| E | 2 | 66,129 | 5,000 | 7.561% | 1250 / 1250 / 1250 / 1250 | 1,250 | 250 | 5,000 | 37,282 | 0,5,10,15 |
| E | 3 | 67,358 | 5,000 | 7.423% | 1250 / 1250 / 1250 / 1250 | 1,250 | 250 | 5,000 | 37,282 | 0,5,10,15 |
| Q15 | 0 | 67,358 | 10,104 | 15.000% | 2526 / 2526 / 2526 / 2526 | 2,526 | 505 | 10,104 | 32,178 | 10,20,30,40 |
| Q15 | 1 | 68,413 | 10,262 | 15.000% | 2566 / 2566 / 2565 / 2565 | 2,566 | 513 | 10,262 | 32,020 | 10,20,30,40 |
| Q15 | 2 | 66,129 | 9,919 | 14.999% | 2480 / 2480 / 2480 / 2479 | 2,480 | 496 | 9,919 | 32,363 | 10,20,30,40 |
| Q15 | 3 | 67,358 | 10,104 | 15.000% | 2526 / 2526 / 2526 / 2526 | 2,526 | 505 | 10,104 | 32,178 | 10,20,30,40 |
| Q30 | 0 | 67,358 | 20,207 | 29.999% | 5052 / 5052 / 5052 / 5051 | 5,052 | 1010 | 20,207 | 22,075 | 10,20,30,40 |
| Q30 | 1 | 68,413 | 20,524 | 30.000% | 5131 / 5131 / 5131 / 5131 | 5,131 | 1026 | 20,524 | 21,758 | 10,20,30,40 |
| Q30 | 2 | 66,129 | 19,839 | 30.000% | 4960 / 4960 / 4960 / 4959 | 4,960 | 992 | 19,839 | 22,443 | 10,20,30,40 |
| Q30 | 3 | 67,358 | 20,207 | 29.999% | 5052 / 5052 / 5052 / 5051 | 5,052 | 1010 | 20,207 | 22,075 | 10,20,30,40 |

For each arm and seed record: questions asked and "same" answers per round, pairs used vs the cap, per-dataset mAPs and the macro (`tools/partner_w/collect.py`; mAP = the final-table macro of the last attempt log with `checkpoint_50` present, final micro asserted equal to the epoch-49 micro, as in E1/V2a).

## 3. Pre-registered rules (exact two-sided permutation on per-seed macro, 4 + 4, minimum p = 0.0286; also the paired per-seed difference)

Applied to every arm against C0 and against M_FU (difference = mean of the arm's four per-seed macros minus mean of the comparator's four; p = exact permutation over the 70 splits; Hedges g reported).

- **ADOPT arm X as the new method iff**: mean Δ vs M_FU ≥ +0.80 pp (the MDE), p = 0.0286 (all 4 seeds above all 4 of M_FU), and pairs ≤ the C0 cap on every seed.
  - If several qualify, adopt the largest mean Δ; on a tie within 0.2 pp, the one closer to M_FU (Q15 before Q30, E before either). Operational reading: among the qualifying arms take those whose mean Δ is within 0.2 pp of the largest; of these adopt the first in the order E, Q15, Q30.
- **WORSE** iff Δ ≤ −0.5 and p < 0.05. Otherwise **NO CHANGE** (reported as "cannot exclude effects up to 0.80 pp").
- Whatever happens, report the budget curve: macro vs Q at 0.0743 (E1 M_FU), 0.15 and 0.30 (per seed and mean, with pairs used).
- If an arm is adopted, the reruns (sampler-fixed, LBAS, backbones, BECA-L) are a separate phase; they are not started.

## 4. Part 2 (CPU only): small-group candidate diagnostic on the 12 K-R states (seeds 0-3, epochs 20 / 30 / 40; `/bhallukah/dd25007/phaseK/dump/replay`)

Needed merges, units, the candidate union (memory-bank-20 ∪ DINOv2-20, implied pairs dropped) and "asked" are those of Phase CR (`reports/phaseCR_prereg_addendum1.md` items 1-5, 7: nested spanning-forest count per GT identity, duplicate-file images excluded; the per-state totals must reproduce CR0's N and its (a)/(b)/(c) split exactly, asserted). For every needed merge (the forest edge joining two units that hold the same identity) record: dataset; size bucket of the smaller of the two units, in images (1, 2, 3-5, 6+); whether the merge is in the candidate union (not CR0's class (a)); whether it was asked (CR0's class (c)); whether it was recovered by epoch 50 of that seed's M_FU run if derivable from the saved states, otherwise say so (the K-R dumps hold the labels after the round at epoch 40; the labels of epochs 41-49 and 50 were not saved: the proxy used, if any, is stated in the report). **Rule: CANDIDATE-LIMITED for turtles iff, pooled over the four turtle datasets (AmvrakikosTurtles, ReunionTurtles, SouthernProvinceTurtles, ZakynthosTurtles) and the 12 states, at least 30% of the needed merges lie outside the union.** The same share is reported for every dataset.

## 5. Resources and rules of operation

- GPU rule: no shared lock directory; a job starts only on a card with free memory ≥ 31,010 MiB + 2 GiB = 33,058 MiB; at most one job per card from this repo (a card with any process whose cwd is under `/storage/dd25007/AAS-ideas*` is taken); cards are claimed explicitly in `/bhallukah/dd25007/phaseW/claims/<card>` (`<wrapper pid> <job>`); never `pkill`/`killall`, stop only my own PIDs (identified by working directory); never stop a job for an overrun, report it. Scheduler pattern of V2a (`tools/partner_w/sched.py`, detached; wrappers restart a crashed attempt from the run's newest resume file once the card again has the memory).
- Outputs under `/bhallukah/dd25007/phaseW/`; environment `/bhallukah/dd25007/phaseV/env.sh`. Nothing heavy goes to /tmp.
- Cost: `reports/phaseW_cost_table.md`.
- This phase writes the launch report `reports/phaseW.md`, commits, and stops; it does not wait for the runs.
