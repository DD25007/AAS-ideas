# Phase CR-E: pre-registration (verbatim task text and rule)

Written before any GPU job of this phase. Branch `cre-macro-order` (from `cr-candidate-recall` 741cd89), worktree `/storage/dd25007/AAS-ideas-cre`. This file changes only through hashed addenda (`reports/phaseCRE_prereg_addendum<N>.md`), written before the affected result exists.

---

# Phase CR-E: end-to-end arm for the macro-normalised merge order (CR2), 4 seeds

Context: read reports/phaseCR_candidate_recall.md and reports/phaseCR_prereg_addendum1.md (items 15–16 define the CR2 order and M_d; tools/partner_cr/sim.py implements them). Frozen M_FU = E1 arm (reports/phaseE1_1_gate.md).

## Setup
- New branch `cre-macro-order` from `cr-candidate-recall` HEAD (741cd89); worktree `/storage/dd25007/AAS-ideas-cre`. Outputs in `/bhallukah/dd25007/phaseCRE/`.
- New flag `--merge-order {p, macro_norm}` (default p). With `macro_norm`, from merge cycle 2 onward the scorer's ranked list is re-ordered by P·|A|·|B|/M_d, exactly as in sim.py:
  - no GT in the score;
  - refits every 250 answers as now;
  - cycle 1 (epoch 10) keeps the DINOv2 warm-up order, unchanged.
- **Sampler:** unfixed (the headline pairing). Pair cap: C0 same-seed totals, as M_FU.
- **GPU rule:** no shared lock directory. Launch a job on a card only if its free memory is ≥ the job's measured peak + 2 GiB. At most one job per card from this repo; Stage 2 jobs from AAS-ideas count, so use other cards. Never stop a run for exceeding its projection; report the overrun.

## Step 0: pre-registration
Write `reports/phaseCRE_prereg.md` (rule below, verbatim) and its sha256 before any GPU job.

## Gates (STOP if any fails)
- **G-off (flag off):** replay the M_FU s0 segment from `resume_epoch10.pth` with `--exit-after-epoch 20` and the dump flag on. The epoch-20 questions, answers, post-NP3 labels and every tensor of `resume_epoch20.pth` must be bit-equal to the original run (as K-R D0).
- **G-on (flag on):** the same segment with `--merge-order macro_norm`. The 1,250 epoch-20 questions (pairs, order, P) must equal CR's offline cr2 list for s0 ep20 exactly (P within 1e-12).
- **Prefix identity:** confirm from the code that the flag cannot change anything before cycle 2. Then every seed's arm may start from that seed's M_FU `resume_epoch10.pth`.

## Arm
- **M_CR2:** M_FU arguments + `--merge-order macro_norm`, train-seeds 0–3, resumed from each seed's M_FU `resume_epoch10.pth`, through epoch 50.
- **Projection (write it in the report before launch):** per seed, the M_FU wall time from epoch 10 to 50 from the E1 logs, × 1.3 for load. Sum it, and show a cost table. The owner approved GPU use.

## Rule (pre-registered)
- **ADOPT (M_FU v2)** iff all of:
  - M_CR2 − M_FU macro mAP ≥ +0.5 pp (4-seed means; M_FU from E1);
  - exact permutation p < 0.05 over the 70 splits;
  - pairs ≤ the C0 cap on every seed.
- **NEGATIVE** iff the difference is ≤ −0.5 with p < 0.05.
- Otherwise **INCONCLUSIVE**, and M_FU stays.
- Report alongside, as descriptive only: micro mAP (flag a micro drop ≥ 0.5 pp as a trade-off), per-dataset mAP, the 4-turtle-dataset mean, merges recovered, wrong joins and questions per dataset per cycle.

## Report (one file, then commit and STOP)
`reports/phaseCRE_result.md` containing:
- gates;
- the projection against the actual cost;
- per-seed macro and micro, with pairs;
- the verdict (mechanical);
- per-dataset table;
- deviations;
- "Not measured, and why";
- reproduce commands.

Numbers in `cre_result.json`. Verify the prereg hash before writing. Commit, then STOP.
