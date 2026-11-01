# Phase K-R — clustering mathematics on exact, re-dumped M_FU merge states: all arms KILLED

Written for: the project owner, who needs the mechanical verdicts and the caveats before deciding what to run next.

Branch `k-cluster-math`, worktree `/storage/dd25007/AAS-ideas-k`. Pre-registered rules: `reports/phaseK_prereg.md` plus addenda 1 and 2 (hashes verified, below). Every number is in `/bhallukah/dd25007/phaseK/k_result.json` (full tables: `report_tables.md` in the same directory). The earlier attempt that stopped at G1 is kept at the end, marked superseded.

## Bottom line

- The 12 states were re-dumped on the GPU (12 segment replays) and **all three replay gates pass on all 12**: D0 (the dump does not perturb the run), G1 (every logged question, answer and order reproduced; P differs by exactly 0.0) and G2 (standalone NP3 reproduces the dumped partition before and after the answers).
- **No arm is ALIVE.** K1-SW, K1-SQ, K2-MC, K2-IMG, K3, K4-V and K4-U are all KILLED by the pre-registered rules, applied mechanically.
- One gate clause is not met as literally written: G3's "0 hard-constraint violations on the real states" shows 2 (CL pairs), both already inside one NP3 unit before the multicut ran. The solver introduced none and a merge-only multicut cannot remove them (section G3). No K2 verdict depends on this: K2-MC passes the rule on 0 of 12 states.
- Cost: 57.4 GPU-h against a 43.3 GPU-h projection (the overrun and its causes are in the provenance table); CPU work about 2 CPU-h (estimated, not metered) against the 24 CPU-h cap.

## Verdict table (rules from the prereg, applied by `tools/partner_k/aggregate.py`)

| arm | rule | numbers | verdict |
|---|---|---|---|
| K1-SW (P·\|A\|·\|B\|) | macro pair recovery ≥ 1.05 × control on ≥ 10/12 states **and** SeaStar question share ≥ 0.80 × control (pooled) | 5/12 states; SeaStar share 0.0053 vs control 0.0344 = 0.155 | **KILLED** (both conditions fail) |
| K1-SQ (P·√(\|A\|·\|B\|)) | same | 8/12 states; SeaStar share 0.0243 vs 0.0344 = 0.707 | **KILLED** (both conditions fail) |
| K2-MC (NP3 + multicut) | needed merges fall ≥ 15 % and pairwise precision ≥ NP3 − 0.5 pp, on ≥ 10/12 | 0/12 states. The fall condition holds on 4 states (all epoch 20: 17.7, 19.6, 21.8, 22.1 %), but precision falls 0.85–3.11 pp on those 4. At epochs 30 and 40 the fall is 0.3–5.2 % | **KILLED** (no MATH NEEDED / THRESHOLD SUFFICES label is assigned, since it is not ALIVE; for the record MC's F1 is above the better of TH50/TH90 on 12/12) |
| K2-IMG (image-level multicut) | same rule against NP3 | 0/12; precision 0.07–0.38 against NP3's 0.85–0.98 | **KILLED** |
| K3 (persistence f8, f9) | merges recovered ≥ control + 2.0 pp on ≥ 10/12 | 1/12 (s3 ep30, +5.57 pp); mean difference −0.24 pp; no state excluded | **KILLED** |
| K4-V (verify planned merges) | ≥ 1.05 × control on ≥ 10/12 and SeaStar guard | 2/12; guard passes (ratio 1.029) | **KILLED** |
| K4-U (structural uncertainty) | same | 3/12; guard passes (ratio 1.297) | **KILLED** |

Two descriptive observations that the rules do not use but a reader will want:

- K1-SW and K1-SQ raise macro pair recovery in the early cycles (epoch 20: ratio 1.11–1.43 for SW, 1.55–1.74 for SQ, on all four seeds) and lose it by epoch 40 (SW 0.56–0.80, SQ 0.76–0.91). They also recover fewer merges (mean 320 and 520 against 718 for the control) and create about 3× the wrong joins (mean 4,875 and 4,544 against 1,655). The SeaStar questions are nearly all dropped by SW.
- K2-MC has a real but small effect on the unit count (mean needed merges 1,372 → 1,204; F1 0.818 → 0.827; precision 0.9385 → 0.9322). It beats the threshold baselines in F1 everywhere (TH50 precision 0.39 on average: it merges everything above 0.5).

## Step 1: the dump flag and gate D0

`--dump-merge-state DIR` (default off; `infra/merge_dump.py`, hooks in `train_al.py` and `infra/merge_fuse.py`, commit `10f58f4`). At each merge cycle it writes one `merge_state_s<train_seed>_epoch<epoch>.npz` with the float32 bank used for scoring, the run's float32 rerank matrix, the DBSCAN, FINCH, pre-NP3 and post-NP3 labels (before and after the answers), ML/CL lists before and after, the candidate list with its 7 features, the scorer coefficients at every refit, every asked question with P, answer and position, and the RNG states. The CPU plumbing test (`tools/partner_k/test_dump_offline.py`) shows identical questions with and without the flag.

**D0 passes on all 12 segments.** For each: all 1,250 questions identical in all fields, answers identical, P bitwise equal, pre-merge labels identical, float16 bank identical, and every tensor of the new `resume_epoch<E>.pth` bit-equal to the original run's (263,938 leaves compared for s0 ep40, 0 mismatches; the counts per segment are in `dump/replay/s<S>_ep<E>/d0.json`).

## Step 2: per-state replay provenance

Every state is a **segment replay** from `resume_epoch<E−10>.pth` (the resume file at the end of epoch E−10 holds the bank used by the cycle at the start of epoch E; `resume_epoch<E>` holds a later bank and cannot be used). No seed needed a full replay from epoch 0. Hours are card-held wall hours from the `started`/`finished` stamps.

| seed | epoch | projection (GPU-h) | actual (GPU-h) | card | note |
|---|---|---|---|---|---|
| 0 | 20 | 2.95 | 1.48 | 5 | the D0 gate segment, run alone first |
| 0 | 30 | 3.47 | 7.96 | 0 | 2.3 × projection; cause not diagnosed (shared card) |
| 0 | 40 | 3.29 | 4.84 | 3 | |
| 1 | 20 | 4.54 | 4.96 | 5 | |
| 1 | 30 | 4.18 | 5.45 | 6 | |
| 1 | 40 | 3.68 | 5.74 | 2 | first start lost to a slot-lock race (no GPU time) |
| 2 | 20 | 3.46 | 4.42 | 3 | |
| 2 | 30 | 3.02 | 4.08 | 6 | |
| 2 | 40 | 3.17 | 4.14 | 3 | attempt 1 died at start-up (Faiss cuBLAS assertion, exit 134) after 0.25 h |
| 3 | 20 | 3.69 | 3.59 | 1 | |
| 3 | 30 | 4.03 | 3.57 | 4 | |
| 3 | 40 | 3.83 | 4.43 | 4 | attempt 1 hit a CUDA OOM after 2.48 h (exit 1) |

Projection 43.3 GPU-h; successful segments 54.6 GPU-h; failed attempts 2.7 GPU-h (s2 ep40 0.25, s3 ep40 2.48); **total 57.4 GPU-h**, 33 % over the projection. The overrun is not from any change to the runs (they are deterministic and D0 passes) but from the shared cards (the projection used the original runs' load). No run was stopped for the overrun. The three failures were resource failures (card taken by another job), not numerical; the failed attempt directories are kept as `s*_ep40.failed1`.

**Incident, s3 ep40.** A tool timeout left two copies of the retry wrapper for this segment running. At 11:58 the second one found `attempt.log` present, counted that as a failed attempt and renamed the live run's output directory to `s3_ep40.failed2` while the run was at epoch 30 (the live run's `attempt.log` therefore sits there; I copied it back). I killed the duplicate and restored `hist_epoch30.npz`, `cmd.txt` and `started` into the new `s3_ep40/` before the run reached the merge step. D0 for this segment passes (it compares the dump and the full resume file bitwise with the original run), so the rename did not change the result. The `s3_ep40.failed2` directory is the same run as `s3_ep40`, not an extra attempt, and its 4.42 GPU-h is not counted twice above.

Dumps: 30 GB under `/bhallukah/dd25007/phaseK/dump/replay/` (not committed).

## Gates G1–G3

**G1 (addendum 1): PASS on 12/12, strict.** The harness on dumped inputs reproduces all 1,250 logged questions of every state: same pairs in the same order, same answers, candidate lists bitwise equal; max |P − logged P| = 0.0 (the 1e-12 criterion and the 1e-6 fallback were not needed). Both the infra `ask_fuse` and the K question loop (control arm) were checked. Table: `report_tables.md`.

**G2 (addendum 1): PASS on 12/12.** Standalone NP3 (`constrained_clustering`, `~DBSCAN`, `min_samples=4`, canonical pairs on, per-cluster skip off) on the dumped pre-NP3 labels, constraints and float32 rerank matrix reproduces the dumped post-NP3 partition exactly (identical up to label names), both before the answers and after them. Cluster counts after the answers: 1,838–3,466 (per state in `report_tables.md`).

**G3 (multicut solver).**

| solver | exact on 200 random graphs (3–8 nodes) | mean energy gap | max gap |
|---|---|---|---|
| nifty 1.2.4 (conda-forge) GAEC + Kernighan–Lin, **used for K2/K4** | 191 (95.5 %) | 0.0231 | 2.243 |
| my numpy GAEC + multi-way KL + joins (cross-check) | 197 (98.5 %) | 0.0126 | 2.243 |

nifty never returned an energy below the brute-force optimum. No pass threshold was set for the share (addendum 2). On the real state s0 ep20 the two solvers agreed (development check; not repeated on the other states).

**Real-state constraint clause: 2 violations, both inherited.** The prereg asks for 0 hard-constraint violations on the real states. K2-MC has 2 CL violations (s1 ep20 and s2 ep20, one each) and 0 ML violations. In both, the CL pair lies inside a single NP3 unit already after NP3 (NP3 itself has the same 2 violations, `cl_inside_one_node` = 2); a merge-only multicut cannot split a unit. So the solver introduced 0 violations, but the literal "0 violations" is not met. For reference the naive threshold baselines violate many more: TH50 64,411 CL violations, TH90 5,339 over the 12 states. K2-IMG: 0 CL and 0 ML violations. I report this as an unmet clause rather than a silent pass; it does not change any verdict (K2-MC fails the rule on 12/12 states without reference to it).

## Per-state and per-dataset tables

`report_tables.md` has every table: G1 and G2 per state; K1 (SW, SQ), K4 (V, U) and K3 per state; K1 and K4 per dataset (pair recovery and questions); K2-MC pooled counts per state, macro precision/F1 per state, means over the states, and per dataset; K2-IMG per state. Headline numbers are in the verdict table above. Duplicates: the 596 pool images in byte-identical groups (592 CatIndividualImages, 4 PrimFace) are deleted from every count; per state 14,192 GT pairs are removed, 5,432–8,631 missing pairs (varies with the round), and 40–79 asked questions touch a duplicate image (per state in `k_result.json` under `dup_removed`).

## Cliff check (K2, descriptive; summed over the 12 states)

Pairs that NP3+MC joins beyond NP3, grouped by the model type of the species in the end-of-round fit.

| group | dataset-states | pairs newly joined by MC | of which wrong | wrong share | new correct pairs |
|---|---|---|---|---|---|
| young (species model, < 100 minority) | 74 | 40,874 | 6,548 | 0.160 | 34,326 |
| mature (≥ 100 minority) | 44 | 54,561 | 19,993 | 0.366 | 34,568 |
| pooled-model species | 38 | 19,328 | 4,895 | 0.253 | 14,433 |

The extra wrong joins are not concentrated in the young-species "cliff" group; the mature species have the highest wrong share.

## Deviations

1. **Solver:** nifty (addendum 2) for all K2/K4 solves; the numpy solver is only a cross-check (G3 table). It was compared on real states only at s0 ep20.
2. **K3 round-1 candidates** are recomputed from the float16 bank in the E1 state directories (no dump exists for round 1); rounds 2–3 use the dumps (row checks in `k_result.json`, `K3.checks`).
3. **G3 real-state clause** not literally met (2 inherited violations, above).
4. **Replay failures and retries:** s1 ep40 (slot-lock race), s2 ep40 (cuBLAS init), s3 ep40 (CUDA OOM); the queue launcher had no retry (my bug), fixed by `retry_segment.sh`. The duplicated retry wrapper incident for s3 ep40 is described above.
5. **GPU cost** overran the projection by 33 %.
6. **CPU time was not metered**; the figure below is an estimate.

## Not measured, and why

- Whether any of these ideas helps in a **live, retrained run**. Everything here is offline on frozen states: the retrained encoder, the later rounds and the change in the pool after a different question order are not simulated. A killed arm means the offline measurement fails the rule, not that the idea cannot help once it also changes the representation.
- K1-SW/SQ/K4 effects on **later rounds' scorer fits** beyond the refits inside one round (the scorer is refit every 250 answers inside the simulation; the next round's fit is not replayed).
- The **numpy solver on all 12 real states** (only s0 ep20), and nifty's behaviour on graphs larger than 8 nodes against brute force (not enumerable; the real-state agreement with numpy is the only check).
- **Per-species K1 thresholds** and any tuning of the 1.05 / 15 % / 2.0 pp rules: the rules were fixed beforehand and not tuned.
- The cause of the **7.96 GPU-h for s0 ep30** (2.3 × projection); I did not investigate card contention.

## Cost

- GPU: **57.4 GPU-h** (43.3 projected): 12 successful segments 54.6, failed attempts 2.7 (3 attempts, 3 cards at different times). One job per card throughout.
- CPU: about **2 CPU-h** (estimate: G1+G2+K1+K2+K2-IMG+K4 about 4 min wall per state on one core, K3 about 36 s per state, the G3 self-test, solver development and the nifty install). Cap 24 CPU-h: not approached.

## Hash verification (done before writing this report)

```
651a4e0a76a8d82c10c507b8bb485393f207bcbc7ade3d9a8072b524619b1942  reports/phaseK_prereg.md
1edbbbda221a955bf7497c17dc38c91565377e762d49c30e70c1b44d3ebe7ef4  reports/phaseK_prereg_addendum1.md
25e69cbf5a0accf855514d350836763aace9df13d40615d47d64d4ad4fdf573c  reports/phaseK_prereg_addendum2.md
```
All three match their `.sha256` files.

## Reproduce

```
cd /storage/dd25007/AAS-ideas-k
sha256sum -c reports/phaseK_prereg.sha256 reports/phaseK_prereg_addendum1.sha256 reports/phaseK_prereg_addendum2.sha256
# replay (GPU, one card each; gate with scripts/gpu_guard.sh)
tools/partner_k/retry_segment.sh <seed> <epoch>          # epoch in 20 30 40, seed in 0 1 2 3
# gates and arms (CPU)
tools/partner_k/process_state.sh <seed> <epoch>          # D0, G1, G2, then K1, K2, K2-IMG, K4
/storage/dd25007/conda_envs/hitl/bin/python tools/partner_k/k3.py <seed> <epoch>
# G3 self-test: tools/partner_k/nifty_solve.py selftest   (nifty env)
/storage/dd25007/conda_envs/hitl/bin/python tools/partner_k/aggregate.py   # writes k_result.json, report_tables.md
```

---

# Appendix (superseded): attempt 1, which stopped at G1

The text below is the first attempt's report, kept for the record. Its G1/G2/G3 conclusions are **superseded** by the sections above (the cause was the saved states, not the harness).

# Phase K — clustering mathematics on the saved M_FU states: STOPPED at gate G1

Branch `k-cluster-math` (worktree `/storage/dd25007/AAS-ideas-k`, from `cb795ac`, the head of `e3-scorer-fix`). Code: `tools/partner_k/g1_replay.py`. Numbers: `/bhallukah/dd25007/phaseK/k_result.json` (per-state G1 files `g1_s<seed>_ep<epoch>.json`, G2 probe `g2_probe.json`). CPU only, no GPU, no lock.
Pre-registration `reports/phaseK_prereg.md`, sha256 `651a4e0a…b1942`; verified against `reports/phaseK_prereg.sha256` before this report (OK). No addendum exists.

**No K arm was computed.** The prereg says STOP and report if a gate fails. G1 fails on 12 of 12 states and G2 cannot be evaluated as written. No verdict below is a kill or a pass; all arms are "not run".

## Verdict table

| arm | rule | numbers | verdict |
|---|---|---|---|
| K1-SW, K1-SQ | macro pair recovery ≥ 1.05 × control on ≥ 10/12 states and SeaStar share ≥ 0.80 × control | not computed | NOT RUN (G1 failed) |
| K2-MC, K2-TH50/90, K2-IMG | needed merges −15 % and precision ≥ NP3 − 0.5 pp on ≥ 10/12 | not computed | NOT RUN (G1 failed, G2 not evaluable) |
| K3 | merges recovered ≥ control + 2.0 pp on ≥ 10/12 | not computed | NOT RUN |
| K4-V, K4-U | as K1 | not computed | NOT RUN |

## Gates

### G1, replay identity: FAIL (0 of 12 states pass)

The E3 harness (`E.State.run_fuse('fuse_u')`, unchanged) was run on each of the 12 states with the logged history and compared with the logged questions: same pair at the same position, same answer, |P_sim − P_logged| ≤ 1e-12 for all 1,250 questions.

| seed | cycle (epoch) | positions equal (of 1,250) | first divergence | same unordered pairs | max abs diff of P where the pair is equal | values with diff > 1e-12 / compared | pass |
|---|---|---|---|---|---|---|---|
| 0 | 2 (20) | 743 | 452 | 1,244 | 6.7e-4 | 742 / 743 | no |
| 0 | 3 (30) | 756 | 129 | 1,234 | 2.6e-2 | 756 / 756 | no |
| 0 | 4 (40) | 1,139 | 135 | 1,250 | 2.9e-3 | 1,139 / 1,139 | no |
| 1 | 2 (20) | 775 | 435 | 1,232 | 3.4e-3 | 743 / 775 | no |
| 1 | 3 (30) | 1,120 | 152 | 1,250 | 1.3e-3 | 1,120 / 1,120 | no |
| 1 | 4 (40) | 1,211 | 165 | 1,250 | 3.3e-4 | 1,211 / 1,211 | no |
| 2 | 2 (20) | 1,163 | 152 | 1,250 | 4.7e-4 | 917 / 1,163 | no |
| 2 | 3 (30) | 1,202 | 258 | 1,250 | 7.9e-4 | 1,202 / 1,202 | no |
| 2 | 4 (40) | 759 | 240 | 1,242 | 3.8e-2 | 759 / 759 | no |
| 3 | 2 (20) | 1,193 | 65 | 1,249 | 6.7e-5 | 945 / 1,193 | no |
| 3 | 3 (30) | 481 | 143 | 1,240 | 1.7e-2 | 481 / 481 | no |
| 3 | 4 (40) | 685 | 205 | 1,244 | 8.1e-3 | 684 / 685 | no |

Total 11,227 of 15,000 positions equal (75 %). Where the pair is the same the answer is the same (12 of 12). This reproduces the E3 table (`reports/phaseE3_offline.md`, "Reproduction") position for position, so the E3 harness behaves deterministically here; it is not a new fault.

**Why it cannot pass as written.** The E1 run scored with the float32 memory bank at the merge step and the GPU re-ranking matrix. Neither is saved: the state keeps a float16 bank, and `resume_epoch*.pth` holds a float32 `memory_features` that is a later bank (I compared it with the saved float16 bank for two states: it differs by up to 0.15 per component), and the rerank matrix is a CPU recomputation. E3 traced the divergence to these two inputs (replacing the asked pairs' stored features gave exact reproduction in 2 of 4 diagnosed states). The 1e-12 tolerance on P is out of reach whenever a feature goes through float16; the typical difference is 1e-8 to 1e-3. This is a property of the saved material, not of the K code.

### G2, NP3 baseline: NOT EVALUABLE (neither option can be run)

- **Saved NP3 labels:** the labels after the round's answers and NP3 are saved (`labels_post` in `resume_epoch<E>.pth`, via `phaseE2/cache`). But "the partition after that round's answers" has to be *produced* by the harness to be compared, and that needs NP3 itself:
- **Recompute NP3:** NP3 (`constrained_clustering`) takes the **pre-NP3 labels** and the rerank matrix plus the ML/CL lists (`train_al.py:757-761`). The pre-NP3 labels are not saved for the E1 states (the state directory holds `labels_pre_merge.npy` = labels *after* ConSam's NP3, `memory_bank_f16.npy`, `models.pkl`, `fits.json`), and the run's rerank matrix is not saved either. Matching the logged cluster count and ML/CL counts exactly is therefore not testable. (The ML/CL counts of each state are in the resume cache and are not the issue.)
- **A second finding that affects the K2 design:** the NP3-after-answers labels are **not a coarsening** of `labels_pre_merge`. Probe on the 12 states (`g2_probe.json`): 118–266 of the 2,234–4,246 pre-merge units are spread over more than one post-NP3 label (e.g. seed 0 cycle 2: 148 units split, 766 extra pre-units joined, 3,981 → 3,363 units). K2 says the multicut "can only merge units, never split them" and compares against NP3, so the multicut and NP3 do not start from the same partition and their needed-merge counts are not like-for-like.

### G3, multicut solver: NOT RUN

Stop rule after G1. Nothing about nifty/elf availability, GAEC+KL or the 200-graph brute-force test was done. It is independent of G1 and G2 and can be run on request.

## Not computed, and why

Per-state and per-dataset tables, the cliff check, solver details, duplicate-file counts removed (no metric was computed, so nothing was excluded), K1–K4: all depend on a harness that passes G1 and on a defined NP3 baseline.

## Deviations

None from the prereg. The scripts import `infra/` from the K worktree; `e2lib`/`e3lib` (unchanged copies of the same files) put the main checkout on `sys.path` too, but `infra` is already loaded from the K worktree by then. `git diff sampler-fixed -- infra tools/partner_e*` differs only in `infra/resume.py`, which is not used here.

## Cost

12 single-threaded processes of 2.5–4.3 s each plus loading: well under 0.1 CPU-h of the 24 CPU-h cap.

## Decisions needed from the owner (not taken by me)

1. **G1.** Options: (a) an addendum replacing the exactness criterion with the one E3 measured (for example answers equal where the pair is equal, ≥ 99 % set overlap, P within a stated tolerance), stating that the control arm is then the harness's own FUSE_U and not the logged questions; or (b) a GPU re-run of M_FU that saves the float32 bank, the rerank matrix and the pre-NP3 labels at each merge step (outside this phase: it forbids GPU jobs). With (a), K1's control would be internal to the harness, as in E3.
2. **G2.** The "NP3 baseline" needs to be redefined, since it cannot be reproduced. Candidate baselines available from the saved material: the logged post-NP3 labels as the reference partition for the metrics, or a pure-merge baseline (units of `labels_pre_merge` joined by the round's ML answers and closure). The K2 rule's "needed merges remaining" for NP3 would use the first.
3. Any addendum must be written and hashed before the result it affects is computed; nothing affected has been computed.

## Reproduce

```
cd /storage/dd25007/AAS-ideas-k
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= PYTHONHASHSEED=0
sha256sum -c reports/phaseK_prereg.sha256
for s in 0 1 2 3; do for ep in 20 30 40; do /storage/dd25007/conda_envs/hitl/bin/python tools/partner_k/g1_replay.py $s $ep; done; done
```
(G2 probe: the 12-state `labels_pre_merge.npy` against `labels_post` of `/bhallukah/dd25007/phaseE2/cache/M_FU_s<seed>_ep<epoch>.npz`; inline snippet, output in `g2_probe.json`.)

---

# Phase K-R (re-dump, then Phase K): projection, written before the first launch

Addendum 1 (`reports/phaseK_prereg_addendum1.md`, sha256 `1edbbbda…edf4`) was written and committed before any K result was computed. Code: `infra/merge_dump.py`, hooks in `train_al.py` and `infra/merge_fuse.py` (`--dump-merge-state DIR`, default off; commit `10f58f4`); the CPU plumbing test `tools/partner_k/test_dump_offline.py` shows `cycle_step` with and without the dump gives identical answers and question log and that the file has every key.

**Which resume file.** The merge cycle of epoch E runs at the *start* of epoch E, from the bank at the end of epoch E−1's training. `resume_epoch<E>.pth` is written at the *end* of epoch E (after that epoch's training, which updates the bank: the "later bank" Phase K found), so it is useless for the cycle at E. The file immediately before is `resume_epoch<E−10>.pth` (resume files exist only for epochs 10, 20, 30, 40; they exist for all four M_FU seeds, with the matching `hist_epoch<E−10>.npz`). Every state is therefore a **segment replay** of 10 epochs (9 training epochs, the evaluation at epoch E−1, the cycle at epoch E, then epoch E's training with `--exit-after-epoch E --resume-save-epochs E`, so that the new `resume_epoch<E>.pth` can be compared tensor by tensor with the original, gate D0). No seed needs a full replay. Code is the E1 code (`3f6f491`; `git diff 3f6f491 -- train_al.py infra spcl scripts` was empty before this phase's change).

**Projection (GPU-h = card-held hours, one card per job).** From the original M_FU logs, the time between `resume_epoch<E−10>` and `resume_epoch<E>`, at the load of the original runs:

| seed | E=20 | E=30 | E=40 |
|---|---|---|---|
| 0 | 2.95 | 3.47 | 3.29 |
| 1 | 4.54 | 4.18 | 3.68 |
| 2 | 3.46 | 3.02 | 3.17 |
| 3 | 3.69 | 4.03 | 3.83 |

Total **43.3 GPU-h** for the 12 segments (mean 3.6, range 2.95–4.54 per segment); 5 GPU-h of that is the extra epoch E that D0 needs, 5 GPU-h is evaluation at epoch E−1. Wall time depends on how many cards pass the gate (one job per card, 16 GiB free, no live slot, no beca-al process): at 3 cards about 15 h after D0, at 8 cards about 4 h. Disk: each dump is about 2 GB (`rerank_f32` 1.7 GB, bank 0.17 GB), 12 dumps about 25 GB. The owner approved GPU use; the 43 GPU-h exceed the 20 GPU-h line of CLAUDE.md rule 3 and are covered by that approval. No run is stopped for exceeding the projection; an overrun is reported.

**Order.** One segment first (seed 0, cycle at epoch 20): gate D0 on it. Only if D0 passes are the other 11 segments launched. CPU work (G3 solver gate, K harness) runs meanwhile.
