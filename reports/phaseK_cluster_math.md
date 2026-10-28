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
