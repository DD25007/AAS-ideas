# Phase CR-E: end-to-end arm for the macro-normalised merge order (CR2), 4 seeds

Written for: the project owner, who decides whether M_FU is replaced by M_FU v2.

Branch `cre-macro-order` (from `cr-candidate-recall` 741cd89). Pre-registration `reports/phaseCRE_prereg.md` (sha256 `2e01ce18…`) and addendum 1 (`phaseCRE_prereg_addendum1.md`, sha256 `242c8bfb…`), both committed in `fb6a1f2` before any GPU job; **both hashes were re-verified (`sha256sum -c`: OK) before this report was written.** Numbers: `/bhallukah/dd25007/phaseCRE/cre_result.json`, full evaluation text `evaluate.txt` there.

## Verdict (mechanical, rule of the pre-registration)

**INCONCLUSIVE. M_FU stays.** M_CR2 − M_FU macro mAP = **−0.42 pp** (4-seed means, 58.91 vs 59.33), exact two-sided permutation p = 0.314 (70 splits), Hedges g = −0.68. ADOPT needs ≥ +0.5 pp (not met) and NEGATIVE needs ≤ −0.5 pp with p < 0.05 (the difference is not below −0.5, and p is far above 0.05). The pairs condition holds on every seed (it is not what decides). **Micro mAP drops 0.87 pp (62.98 → 62.11, p = 0.114): flagged as a trade-off** by the pre-registered ≥ 0.5 pp rule.

## Gates (all passed; nothing was stopped)

| gate | result |
|---|---|
| **G-off** (flag off; M_FU s0 segment from `resume_epoch10.pth`, `--exit-after-epoch 20`, dump flag on; `g_off_check.py` = K-R D0) | **PASS.** The 1,250 epoch-20 question records are equal in all fields and order (P exactly), answers equal, the labels the merge step received, the float16 bank and the post-NP3 labels equal, and all 230,910 leaves of `resume_epoch20.pth` (tensors, arrays, lists, RNG states) are bit-equal to the original run, 0 mismatches. |
| **G-on** (same segment, `--merge-order macro_norm`; `g_on_check.py`) | **PASS.** Same unit pairs in the same order, same medoid image pairs and answers at all 1,250 positions as CR's offline cr2 list for s0 ep20 (regenerated with `tools/partner_cr/sim.py` and equal to the stored `cr23_s0_ep20.json` list); max \|P − P_sim\| = 0.0 (bound 1e-12); every record carries `merge_order = macro_norm`. The state the merge step received (labels, float16 bank, new dump's post-NP3 labels, float32 bank, candidate pairs and features) equals the original M_FU run's and the K-R dump's. All 1,250 positions differ from the logged M_FU order, so the flag does change the questions. |
| **Prefix identity** | Code: the only branch the flag opens requires `merge_order == "macro_norm"` and cycle ≥ 2 (epoch ≥ 20); nothing before the epoch-20 merge step reads it (addendum 1 item 2). Run-time confirmation: G-on's pre-merge state equals M_FU's. So each arm started from its seed's M_FU `resume_epoch10.pth`, and cycle 1 (epoch 10) in the tables below is M_FU's own. |
| Offline preview (not a gate) | The in-run code path equalled the logged M_FU questions (flag off) and sim.py's cr2 (flag on) on all 12 K-R states, max \|ΔP\| = 0.0 (`g_on_offline_s*_ep*.json`). |

## Per-seed results (macro / micro mAP %, final epoch; pairs = final consumed total)

| seed | C0 cap | M_FU macro | M_CR2 macro | Δ macro (pp) | M_FU micro | M_CR2 micro | Δ micro (pp) | M_FU pairs | M_CR2 pairs |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 67,358 | 59.41 | 58.89 | −0.52 | 63.50 | 62.70 | −0.80 | 65,011 | 64,481 |
| 1 | 68,413 | 58.97 | 57.97 | −1.00 | 62.39 | 61.36 | −1.03 | 63,757 | 63,737 |
| 2 | 66,129 | 59.30 | 59.19 | −0.12 | 63.29 | 61.83 | −1.46 | 65,669 | 65,321 |
| 3 | 67,358 | 59.63 | 59.61 | −0.03 | 62.74 | 62.55 | −0.19 | 63,436 | 64,024 |
| **mean ± sd** | | **59.33 ± 0.28** | **58.91 ± 0.69** | **−0.42** | **62.98 ± 0.51** | **62.11 ± 0.63** | **−0.87** | 64,468 | 64,391 |

(C0: macro 56.19 ± 0.25, micro 58.90 ± 0.52.) M_CR2 is below M_FU on all four seeds, by −0.03 to −1.00 pp. Pairs ≤ the C0 cap on every seed for both arms; the closest approach to the cap over all cycles is 808 pairs below it (M_CR2 s2). The final-table micro equals the epoch-49 micro for all 8 runs (asserted); no Traceback in any log.

## Per-dataset mAP (%), mean ± sd over 4 seeds (descriptive; no per-dataset test, no multiplicity correction)

| dataset | C0 | M_FU | M_CR2 | M_CR2 − M_FU (pp) |
|---|---|---|---|---|
| AmvrakikosTurtles (turtle) | 20.93 ± 1.93 | 23.13 ± 0.52 | 24.20 ± 1.64 | +1.06 |
| CatIndividualImages | 67.85 ± 0.49 | 71.65 ± 0.38 | 70.10 ± 1.19 | −1.55 |
| Chicks4FreeID | 72.14 ± 1.29 | 74.87 ± 0.38 | 75.08 ± 1.09 | +0.21 |
| CowDataset | 82.33 ± 1.33 | 83.94 ± 0.35 | 83.39 ± 2.20 | −0.55 |
| DogFaceNet | 40.67 ± 0.68 | 43.95 ± 0.76 | 43.31 ± 0.89 | −0.64 |
| MPDD | 82.65 ± 0.69 | 83.83 ± 0.99 | 84.23 ± 0.86 | +0.40 |
| MultiCamCows2024 | 59.94 ± 2.20 | 65.91 ± 2.20 | 65.38 ± 2.56 | −0.53 |
| PolarBearVidID | 60.39 ± 1.02 | 63.54 ± 2.10 | 62.98 ± 1.97 | −0.56 |
| PrimFace | 50.99 ± 0.92 | 57.02 ± 2.30 | 56.24 ± 1.45 | −0.78 |
| ReunionTurtles (turtle) | 28.46 ± 0.76 | 28.96 ± 1.52 | 28.52 ± 1.10 | −0.45 |
| SeaStarReID2023 | 78.94 ± 1.97 | 83.42 ± 2.13 | 83.58 ± 0.49 | +0.15 |
| SouthernProvinceTurtles (turtle) | 55.34 ± 1.54 | 59.07 ± 1.19 | 58.17 ± 3.24 | −0.90 |
| ZakynthosTurtles (turtle) | 29.91 ± 1.48 | 31.97 ± 3.21 | 30.70 ± 1.42 | −1.27 |

**4-turtle mean:** C0 33.66 ± 1.14, M_FU 35.78 ± 0.82, M_CR2 35.40 ± 0.93 (−0.39 pp, p = 0.486, descriptive). The largest single drop is CatIndividualImages (−1.55), the dataset that gets most of the merge questions; the gains are small (≤ +1.06, within the seed sd).

## Merge step (descriptive; pooled over the 4 seeds; from the question logs and pre-merge labels, addendum 1 item 8)

| epoch (cycle) | arm | asked | same | merges recovered | wrong joins |
|---|---|---|---|---|---|
| 10 (1) | M_FU = M_CR2 (same questions) | 5,000 | 3,409 | 3,338 | 12,585 |
| 20 (2) | M_FU | 5,000 | 3,436 | 3,348 | 3,343 |
| 20 (2) | M_CR2 | 5,000 | 2,123 | 2,103 | 19,163 |
| 30 (3) | M_FU | 5,000 | 3,470 | 3,302 | 7,559 |
| 30 (3) | M_CR2 | 5,000 | 1,985 | 1,945 | 12,909 |
| 40 (4) | M_FU | 5,000 | 2,056 | 1,969 | 8,960 |
| 40 (4) | M_CR2 | 5,000 | 1,641 | 1,565 | 4,976 |

In cycles 2–4 M_CR2 recovers fewer merges (5,613 vs 8,619 over the three cycles, −35%) and joins more wrong pairs in cycles 2 and 3 (32,072 vs 10,902) and fewer in cycle 4 (4,976 vs 8,960). This reproduces the offline caveat of Phase CR (CR2 passed the K1 rule on pair recovery but recovered fewer merges); the per-dataset question counts per cycle and seed are in `cre_result.json` (key `merge`). "Wrong joins" counts newly joined negative image pairs of the closure of the cycle's "same" answers, so it grows with the size of the units joined, not only with the number of mistakes. Whether the lower merge count or the larger wrong joins explains the mAP change is **not tested** (no run varies one of them).

## Projection against actual cost

| job | projected (E1 M_FU wall × 1.3) | actual card-held time | note |
|---|---|---|---|
| M_CR2 seed 0 | 16.27 GPU-h | 20.13 h | one restart (see below) |
| M_CR2 seed 1 | 19.96 | 19.83 | no restart |
| M_CR2 seed 2 | 16.34 | 27.39 | one restart from epoch 10: about 7 h of epochs 11–19 done twice |
| M_CR2 seed 3 | 18.77 | 17.02 | no restart |
| arm total | **71.33** | **84.37** | +18% |
| G-off segment | 4.7 | 4.95 | |
| G-on segment | 4.7 | 3.99 | |
| **phase total** | **80.7** | **93.31 GPU-h** | **+16%; overrun reported, nothing stopped** |

Card-held time = attempt-log first line to last write (includes waiting for the 14 GiB ballast). Measured peak footprint (nvidia-smi over the job's process tree): G-off 31,010 MiB (torch reserved 28.75 GiB), G-on 16,674 MiB; the arm jobs peaked at 29,448 / 16,680 / 31,014 / 16,680 MiB. The launch threshold was therefore 33,058 MiB (31,010 + 2 GiB); seed 2 exceeded the G-off figure by 4 MiB (inside the 2 GiB margin). Jobs started on cards 6, 3, 2, 5 at 05:21–06:32 on 2026-11-02, once cards passed the rule (the gates waited for 18,432 MiB free before that).

## Deviations

- **Restarts.** M_CR2 s0 and s2 each lost one attempt to a CUDA/faiss error in the epoch-20 re-ranking (`Faiss assertion blasStatus == CUBLAS_STATUS_SUCCESS`, exit 134) on a card that other users had filled; the wrapper restarted them as designed (s0 from its own `resume_epoch20.pth`, s2 from M_FU's `resume_epoch10.pth` because it had not yet written its own). Resume identity was shown (G-off, K-R D0) for the flag-off path; it was not separately tested for a flag-on segment, so the two restarted runs rest on that assumption (their results are not outliers: s0 −0.52, s2 −0.12).
- The projection was exceeded by 16% (above); the extra time is the s2 repeat and load.
- The in-run edits to `infra/merge_fuse.py` introduced a dynamic argmax (the next question is recomputed before every question), as in sim.py; the flag-off path is the old precomputed list (G-off).
- The GPU threshold was provisional 18,432 MiB for the two gate jobs (16 GiB project gate + 2 GiB), then measured peak + 2 GiB for the arm (addendum 1 item 9); the G-off job itself peaked at 31,010 MiB, i.e. above its provisional figure; the card it ran on had room, nothing failed.

## Not measured, and why

- **Why CR2 does not help end to end** although it passed the offline pair-recovery rule: not isolated. The merge table shows fewer merges recovered and (cycles 2–3) more wrong joins; no run varies the normalisation, the size weighting, or the refit rule alone.
- **More seeds.** With n = 4 the smallest reachable p is 0.029; p = 0.314 cannot distinguish "no effect" from a small effect of either sign.
- **A fused arm that keeps R_DINO for SeaStar, a different M_d definition, CR2 with routing, or CR2 with the sampler fixed:** not part of this pre-registered arm.
- **The micro drop (−0.87 pp):** flagged; its cause (the large datasets receive fewer questions in CR2) is only suggested by the offline analysis of Phase CR, not tested here.
- **Per-dataset significance** and the cycle-wise effect on mAP (only the final epoch is evaluated).
- **Whether the restarts changed anything** (see Deviations).

## Reproduce

```bash
git checkout cre-macro-order            # worktree /storage/dd25007/AAS-ideas-cre
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
# offline preview (CPU), per state:        python tools/partner_cre/g_on_offline.py <seed> <epoch>
# gates (GPU, cards chosen by the memory rule):
tools/partner_cre/launch_queue.sh gate_off:0 gate_on:0            # = tools/partner_cre/run_segment.sh gate_off|gate_on <gpu> 0
python tools/partner_cre/g_off_check.py 0 20 ; python tools/partner_cre/g_on_check.py 0 20
# arm and evaluation: the detached pipeline (checks, measured peak -> need_mib, 4 runs, evaluation)
tools/partner_cre/pipeline.sh     # = launch_queue.sh arm:0 arm:1 arm:2 arm:3 ; python tools/partner_cre/evaluate.py
# one arm run by hand: tools/partner_cre/run_segment.sh arm <gpu> <seed>
#   = M_FU args (tools/partner_e1/common.sh arm_flags) + --merge-order macro_norm --resume <E1 M_FU run>/logs/resume_epoch10.pth --resume-save-epochs 20,30,40
```
