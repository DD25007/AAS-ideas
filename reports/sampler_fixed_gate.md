# Sampler-fixed — `--consam-fixes`: code, gates, Stage 1 launch

Branch `sampler-fixed` (from `e3-scorer-fix` HEAD `cb795ac`). Code commits `36258a9` (flag) and `6531491` (log line `self-pairs asked`, flag-on only); tools `b3eeccf`. Launch code = `b3eeccf`. Gate outputs: `/bhallukah/dd25007/phaseSF/gates/`; runs: `/bhallukah/dd25007/phaseSF/runs/AAS_fixed/s{0..3}`. Tools: `tools/sampler_fixed/` (`prefix_gate.py`, `smoke_report.py`, `launch_gates.sh`, `launch_stage.sh`, `final_pairs.py`).

## What the flag changes (`spcl/sampling/consistency.py`, `train_al.py`, `infra/resume.py`)

`--consam-fixes` (default off). With the flag off every changed line takes its original branch (the literal `k_medoids = 5`, `closest_k[j]`, and the two no-op `prob[mask][prob[mask] < s_min] = 0` lines are kept verbatim); nothing else changed. With the flag on:

1. **U_os partner index.** List position `p` of the sorted neighbour list stands for region `p` if `p < i` and `p + 1` if `p >= i` (region `i` is not in the list); the partner medoid is `medoids[that region]`. No self-pairs, no shifted partners.
2. **s_min on U_us by real assignment**, for both the inlier-inlier and the mixed pairs (`_p = prob[mask]; _p[_p < s_min] = 0; prob[mask] = _p`) — the authors' line assigns into the copy returned by boolean indexing and changes nothing. U_os already applied s_min to the pair actually formed; unchanged.
3. **`k_medoids` = `--consam_k`** (default 5) instead of the overwritten literal 5 (the loop runs over the neighbours actually found, `min(k, #regions - 1)`).

Also: `consam_fixes`, `consam_k` added to `infra/resume.py::KEY_ARGS` (a resume now refuses on a mismatch; old resume files lack the keys and are unaffected, because the check iterates over the saved keys). Flag-on only: two log lines `[consam-fixes] U_os pairs …(self-pairs …), U_us entries … (p>0 …)` and `[consam-fixes] asked …, self-pairs asked …`.

## Gate 1 — flag off, C0 seed 0 vs the archived C0 s0: PASS

Run `G_C0_off` = the C0 seed 0 command, `--stop-after-epoch 10`. Reference `P2b_full_gate` (bit-identical to C0 s0 per CLAUDE.md). Through epoch 10 (cycles at epochs 0 and 10): all 19 `[record]` fields of both cycles incl. `ml_sha256` / `cl_sha256` (epoch 0: 13,593 ML / 28,689 CL; epoch 10: 16,709 / 36,294), the 11 cluster-statistics lines, all 22 loss lines, and **all 323 model tensors and the memory bank at the end of epoch 10 are `torch.equal`**. The model tensors and memory bank are also equal to the archived `archive/idea-1/runs/C0_consam_det/logs/resume_epoch10.pth` itself. Output: `gates/G_C0_off.compare.txt`.

## Gate 2 — flag off, M_FU seed 0 vs the E1 M_FU s0 run: PASS

Run `G_MFU_off` = the E1 M_FU s0 arguments, `--stop-after-epoch 10`. Reference `/bhallukah/dd25007/phaseE1/runs/M_FU/s0`. Through the epoch-10 merge step: all 19 `[record]` fields at epochs 0 and 10 (epoch 10: 15,115 ML / 32,047 CL after the merge answers), cluster statistics, 22 loss lines, the `[merge-queries]` line (1,250 asked, 836 same, `order_sha256` 801b8c52…), `merge_fuse/questions_epoch10.jsonl` identical by sha256 (1,250 logged questions), 323 model tensors and the memory bank at the end of epoch 10 equal. Output: `gates/G_MFU_off.compare.txt`.

Scope: the gate covers what a run stopped after epoch 10 contains (`stop_epoch10.pth` vs the reference's `resume_epoch10.pth`); later cycles are not covered, and the optimizer/scheduler state is not compared. `scripts/test_gpu_locks.py` cannot run (it writes under the now-missing `/scratch/dd25007`); the lock directory used by every launch is `/bhallukah/dd25007/gpu_locks` (as in E1).

## Gate 3 — flag on, cycle-0 smoke, both commands: PASS (self-pairs 0)

Runs `S_C0_on` (C0 command + flag) and `S_MFU_on` (E1 M_FU command + flag), `--stop-after-epoch 0`, seed 0. (A first pair of smoke runs was killed by me and relaunched after adding the `self-pairs asked` log line; their logs are `S_*_aborted`.) Cycle 0, same state in all runs (n_regions 1,186 and images_covered 19,972 equal):

| | unfixed (C0 s0 / P2b) | **`--consam-fixes`** |
|---|---|---|
| U_os entries (ML, CL) | 207 (169, 38) | **108 (40, 68)** |
| self-pairs asked (exact, from the ML list) | 146 | **0** |
| U_us entries (ML, CL) | 54,411 (14,933, 39,478) | 54,411 (14,933, 39,478) |
| U_us entries with p > 0 | not logged | 17,861 |
| pairs asked (ML + CL) | 42,282 (13,593 + 28,689) | **17,915 (11,000 + 6,915)** |
| budget shortfall (budget 42,289) | 7 | 24,374 |
| M_FU command: pairs after the cycle-0 cut of 5,000 (ML + CL) | 37,282 (12,078 + 25,204) | 12,915 (7,211 + 5,704) |

The M_FU smoke run's pool and asked numbers equal the C0 smoke run's before the cut (the merge step starts at cycle 1).

**Consequence to know before reading any result: the s_min fix removes most of the U_us pool in cycle 0** (17,861 of 54,411 entries keep p > 0), so with the budget 42,289 the fixed sampler asks 17,915 pairs, not 42,282 — fewer than half. The unfixed sampler asked almost every entry with a positive probability, most of them with sim < 0.3. AAS-fixed will therefore end with far fewer human pairs than C0 (to be measured); that is why the Stage 2 cap is each AAS-fixed seed's own final total, as pre-registered. Comparisons of AAS-fixed with C0 are not at equal pairs and are descriptive only.

## Stage 1 launch

AAS-fixed = C0 arguments + `--consam-fixes`, 50 epochs, `--train-seed 0..3`: `-d wildlife --subset combined -s ConSam --seed 1 --split-seed 0 --canonical-pairs --data-dir /storage/dd25007/AAS-ideas/dataroot -j 6 --deterministic --fast-rerank --consam-fixes --train-seed S`, through `scripts/train_forkserver.py` under `scripts/run_resumable.sh` (detached `setsid`, slot lock held for the run's lifetime, resume files every 10 epochs, up to 30 automatic resumes, OOM guard as in E1, card gate ≥ 16 GiB free + no live slot + no beca-al process, one job per card). Load-driven cost is not a kill reason. Launched 2026-10-28 (IST):

| seed | card | launched |
|---|---|---|
| 0 | GPU 1 | 18:11 |
| 1 | GPU 2 | 18:13 |
| 2 | GPU 3 | 18:14 |
| 3 | GPU 4 | 18:16 |

Cost: 4 runs × ~17 h × 1 card ≈ 70 GPU-h at the E1 per-run rate (E1: 134.9 GPU-h for 8 runs); the four gate runs held cards for about 8 GPU-h (G_C0_off 3.8 h, G_MFU_off 2.7 h, two smoke runs about 0.5 h each). The ~17 h per run is an estimate from E1, not a measurement for these runs. Stage 2 (M_FU-fixed, 4 runs) is not launched; it starts on the user's "go stage 2" with `tools/sampler_fixed/launch_stage.sh 2`, which reads each AAS-fixed seed's final total pairs (ml_total + cl_total of its last `[record]`) as `--human-pair-cap`.

## Caveats

- The cost of Stage 1 (~70 GPU-h) is above the 20 GPU-h line of rule 3; the instruction to launch it was explicit and this report holds the table, but it was not a separate approval step.
- The gates compare one seed (0) through epoch 10. They show the flag-off path is unchanged in the code that runs up to there; they do not by themselves prove identity for seeds 1–3 or later cycles.
- The pre-registered decision rules and the Stage 2 plan are as given in the task; no prereg file was hashed for them beyond this report and the task text.
