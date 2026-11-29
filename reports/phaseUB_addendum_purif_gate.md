# Phase UB: Purification gate addendum (owner decision, 27 Nov 2026)

Written and hashed (sha256 in `phaseUB_addendum_purif_gate.sha256.txt`) BEFORE any new run or result under it. Prereg hash, addendum-1/2/2a hashes are unchanged.
The loss threshold of prereg line 82 / deviation 6 is NOT changed. What changes, for Purification only, is which runs are compared: like with like, by epoch-0 labels.

## 1. Evidence that led to it (Step A, read-only, 27 Nov 2026 10:13-10:30 IST; nothing below is a result under this addendum)

- G-hook-off for Purification failed on 27 Nov 10:13 (`gates/FAIL_purification`; `gates/status/G-hook-off_purification.json`): max |hook-off - no-hook| over the first 50 losses 1.12, spread among the three no-hook runs (A, B, C) 0.058.
- The compared hook-off trace comes from attempt 7 alone (teacher stage, one clean run; attempts 0-6 died of CUDA OOM / a CUDA error before 50 losses; no attempt resumed from a checkpoint; no arguments changed).
- The difference starts at iteration 0 (4.561 vs 4.895). The epoch-0 clustering of that run found 927 clusters; no-hook A, B, C found 928.
- The hook is a no-op: `OffHook.__call__` returns the labels unchanged; in the hook-off run `epoch0_labels_in.npy` and `epoch0_labels_base.npy` are array-equal; the hook call sits after `cluster.fit_predict`; the hook path draws from no RNG (grep of `al_hook/*.py`).
- Hook-off teacher attempts of the hookoff2 run that reached the epoch-0 statistics line: 928, 928, 928, 927, 928, 927 (attempts 0, 1, 4, 5, 6, 7); the round-1 hook-off teacher: 928. No-hook teacher attempts that reached it (round 1 and hookoff2, A/B/C): 928 in 6 of 6.
- Purification's script sets `cudnn.deterministic = True` (lines 118-122) and then `cudnn.benchmark = True` (line 131); its clustering uses the faiss GPU kNN (`bruteForceKnn`) before DBSCAN.

## 2. The decision (owner's text, verbatim)

> Decision: option B, as a hashed addendum (Purification gate addendum), written and hashed before any new result. The loss threshold (prereg line 82, deviation 6) is NOT changed. What changes is which runs are compared: like with like, by epoch-0 labels.
>
> Step 0: write the addendum text verbatim + sha256, commit, before any launch.
>
> Test 1 — base non-determinism (no hook involved):
> - Run only the epoch-0 stage of the no-hook teacher build (feature extraction + faiss kNN/Jaccard + DBSCAN, seed 0, identical args) 6 times. Save each epoch-0 label array.
> - Report: cluster count per run, number of distinct label arrays (array-equal check, by script not by eye), and the pairwise number of images whose label differs.
> - CONFIRMED-BASE-ND if the no-hook build alone gives >= 2 distinct label arrays. Otherwise NOT CONFIRMED.
>
> Test 2 — matched-label gate (this replaces the comparison for Purification only):
> - Pair a hook-off teacher run and a no-hook teacher run whose epoch-0 label arrays are array-equal. Use existing saved runs if their labels and all 50 losses exist (e.g. gates/hookoff attempt 0 at 928); otherwise run hook-off attempts until one has labels array-equal to a no-hook run (at most 6 attempts).
> - Threshold: the max |difference| over the first 50 losses must be <= the spread among no-hook runs with the same labels (the current 0.058 from A/B/C, all at 928). Same rule as before, applied to matched labels.
> - PASS if a matched pair is found and is within the threshold. FAIL if a matched pair exceeds it. If no matched pair is found within 6 hook-off attempts: FAIL, and report the 927/928 counts per build.
>
> Verdict:
> - Test 2 PASS: write gates/PASS_purification. Purification enters Part 1. Note in the report that its epoch-0 clustering is non-deterministic (cite Test 1 and lines 118-131: benchmark=True after deterministic=True). Do NOT change the base's code. Its seed-to-seed sd is reported as usual.
> - Test 2 FAIL: Purification is NOT RUNNABLE, with all the evidence.
> - Report whether any other base's script also sets cudnn.benchmark=True or uses faiss GPU kNN before clustering (grep, file:line). Information only; no changes.
>
> GPU: follow the owner rule (<= 3 AAS-family jobs per card, re-read nvidia-smi before every launch, free - peak >= 2 GiB; peak = the teacher's smoke peak). Wait for space; stop nothing. Do not touch other bases or the sq224 queue.
> Report: one section "Purification gate addendum" in reports/phaseUB.md. Commit, STOP.

## 3. Operational definitions (how the text above is carried out; none of them changes a number or a threshold)

1. **Label tap.** A new environment variable of `tools/partner_ub/run_base.py` (`UB_PROBE_LABELS=<dir>`, default off = no-op) wraps `sklearn.cluster.DBSCAN.fit_predict`: it calls the original, saves the returned array as int32 to `<dir>/dbscan_call<n>.npy`, prints the cluster count, returns the array unchanged. With `UB_PROBE_EXIT=1` the process exits with code 0 right after the first call (Test 1: "only the epoch-0 stage"). Nothing before the call is touched; no training iteration runs in a probe. The same tap is used on the no-hook and the hook-off build, so "epoch-0 label array" is the raw DBSCAN output of both.
2. **Test 1.** One wrapper (`tools/partner_ub/run_job.py --probe-reps 6`) runs the epoch-0 probe of the **no-hook teacher build** (`baselines/purification/build_nohook`, 256x128, seed 0, the same arguments as the hookoff2 no-hook runs, UB guard on) 6 times in a row; the card of each repetition is logged. Array-equality = `numpy.array_equal` on the int32 arrays; pairwise difference = number of images whose raw label differs (`(a != b).sum()`), plus the number of images whose cluster membership differs after matching clusters by overlap, as information. CONFIRMED-BASE-ND iff the six arrays contain >= 2 distinct arrays.
3. **Test 2 pairing.** A no-hook teacher run (`--teacher-only`, 1 epoch x 50 iterations, first 50 losses recorded) is made WITH the label tap, because none of the existing no-hook runs saved labels (the hook is what saved labels in the hook-off runs). Hook-off candidates, in this order: (a) existing saved hook-off teacher runs that have both `labels/epoch0_labels_in.npy` and a 50-loss trace (`gates/hookoff/purification/off`, round 1: 928 clusters, one clean attempt; `gates/hookoff2/purification/off`: 927 clusters); a candidate is paired with the new no-hook run if the two label arrays are array-equal; (b) if none matches: new hook-off teacher attempts (`--teacher-only`, label tap + hook labels), at most 6, stopping at the first whose labels are array-equal to the no-hook run's. A no-hook run whose labels equal none of the candidates is followed by further no-hook runs with the tap (counted against the same budget of 6 runs in total per build) until a pair exists or the budget is used.
4. **Threshold.** max over the first 50 losses of |hook-off - no-hook| <= 0.0578007698059082 (the spread among no-hook A/B/C, all at 928; `gates/status/G-hook-off_purification.json`, `nohook_spread_3runs`). The spread of the new tapped no-hook run(s) against A/B/C is reported as information; it does not change the threshold.
5. **Verdict files.** `gates/purif_addendum/result.json` (all numbers, per-run cards, paths) and `gates/purif_addendum/verdict.json` (`test1`, `test2`). `gate_check.py` reads `verdict.json` for Purification only: Test 2 PASS gives `gates/PASS_purification` (replacing `FAIL_purification`), FAIL leaves/keeps `FAIL_purification` and the base is reported NOT RUNNABLE. No other base's gate is touched.
6. **GPU.** The runs use the family rule of the wrapper (`gpu_rule.py`: < 3 family jobs on the card, free minus peak >= 2 GiB read from nvidia-smi before every attempt, a card is left to wait otherwise); peak 25,000 MiB (the measured teacher smoke peak is 24,344 MiB; the hookoff2 hook-off run 23,334 MiB) with the usual ballast. They are launched by a detached driver (`tools/partner_ub/purif_gate.py`), not through the running scheduler (whose code does not know the new flags), and they stop nothing and touch no other base or run.
7. **Information item.** A grep over all six vendored base scripts for `cudnn.benchmark`, `cudnn.deterministic` and faiss GPU kNN before clustering, with file:line; no change.
