# Phase D3.1 — real (non-oracle) merge rankers: gates and launch

Branch `d3-real-rankers` (from `3275d70`), code commit `92ca33f`. Heavy outputs: `/bhallukah/dd25007/phaseD3/` (`out/`, `logs/`, `gates/`, `runs/`, `dino_pool.npy`).

**Status: gates 1, 2 and 3 pass (with the explained differences below); the 8 runs are launched and still running.** This report stops here; results come in `reports/phaseD3_2_result.md`.

## What was built (all behind `--merge-queries`; `oracle20` and flags-off unchanged)

Two new values of `--merge-queries` in [infra/merge_oracle.py](../infra/merge_oracle.py) (`MODES`, line 32; `order_pairs` line 149; `load_dino` line 206; `ask` line 219) and the wiring in [train_al.py](../train_al.py) (DINO cache load line 375; call with `mode=` line 739; log assertion line 741).
Everything is as M_orc (cycle-0 cut 5,000; 1,250 merge questions at cycles 1–4; medoid questions inside the unit's majority dataset; every unit generates its 20 nearest same-dataset units as candidates; per-seed pair cap = the C0 total; transitive closure) **except the order**:

| `--merge-queries` | arm | order of the unit pairs (best first) |
|---|---|---|
| `oracle20` (D2, unchanged) | M_orc | candidates sharing a GT identity first (centroid order inside), then all other same-dataset pairs in centroid order |
| `centroid20` | **M_B** | candidates in cosine order of the unit centroids in the run's memory bank, then all other same-dataset pairs in that order |
| `dino20` | **M_DINO** | candidates in cosine order of the unit centroids of frozen DINOv2-large CLS features (ties: the centroid order = the oracle20 inner order), then all other same-dataset pairs in centroid order |

- Ground truth enters only the answer loop. `order_pairs()` has no GT parameter; its only GT-like input, `ident`, must be `None` unless the mode is `oracle20` (asserted, and tested).
- Every `[merge-queries]` log line carries `mode`, `order_uses_gt` (False for the new modes), `order_sha256` (hash of the whole ordered pair list), `checks` (cross-dataset / self-pair / repeated counts), and for `dino20` the DINO cache sha. `train_al.py` asserts `order_uses_gt` is False for the new modes and that there is no self-pair or repeated pair in the cycle's questions.
- New flag `--merge-dino-cache` (default `/bhallukah/dd25007/phaseD3/dino_pool.npy`), added to the resume key arguments.
- **DINOv2 cache** (`tools/partner_d3/dino_cache.py`, 0.14 GPU-h): `facebook/dinov2-large` from the local HF cache (`HF_HUB_OFFLINE=1`, nothing downloaded), 224×224, CLS (`pooler_output`), L2-normalised, float32, rows in the training pool order `[path for path,_,_ in sorted(dataset.train)]` (asserted equal to the kit pool order). Sha256 of the file: `5775d02b0de7d6f6e27447f2f90fac8a0f7217147e36a5f44a6bfa5f2377396c`; path-list sha `57f9aa4954c0fbd8322f8fdd490b52a9c284cc4df3b7209c40467e71bf3961e7`; sidecar `dino_pool.npy.json`. **The new cache is bit-identical to D1's `dino_feat.npy`** (max abs difference 0.0). At run time `load_dino` checks the file sha against the sidecar and the training pool order against the path-list sha, and the sha is printed in a `[dino-cache]` line and in every `dino20` merge line.

## Checks that nothing else changed

- **oracle20 identical to D2**: the refactored `ask(mode="oracle20")` returns the same questions, answers and common statistics as the D2 version (`git show 3275d70:infra/merge_oracle.py`) at Q = 1,250 / 2,500 / 5,000 on the D1 states of all four seeds (12 of 12 cases; `out/gate_oracle20_identity.json`).
- **Flags off identical to C0** (epoch-0 check, a smaller test than D2's full gate 1): a flags-off run of the final code stopped after its first AL cycle gives a first `[record]` identical to C0 seed 0 on all 19 fields (`scripts/compare_epoch0_record.py`: 19 compared, 0 differing; also identical cluster statistics). The D3 edits that run with flags off are a string comparison and one extra argparse argument; the full-length C0 identity was shown in D2 gate 1 and is not repeated. *Not measured:* a full-length flags-off run of this commit.

## Gate 1 — offline consistency with D1.6 (D1 seed-0 epoch-50 state, 1,840 needed merges)

`tools/partner_d3/gate1_offline.py`, output `out/gate1_offline.json`. Entries are merges recovered / wasted answers (answers 'different') at Q questions. Three views: **D1.6** = D1's own B / R_DINO row (re-run at these budgets with `sim_d1.simulate`); **replay** = the in-loop code with only the fragment units generating candidates (D1.6's candidate rule); **as-implemented** = the in-run design (every unit generates its 20 nearest).

| order | Q | D1.6 row | replay | as-implemented (the arm) |
|---|---|---|---|---|
| centroid20 vs B | 1,250 | 556 / 705 | 591 / 670 | **556 / 705** |
| | 2,500 | 705 / 1,807 | 759 / 1,754 | **705 / 1,807** |
| | 5,000 | 835 / 4,178 | 900 / 4,113 | **835 / 4,178** |
| dino20 vs R_DINO | 1,250 | 499 / 763 | 497 / 765 | 420 / 841 |
| | 2,500 | 803 / 1,712 | 791 / 1,724 | 693 / 1,821 |
| | 5,000 | 1,083 / 3,933 | 1,079 / 3,937 | 1,008 / 4,008 |

Explanations, each measured:
1. **centroid20 as implemented = D1's B exactly** (all three budgets, recovered and wasted). With every unit generating candidates (35,318 candidate pairs) the first 5,000 questions of "candidates first, then everything, all in centroid order" are the same as D1's global centroid order.
2. **The replay differs from D1's rows by small amounts** (centroid20 +35/+54/+65 against B because B there is the global order, not candidate-first; dino20 −2/−12/−4). The cause is the candidate set, not the medoid: D1's lists were built with the dataset of the fragment's *GT row* (26,399 candidate unit pairs), the in-loop rule uses the unit's majority dataset (25,912); 713 pairs are only in D1's set, 226 only in the replay's. A simulation written independently of `order_pairs` (`B_replay_cands`, `R_DINO_replay_cands`, same candidate set, `sim_d1.simulate`) reproduces the replay **exactly** at all six cells. The D2.1 medoid rule (majority dataset) changes the medoid of **0 of 2,809** units on this state, so it does not contribute.
3. **dino20 as implemented recovers 79 / 110 / 75 fewer merges than D1's R_DINO row** (−7 % to −16 % relative; 54.8 % of the needed merges at Q = 5,000 against D1's 58.9 %). The cause is the candidate generators: D1's R_DINO row let **only fragment units generate candidates, which is a choice that used GT** (which units are fragments); the arm cannot do that and lets all 2,809 units generate, which adds 9,406 candidate pairs that DINO has to rank among. Restricting the generators to the fragment units (the replay) recovers 497 / 791 / 1,079, i.e. D1's number, so the whole gap is this one factor. **D1's R_DINO figures were therefore GT-assisted by that amount; the arm's own figure is the as-implemented one.**
4. **Prefix property**: the first 1,250 answers are the first 1,250 of the 5,000-question run, for both modes.
5. `free_merges_not_asked` = 0 in all cells; ties are broken by the stable centroid order.

## Gate 2 — no ground truth in the ordering

`tools/partner_d3/gate2_nogt.py`, output `out/gate2_nogt.json`, same state, Q = 1,250, three random permutations of the GT labels (`gt[perm]`).

| check | centroid20 | dino20 | oracle20 (control) |
|---|---|---|---|
| `order_pairs()` parameters contain no GT argument | yes | yes | (`ident`) |
| ordering sha identical with real and permuted GT (3 permutations) | **yes** | **yes** | no, differs (as it must) |
| `order_pairs` called directly with no GT gives the same sha as `ask()` | yes | yes | – |
| passing `ident` to `order_pairs` is rejected | yes | yes | – |
| **teacher-forced** (permuted GT, but the real run's answers fed in): all 1,250 questions identical | **yes** (3/3) | **yes** (3/3) | no |
| permuted GT, answers free: first divergence of the question sequence | at index 10 (first changed answer at index 2) | at index 6 (changed at 1) | at index 0 |
| `order_uses_gt` in the stats | False | False | True |

The requirement "the first 50 questions are identical and only the answers change" is **not met literally** for free-running answers: with a different answer the transitive closure skips different later pairs, so the question sequence diverges after the first changed answer (identical up to and including it in all 6 cases). What is identical is the ordering and, when the answers are forced to be the same, every question. Under permuted GT the number of 'same' answers falls from 545 to 1–6 (centroid20) and from 409 to 2–3 (dino20), and for oracle20 the order itself changes, so the test has power.

## Gate 3 — smoke test (each new flag value through a merge step, seed 0, stopped right after the step)

**Deviation, stated plainly:** the merge step ran at the first AL cycle (epoch 0, `--merge-cycles 0`) and not at cycle 1 (epoch 10). Reaching epoch 10 costs about 3.3 GPU-h per run (D2), against the 2 GPU-h cap for this gate. The step reads the same things at epoch 0 (pseudo-labels, memory bank, ML/CL, DINO cache); the budget cut and the cap flags were on. The cycle-1 and later behaviour is therefore **not** exercised by the smoke test, but it is by the same code that ran in D2 (`oracle20`) and by the offline gates.

Final code `92ca33f`-equivalent (the `checks` field was added before these runs); the first pair of smoke runs without it is kept in `gates/smoke_*_v1_nochecks` and gave the same `order_sha256`. Runs: `gates/smoke_centroid20`, `gates/smoke_dino20`, `gates/smoke_off`.

| | centroid20 | dino20 |
|---|---|---|
| cycle-0 pairs after the 5,000 cut | 37,282 (12,078 ML / 25,204 CL) | 37,282 (12,078 ML / 25,204 CL) |
| merge questions asked | 1,250 | 1,250 |
| same / different | 843 / 407 | 893 / 357 |
| consumed_total after the merge | 38,532 (= 37,282 + 1,250) | 38,532 |
| candidate pairs | 105,506 | 105,506 |
| implied-different pairs skipped (free) | 712 | 728 |
| units before → after | 6,637 → 5,992 | 6,637 → 5,885 |
| `order_uses_gt` | False | False |
| cross-dataset / self-pair / repeated (in-run `checks`) | 0 / 0 / 0 | 0 / 0 / 0 |
| DINO cache sha in the log | – | `5775d02b…` |
| step time | 3.5 s | 4.1 s |

Not covered by the smoke test (no resume file is written before it is stopped): the monitor's checks on the saved ML/CL lists (answer = GT, not implied) — they run on the real runs at epochs 10–40; implied-ness is by construction in `ask()`. Cost: smoke runs 0.58 GPU-h, flags-off check 0.12 GPU-h, DINO cache 0.14 GPU-h, total **0.85 GPU-h** (cap for the smoke test: 2).

## Cost table and launch

| | value |
|---|---|
| runs | 8 (M_B and M_DINO × seeds 0–3) |
| time per run (D2, same code path, same node) | 16.8–18.8 h, mean 17.7 h |
| projected phase GPU-h | 8 × 17.7 ≈ **142 GPU-h** (stop rule: 160) |
| cards free for me at launch | 2 or 3 of 8: GPUs 1, 2, 3, 5, 7 each host a beca-al process and are never used; GPU 0, 4, 6 pass the 16 GiB gate |
| wall time | with 2–3 cards in parallel about 3–4 sequential waves of ~18 h, i.e. 3–4 days; more cards are used as they pass the gate |

Launch (`tools/partner_d3/launch_d3.sh`, detached, resumable, slot-locked, 16 GiB gate re-checked before every launch, beca-al cards skipped, queue interleaved s0 B, s0 DINO, s1 B, s1 DINO, …, caps 67,358 / 68,413 / 66,129 / 67,358, outputs `/bhallukah/dd25007/phaseD3/runs/{M_B,M_DINO}/s{0..3}/`). Monitoring: `tools/partner_d3/monitor.py` (the D2 checks plus `order_uses_gt`, mode and DINO sha) via `tools/partner_d3/watch.sh` every 20 minutes into `reports/phaseD3_monitor.md`; kill conditions as in D2 plus any `order_uses_gt` not False; no kill for node-load cost; stop and report if the phase passes 160 GPU-h. `tools/partner_d3/evaluate.py` is written (self-test only, not run on real results).

Launch log: see `/bhallukah/dd25007/phaseD3/logs/launch_d3.log` (first line: M_B seed 0 on GPU 0 at 2026-10-23 11:25).

## Pre-registered decision rules (verbatim)

Macro mAP over 13 datasets, seeds 0–3; exact two-sided permutation test, 70 splits; pairs condition = every seed's total pairs ≤ its C0 seed's total.
- **Arm vs C0** (for M_B and for M_DINO separately):
  - **WINS** if the difference ≥ +1.0 pp, p < 0.05 and the pairs condition holds;
  - **FAILS** if the difference < +0.5 pp;
  - otherwise **inconclusive**.
- **Captured share of the bound:** (arm − C0) / (M_orc − C0), with M_orc = 59.69 and C0 = 56.19. Descriptive.
- **M_DINO vs M_B:** DINO **adds** if the difference ≥ +1.0 pp and p < 0.05; **no added value** if the difference < +0.5 pp; otherwise inconclusive.
- Report micro mAP; per-dataset mAP for C0, M_orc, M_B and M_DINO, with turtles individually; per-cycle same/different and per-dataset question shares; and total pairs per seed.

## Not measured, and why

- Cycle-1+ behaviour of the new flag values in a real run (the smoke test ran at epoch 0 because of its 2 GPU-h cap); it is covered by the monitor on the real runs.
- A full-length flags-off identity of this commit (D2 gate 1 did it for the previous commit; here only the epoch-0 record, 19 fields).
- Whether the as-implemented dino20 loss against D1's R_DINO (−75 to −110 merges on seed 0) is the same on seeds 1–3: gate 1 was run on seed 0 only, as specified.
- Any ranker other than centroid cosine and DINOv2-large CLS cosine (no other model, no patch features, no fine-tuning).
