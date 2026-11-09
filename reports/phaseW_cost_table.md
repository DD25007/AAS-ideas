# Phase W cost table (written before launch; GPU-hours = runs x hours x cards, one card per job)

Basis: the wall-clock of the E1 M_FU runs on the shared cards, first to last log line of `attempt_0.log`: 15.70 / 19.22 / 16.51 / 18.35 h for seeds 0-3 (one attempt each, no restart). The arms differ from M_FU only in the number and timing of the merge rounds; the merge step itself takes 7-75 s per round in E1 (`merge_step_seconds`), so even a 4x larger round (Q30) adds minutes, not hours. Epoch time is the same, so the estimate per run is the E1 time of the same seed. Cards are shared: V2a saw 1.0-1.5x the E1 times, so the right-hand column is a range, not a bound; nothing is stopped for an overrun.

| job | seed 0 | seed 1 | seed 2 | seed 3 | total GPU-h (E1 timings) |
|---|---|---|---|---|---|
| G-off (M_FU to the end of epoch 10, V2a PRE0 + G-pre0 = 2.96 + 0.52) | 3.5 | - | - | - | 3.5 |
| smoke test of the new flags (short epochs, `--iters 3`, 2 attempts, one evaluation) | 1.0 (estimate) | - | - | - | 1.0 |
| arm E (4 seeds) | 15.70 | 19.22 | 16.51 | 18.35 | 69.78 |
| arm Q15 (4 seeds) | 15.70 | 19.22 | 16.51 | 18.35 | 69.78 |
| arm Q30 (4 seeds) | 15.70 | 19.22 | 16.51 | 18.35 | 69.78 |
| **Part 1 total** | | | | | **213.8** (range 214-321 with the V2a slow-down factor) |
| Part 2 (CPU only, 12 states, no GPU) | | | | | about 2 CPU-h (budget 6 CPU-h) |

12 full runs x about 17.4 h = 209.3 GPU-h plus the gates. Disk: 11 resume files (about 450 MB each) per run, about 5 GB per run, 60 GB for the 12 runs, on /bhallukah (843 TB free). This is above the 20 GPU-h threshold of working rule 3; the owner approved the launch on 10 Nov.

Wall-clock depends on the cards: at the time of writing only cards 4 and 6 of the 8 H200 have >= 33,058 MiB free (35,906 and 79,903 MiB free). On one card the 12 runs take about 8.7 days back to back, on three cards about 2.9 days. The scheduler takes cards as they free up.
