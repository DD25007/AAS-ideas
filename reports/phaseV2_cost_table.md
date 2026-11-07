# Phase V2a cost table (step 0, written before launch)

Projected GPU-hours = card-hours (one job holds one card). Sources: epoch timings of the E1 M_FU logs (`/bhallukah/dd25007/phaseE1/runs/M_FU/s*/attempt_0.log`, shared cards; contended cards run 1.0–1.5× slower, as the V1 gate segments did) and the matcher throughput measured in V1 (7.46 pairs/s per card, mean of three concurrent shards on shared H200s). Script: `tools/partner_v2/cost_table.py` → `/bhallukah/dd25007/phaseV2/cost_table.json`. **The owner approved the launch on 8 Nov; this table is written, hashed and then the launch proceeds without waiting.**

Each training job needs a card with ≥ 33,058 MiB free (CR-E's measured peak 31,010 MiB + 2 GiB); each matcher shard ≥ 3,072 MiB (0.9 GiB measured + 2 GiB). At most one job of this repo per card.

| job | what | seed 0 | seed 1 | seed 2 | seed 3 | total |
|---|---|---|---|---|---|---|
| PRE | M_FU epochs 0–9 rerun → pre_r1 (= resume_epoch9.pth) | 2.96 | 3.49 | 3.64 | 3.61 | **13.69** |
| GPRE | G-pre: pre_r1 → end of epoch 10 (default view) | 0.52 | 0.67 | 0.60 | 0.60 | **2.39** |
| M_S | DINOv2-S arm, pre_r1 → epoch 50 | 12.81 | 15.83 | 12.95 | 14.84 | **56.43** |
| M_B | DINOv2-B arm, pre_r1 → epoch 50 | 12.81 | 15.83 | 12.95 | 14.84 | **56.43** |
| M_LF training | LF0 arm, epoch 10 → 50 (seed 0: epoch 20 → 50, the G-on segment did 10 → 20) | 9.54 | 15.36 | 12.55 | 14.44 | **51.89** |
| M_LF matching | in-run matching of the pairs not in the starting cache | 2.80 | 5.39 | 5.21 | 5.13 | **18.53** |
| **B total** | M_LF training + matching | 12.34 | 20.75 | 17.76 | 19.58 | **70.42** |

**Total B + S/Bv (PRE + GPRE + M_S + M_B + M_LF): 199.4 GPU-h**, plus D matching 2.1 GPU-h (below) = **about 201 GPU-h**. Per arm: M_LF 70.4, M_S 56.4 (+ shared PRE/GPRE 16.1), M_B 56.4.

Matching pairs per seed (M_LF): unique medoid image pairs of rounds R1–R4 (from the K-R states of M_FU; R3/R4 are proxies, an M_LF run's later states differ) that the starting cache (V1: LF0's 210,982 + 72,598 pairs matched in V1; 283,580 in all) lacks: seed 0: 75,152 of 193,502, seed 1: 144,873 of 202,410, seed 2: 139,921 of 196,645, seed 3: 137,790 of 195,970. Each M_LF run keeps its own copy (hard links) of the cache, so cross-seed sharing is lost (a shared directory would let two runs write the same pair twice, which the cache loader rejects); the cost of that is about 3.7 GPU-h against a shared cache (V1: 16.0 deduplicated vs 19.8 summed).

**D** (matching only; the rest is CPU): 12,000 sampled unit pairs (4 states × 3,000) → 64,500 unique image pairs over the four schemes, 9,257 already in the V1 cache, **55,243 to match → 55,243 / 7.46 / 3600 = 2.06 card-hours**, run as 3 shards on 3 cards (about 0.7 h wall each).

**Wall-clock.** The jobs are queued; whether they run in parallel depends on free cards (at the time of writing 2 of 8 cards have ≥ 33,058 MiB free). The critical path of an S/Bv arm is PRE (3.0–3.6 h) + GPRE (0.5–0.7 h) + ARM (12.8–15.8 h) ≈ 17–20 h on an uncontended card; M_LF ≈ 12–21 h. If the cards stay as scarce as now the whole set takes several days; nothing is stopped for an overrun.
