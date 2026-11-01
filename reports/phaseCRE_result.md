# Phase CR-E: end-to-end arm for the macro-normalised merge order (CR2), 4 seeds

Branch `cre-macro-order` (from `cr-candidate-recall` 741cd89). Pre-registration `reports/phaseCRE_prereg.md` (sha256 in `phaseCRE_prereg.sha256`) and addendum 1 (`phaseCRE_prereg_addendum1.md`, hash in `.sha256`), both committed in `fb6a1f2` before any GPU job. Outputs `/bhallukah/dd25007/phaseCRE/`.

*(Draft written before the arm launch: the projection section is final; the other sections are filled in as results arrive.)*

## Projection (written before launch)

Per seed, the wall time of the E1 M_FU run from the write of `resume_epoch10.pth` to the last line of the final table (`/bhallukah/dd25007/phaseE1/runs/M_FU/s<S>/attempt_0.log`, one attempt each), times 1.3 for load. The gate segments use the K-R replay mean (3.6 GPU-h per epoch-20 segment, range 2.95–4.54; `reports/phaseK_cluster_math.md`) times 1.3.

| job | M_FU wall time epoch 10 → end | × 1.3 |
|---|---|---|
| M_CR2 seed 0 | 12.51 h | 16.27 GPU-h |
| M_CR2 seed 1 | 15.35 h | 19.96 GPU-h |
| M_CR2 seed 2 | 12.57 h | 16.34 GPU-h |
| M_CR2 seed 3 | 14.44 h | 18.77 GPU-h |
| **arm total** | **54.87 h** | **71.33 GPU-h** |
| G-off segment (s0, epoch 11–20) | 3.6 h | 4.7 GPU-h |
| G-on segment (s0, epoch 11–20) | 3.6 h | 4.7 GPU-h |
| **phase total** | | **80.7 GPU-h** |

Wall clock: with the four arm jobs on four cards at once about 20 h (the slowest seed, 19.96 h); the start depends on when cards pass the memory rule (each job needs the measured peak + 2 GiB free, on a card with no other AAS-ideas job). The owner approved GPU use; the total is above the 20 GPU-h line of CLAUDE.md rule 3 and is covered by that approval. No run is stopped for exceeding the projection; an overrun is reported in the final report.
