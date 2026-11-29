# Phase UB, addendum 1 (23 Nov 2026): AAS and the full-label ceiling on every runnable base; Q30 stays on the top two. Seeds 0-3.

Paste into the Claude Code session that runs Phase UB. Phase UB is running: **do not stop, restart or change any launched run**. This addendum only **adds arms and readings**; every existing gate, arm and reading stays exactly as preregistered.

## Step 0
Write `reports/phaseUB_addendum1.md` (this text verbatim) and its sha256 (in `reports/phaseUB_prereg.sha256.txt` or `reports/phaseUB_addendum1.sha256.txt`) **before** the Part 1 selection is written, if it has not been written yet, and in any case before any Part 2 result is read. Commit. If the selection or any Part 2 run already exists, say so in the report with timestamps; it does not change anything below.

## Why (context, do not act on it)
The owner's question is where AAS works and where it falls short across bases, not how Q30 does on every base. With AAS and a ceiling on all six bases, the report can show for each base: how much AAS adds, how much of that base's gap to full labels it closes, and (with Phase UB-D) which error types remain.

## New arms (sq224, train-seeds 0-3)
For **every runnable base B that is not one of the two selected bases** (the selected two already have these arms):
1. **B-AAS:** hook `aas`, seeds 0-3.
2. **B-SKY:** hook `gt`, seeds 0-3.

B-Q30 stays on the two selected bases only (unchanged). With six runnable bases this adds 4 x 2 x 4 = 32 runs; Part 2 becomes 56 runs.

**Skip rule (mechanical):** run a base's new arms only if all four of its sq224 USL runs finished cleanly (no unrecovered crash) **and** its sq224 USL mean is not more than 5 pp below SpCL-USL-SQ's mean (likely a broken port). A skipped base is listed in the report with the reason; launch nothing for it.

**Launch order:** the two selected bases' arms first (as preregistered: B-AAS seed s, then B-Q30 seed s; B-SKY any time); then the other bases' B-AAS and B-SKY, highest USL mean first. Same GPU rule, wrapper, saving and backup rules as the main prompt (re-read free memory before **every** launch).

## New readings (apply mechanically; macro mAP x100, final epoch, all closed queries (also R1 removed); exact two-sided permutation test, 4 + 4, minimum p 0.0286)
- **AAS-HELPS-B** and **BASE-UNDER-AL** (definitions as in the main prompt) are now applied to **every** base that has B-AAS. Report them in one table, one row per base plus SpCL; say that the tests are per base and not corrected for multiple comparisons.
- **AAS-GAP-CLOSED(B)** (descriptive): (B-AAS - B-USL) / (B-SKY - B-USL), mean over seeds, per base and for SpCL ((C0-SQ - SpCL-USL-SQ) / (SKY-SQ - SpCL-USL-SQ)).
- **CEILING(B)** (descriptive): B-SKY mean and sd per base next to SKY-SQ 69.28; and B-SKY - B-USL (the room each base leaves for labels).
- **Across bases** (descriptive, 7 points: six bases + SpCL): AAS gain (B-AAS - B-USL) against B-USL, against B-SKY - B-USL, and (when Phase UB-D reports) against each base's needed merges; Spearman rho only, no test.
- Per-dataset table (mean of 4) of B-USL, B-AAS, B-SKY for every base, turtles vs the other nine.

## Cost
Restate the GPU-hour estimate with the 32 added runs (owner's rough figure: about 650 GPU-h more).

## Report
Add a section "Addendum 1" to `reports/phaseUB.md`: hash check, skipped bases and why, the new per-run rows, the readings above, and the updated GPU-hour estimate vs actual. Then continue the phase as preregistered; the final STOP is unchanged.
