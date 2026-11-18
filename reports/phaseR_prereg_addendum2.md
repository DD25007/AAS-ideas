# Phase R preregistration, addendum 2 (gate comparator: wall-clock fields)

Written 2026-11-18, after the first run of the `g_off_q30` check (strict comparator, result FAIL) and before any arm run, before the `g_share` check and before any Phase R result. Nothing in the prompt changes; this fixes a flaw in the check code written for addendum 1.

## What happened
`tools/partner_r/gate_check.py g_off_q30` compared the whole `[record]` line of epochs 0 and 10 of the gate run against Phase W's Q30 seed-0 log with `==`. Everything that the prompt's G-off names was equal:
- Round-1 merge question list (5,052 questions): equal field by field, in order, answers equal.
- `[merge-queries]` epoch-10 line: `order_sha256`, `units_before`, `candidate_pairs`, `candidate_pairs_mem20`, `asked`, `same`, `different`, `history_before`, `stop_reason`, `q_max` equal.
- `[record]` epoch 0: equal in all fields.
- `[record]` epoch 10: equal in every field except `merge.merge_step_seconds` (19.6 s in the gate run, 36.9 s in Phase W). That field is the wall-clock time of the merge step on a loaded shared node; it is not state and cannot be reproduced bit-for-bit.

The strict check therefore returned FAIL (`gates/g_off_q30.json`, kept as `gates/g_off_q30_strict_FAIL.json`). The scheduler logged `GATE FAIL` and launched nothing further, as designed. `g_share` (not yet evaluated) would trip on the same field.

## Fix (decided before the g_share check and before any arm run)
- The record comparison in `g_off_q30` and `g_share` ignores keys whose name ends in `_seconds` (recursive). Nothing else is ignored; the set of ignored paths is printed into the gate JSON (`ignored_wallclock_paths`) so it can be audited.
- The gate JSON for g_off_q30 is regenerated; the strict FAIL file stays, and the report lists both.
- No other gate is touched (g_off_c0 and g_sq/g_sky_smoke did not involve wall-clock fields; g_off_c0 already passed with equal records).

## Reading
The FAIL is a flaw of the comparator, not a failure to reproduce Phase W. It is reported as such in `reports/phaseR.md`, struck-through style (strict result shown, not hidden). If the regenerated check finds any other difference it is a FAIL and the phase stops.
