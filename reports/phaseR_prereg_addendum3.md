# Phase R preregistration, addendum 3 (g_share check crashed: record epochs)

Written 2026-11-18 after the g_share check CRASHED (not a comparison result) and before it was re-run, before any arm run, before any Phase R result.

## What happened
`gate_check.py g_share` raised `KeyError: 1` and wrote no `g_share.json`; the scheduler counted the non-zero exit as `FAIL`. Cause: the check iterated `range(11)` over the `[record]` lines, but a `[record]` line exists only at the AL-cycle epochs (0 and 10 within the first 11 epochs). That is a bug in the check code written for addendum 1, in the same place as the wall-clock flaw of addendum 2. No gate comparison was made, so there is no strict result to report beyond the crash itself (`gates/g_share_crash.log` keeps the traceback).

## Fix
The record comparison runs over the record epochs actually present (`sorted(ra)` must equal `sorted(rb)`, each equal under the addendum-2 normalisation). The per-iteration loss comparison (all 11 epochs, bitwise), the byte comparison of the round-1 list, the `[merge-queries]` line and the derived q-list are unchanged. Nothing is loosened: only a crash is repaired.

## Reading
If the repaired check finds any difference, G-share FAILS and the phase stops.
