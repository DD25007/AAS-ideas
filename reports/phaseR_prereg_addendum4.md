# Phase R preregistration, addendum 4 (updated prompt: re-read free VRAM before every launch)

Written 2026-11-18 after the owner supplied an updated `phaseR_prompt.md`, before any arm result (the first three seed-0 arms were running, no epoch evaluated).

## Difference between the updated prompt and `reports/phaseR_prereg.md`
Found by reading both texts side by side (the updated text was not on disk, so no machine diff): ONE change, in the GPU rule: "**re-read free memory before EVERY launch, including serial jobs inside one script;**" inserted after "launch only if, read from nvidia-smi just before launch, free memory minus the job's peak >= 2 GiB (...)". Everything else (arms, flags, gates, readings, report) is unchanged. The original prereg file keeps the old wording; this addendum is the amendment.

## Audit of my launch paths against the new clause
| Launch path | Re-reads free memory just before launch? |
|---|---|
| Scheduler launch of a job (`sched.py`) | yes: `free_mib()` at selection and again "immediately before the launch", free - peak >= 2 GiB, logged per launch; 1500 s settle per card. |
| Wrapper restart after a crash (`run_job.sh`) | yes: waits until the card has `NEED` = 18,728 MiB free (16,680 + 2 GiB), reads it again in the same `while` test right before the restart. |
| **Post step `embed.py` after training (serial job inside the wrapper)** | **no (gap)**: it started straight after training exits. |
| `embq30.sh` (Phase W feature re-extraction) | launched by the scheduler like any job (yes); the four EMBQ30 jobs finished before the updated prompt arrived. |
| Gate runs | launched by the scheduler (yes). |
| `copy_ckpt.sh` | no GPU use. |

## Fix
`embed.py` now blocks at the top of `main()` (before any CUDA call) until the physical card (`CUDA_VISIBLE_DEVICES`) has >= `EMBED_NEED_MIB` free (default 18,728 MiB = the arms' 16,680 MiB peak + 2 GiB; embed.py's own peak was never measured, so the arms' peak is used, which is conservative). It logs `[vram-gate]` with the free value read. Applying it inside embed.py, a fresh Python process per call, makes it effective for the three wrappers already running (they invoke `tools/partner_r/embed.py` from the run tree at post time); `run_job.sh` is left untouched so running bash wrappers are not disturbed. The tool changes no number (it only waits).

## Reporting
The audit table goes into the report; the "gap" row is the deviation (the first three seed-0 arms and the four EMBQ30 jobs were launched before the clause existed; their embed steps are covered by the fix from this point on).
