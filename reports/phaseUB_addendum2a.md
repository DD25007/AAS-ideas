# Phase UB, addendum 2a (25 Nov 2026): clarification of addendum 2's guard rule (owner's answer to the question about the 41 pre-guard Part 1 runs)

Written verbatim from the owner's message of 25 Nov 2026, before any action under it.

- The DINO_ACCESS=0 rule applies to every run launched from now on (all modes), and is mandatory for every run that can ask merge questions (nodq30). For runs that started before addendum 2 in a mode that cannot reach DINOv2 code (off, aas, gt), the code-path evidence (mode, no dino-cache line, merge_queries='off', the dino grep) replaces the log line; mark them "pre-guard, code-path verified" in every table.
- Keep the 20 finished pre-guard Part 1 runs on that basis.
- The 21 started but unfinished pre-guard runs: stop any that are running (own PIDs, run-tree working directory only), move their partial outputs to /bhallukah/dd25007/phaseUB/superseded_preguard/, and relaunch them from scratch with the guard on, same seeds and configs, under the usual GPU rule (re-read free memory before every launch).
- Report the GPU-hours lost to the restarted runs.
