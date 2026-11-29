# Phase K pre-registration, addendum 1

Written before any Phase K result was computed (the first attempt stopped at G1; no K arm, no G2, no G3 number exists). Prereg: `reports/phaseK_prereg.md` (sha256 in `reports/phaseK_prereg.sha256`). Everything not listed here stays as written in the prereg.

## G1 replaced
The harness, run on the dumped inputs with M_FU's own ordering, must reproduce the logged questions of every state: the same pairs in the same order, the same answers, and P within 1e-12 of the dumped run-time P.
- Fallback, fixed now: if the order is identical but P differs only by float noise, accept P within 1e-6. If the order is not identical, STOP.

## G2 replaced
Standalone NP3 on the dumped pre-NP3 labels, constraints and rerank matrix must reproduce the dumped post-NP3 labels exactly (identical partition, up to label names). Otherwise STOP.

## K2-MC redefined
- Nodes = NP3's output units after the round's answers.
- Edges, costs and hard ML/CL as in the prereg; the multicut can only merge.
- Compare "NP3 + MC" against NP3 under the prereg's K2 rule. TH50/TH90 are also applied on top of NP3.
- K2-IMG is unchanged and is compared against NP3.

## Also fixed by this phase (task text, K-R)
- Gate D0 (the dump does not perturb the run): replay one segment with the flag on; questions, answers and post-NP3 labels identical with the logs, and every tensor of the next saved checkpoint or resume file bit-equal. If either fails, STOP.
- Heavy outputs in `/bhallukah/dd25007/phaseK/dump/`. GPU rules unchanged (16 GiB VRAM gate, `gpu_guard.sh` slot lock, never a beca-al card). A run is never stopped for exceeding its projection; the overrun is reported.
