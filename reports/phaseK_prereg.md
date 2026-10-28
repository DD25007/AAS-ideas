# Phase K pre-registration: clustering mathematics on the saved M_FU states (offline, CPU only; kill tests)

Written before any Phase K result was computed. The text below is the task's rules, verbatim. Changes only as `phaseK_prereg_addendum<N>.md` (hashed), only before the result they affect is computed.

Context: read reports/phaseE3_offline.md, reports/phaseE2_diagnosis.md and reports/phaseD1_partner.md first. Reuse E3's replay harness and its 12 real M_FU states; reuse D1's definitions of "needed merge" and "wrong merge". The scorer is the frozen M_FU scorer (reports/phaseE1_1_gate.md).

## Setup
- New branch `k-cluster-math` and worktree `/storage/dd25007/AAS-ideas-k`, cut from the head of `e3-scorer-fix`. Code goes in `tools/partner_k/`; heavy outputs go in `/bhallukah/dd25007/phaseK/`.
- **No GPU.** CPU only. Cap: 24 CPU wall-hours in total. If a projection goes over the cap, report it; do not kill the run (owner rule).
- **Answers** are simulated from GT only. **Duplicate files:** exclude pairs with a byte-identical endpoint from every metric (the dup_check.md list), and report the counts removed.

## Gates (STOP and report if any gate fails)
- **G1, replay identity.** For every state, the harness with M_FU's own ordering reproduces the logged questions and answers of that round exactly: same pairs, same order, scores within 1e-12.
- **G2, NP3 baseline.** For every state, the partition after that round's answers equals the logged NP3 labels. If those labels are not saved, recompute NP3 and match the logged cluster count and the logged ML/CL counts exactly. Say which of the two was used.
- **G3, multicut solver.**
  - First check whether a maintained multicut solver installs (nifty or elf, via pip or conda).
  - Otherwise implement GAEC (greedy additive edge contraction) plus a Kernighan–Lin / greedy-move refinement in numpy.
  - Test on 200 random graphs with ≤ 8 nodes against brute force over all partitions. Report the share solved exactly and the mean energy gap.
  - On the real states, every solution must respect every hard ML/CL constraint (0 violations).

## Shared metrics (per state, per dataset, and macro = mean over the 13 datasets)
- **Pair recovery:** the fraction of the state's missing GT-positive image pairs (same identity, different unit) that the arm joins.
- **Wrong joins:** GT-negative image pairs that the arm newly joins.
- **Pairwise precision, recall and F1, and BCubed F1**, all against GT.
- **Merges:** needed merges remaining and wrong merges, both by D1's definitions.

## K1: transitivity-aware ordering (scorer step)
- **What it changes.** Re-rank the same candidate set (memory-bank 20 ∪ DINOv2 20, implied pairs dropped) by expected deduced pairs instead of by P(yes).
- **Arms.**
  - K1-SW: P · |A| · |B|.
  - K1-SQ (optional): P · sqrt(|A| · |B|).
  - Control: M_FU's own order (G1).
- **Simulation.** Each arm asks 1,250 questions per round with refits exactly as in the run: every 250 answers, the same per-species and pooled rules. Union-find closure is updated after every answer.
- **Primary metric:** macro pair recovery after the round. Also report merges recovered (E3's metric), per-dataset shares of questions, and the SeaStar share.
- **Rule:** K1-SW is ALIVE iff macro pair recovery ≥ 1.05 × control on ≥ 10 of 12 states **and** SeaStar's share of questions ≥ 0.80 × control's, pooled over the states. Otherwise KILLED. Apply the same rule to K1-SQ, reported separately.

## K2: answer-learned multicut versus NP3 (clustering step)
- **Graph.**
  - Nodes = the units after NP3 for that round (G2).
  - Edges = the candidate pairs. Cost = logit(p), where p is the state's scorer probability clipped to [1e-4, 1 − 1e-4].
  - Answered ML pairs are contracted. Answered CL pairs get cost −1e6. The CL-transitive implied pairs follow from the summed costs.
  - Solve the minimum-cost multicut (G3 solver). It can only merge units, never split them.
- **Arms.**
  - K2-MC: the multicut.
  - K2-TH50 / K2-TH90: union-find joining every edge with p > 0.5 / p > 0.9 (naive baselines).
  - Baseline: NP3 (G2).
  - **Optional K2-IMG:**
    - Nodes = all pool images.
    - Edges = memory-bank 20-NN ∪ answered pairs.
    - Cost = logit of a per-species isotonic calibration of the memory-bank cosine, fitted on that state's answered pairs (pooled fallback if a class has < 50).
    - Hard ML/CL as above.
    - This replaces DBSCAN/FINCH + NP3 entirely; compare it with NP3.
- **Rule for K2-MC:**
  - ALIVE iff, against NP3, needed merges remaining fall by ≥ 15% **and** pairwise precision ≥ NP3's precision − 0.5 pp, on ≥ 10 of 12 states.
  - If ALIVE, it is labelled "MATH NEEDED" iff its pairwise F1 > the better of TH50/TH90 on ≥ 10 of 12 states; otherwise it is labelled "THRESHOLD SUFFICES".
  - K2-IMG uses the same rule against NP3, reported separately.
- **Cliff check (descriptive):** wrong merges in species whose per-species model was fitted with < 100 minority answers (the E2 cliffs), against the other species.

## K3 (optional): cross-round persistence feature (the Hungarian / RLCC alignment)
- **Alignment.** For consecutive rounds, align the partitions by the IoU consensus matrix and Hungarian matching (scipy `linear_sum_assignment`).
- **Features.** For a candidate pair (A, B), take the mean over earlier rounds of:
  - (f8) the fraction of A ∪ B's images that shared one cluster;
  - (f9) whether the Hungarian predecessors of A and B were also a candidate pair.
- **Test.** Add f8 and f9 to the 7-feature scorer and replay as in K1.
- **Rule:** ALIVE iff merges recovered ≥ control + 2.0 pp on ≥ 10 of 12 states. States without an earlier partition are listed and excluded.

## K4 (optional): question selection driven by the multicut
- Take the K2-MC solution.
- **K4-V (verify planned merges):** ask first the unit pairs the multicut joins, ordered by p, then the rest in M_FU order.
- **K4-U (structural uncertainty):** aggregate the edge costs between the MAP components, then ask the component pairs with the smallest |summed cost| first, using their highest-p unit pair.
- Same simulation and refits as K1.
- **Rule** (each arm separately): ALIVE iff macro pair recovery ≥ 1.05 × control on ≥ 10 of 12 states, with the same SeaStar guard as K1.

## Report (one file, then commit and STOP)
Write `reports/phaseK_cluster_math.md` containing:
- Verdict table: arm, rule, numbers, verdict, applied mechanically.
- Gates G1–G3 with their numbers.
- Per-state tables and per-dataset means.
- Cliff check.
- Solver details and the G3 exactness.
- Deviations.
- "Not measured, and why".
- Cost in CPU-h.
- Reproduce commands.

Put all numbers in `/bhallukah/dd25007/phaseK/k_result.json`. Verify both prereg hashes before writing the report. Commit everything except heavy files, then STOP. Do not start any GPU job.
