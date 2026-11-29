# Phase CR pre-registration: candidate-recall ceiling and answer-trained candidate view (offline, CPU only; kill tests)

Branch `cr-candidate-recall` (from `k-cluster-math` HEAD babed51), worktree `/storage/dd25007/AAS-ideas-cr`. The text below is the owner's specification, copied verbatim.
Changes only as hashed addenda (`reports/phaseCR_prereg_addendum<N>.md` + `.sha256`), written before the affected result is computed.

---

Context: read reports/phaseK_cluster_math.md first. Reuse the K-R dumps (/bhallukah/dd25007/phaseK/dump/replay/, 12 states: seeds 0–3 × epochs 20/30/40), the K harness (tools/partner_k/) and D1's definition of a needed merge. Duplicate-file images are excluded from every count, as in K-R.

## Setup
- New branch `cr-candidate-recall` from `k-cluster-math` HEAD (babed51); worktree `/storage/dd25007/AAS-ideas-cr`. Code in `tools/partner_cr/`, outputs in `/bhallukah/dd25007/phaseCR/`.
- No GPU. Cap 24 CPU-h; if the projection exceeds it, report the overrun, don't stop.
- First check whether reports/phaseE0_components.md already measures candidate-union recall. If so, cite it and still compute CR0 on the dumps (exact states).

## Step 0: pre-registration
Write `reports/phaseCR_prereg.md` with the rules below verbatim, plus its sha256. Changes only as hashed addenda, before the affected result is computed.

## Gate G0 (STOP if it fails)
On every state, the K harness's control arm reproduces the dumped candidate list (bitwise) and the 1,250 logged questions (K-R G1 already passed; re-run it here as the gate).

## CR0: where do the missing merges go? (descriptive)
For every state, split the needed merges at round start (N) into three disjoint parts:
- (a) **not in the candidate union** (memory bank top-20 ∪ DINOv2 top-20, same dataset, implied pairs dropped);
- (b) **in the union but not asked** (ranked below the 1,250 cut);
- (c) **asked** (and its yes rate).
Report per state, per dataset and macro (mean over the 13 datasets). Also break down by unit-size class (1–1, 1–many, many–many).
Also report union recall at k = 10, 20, 40, 80 per view (memory bank, DINOv2, union), computed from the dumped float32 bank and the DINOv2 cache.

**Rule R0 (recall is the binding limit):** BINDING iff part (a) ≥ 40% of N, pooled over the 12 states, **and** union recall at k = 80 adds ≥ 10 pp over k = 20. If (a) ≥ 40% but k = 80 adds < 10 pp, label it VIEW-LIMITED (more neighbours don't help; a different view is needed). Otherwise label it NOT BINDING.

## CR1: answer-trained candidate view (the DIAL-like idea; kill test)
- **Training data:** at each state, only the ML/CL answers that existed *before* that round (dumped ML/CL "before" lists: ConSam pairs plus earlier merge answers). No GT.
- **View:** a linear projection W (to 128-d) on the concatenation [float32 bank, DINOv2 CLS], L2-normalised. Trained with a pairwise logistic (or contrastive) loss on the ML/CL pairs, weight decay chosen by 5-fold CV on those pairs only. One pooled model with the dataset as a stratum; record its per-species AUC on held-out answer pairs.
- **Candidates at equal size:**
  - CR1-R: memory bank 20 ∪ learned 20 (replaces DINOv2);
  - CR1-A: memory bank 20 ∪ DINOv2 10 ∪ learned 10.
- **Primary metric:** union recall of N.
- **Rule** (each arm separately): ALIVE iff union recall ≥ current union + 10 pp on ≥ 10 of 12 states **and** SeaStar recall ≥ the current union's SeaStar recall on ≥ 10 of 12 states.
- **If ALIVE,** also run the K1 question simulation (same scorer, refits and 1,250 questions) on the new candidate set and report macro pair recovery against the control. This is descriptive only; it does not change the verdict.

## CR2: macro-normalised transitivity order (POST HOC: motivated by K1-SW's failure; label it so everywhere)
- **Order:** score = P · |A| · |B| / M_d, where M_d is the number of missing GT-free *estimated* pairs in dataset d, i.e. Σ over the dataset's candidate pairs of P · |A| · |B| at round start. No GT may enter the score.
- **Simulation:** same as K1 (refits every 250 answers, union-find after every answer).
- **Rule:** the K1 rule unchanged (macro pair recovery ≥ 1.05 × control on ≥ 10 of 12 states, and SeaStar share ≥ 0.80 × control, pooled).
- Any ALIVE verdict here is marked "post hoc, offline; needs a pre-registered end-to-end arm".

## CR3 (optional): two-model disagreement baseline (reviewer risk named in the handover)
- **Order:** candidates by |cos_bank − cos_DINOv2| (largest first), restricted to pairs with max(cos) ≥ the 50th percentile of their dataset.
- **Simulation:** same as K1.
- **Reporting:** macro pair recovery and merges recovered against the control. Descriptive only; if it beats the control on ≥ 6 of 12 states, flag it as a threat in the report.

## Report (one file, then commit and STOP)
`reports/phaseCR_candidate_recall.md`, containing:
- the verdict table (mechanical);
- G0;
- the CR0 decomposition, with a per-dataset table;
- the k-sweep;
- CR1: the learned view's held-out AUC per species, recall tables, and the descriptive K1 simulation if run;
- CR2 and CR3 per state and per dataset;
- deviations;
- "Not measured, and why";
- cost in CPU-h (metered);
- reproduce commands.

Numbers in `/bhallukah/dd25007/phaseCR/cr_result.json`. Verify the prereg hashes before writing the report. Commit, then STOP. Start no GPU job.
