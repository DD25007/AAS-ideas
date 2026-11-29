# Phase CR: the missing merges are in the candidate union, not outside it; the answer-trained view and the disagreement order fail; the macro-normalised order passes its rule with a cost

Written for: the project owner, who needs the mechanical verdicts and the caveats before deciding what to pre-register next.

Branch `cr-candidate-recall` (from `k-cluster-math` babed51), worktree `/storage/dd25007/AAS-ideas-cr`, code in `tools/partner_cr/`. Pre-registered rules: `reports/phaseCR_prereg.md` + addendum 1 (hashes verified before writing, below). Every number is in `/bhallukah/dd25007/phaseCR/cr_result.json`; all tables in `report_tables.md` of the same directory. CPU only, no GPU job was started.

## Bottom line

- **Candidate recall is not the binding limit (R0: NOT BINDING).** Of the 23,831 needed merges at the 12 round starts, only **7.8 %** (1,860) are outside the memory-bank-20 ∪ DINOv2-20 union (macro over the 13 datasets 5.3 %); **55.0 %** (13,099) are inside the union but were not asked, **37.2 %** (8,872) were asked. Raising k from 20 to 80 adds only +4.9 pp of union recall (92.2 → 97.1 %). The binding limit is which pairs the 1,250 questions go to, not whether the pair is on the list. The one place recall matters is SeaStarReID2023: 21.2 % of its needed merges (515 of 2,433) are outside the union.
- **CR1 (answer-trained linear view): both arms KILLED.** Union recall does not rise by +10 pp on any of the 12 states: CR1-R changes it by −6.3 pp on average (−7.7 to −5.4), CR1-A by −0.4 pp (−1.6 to +0.6). The learned view alone is a worse neighbour finder (67.9 % recall at k = 20) than the raw memory bank (77.7 %) or DINOv2 (82.6 %), although its held-out pair AUC (0.97) is above both raw cosines. One caveat on the rule itself is in the CR1 section: it could not have been met on 8 of the 12 states whatever the view.
- **CR2 (post hoc): the rule's mechanical verdict is ALIVE, 12 of 12 states, SeaStar share 1.30 × control. Post hoc, offline; needs a pre-registered end-to-end arm.** The gain is in macro pair recovery (mean 0.309 → 0.583). It is bought with fewer recovered merges (mean 412 against 718, lower on **12 of 12** states) and 2.4 × more wrong joins (3,907 against 1,655); the large datasets lose questions and merges (CatIndividualImages 224 → 29 merges per state), the small ones gain. Read the verdict together with that.
- **CR3 (disagreement order): not a threat.** Beats the control on 0 of 12 states (macro pair recovery 0.008 against 0.309; 17.5 merges against 718).
- Cost: 43.8 CPU-h metered against the 24 CPU-h cap, an overrun (section Cost).

## Verdict table (mechanical; `tools/partner_cr/aggregate.py`)

| arm | rule | numbers | verdict |
|---|---|---|---|
| R0 | BINDING iff (a) ≥ 40 % of N pooled **and** union recall k = 80 − k = 20 ≥ 10 pp | (a) = 7.8 %; gain +4.9 pp | **NOT BINDING** |
| CR1-R (mem 20 ∪ learned 20) | union recall ≥ current + 10 pp on ≥ 10/12 **and** SeaStar recall ≥ current on ≥ 10/12 | gain ≥ 10 pp on 0/12 (mean −6.3 pp); SeaStar ≥ current on 12/12 | **KILLED** |
| CR1-A (mem 20 ∪ DINOv2 10 ∪ learned 10) | same | gain ≥ 10 pp on 0/12 (mean −0.4 pp); SeaStar ≥ current on 12/12 | **KILLED** |
| CR1 K1 simulation | only if an arm is ALIVE | not run (no arm ALIVE) | – |
| CR2 (P·\|A\|·\|B\|/M_d, POST HOC) | macro pair recovery ≥ 1.05 × control on ≥ 10/12 states and SeaStar share ≥ 0.80 × control (pooled) | 12/12 states (ratio 1.17–3.05); SeaStar share 0.0449 vs 0.0344 = 1.30 | **ALIVE — post hoc, offline; needs a pre-registered end-to-end arm** |
| CR3 (disagreement) | descriptive; threat flag if it beats the control on ≥ 6/12 | beats the control on 0/12 | no flag |

For reference (re-run in this harness, equal to Phase K's K1-SW question for question): K1-SW passes the 1.05 ratio on 5/12 states and has SeaStar share 0.155.

## G0: PASS on 12/12

K-R's G1 re-run with this worktree's `infra`. On every state the candidate list (and its 7 features) is bitwise equal to the dump, `infra.merge_fuse.ask_fuse` and the K harness's control loop reproduce all 1,250 logged questions (same pairs, order, answers), and the largest |P − logged P| is 0.0. Separately, the question loop copied into `tools/partner_cr/sim.py` (used for CR2/CR3) reproduces the K control and K1-SW questions of Phase K exactly on all 12 states (`sim_checks` in `cr_result.json`).

**G0 (per state)**

| seed | epoch | candidates | candidate list bitwise | infra: pairs / answers / max abs P diff | K loop: pairs / answers / max abs P diff | pass |
|---|---|---|---|---|---|---|
| 0 | 20 | 95168 | True | True / True / 0.0e+00 | True / True / 0.0e+00 | True |
| 0 | 30 | 70317 | True | True / True / 0.0e+00 | True / True / 0.0e+00 | True |
| 0 | 40 | 48756 | True | True / True / 0.0e+00 | True / True / 0.0e+00 | True |
| 1 | 20 | 102171 | True | True / True / 0.0e+00 | True / True / 0.0e+00 | True |
| 1 | 30 | 73393 | True | True / True / 0.0e+00 | True / True / 0.0e+00 | True |
| 1 | 40 | 50332 | True | True / True / 0.0e+00 | True / True / 0.0e+00 | True |
| 2 | 20 | 97935 | True | True / True / 0.0e+00 | True / True / 0.0e+00 | True |
| 2 | 30 | 70171 | True | True / True / 0.0e+00 | True / True / 0.0e+00 | True |
| 2 | 40 | 49506 | True | True / True / 0.0e+00 | True / True / 0.0e+00 | True |
| 3 | 20 | 99155 | True | True / True / 0.0e+00 | True / True / 0.0e+00 | True |
| 3 | 30 | 69781 | True | True / True / 0.0e+00 | True / True / 0.0e+00 | True |
| 3 | 40 | 49414 | True | True / True / 0.0e+00 | True / True / 0.0e+00 | True |


## Existing measurement of candidate recall (cited, then recomputed on the exact states)

`reports/phaseE0_components.md` E0.1 already measures it, at fragment level on the E0/D1 epoch-50 states (4 seeds): a true partner is in the memory-bank-20 list for 79.4 %, in the DINOv2-20 list for 82.7 % and in the union for **90.7 %** of fragments (SeaStar: union 79.4 %, DINOv2 alone 58.5 %). On the 12 exact states here the same fragment-level quantity (k = 20, implied pairs dropped) is 81.2 % / 86.4 % / **93.0 %** pooled, so the two measurements agree within the difference between the states. E0 also gave the ground-truth-ordered ceiling over the union list: 56.9 % of needed merges at 1,250 questions (75.7 % at 5,000).

## CR0: where do the missing merges go?

Definitions are in addendum 1: (a), (b), (c) come from a nested spanning-forest count per GT identity, so they are disjoint and sum to N (checked by assertion on every state; N equals the K metric's `needed`). "Asked" = one of the 1,250 logged unit pairs. Implied pairs (medoids already ML-connected or CL-blocked at round start) are dropped from the union: on average 7,219 of 73,008 candidate pairs per state, of which 96 were GT-identity pairs.

**CR0 per state: needed merges N split into (a) not in the candidate union, (b) in the union but not asked, (c) asked (shares in % of N; macro = mean over the datasets with N > 0)**

| seed | epoch | N | (a) | (b) | (c) | (a) % | (b) % | (c) % | macro (a) % | macro (b) % | macro (c) % | merges the control realises |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 20 | 2875 | 182 | 1933 | 760 | 6.3 | 67.2 | 26.4 | 5.5 | 70.1 | 24.4 | 735 |
| 0 | 30 | 1846 | 151 | 803 | 892 | 8.2 | 43.5 | 48.3 | 5.0 | 56.3 | 38.7 | 874 |
| 0 | 40 | 1009 | 133 | 357 | 519 | 13.2 | 35.4 | 51.4 | 9.1 | 33.9 | 57.0 | 490 |
| 1 | 20 | 3200 | 202 | 2108 | 890 | 6.3 | 65.9 | 27.8 | 3.3 | 66.3 | 30.4 | 869 |
| 1 | 30 | 1974 | 148 | 924 | 902 | 7.5 | 46.8 | 45.7 | 4.5 | 57.9 | 37.6 | 876 |
| 1 | 40 | 1081 | 135 | 417 | 529 | 12.5 | 38.6 | 48.9 | 6.9 | 47.7 | 45.4 | 509 |
| 2 | 20 | 3016 | 180 | 1935 | 901 | 6.0 | 64.2 | 29.9 | 4.0 | 71.0 | 25.0 | 882 |
| 2 | 30 | 1874 | 142 | 877 | 855 | 7.6 | 46.8 | 45.6 | 5.2 | 60.8 | 34.0 | 826 |
| 2 | 40 | 1055 | 134 | 418 | 503 | 12.7 | 39.6 | 47.7 | 9.2 | 35.6 | 55.2 | 488 |
| 3 | 20 | 3045 | 179 | 1985 | 881 | 5.9 | 65.2 | 28.9 | 4.6 | 72.6 | 22.8 | 862 |
| 3 | 30 | 1812 | 142 | 928 | 742 | 7.8 | 51.2 | 40.9 | 5.3 | 63.0 | 31.7 | 726 |
| 3 | 40 | 1044 | 132 | 414 | 498 | 12.6 | 39.7 | 47.7 | 9.8 | 45.4 | 44.8 | 482 |


**CR0 per dataset (counts summed over the 12 states)**

| dataset | N | (a) | (b) | (c) | (a) % | (b) % | (c) % |
|---|---|---|---|---|---|---|---|
| AmvrakikosTurtles | 45 | 0 | 39 | 6 | 0.0 | 86.7 | 13.3 |
| CatIndividualImages | 6258 | 567 | 2900 | 2791 | 9.1 | 46.3 | 44.6 |
| Chicks4FreeID | 903 | 36 | 443 | 424 | 4.0 | 49.1 | 47.0 |
| CowDataset | 623 | 9 | 288 | 326 | 1.4 | 46.2 | 52.3 |
| DogFaceNet | 5511 | 504 | 2790 | 2217 | 9.1 | 50.6 | 40.2 |
| MPDD | 754 | 53 | 340 | 361 | 7.0 | 45.1 | 47.9 |
| MultiCamCows2024 | 4810 | 130 | 3480 | 1200 | 2.7 | 72.3 | 24.9 |
| PolarBearVidID | 1323 | 5 | 645 | 673 | 0.4 | 48.8 | 50.9 |
| PrimFace | 606 | 18 | 214 | 374 | 3.0 | 35.3 | 61.7 |
| ReunionTurtles | 133 | 10 | 114 | 9 | 7.5 | 85.7 | 6.8 |
| SeaStarReID2023 | 2433 | 515 | 1534 | 384 | 21.2 | 63.0 | 15.8 |
| SouthernProvinceTurtles | 407 | 13 | 291 | 103 | 3.2 | 71.5 | 25.3 |
| ZakynthosTurtles | 25 | 0 | 21 | 4 | 0.0 | 84.0 | 16.0 |
| **pooled (micro)** | 23831 | 1860 | 13099 | 8872 | 7.8 | 55.0 | 37.2 |
| **macro (13 datasets)** |  |  |  |  | 5.3 | 60.4 | 34.4 |


Reading it:

- (a) is small everywhere except SeaStarReID2023 (21.2 %), CatIndividualImages and DogFaceNet (9.1 % each). It rises with the epoch (about 6 % of N at epoch 20, 13 % at epoch 40) because N falls from about 3,000 to about 1,000 while (a) stays at 130–200 merges per state.
- (b) is the largest part at epoch 20 (64–67 % of N), about equal to (c) at epoch 30 (44–51 % against 41–48 %) and smaller at epoch 40: the union contains the pair, the order ranks it below the 1,250 cut (or it is skipped as implied during the round; the two are not separated here).
- (c): the control realises 8,619 of the 8,872 merges that its asked pairs could provide (the gap: an identity pair answered "different" because the medoid images belong to different identities).

**CR0 by unit-size class of the merge (pooled over the 12 states)**

| class | N | (a) | (b) | (c) | (a) % | (b) % | (c) % |
|---|---|---|---|---|---|---|---|
| 1-1 | 1618 | 55 | 762 | 801 | 3.4 | 47.1 | 49.5 |
| 1-many | 12215 | 495 | 6368 | 5352 | 4.1 | 52.1 | 43.8 |
| many-many | 9998 | 1310 | 5969 | 2719 | 13.1 | 59.7 | 27.2 |


The merges outside the union are mostly between two larger units (many–many: 13.1 % of that class is in (a), against 3.4 % for 1–1 and 4.1 % for 1–many).

**CR0 (c): the asked pairs (pooled over the 12 states)**

| dataset | asked | identity pairs | identity % | yes % (all asked) | yes % among identity pairs | (c) merges |
|---|---|---|---|---|---|---|
| AmvrakikosTurtles | 20 | 6 | 30.0 | 30.0 | 100.0 | 6 |
| CatIndividualImages | 5749 | 2777 | 48.3 | 53.1 | 95.7 | 2791 |
| Chicks4FreeID | 691 | 417 | 60.3 | 57.2 | 94.7 | 424 |
| CowDataset | 404 | 326 | 80.7 | 79.0 | 97.9 | 326 |
| DogFaceNet | 3368 | 2213 | 65.7 | 64.0 | 97.4 | 2217 |
| MPDD | 435 | 359 | 82.5 | 80.7 | 97.8 | 361 |
| MultiCamCows2024 | 1739 | 1197 | 68.8 | 67.2 | 97.6 | 1200 |
| PolarBearVidID | 895 | 670 | 74.9 | 72.5 | 96.9 | 673 |
| PrimFace | 528 | 374 | 70.8 | 70.6 | 99.2 | 374 |
| ReunionTurtles | 34 | 9 | 26.5 | 26.5 | 100.0 | 9 |
| SeaStarReID2023 | 516 | 384 | 74.4 | 73.4 | 98.7 | 384 |
| SouthernProvinceTurtles | 613 | 102 | 16.6 | 16.5 | 99.0 | 103 |
| ZakynthosTurtles | 8 | 4 | 50.0 | 50.0 | 100.0 | 4 |
| **all** | 15000 | 8838 | 58.9 | 59.7 | 96.9 | 8872 |


Yes rate of the asked pairs: 59.7 % of all 15,000 questions; **96.9 %** among the 8,838 questions on pairs of units that share an identity (the other 3.1 % are medoid picks from different identities); 58.9 % of the questions are on identity pairs at all.

### The k-sweep

**CR0 k-sweep: recall of N (1 − (a)/N; implied pairs dropped), pooled over the 12 states**

| view | k | pairs (mean/state) | of which dropped as implied | recall % pooled | recall % macro (13 datasets) | SeaStar recall % | fragment-level recall % (E0.1 style) |
|---|---|---|---|---|---|---|---|
| mem | 10 | 21762 | 3863 | 69.4 | 79.8 | 64.0 | 72.7 |
| mem | 20 | 41296 | 5359 | 78.8 | 88.2 | 74.4 | 81.2 |
| mem | 40 | 78134 | 7054 | 86.1 | 92.9 | 85.7 | 87.6 |
| mem | 80 | 145752 | 8792 | 91.5 | 95.3 | 94.0 | 92.4 |
| dino | 10 | 23903 | 3357 | 78.2 | 83.7 | 46.7 | 81.0 |
| dino | 20 | 46186 | 5078 | 84.4 | 89.8 | 57.5 | 86.4 |
| dino | 40 | 87889 | 7034 | 90.1 | 93.8 | 75.2 | 91.2 |
| dino | 80 | 164526 | 8646 | 95.0 | 96.7 | 98.2 | 95.4 |
| union | 10 | 38894 | 5349 | 88.1 | 90.8 | 66.7 | 89.5 |
| union | 20 | 73008 | 7219 | 92.2 | 94.7 | 78.8 | 93.0 |
| union | 40 | 133908 | 9023 | 95.2 | 96.5 | 91.6 | 95.5 |
| union | 80 | 238869 | 10377 | 97.1 | 97.4 | 99.1 | 97.3 |


**CR0 k-sweep per state: recall % at k = 20 and k = 80**

| seed | epoch | mem 20 | mem 80 | dino 20 | dino 80 | union 20 | union 80 | union gain 80 vs 20 (pp) |
|---|---|---|---|---|---|---|---|---|
| 0 | 20 | 79.9 | 92.1 | 87.0 | 95.7 | 93.7 | 97.8 | +4.2 |
| 0 | 30 | 77.4 | 92.0 | 84.1 | 95.2 | 91.8 | 97.0 | +5.1 |
| 0 | 40 | 73.5 | 87.8 | 75.1 | 91.9 | 86.8 | 94.4 | +7.5 |
| 1 | 20 | 80.9 | 92.4 | 87.1 | 95.7 | 93.7 | 97.6 | +3.9 |
| 1 | 30 | 79.0 | 91.2 | 84.3 | 95.6 | 92.5 | 97.5 | +5.0 |
| 1 | 40 | 73.6 | 88.3 | 77.2 | 92.7 | 87.5 | 95.3 | +7.8 |
| 2 | 20 | 80.5 | 92.8 | 87.2 | 95.9 | 94.0 | 98.4 | +4.4 |
| 2 | 30 | 79.6 | 90.4 | 85.0 | 94.4 | 92.4 | 96.4 | +3.9 |
| 2 | 40 | 73.5 | 88.0 | 77.6 | 92.5 | 87.3 | 94.7 | +7.4 |
| 3 | 20 | 80.3 | 92.5 | 87.8 | 95.9 | 94.1 | 98.1 | +4.0 |
| 3 | 30 | 79.2 | 93.2 | 84.3 | 95.5 | 92.2 | 97.4 | +5.2 |
| 3 | 40 | 75.4 | 89.1 | 74.9 | 91.4 | 87.4 | 94.2 | +6.8 |


**R0: NOT BINDING.** (a)/N = 7.8 % < 40 %; the union gain from k = 20 to k = 80 is +4.9 pp (range over states +3.9 to +7.8) < 10 pp. The DINOv2 view is the better single view except on SeaStar for k ≤ 40 (46.7 / 57.5 / 75.2 % at k = 10 / 20 / 40, against 64.0 / 74.4 / 85.7 % for the memory bank); at k = 80 both views reach 94–98 % there.

## CR1: answer-trained candidate view

Training data per state: the ML/CL lists before the round (53,060–62,334 pairs per state after removing cross-dataset pairs, 1,175–1,860 per state; no pair is in both lists on any state); linear W: 3,072 → 128, pairwise logistic with a per-dataset bias, 150 Adam steps, λ chosen by 5-fold CV from {1e-5 … 1e-2}. λ = 1e-4 was chosen on all 12 states (CV BCE in the table; the curve is not monotone, λ = 1e-3 is worse than 1e-2 on 7 of the 12 states, which points to optimisation noise at the fixed lr and step count; I did not tune either).

**CR1 training pairs, weight decay and held-out AUC per state (5-fold OOF at the chosen λ; CV BCE for λ = 1e-5 / 1e-4 / 1e-3 / 1e-2)**

| seed | epoch | pairs | ML | CL | images | λ | CV BCE | AUC learned (OOF) | AUC cos bank | AUC cos DINOv2 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 20 | 53846 | 18017 | 35829 | 16776 | 0.0001 | 0.504 / 0.379 / 0.709 / 0.679 | 0.9671 | 0.9085 | 0.7773 |
| 0 | 30 | 57960 | 19925 | 38035 | 17412 | 0.0001 | 0.479 / 0.362 / 0.975 / 0.591 | 0.9734 | 0.9386 | 0.7762 |
| 0 | 40 | 61648 | 21497 | 40151 | 17830 | 0.0001 | 0.456 / 0.346 / 0.386 / 0.566 | 0.9781 | 0.9601 | 0.7770 |
| 1 | 20 | 53060 | 17480 | 35580 | 16883 | 0.0001 | 0.503 / 0.381 / 0.438 / 0.759 | 0.9674 | 0.9129 | 0.7869 |
| 1 | 30 | 57493 | 19533 | 37960 | 17509 | 0.0001 | 0.476 / 0.360 / 0.403 / 0.799 | 0.9743 | 0.9481 | 0.7897 |
| 1 | 40 | 59992 | 20921 | 39071 | 17887 | 0.0001 | 0.450 / 0.348 / 0.388 / 0.561 | 0.9778 | 0.9674 | 0.7867 |
| 2 | 20 | 55111 | 17910 | 37201 | 16912 | 0.0001 | 0.510 / 0.383 / 1.291 / 0.630 | 0.9666 | 0.9136 | 0.7916 |
| 2 | 30 | 60326 | 20053 | 40273 | 17593 | 0.0001 | 0.487 / 0.362 / 0.806 / 0.646 | 0.9733 | 0.9429 | 0.7912 |
| 2 | 40 | 62334 | 21221 | 41113 | 17892 | 0.0001 | 0.466 / 0.350 / 0.789 / 0.650 | 0.9766 | 0.9637 | 0.7876 |
| 3 | 20 | 53395 | 17546 | 35849 | 16842 | 0.0001 | 0.506 / 0.384 / 0.425 / 0.641 | 0.9660 | 0.9151 | 0.7891 |
| 3 | 30 | 57625 | 19610 | 38015 | 17502 | 0.0001 | 0.478 / 0.359 / 0.843 / 0.617 | 0.9743 | 0.9450 | 0.7898 |
| 3 | 40 | 60128 | 20963 | 39165 | 17871 | 0.0001 | 0.460 / 0.347 / 0.609 / 0.598 | 0.9783 | 0.9654 | 0.7875 |


**CR1 held-out AUC per species (mean over the states in which the species has >= 20 pairs of both classes)**

| species | states | pairs (mean) | learned (OOF) | cos bank | cos DINOv2 |
|---|---|---|---|---|---|
| cat | 36 | 12934 | 0.9761 | 0.9293 | 0.9422 |
| chicken | 36 | 3969 | 0.9480 | 0.9366 | 0.7321 |
| chimpanzee | 36 | 435 | 0.9658 | 0.9069 | 0.8106 |
| cow | 36 | 10024 | 0.9739 | 0.9387 | 0.7517 |
| dog | 36 | 14470 | 0.9850 | 0.9628 | 0.9790 |
| macaque | 36 | 2423 | 0.9692 | 0.9263 | 0.8821 |
| polar bear | 36 | 3374 | 0.9361 | 0.7879 | 0.6582 |
| sea star | 36 | 8708 | 0.9690 | 0.9735 | 0.8075 |
| sea turtle | 36 | 1401 | 0.9171 | 0.9454 | 0.6482 |


The learned score beats both raw cosines on held-out ML/CL pairs for 7 of 9 species and loses on sea star (0.969 vs 0.974 for the memory bank) and sea turtle (0.917 vs 0.945). The AUC is optimistic: the folds split pairs, not images, and 16.8–17.9 k of the 20,565 pool images appear in the pairs, so a held-out pair usually has both images seen in training pairs.

**CR1 union recall of N (%, implied pairs dropped) per state, and SeaStar recall**

| seed | epoch | current | CR1-R | CR1-A | learned_10 | learned_20 | mem_20 | dino_20 | SeaStar current | SeaStar CR1-R | SeaStar CR1-A |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 20 | 93.7 | 87.8 | 93.5 | 62.3 | 70.6 | 79.9 | 87.0 | 80.1 | 86.8 | 84.3 |
| 0 | 30 | 91.8 | 84.9 | 91.9 | 59.1 | 68.1 | 77.4 | 84.1 | 75.4 | 84.8 | 81.3 |
| 0 | 40 | 86.8 | 79.1 | 85.8 | 53.3 | 60.9 | 73.5 | 75.1 | 75.8 | 84.4 | 79.7 |
| 1 | 20 | 93.7 | 88.2 | 93.4 | 66.4 | 74.4 | 80.9 | 87.1 | 84.7 | 89.0 | 87.0 |
| 1 | 30 | 92.5 | 86.5 | 92.0 | 62.5 | 71.4 | 79.0 | 84.3 | 81.9 | 86.5 | 84.5 |
| 1 | 40 | 87.5 | 80.5 | 85.9 | 51.9 | 61.3 | 73.6 | 77.2 | 74.6 | 82.3 | 75.4 |
| 2 | 20 | 94.0 | 88.7 | 93.8 | 66.1 | 74.5 | 80.5 | 87.2 | 78.4 | 86.3 | 84.2 |
| 2 | 30 | 92.4 | 86.9 | 92.2 | 61.7 | 69.9 | 79.6 | 85.0 | 79.3 | 86.7 | 84.0 |
| 2 | 40 | 87.3 | 80.2 | 86.7 | 51.8 | 61.9 | 73.5 | 77.6 | 66.1 | 79.5 | 71.4 |
| 3 | 20 | 94.1 | 87.5 | 93.7 | 65.4 | 73.2 | 80.3 | 87.8 | 79.7 | 85.2 | 83.8 |
| 3 | 30 | 92.2 | 86.1 | 92.0 | 60.9 | 68.9 | 79.2 | 84.3 | 77.0 | 87.2 | 82.9 |
| 3 | 40 | 87.4 | 80.9 | 87.9 | 52.0 | 60.1 | 75.4 | 74.9 | 79.5 | 86.9 | 85.2 |


Mean union recall over the 12 states: current 91.1 %, CR1-R 84.8 %, CR1-A 90.7 %; learned-only 59.5 % (k = 10) and 67.9 % (k = 20), memory bank 77.7 %, DINOv2 82.6 %. So the view that separates ML from CL pairs well does not retrieve the missing partners of a fragment better than the cosines it was trained from (a cause was not diagnosed). SeaStar recall is higher than current for both arms on 12 of 12 states (e.g. s0 ep20 80.1 → 86.8 % for CR1-R), so the learned view does add something on that dataset, but not enough to move the pooled union by +10 pp.

**On the rule.** "+10 pp over the current union" needs headroom: the current union's recall is 86.8–94.1 % per state (mean 91.1 %), so only the four epoch-40 states (headroom 12.5–13.2 pp) could reach +10 pp at all. The rule was therefore not satisfiable on 8 of the 12 states for any candidate set, and so ≥ 10 of 12 was not reachable. The negative measured gains (not just a failure to reach +10) are what makes the kill robust; I did not change the rule.

The K1 question simulation on a new candidate set was not run (no arm ALIVE).

## CR2 (POST HOC: motivated by K1-SW's failure) and CR3

The order, M_d and the simulation are specified in addendum 1 items 15–16; the control is re-run in this harness.

**cr2 vs control (macro pair recovery per state)**

| seed | epoch | control | cr2 | ratio | >= 1.05 | merges ctrl | merges cr2 | wrong joins ctrl | wrong joins cr2 | SeaStar q ctrl | SeaStar q cr2 | same-answers ctrl / arm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 20 | 0.1675 | 0.4869 | 2.907 | True | 735 | 468 | 617 | 2941 | 35 | 8 | 754 / 480 |
| 0 | 30 | 0.3366 | 0.6663 | 1.979 | True | 874 | 475 | 2040 | 2870 | 35 | 44 | 920 / 477 |
| 0 | 40 | 0.5162 | 0.6012 | 1.165 | True | 490 | 273 | 2155 | 3124 | 31 | 40 | 514 / 285 |
| 1 | 20 | 0.1791 | 0.4520 | 2.524 | True | 869 | 604 | 1065 | 7707 | 47 | 102 | 893 / 614 |
| 1 | 30 | 0.3080 | 0.6321 | 2.052 | True | 876 | 463 | 1983 | 2733 | 49 | 106 | 918 / 470 |
| 1 | 40 | 0.4372 | 0.6937 | 1.587 | True | 509 | 299 | 1555 | 1912 | 45 | 75 | 524 / 306 |
| 2 | 20 | 0.1890 | 0.5753 | 3.045 | True | 882 | 632 | 1407 | 3520 | 59 | 86 | 908 / 626 |
| 2 | 30 | 0.2688 | 0.6253 | 2.326 | True | 826 | 422 | 996 | 2724 | 64 | 64 | 867 / 421 |
| 2 | 40 | 0.5154 | 0.6477 | 1.257 | True | 488 | 274 | 2154 | 2800 | 31 | 24 | 510 / 279 |
| 3 | 20 | 0.1460 | 0.4220 | 2.890 | True | 862 | 399 | 254 | 4995 | 30 | 23 | 881 / 403 |
| 3 | 30 | 0.2290 | 0.5770 | 2.520 | True | 726 | 379 | 2540 | 8103 | 44 | 64 | 765 / 381 |
| 3 | 40 | 0.4203 | 0.6188 | 1.472 | True | 482 | 256 | 3096 | 3450 | 46 | 37 | 508 / 259 |

States with ratio >= 1.05: **12 of 12**; states with arm > control: 12. SeaStar share of questions (pooled): control 0.0344, cr2 0.0449, ratio 1.304 (needs >= 0.80): **pass**.


**CR2 mechanical verdict: ALIVE (post hoc, offline; needs a pre-registered end-to-end arm).** Do not read it as "better questions". The rule scores macro pair recovery, which weights each dataset equally; the order was built to do that and it does (division by M_d moves questions from the large datasets to the small ones). Over the 12 states: macro pair recovery 0.309 → 0.583; merges recovered 718 → 412 (arm ≥ control on 0 of 12 states); wrong joins 1,655 → 3,907 (higher than the control on 12 of 12 states). The per-dataset table shows where it goes:

**CR2 and CR3 per dataset (mean over the 12 states): pair recovery, questions per state, merges recovered per state**

| dataset | rec control | rec cr2 | rec cr3 | q control | q cr2 | q cr3 | merges control | merges cr2 | merges cr3 |
|---|---|---|---|---|---|---|---|---|---|
| AmvrakikosTurtles | 0.1399 | 0.9630 | 0.0000 | 1.7 | 11.3 | 0.2 | 0.5 | 3.6 | 0.0 |
| CatIndividualImages | 0.2727 | 0.3142 | 0.0129 | 479.1 | 176.8 | 614.2 | 224.0 | 28.8 | 14.7 |
| Chicks4FreeID | 0.4242 | 0.3918 | 0.0000 | 57.6 | 48.8 | 25.8 | 33.2 | 21.8 | 0.0 |
| CowDataset | 0.4297 | 0.7947 | 0.0000 | 33.7 | 85.5 | 14.3 | 26.6 | 32.1 | 0.2 |
| DogFaceNet | 0.4212 | 0.3816 | 0.0010 | 280.7 | 147.7 | 4.8 | 179.9 | 83.8 | 0.8 |
| MPDD | 0.4513 | 0.6546 | 0.0000 | 36.2 | 89.1 | 0.0 | 29.3 | 35.3 | 0.0 |
| MultiCamCows2024 | 0.3041 | 0.6182 | 0.0000 | 144.9 | 275.6 | 212.7 | 97.7 | 70.0 | 0.0 |
| PolarBearVidID | 0.4916 | 0.6824 | 0.0001 | 74.6 | 132.2 | 33.8 | 54.8 | 70.4 | 0.6 |
| PrimFace | 0.4863 | 0.4139 | 0.0202 | 44.0 | 35.1 | 30.3 | 31.0 | 12.7 | 0.3 |
| ReunionTurtles | 0.0623 | 0.5946 | 0.0152 | 2.8 | 57.9 | 10.8 | 0.8 | 6.6 | 0.2 |
| SeaStarReID2023 | 0.1141 | 0.1706 | 0.0016 | 43.0 | 56.1 | 283.7 | 31.6 | 28.6 | 0.6 |
| SouthernProvinceTurtles | 0.2170 | 0.6020 | 0.0010 | 51.1 | 128.3 | 19.0 | 8.5 | 16.2 | 0.1 |
| ZakynthosTurtles | 0.2083 | 1.0000 | 0.0556 | 0.7 | 5.6 | 0.2 | 0.3 | 2.1 | 0.2 |


(CR2: CatIndividualImages 479 → 177 questions and 224 → 29 merges per state, DogFaceNet 281 → 148 questions and 180 → 84 merges; ReunionTurtles 2.8 → 57.9 questions for 0.8 → 6.6 merges.) Whether this helps the benchmark metric (macro mAP over 13 datasets) depends on how a wrong join and a recovered merge in a small dataset translate into mAP; that is not measurable offline here.

**cr3 vs control (macro pair recovery per state)**

| seed | epoch | control | cr3 | ratio | >= 1.05 | merges ctrl | merges cr3 | wrong joins ctrl | wrong joins cr3 | SeaStar q ctrl | SeaStar q cr3 | same-answers ctrl / arm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 20 | 0.1675 | 0.0004 | 0.002 | False | 735 | 36 | 617 | 3 | 35 | 256 | 754 / 36 |
| 0 | 30 | 0.3366 | 0.0014 | 0.004 | False | 874 | 16 | 2040 | 1 | 35 | 291 | 920 / 16 |
| 0 | 40 | 0.5162 | 0.0025 | 0.005 | False | 490 | 3 | 2155 | 15 | 31 | 310 | 514 / 3 |
| 1 | 20 | 0.1791 | 0.0014 | 0.008 | False | 869 | 33 | 1065 | 13 | 47 | 273 | 893 / 33 |
| 1 | 30 | 0.3080 | 0.0272 | 0.088 | False | 876 | 18 | 1983 | 3 | 49 | 319 | 918 / 18 |
| 1 | 40 | 0.4372 | 0.0411 | 0.094 | False | 509 | 7 | 1555 | 24 | 45 | 268 | 524 / 7 |
| 2 | 20 | 0.1890 | 0.0038 | 0.020 | False | 882 | 34 | 1407 | 0 | 59 | 274 | 908 / 34 |
| 2 | 30 | 0.2688 | 0.0092 | 0.034 | False | 826 | 14 | 996 | 2 | 64 | 277 | 867 / 14 |
| 2 | 40 | 0.5154 | 0.0014 | 0.003 | False | 488 | 4 | 2154 | 0 | 31 | 219 | 510 / 4 |
| 3 | 20 | 0.1460 | 0.0023 | 0.016 | False | 862 | 31 | 254 | 4 | 30 | 283 | 881 / 31 |
| 3 | 30 | 0.2290 | 0.0061 | 0.027 | False | 726 | 9 | 2540 | 29 | 44 | 332 | 765 / 10 |
| 3 | 40 | 0.4203 | 0.0023 | 0.006 | False | 482 | 5 | 3096 | 24 | 46 | 302 | 508 / 5 |

States with ratio >= 1.05: **0 of 12**; states with arm > control: 0. SeaStar share of questions (pooled): control 0.0344, cr3 0.2269, ratio 6.597 (needs >= 0.80): **pass**.


CR3 sends 22.7 % of its questions to SeaStar (6.6 × the control's share), where the two models disagree most, but almost every disagreeing pair is a different identity: 3–36 "same" answers per state against 508–920 for the control. The reviewer-risk baseline does not compete.

## Deviations

1. **Operational definitions** were fixed in addendum 1 after G0 and before any CR0/CR1/CR2/CR3 number. Its first version abbreviated the prereg hash wrongly (`…c2069`); I corrected it and re-hashed before any result existed (the `.sha256` file holds the corrected hash; commit history shows both).
2. **Size-class bug, found and fixed before the real run:** the first smoke run of `cr0.py` on s0 ep20 added two numpy booleans (acting as OR), so the "1–1" class was always empty. Fixed (`int(...)`), and all 12 states were then run; no number of the smoke run is used.
3. **Training sanity run.** Before the CR1 launch I ran the learned-view trainer once on s0 ep20 (an 80/20 split of its ML/CL pairs, λ = 1e-4 and 1e-2) to check that it learns (held-out AUC 0.973 and 0.950 against 0.908 for the raw bank cosine). Nothing about recall had been computed for any candidate set by then; no hyper-parameter was changed afterwards.
4. **Imports.** `infra` is imported from this worktree; the K harness `klib.py` (unchanged) still reads `e2lib` from the K worktree path (same commit).
5. **Cost** overran the 24 CPU-h cap (below).
6. **G0** is K-R's G1 re-run (strict criterion, 1e-12) as written in the prereg ("re-run it here as the gate").
7. (a)/(b)/(c) use a nested-forest count per identity (so that the three parts add to N exactly) rather than a per-fragment "has a candidate partner" test; the fragment-level numbers are reported next to it (k-sweep table) for comparison with E0.1.

## Not measured, and why

- **Any live effect.** Everything is offline on 12 frozen states; the retrained encoder, later rounds, the scorer's later refits on a different question set and mAP are not simulated. CR2 in particular needs a pre-registered end-to-end arm before its verdict means anything for the benchmark.
- **Why (b) is so large.** (b) mixes pairs ranked below the cut with pairs skipped as implied during the round; they are not separated. The K and CR2 results suggest the order, but CR0 does not test it.
- **Why the learned view retrieves worse than its inputs.** Not diagnosed. Candidates (untested): the ML/CL pairs are ConSam-selected hard pairs, not neighbourhood queries; the projection to 128-d discards the fine structure a neighbour search uses; image-level overfitting. I did not try other losses, depths, dimensions, step counts or pair-disjoint folds; "KILLED" is for the specified linear 128-d view with the fixed training recipe.
- **Fold leakage in the AUC** (pair-level folds), above; not re-done with image-disjoint folds.
- **CR1 K1 simulation** (conditional on ALIVE; not run).
- **Held-out AUC of the learned view on the merge questions' own pairs** (the pairs asked this round are not in the training lists by construction; scoring them would be a separate test).
- **Duplicate-file pairs:** images in byte-identical groups (596) are removed from every count; candidate pairs and questions that touch them are left in the order (as in K-R).

## Cost

- **CPU time metered (user + system seconds of the processes, `os.times`): 43.8 CPU-h** (G0 0.13, CR0 0.10, CR1 43.51, CR2/CR3 0.09), against the 24 CPU-h cap: **overrun 1.8 ×**. Plus under 1 CPU-h of unmetered smoke and sanity runs (one CR0 state, one CR2/CR3 state, the training check).
- Wall clock: CR1 ran 12 jobs in parallel, 16 torch threads each, 29–31 min each (6.0 process-wall-hours); everything else about 2 min wall per stage.
- I never wrote a projection before the launch (my mental estimate was 6–12 CPU-h from FLOPs: 21 fits × 150 steps per state). The measured value is 3.6–7 × higher; the node's load average was about 600 on 224 cores during the run and torch's OpenMP threads busy-wait, which I believe (not measured) inflated the user time. I did not stop the run, as the prereg says.
- No GPU.

## Hash verification (done before writing this report)

```
cd7bfe8ece6fc93209511f66f431091e6cd168c895e2a275bc2186f690f2c069  reports/phaseCR_prereg.md
ab7a440ce0a2f014b03c61d50bcd86b3ec3753bec63048558ad48c0fc22e0b9f  reports/phaseCR_prereg_addendum1.md
```
Both match their `.sha256` files (`sha256sum -c`: OK).

## Reproduce

```
cd /storage/dd25007/AAS-ideas-cr
sha256sum -c reports/phaseCR_prereg.sha256 reports/phaseCR_prereg_addendum1.sha256
tools/partner_cr/run_states.sh tools/partner_cr/g0.py g0          # G0, 12 states in parallel (CPU)
tools/partner_cr/run_states.sh tools/partner_cr/cr0.py cr0        # CR0 + k-sweep
THREADS=16 tools/partner_cr/run_states.sh tools/partner_cr/cr1.py cr1   # CR1 (about 30 min wall, 43.5 CPU-h)
tools/partner_cr/run_states.sh tools/partner_cr/cr23.py cr23      # CR2, CR3 (and control, K1-SW)
/storage/dd25007/conda_envs/hitl/bin/python tools/partner_cr/aggregate.py   # cr_result.json, report_tables.md
```
(`run_states.sh` sets `CUDA_VISIBLE_DEVICES=` and `PYTHONHASHSEED=0`; interpreter `/storage/dd25007/conda_envs/hitl/bin/python`.)
