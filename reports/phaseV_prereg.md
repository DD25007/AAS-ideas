# Phase V1 — pre-registration (written before any result of this phase)

Branch `v-validate` (from `cre-macro-order` 44e3a03), worktree `/storage/dd25007/AAS-ideas-v`, outputs `/bhallukah/dd25007/phaseV/`.
Context read before writing: `reports/phaseLF0_local.md` (branch `lf0-local-views`), `reports/phaseK_cluster_math.md`, `reports/phaseCR_candidate_recall.md`, `reports/phaseCRE_result.md`.
This phase is **V1: (A) frozen non-foundation second views, offline; (B-prep) LF0 end-to-end gates + projection. STOP before the B launch.** Part B itself is not run in this phase.

## 1. The task rules, verbatim from the owner

- New branch v-validate from cre-macro-order HEAD; worktree /storage/dd25007/AAS-ideas-v; outputs /bhallukah/dd25007/phaseV/.
- export TMPDIR, TORCH_HOME, the HF cache and the ALIKED/LightGlue caches under /bhallukah/dd25007/phaseV/cache. Nothing heavy on /dev/md0.
- GPU rule: no shared lock dir; launch only if the card's free memory ≥ the job's measured peak + 2 GiB; at most one job per card from this repo; never stop for an overrun, report it.
- Step 0: write reports/phaseV_prereg.md (the rules below, verbatim, plus the MDE from step B0) and its sha256 before any result.
- "M_FU" = the frozen UNFIXED M_FU (e1-method @ d7cfff7, launch sampler-fixed @ b3eeccf, 4-seed macro 59.33). Merge rounds are at epochs 10/20/30/40 (R1–R4); R1 is the DINOv2 warm-up.

### Part A (offline; about 0.5 GPU-h extraction, then CPU). Can a lighter, non-DINOv2 view replace DINOv2-L?
- A0 (facts first): state from code whether DINOv2-L is loaded at any point during M_FU training or only read from cached features. Measure the DINOv2-L extraction: peak GPU memory (torch.cuda.max_memory_allocated + nvidia-smi), wall time, and cache size on disk.
- Swap the view in for DINOv2 everywhere it is used: the candidate list (top 20), scorer features 2 and 4, AND the warm-up order.
  - (a) a frozen copy of OUR OWN backbone's initialization weights (read the exact torchvision weights enum used to initialize the re-ID ResNet-50 from code and state it); no new model;
  - (a2) torchvision resnet50 IMAGENET1K_V2, only if it differs from (a);
  - (b) torchreid osnet_x1_0_imagenet (verify the download and its sha256; not the MSMT17 weights);
  - (c) no second view (memory bank only) = lower control;
  - DINOv2-L CLS = upper control.
- Extract features once per view for the 20,565 pool images. Record each view's peak GPU memory, time and parameter count.
- Simulate on the 12 K-R dumps with the K harness: same budget (1,250 per round), same refit schedule, union-find, GT answers. State that the epoch-20/30/40 dumps carry DINOv2-chosen history, so the test is biased toward DINOv2. If an epoch-10 (pre-R1) dump exists, also simulate R1 from it and report it separately.
- Metric: merges recovered and macro pair recovery per state.
- Rule: a view is VIABLE iff (merges − (c)) ≥ 0.90 × (DINOv2 − (c)), pooled over the 12 states, AND ≥ (c) on ≥ 10/12 states.
  - Among VIABLE views, nominate the one with the lowest peak memory.
  - VIABLE only nominates the view for an end-to-end test; offline never promotes.
- Report: per-dataset numbers, the SeaStar share, and a table of view | params | peak GiB | extraction time | merges | verdict.

### Part B-prep (no long training). LF0 end-to-end: gates and projection only
- Arm M_LF = M_FU + an 8th scorer feature log1p(RANSAC inliers) between the two group medoids, exactly as in LF0 (idea-1 ALIKED + LightGlue + RANSAC; duplicate-file pairs as in LF0).
  - Matches are needed for (i) every candidate unit pair at R2–R4 and (ii) every pair already answered, R1 included, because each refit trains on all answers. Cache by image pair across rounds.
- B0: verify that resume_epoch10.pth exists for seeds 0–3 (path, size, sha256), and state from code whether it is saved before or after the R1 questions. Verify in code that R1 ordering ignores the scorer (so the feature can't act at R1). From the existing M_FU per-seed macro, report the per-seed SD and the minimum detectable Δ at 80% power for the exact two-sided permutation test, 4+4 (minimum p = 0.0286). Put the MDE in the prereg.
- G-off: flag off, from resume_epoch10 to epoch 20, bit-identical to the original M_FU (questions, answers, NP3 labels, resume_epoch20 tensors). Record the GPU model.
  - If it fails only through floating-point nondeterminism, say so and plan to rerun an M_FU control arm with the same code on the same card types (the cost goes into the projection).
- G-on: the epoch-20 question list with the flag on equals an offline replay of the same feature on the K-R s0 ep20 dump (P within 1e-12).
- Projection table: matching pairs per round × measured pairs/s, plus training time from epoch 10 to 50 from the E1 logs, plus the control rerun if G-off failed. Per seed and total.

### Pre-registered rule for the later B launch (written now; B is not run in this phase)
- The predicted Δ is about +0.04 (LF0 offline +0.93 recovery points × 0.047 mAP/point).
- Test: exact two-sided permutation on per-seed macro, 4+4. Also report the paired per-seed Δ (each pair shares a resume checkpoint).
- NO FALSE KILL DETECTED iff M_LF − M_FU < +0.5. If MDE > 0.5, the verdict must say "underpowered: cannot exclude effects up to MDE".
- FALSE KILL iff Δ ≥ +0.5 and p < 0.05. Otherwise INCONCLUSIVE.
- ADOPT LF0 into the scorer iff Δ ≥ +0.5, p < 0.05 and pairs ≤ the C0 cap.

### Report (reports/phaseV1.md; then commit and STOP, do not launch Part B)
- B0 facts; gates; Part A verdicts and tables; projection table; MDE; deviations; "Not measured, and why"; reproduce commands.
- Numbers in /bhallukah/dd25007/phaseV/v1_result.json. Verify the prereg hash before writing.

## 2. The MDE from step B0 (computed before any result of this phase; `tools/partner_v/mde.py`, `/bhallukah/dd25007/phaseV/mde.json`)

Per-seed M_FU macro mAP (E1, `phaseCRE/cre_result.json`): 59.412, 58.968, 59.304, 59.632 → mean 59.329, **per-seed SD 0.277 pp (ddof = 1)**.
Test: exact two-sided permutation on 4 + 4, 70 splits, minimum p = 2/70 = 0.0286; with n = 4 + 4 it rejects at p < 0.05 only when the observed split is the single most extreme of the 70 (rank 1 of 35 up to sign). Power by Monte Carlo (40,000 draws per Δ, seed 0, grid 0.01 pp), both arms normal with the M_FU SD:

| true Δ (pp) | 0.04 (predicted) | 0.25 | 0.50 | 0.80 | 1.00 |
|---|---|---|---|---|---|
| power | 0.029 (= the 2/70 level) | 0.12 | 0.41 | 0.80 | 0.94 |

**MDE at 80 % power = 0.80 pp (2.9 SD of the per-seed macro), larger than the 0.5 pp bar. So the later B verdict, when it is not FALSE KILL, must say "underpowered: cannot exclude effects up to 0.80 pp".** The predicted Δ (+0.04) has power 0.029, i.e. no more than the false-positive rate. For reference only: M_CR2's seeds had SD 0.69 pp (CR-E); with that SD the MDE is above 2 pp. The paired per-seed Δ is descriptive only: an exact sign-flip test over four pairs has minimum two-sided p = 2/16 = 0.125 and can never reach 0.05.

## 3. Operational details fixed before any result (my reading of the rules above)

These are not new rules; they pin down choices the text leaves open. Any later departure is listed under "Deviations" in the report.

A. Views and extraction (identical image list = the training pool order `[f for f,_,_ in sorted(dataset.train)]`, 20,565 images, verified against `tools/fragment_sim/data/pool.npz` and the DINOv2 cache's path sha256).
 - DINOv2-L: the existing definition of `tools/partner_d3/dino_cache.py` (facebook/dinov2-large, Resize 224×224 bilinear, ImageNet norm, pooler_output, L2-normalised). Re-extracted here (HF cache copied to `phaseV/cache/hf`) to measure memory and time; the re-extracted array is compared with the D3 cache (sha256 `5775d02b…`) and the D3 cache is the one used in the simulation if they differ at float level (reported).
 - (a) the repo's `spcl.models.resnet50(pretrained=True, num_features=0, norm=True)` built with torchvision `weights="IMAGENET1K_V1"` (read from `spcl/models/resnet.py:40`), in eval mode: layer4 stride 1, global average pooling, `feat_bn` at its initialisation (identity statistics), L2-normalised 2048-d feature; input = the re-ID test transform (Resize (256, 128) bicubic, ImageNet norm). No fine-tuned weights.
 - (a2) the same network with `weights="IMAGENET1K_V2"` (only run because V2 ≠ V1: the two checkpoint files are different, `resnet50-11ad3fa6.pth` vs `resnet50-0676ba61.pth`).
 - (b) torchreid's `osnet_x1_0` architecture (copy of torchreid's `osnet.py` in `/storage/dd25007/cache/osnet`) with `osnet_x1_0_imagenet.pth` (the ImageNet weights, official URL id `1LaG1EJpHrxdAxKnSCJ_i0u-nbxSAeiFY`); the sha256 of the file and of a fresh download from the official URL are compared (done: identical, `fe2d63f9…`); eval mode, 512-d pooled feature, L2-normalised; input Resize (256, 128) bilinear, ImageNet norm. Not the MSMT17 weights.
 - Peak GPU memory = `torch.cuda.max_memory_allocated` of the extraction job and the nvidia-smi reading of the job's process (sampled), batch size 64 for every view; time = wall-clock of the whole extraction (data loading included, 6 workers) and, separately, GPU-only forward time on one cached batch; parameter count = parameters of the module that is run. Cache size = bytes of the float32 `.npy`.
B. Simulation (CPU), for each of the 12 K-R states (seed 0–3 × epoch 20/30/40) and each arm in {DINOv2, (a), (a2), (b), (c)}:
 - the K harness unchanged except for the view (my copy `tools/partner_v/vsim.py` of `tools/partner_cr/sim.py` arm `control`, with the history injectable): round-start labels, float32 bank, rerank matrix, ML/CL, GT answers, 1,250 questions, refit at the round start and every 250 answers, closure by union-find, single-threaded BLAS.
 - view swap: (i) candidate list = memory-bank top-20 ∪ view top-20 (same-dataset units, by unit-centroid cosine of the view); (ii) scorer feature 2 = view centroid cosine, feature 4 = log of the view rank; (iii) the history rows (answers of earlier rounds) get features 2 and 4 recomputed with the view at the unit state of the round they were asked in (labels from the E1 state directories; features 1, 3, 5, 6, 7 are unchanged); (iv) warm-up order (R_DINO analogue) = memory-bank-20 candidates ordered by the view's cosine, then the rest in centroid order — used by the R1 simulation only, since at epochs 20–40 the scorer is in charge. (c): candidates = memory-bank top-20 only, scorer without features 2 and 4 (5 features, history columns dropped), warm-up = centroid order of the memory bank (`centroid20`).
 - the DINOv2 arm goes through the same code path; **check: it must reproduce the K-R control questions (pairs, answers) on every state**, otherwise the arms are not comparable and this is reported.
 - metrics via `klib.arm_summary` (duplicate-file images removed as in K-R): merges recovered = needed merges of the round-start partition minus those after the closure; macro pair recovery as in K. "merges" in the rule = merges recovered, summed over the 12 states (pooled); "≥ (c) on ≥ 10/12 states" = merges recovered of the view ≥ that of (c) on that state. If DINOv2 − (c) ≤ 0 the 0.90 criterion cannot be met and no view is VIABLE (reported as such).
 - R1: the epoch-10 state exists only as the E1 state directory (`labels_pre_merge.npy`, float16 `memory_bank_f16.npy`; no float32 dump). R1 is simulated from it (4 seeds × 5 arms, static warm-up order, no history, no scorer) and reported separately; the DINOv2 arm is compared with the logged R1 questions to show how far the float16 bank departs from the run. The R1 result is not part of the VIABLE rule.
 - bias statement (to be repeated in the report): the epoch-20/30/40 dumps carry the history of DINOv2-chosen questions and the DINOv2-trained scorer's data, so the test favours DINOv2.
 - SeaStar share = SeaStarReID2023's share of the merges recovered (pooled over the states) and of the questions asked, per arm (descriptive, no rule).
C. Part B-prep.
 - Feature = `log1p(n_inliers)` of the **medoid image pair** of the two units (the same medoid used for the question), image pair in canonical order (smaller pool index first), `n_inliers` from the LF0 matcher unchanged (ALIKED cached keypoints `aliked_native.h5`, stock `LightGlue(features="aliked")`, `cv2.findFundamentalMat` FM_RANSAC with the LF0 parameters, `cv2.setRNGSeed(0)`), duplicate-file pairs not treated specially. It is the 8th column of the scorer feature matrix and of the history rows; code is behind a new flag (default off), a no-op unless given.
 - G-off: segment from the M_FU `resume_epoch10.pth` of seed 0 to the end of epoch 20, flag off, `--dump-merge-state` on, checked with the CR-E checker (questions, answers, all fields, pre/post-NP3 labels, bank, and every leaf of `resume_epoch20.pth`) against the original M_FU run. Card type recorded.
 - G-on: the same segment with the flag on, matches pre-computed into the cache by the same matcher module the flag uses; the 1,250 questions of the segment must equal an independent offline replay of the question loop on the K-R s0 ep20 dump with the 8th column read from the same cache (same pairs and order, answers equal, |P − P_replay| ≤ 1e-12). Also checked: the matcher module reproduces the stored LF0 `n_inliers` on a sample of pairs that LF0 scored (count identical or the difference is reported).
 - Projection: pairs to match = unique medoid image pairs of the candidate unit pairs of each round, from the K-R dumps (M_FU's states; the R3/R4 candidate sets of an M_LF run differ because its R2 answers differ, so these are proxies), minus pairs already matched in an earlier round of the same seed, plus the R1 answered pairs (not in R1's candidates; R1 has no candidate list in the dumps, so its answered pairs come from the E1 question logs). Time per round = pairs ÷ measured pairs/s (measured in this phase on the card the matcher ran on); training time from epoch 10 to 50 from the E1 `log.txt` timestamps.
