# Phase UB preregistration (written 2026-11-21, before any run and before any result)

Branch `ub-bases` (from `r-recipe` 8a408f5), dev tree `/storage/dd25007/AAS-ideas-ub`. This file = (A) the owner's prompt, verbatim; (B) the per-base configuration table (Step 2) and the design decisions taken while reading the six official repositories (Step 1, no GPU, no result). Changes only as hashed addenda written before the affected result.

## A. The prompt (verbatim, file `phaseUB_prompt_2026-11-20.md`, prompt v2 of 21 Nov 2026)

````markdown
# Phase UB (AAS-ideas repo): do AAS's questions help on other unsupervised bases? Six USL bases (incl. 3C) on WildlifeReID-10k, then AAS and Q30 on the strongest two. Train-seeds 0-3 for every arm. One report, commit, STOP.

(Prompt v2, 21 Nov 2026: modular folder layout; seeds 0-3 everywhere; label-free cluster-count rule.)

You are working on the owner's AAS follow-up project on the airawat server. Work one step at a time, in the order below. Do not skip a gate. When a gate fails, STOP and report; never loosen a check to make it pass (changes only as hashed addenda, written before the affected result).

## Why this phase exists (context, do not act on it)
- AAS (Sani et al., AAAI-26) is built on SpCL. Its own Table 1 (mean mAP over the 13 datasets, official code of each method, ResNet-50, input size not stated) ranks SpCL **last** among the USL bases: PPLR 51.23, PurificationReID 51.15, ICE 48.70, RTMem 48.00, ClusterContrast 45.92, SpCL 44.95; SpCL + AAS 56.14. AAS says other USL bases "could similarly be integrated" but never tests that.
- The owner wants to know: (1) how each base does on WR10k in our exact protocol, including 3C (2024/2025, the newest); (2) whether AAS's questions still add mAP on a stronger base; (3) whether our merge questions (Q30) still add on top. This decides whether to keep the SpCL + AAS pipeline or redesign it.
- Facts from earlier phases: our SpCL USL (256x128) = 43.93; C0 (SpCL + AAS) 56.19 (256x128) / C0-SQ 60.41 (sq224); Q30 60.29 / Q30-SQ 66.08; SKY-SQ (full labels, SpCL, sq224) 69.28. The training loss is SpCL's hybrid memory (see `reports/hybrid_memory_loss_readout.md`).

## Seeds (owner rule)
**Every arm runs train-seeds 0, 1, 2, 3** (split-seed 0), including every base alone, both input recipes, and the ceilings. No single-seed arm enters any table except the gate and smoke runs. Reported numbers are means over seeds 0-3.

## Read first
- `reports/phaseR.md` (sq224 flag, run_job.sh wrapper, scheduler, embed.py, the 24 h kill, GPU accounting, Q30 and C0-SQ command lines), `reports/phaseQ.md`, `reports/phaseW.md` (Q30 rule), `reports/phaseMS0.md` (GPU addendum 6), `reports/hybrid_memory_loss_readout.md`.
- Locate in our repo, and quote file:line for each: the WR10k split code (split-seed 0, pool 20,565 / query 7,626 / gallery 8,630), the camera id our loader assigns to each image, the evaluation function (macro mAP over 13 datasets, closed queries, eval transform), the ConSam sampler + FINCH + uncertain regions, NP3 (`constrained_clustering`), the merge-question module (Q30 path), the full-supervision path.

## Folder layout (owner rule: modular, each kind of code in its own folder)
New branch `ub-bases` from `r-recipe` HEAD (quote the commit). Dev tree `/storage/dd25007/AAS-ideas-ub`, frozen run tree `/storage/dd25007/AAS-ideas-ub-run`. Inside the tree:

```
baselines/                      # the six official USL methods, one folder each
  README.md                     # table: name, paper, URL, pinned commit, licence, what was patched
  <name>/                       # clustercontrast, ice, pplr, purification, rtmem, threec
    upstream/                   # vendored official code at the pinned commit, unmodified
    UPSTREAM.txt                # URL, commit hash, licence, date fetched
    patches/                    # our changes to upstream, one .patch per purpose (compat, resume, hook call site), applied by a script
    apply_patches.sh
    adapter/                    # wr10k dataset class (calls our split code), sq224 transform, resume, eval model loader
    configs/                    # one file per recipe x mode (256x128 / sq224; off / aas / q30 / gt)
al_hook/                        # thin wrappers that call our repo's existing AAS / NP3 / Q30 / full-supervision code; no copies
  __init__.py  aas.py  q30.py  gt.py  off.py  README.md
tools/partner_ub/               # scheduler, run wrapper, eval_external.py, collect.py, labelq.py, build_report.py, monitor.py
reports/phaseUB*.md             # prereg, addenda, report, tables
```
- Do not edit anything outside `baselines/`, `al_hook/`, `tools/partner_ub/` and `reports/phaseUB*` except to import from our repo. Upstream code under `upstream/` stays byte-identical to the pinned commit; every change lives in `patches/`.
- Outputs, one folder per run: `/bhallukah/dd25007/phaseUB/<part>/<base>/<recipe>/<mode>/s<seed>/` holding `cmd.txt`, logs, `vram.csv`, `labels/`, `questions/`, `resume/`, the final checkpoint, `feats/`. Backups to `/storage/dd25007/phaseUB_ckpt/` with the same sub-paths.
- Official repos to vendor (fetch with git, record the commit; if a fetch fails, STOP and report which):
  - ClusterContrast: https://github.com/alibaba/cluster-contrast-reid
  - ICE: https://github.com/chenhao2345/ICE
  - PPLR: https://github.com/yoonkicho/PPLR
  - PurificationReID: https://github.com/tengxiao14/Purification_ReID
  - RTMem: https://github.com/PRIS-CV/RTMem
  - 3C: https://github.com/stone5265/3C-reid
- `source /bhallukah/dd25007/phaseV/env.sh`. Use the existing conda env first; patch only what is needed to run. If a base truly needs another env, create it under `/bhallukah/dd25007/envs/` and say why. Do not touch other phases' trees, outputs, claims or processes.
- Step 0: write `reports/phaseUB_prereg.md` (this whole prompt verbatim, plus the per-base configuration table from Step 2) and its sha256 before any result.

## Step 1: read each base (no GPU)
For each of the 6 repos, write a short section in the report: its loss and memory (instance or cluster memory, update rule), clustering (algorithm, eps / k, re-ranking), what it does with un-clustered images (dropped from training or kept), extra parts (part features, teacher, camera terms), default schedule (epochs, iterations, lr, batch, input size), seed handling, whether it has resume, and its test-time feature (which layer). Quote file:line.
- **Information it uses that our setting does not give: camera ids, the true number of identities, any label.**
  - Camera ids: WR10k has none. Use exactly the camera id our loader assigns (quote it) and say what each camera-aware part degenerates to.
  - **Number of identities (K).** The true K (1,488 in the pool) is label information: AAS, our methods and the other bases never get it, so giving it to one base would hand it part of the answer key. If a base needs K (e.g. a partition clusterer such as 3C's HDC, if it takes K), run it with a **label-free K** for every arm that enters a reading: the base's own K estimator if it has one; otherwise the number of non-singleton DBSCAN clusters (eps 0.6, min_samples 4, Jaccard re-ranked distances, as our repo) on the same features at the start of that epoch. Additionally run **one descriptive oracle-K arm** (true K = 1,488, seeds 0-3, sq224, hook `off`), labelled "oracle-K, uses label information", which enters no reading and no selection. A base is NOT RUNNABLE only if it cannot run even with a label-free K; then explain why.
- 3C: report how HDC chooses the number of clusters and what CIE does with our camera ids.
- PurificationReID trains an offline teacher and then a student; one "run" = teacher + student with the same seed.

## Step 2: adapters and the hook (default off everywhere)
- **Data adapter** (`baselines/<name>/adapter/`): a `wr10k` dataset class that imports our repo's split code (no copy) and returns the same pool / query / gallery lists. Training uses the pool only (level L0).
- **Input recipes:** `256x128` (each base's person default: train 256x128, test 224x224 = AAS's setting) and `sq224` (train and cluster at 224x224 with the evaluation's resize, exactly as Phase R's `--train-input sq224`). Everything else stays the base's default.
- **Evaluation** (`tools/partner_ub/eval_external.py`): loads a base's final checkpoint into the base's own model class, extracts the base's own test-time feature for query and gallery with our evaluation transform, and calls our repo's evaluation function. Saves features (q, g, pool) as embed.py does.
- **Resume** (a patch per base): default-off save/resume of the full training state at every epoch (model, optimiser, scheduler, memory, labels, RNG states, epoch, accumulated constraints), so the 24 h kill (exit 143) is survivable with Phase R's wrapper.
- **AL hook** (`al_hook/`): one call at the point where the base turns clustering output into pseudo-labels, before training on them (the call site is the only change in the `hook` patch). It receives the features the base clusters on and the base's labels, and returns new labels. Modes:
  - `off`: returns the labels unchanged (must be a no-op);
  - `aas`: AAS exactly as in our C0 path: FINCH on the same features as the second view, uncertain regions against the base's own clustering, ConSam pairs with our budget rule, answers from the answer key, NP3 with all accumulated constraints at every epoch;
  - `q30`: our Q30 exactly as in Phase W/R (with the DINOv2-L view from the cached pool features), on top of `aas`; Q = round_half_up(0.30 x N_s^B), N_s^B = pairs that base's `aas` run asked for the same seed, cut from its cycle-0 pairs, total capped at N_s^B; the "memory-bank" view = the features the base clusters on;
  - `gt`: returns ground-truth pool labels (full-supervision ceiling for that base).
- **AL schedule on another base:** keep the base's own epoch count and lr schedule; question cycles at epochs round(k x E / 5), k = 0..4 (E = the base's epochs); merge rounds at cycles 1-4. If a base drops un-clustered images from training, keep that behaviour (report how many images are trained on per epoch).
- **PurificationReID:** questions are asked only during the teacher training (same cycles and budget); all accumulated constraints are applied by NP3 at every clustering of the student training; no new questions in the student stage.
- **3C:** its HDC clustering is the "first view"; FINCH stays the second view.

## Gates (STOP on failure)
- **G-layout:** `upstream/` of every base is byte-identical to its pinned commit (`git diff` empty or sha256 of the tree listed); `apply_patches.sh` applies cleanly on a fresh copy.
- **G-data:** every adapter's pool / query / gallery lists equal ours (sha256 of the sorted relative paths; counts 20,565 / 7,626 / 8,630).
- **G-eval:** `eval_external.py` on Phase R's C0-SQ seed 0 checkpoint_50 (`/storage/dd25007/phaseR_ckpt/`) with our SpCL model class reproduces its macro 60.723 to <= 0.01 pp.
- **G-hook-off:** for each base, a 1-epoch run with the hook in mode `off` equals the run without the hook (losses of the first 50 iterations bit-equal; if the base is not deterministic, report the largest difference and show the same spread between two unhooked runs).
- **G-hook-port:** on a saved state of our own repo (C0-SQ seed 0, epoch-0 features and labels, from the run tree or a fresh run to the end of epoch 0), the hook's `aas` mode returns the same cycle-0 pair list (order and answers) and the same post-NP3 labels as our repo; the `q30` mode returns the same round-1 merge-question list as our repo from a pre-round-1 state (fresh run to round 1 if none is saved).
- **G-K:** for any base that needs K, the label-free estimator never reads ground-truth labels (show the code path) and its K per epoch is logged.
- **G-smoke:** per base and recipe, a 2-epoch run in mode `off`, then a 2-epoch run in mode `aas` with the cycle moved to epochs 0 and 1 (smoke only); record VRAM peak (nvidia-smi, process tree, 5 s), clusters / un-clustered at epoch 0, pairs asked, and a resume test (kill after epoch 1, resume, finish epoch 2).

## Part 1: every base alone (USL), seeds 0-3, both recipes
- Runs (hook `off`, seeds 0-3): ClusterContrast, ICE, PPLR, PurificationReID, RTMem, 3C at `sq224` and at `256x128`; SpCL USL at `sq224` in our own repo (our USL path, Phase R's C0-SQ command without questions). That is 6 x 2 x 4 + 4 = 52 runs (PurificationReID = teacher + student), plus the oracle-K arm if a base needs K.
- **Order:** all `sq224` runs first (they decide the selection), then the `256x128` runs, which may overlap Part 2.
- When all `sq224` runs are done, write an INTERIM section at the top of `reports/phaseUB.md` and commit: each base's mean macro and micro mAP (sd), per-dataset table, turtles vs other nine, runtime, VRAM; each base vs SpCL USL sq224 with the test below.
- **Selection rule (mechanical):** among runnable bases, take the **two with the highest mean USL macro at `sq224`** (seeds 0-3). Also report, for every base, BASE-VS-SPCL: B-USL - SpCL-USL-SQ: BETTER if >= +0.80 with p = 0.0286; WORSE if <= -0.80 with p = 0.0286; else NO DIFFERENCE DETECTED.
- When the `256x128` runs are done, add each base's mean next to AAS's Table 1 value; flag any base more than 5 pp from it.
- **STOP before Part 2 if:** a selected base is flagged NOT RUNNABLE, or any selected base's run had a crash that was not resumed cleanly. If a selected base later turns out more than 5 pp below its AAS Table 1 value at `256x128`, say so in the report (likely a broken port) but do not stop runs already launched.

## Part 2: AAS and Q30 on the two selected bases (sq224, seeds 0-3)
Per selected base B (B-USL seeds 0-3 come from Part 1):
1. B-AAS: hook `aas`, seeds 0-3.
2. B-Q30: hook `q30`, seeds 0-3; launch seed s after B-AAS seed s (needs N_s^B).
3. B-SKY: hook `gt`, seeds 0-3 (ceiling of that base).
That is 2 x 3 x 4 = 24 runs. Comparators already measured (Phase R, seeds 0-3, do not rerun): C0-SQ (SpCL + AAS) 60.41, Q30-SQ 66.08, SKY-SQ 69.28; SpCL-USL-SQ seeds 0-3 come from Part 1.

## Readings (apply mechanically; macro mAP x100, final epoch, all closed queries (also R1 removed); exact two-sided permutation test, 4 + 4, minimum p 0.0286; MDE about 0.8)
- **BASE-VS-SPCL** (every base, Part 1): as defined in the selection rule.
- **AAS-HELPS-B:** B-AAS - B-USL >= +0.80 with p = 0.0286. Else NO HELP DETECTED.
- **AAS-HELPS-SPCL (reference):** C0-SQ - SpCL-USL-SQ, same rule.
- **BASE-UNDER-AL:** B-AAS vs C0-SQ: BETTER if >= +0.80 with p = 0.0286; WORSE if <= -0.80 with p = 0.0286; else NO DIFFERENCE DETECTED.
- **BASE-UNDER-Q30:** B-Q30 vs Q30-SQ, same three-way rule.
- **Q30-ON-B:** B-Q30 - B-AAS >= +0.80 with p = 0.0286 and pairs <= N_s^B on every seed.
- **Descriptive:** gap closed (method - B-USL) / (B-SKY - B-USL) for AAS and Q30 on each base and on SpCL (SKY-SQ); per-dataset gains; pairs asked by AAS on each base vs on SpCL; label quality per epoch (T and P as in Phase R) for every arm.

## GPU rule (owner; restate and obey exactly)
At most 3 jobs per card across the whole AAS-ideas family (every phase and repo counts). Launch only if, read from nvidia-smi immediately before **every** launch (including serial jobs inside one script and post-training extraction steps), free memory minus the job's peak >= 2 GiB. Peak = the job's own smoke peak; for runs of our repo use 31,016 MiB (Phase R deviation 10: the oom-guard ballast). After a launch, wait 1,500 s before considering that card again. Claims file; no shared lock dir; never pkill / killall; stop only your own PIDs (selected by your run tree's working directory); never stop a run for an overrun. Every launched run must finish (wrapper retries from the newest resume file, including after the 24 h kill). When an attempt aborts, make sure its worker processes are reaped (Phase R deviation 12: use a process group per attempt).

## Cost
After the smokes, state one GPU-hour estimate (single figure with a range), no cap, no cost table. (Owner's rough expectation: about 76 runs plus gates, i.e. well over 1,000 GPU-h; wall time of weeks on shared cards.)

## Save in every run
Pseudo-labels of every epoch incl. the last, every question list with answers, resume files at the four question cycles, the final checkpoint, final-model features (q, g, pool) via `eval_external.py`. Backups to `/storage/dd25007/phaseUB_ckpt/` as in Phase R (no resume files; `df` first, skip if < 50 GB free; report bytes).

## Report (one file: `reports/phaseUB.md`; long tables in `reports/phaseUB_tables.md`; numbers in `/bhallukah/dd25007/phaseUB/ub_result.json`; then commit and STOP)
- Prereg hash check (re-run `sha256sum -c` from the right directory, every addendum); gates; one verdict line per reading.
- The folder layout as built (tree, depth 3) and `baselines/README.md`.
- Step 1 per-base read-out (short), including what each camera-aware part did with our camera ids, the K rule for any base that needs K (estimator, K per epoch, oracle-K result marked descriptive), and anything NOT RUNNABLE.
- Part 1 table (both recipes, mean and sd over seeds 0-3) next to AAS's Table 1; BASE-VS-SPCL tests; the selection and why.
- Part 2: per run (macro, micro, pairs used, cap, merge questions, attempts, compute and wall hours, card, VRAM peak); tests table; per-dataset table (mean of 4) for every arm with C0-SQ, Q30-SQ, SKY-SQ beside; questions per round for every Q30 arm; label quality per epoch.
- Patches to each official repo (diff stat + the important hunks); estimate vs actual GPU-hours; retries; deviations; "Not measured, and why"; reproduce commands. Launch nothing beyond this prompt.
````

## B. Per-base configuration table (Step 2), read from the vendored official code at the pinned commits

"Default" = the base's own README command for a person dataset (Market-1501), single GPU (`CUDA_VISIBLE_DEVICES` = one card; the scripts wrap `nn.DataParallel`, which is a no-op on one card), with only input size and the dataset changed. The in-training evaluation of each script (test-set mAP every N epochs, "best" checkpoint chosen on test mAP) is switched off (compat patch): the reading is the **final-epoch** model evaluated by `tools/partner_ub/eval_external.py`.

| base | official script (pinned commit) | E | iters x batch (inst.) | lr schedule | clustering | un-clustered | memory / loss | K needed | test feature | seed |
|---|---|---|---|---|---|---|---|---|---|---|
| SpCL USL (our repo) | `train_al.py`, no `-s` | 50 | 400 x 64 (16) | Adam 3.5e-4, x0.1 every 20 | DBSCAN eps 0.6, ms 4, Jaccard k1 30 k2 6 | kept as singleton labels | instance memory (momentum 0.2) + cluster-mean in loss | no | pool5 2048-d, L2 | `--train-seed` |
| ClusterContrast `57b62e9` | `examples/cluster_contrast_train_usl.py` | 50 | 200 x 256 (16) | Adam 3.5e-4, x0.1 every 20 | DBSCAN eps 0.6 ms 4 Jaccard 30/6 | dropped | cluster centroid memory, momentum 0.1, InfoNCE tau 0.05 | no | GeM -> BN -> L2 | `--seed` |
| ICE `a206eb9` | `examples/unsupervised_train.py` | 40 | 400 x 32 (4) | Adam 3.5e-4 (warm-up 10 ep, no decay) | DBSCAN eps 0.55 ms 4 Jaccard k1 30, k2 6, on EMA features | dropped | cluster centres CE (tau_c 0.5) + view-contrast + cross-camera proxy + KL; mean-teacher EMA 0.999 | no | EMA model, BN -> L2 | `--seed` |
| PPLR `5337193` | `examples/train_pplr.py` (camera-free) | 50 | 400 x 64 (4) | Adam 3.5e-4, x0.1 every 20 | DBSCAN eps 0.5 ms 4 Jaccard 30/6 on global features | dropped | classifier = centroids (<= 3000 classes), part-guided label refinement, AALS, soft-triplet | no | global BNneck, L2 | `--seed` |
| PurificationReID `de659b8` | `Purification_train_usl_teacher.py`, then `Purification_train_usl.py` | 50 (+1 student pre-epoch) | 200 x 256 (16) | Adam 3.5e-4, x0.1 every 20 | DBSCAN eps 0.6 ms 4 on 0.7 global + 0.15 up + 0.15 down Jaccard | dropped | 3-part cluster memory (global/up/down, lambda2 0.2), momentum 0.1; student adds MSE distillation to the teacher (mu 1.0) | no | GeM -> BN -> L2 (global) | `--seed` |
| RTMem `c0220e1` | `examples/RTMem_train_usl.py` | 50 | 200 x 256 (16) | Adam 3.5e-4, x0.1 every 20 | DBSCAN eps 0.5 ms 4 Jaccard 30/6 | dropped from batches (labelled singleton ids in the instance memory only) | cluster memory initialised with a random member, momentum 0.0 (slot overwritten); effective loss = 2.2 x cluster CE (the instance term is overwritten by `loss_instance = loss_class`, `RTMem/trainers.py`) | no | GeM -> BN -> L2 | `--seed` |
| 3C `00d76d9` | `CCC/main.py` (HDC) | 60 | 200 x 256 (16) | Adam 3.5e-4, warm-up 10 ep (DBSCAN), x0.1 every 20 after | 10 warm-up epochs DBSCAN eps 0.6 ms 4; then HDC (k-means-like, harmonic discrepancy, outlier removal) on Jaccard 30/6 | dropped (HDC outliers + clusters < 4) | cluster memory, mode `hd_camera`, momentum 0.1, tau 0.05 | **yes**: `--num-clusters` (no estimator in the code); label-free rule | GeM -> BN -> L2 | `--seed` |

AL cycles at epochs round(k x E / 5): SpCL / ClusterContrast / PPLR / RTMem / Purification teacher 0,10,20,30,40; ICE 0,8,16,24,32; 3C 0,12,24,36,48. Merge rounds (Q30) at cycles 1-4 (the same epochs without 0).

## C. Design decisions fixed here (from reading; each is a point where the prompt leaves a choice)

1. **Camera id = 0 for every image** (our loader: `spcl/datasets/wildlife.py:131`). Every adapter passes `cid = 0`. Camera-aware parts degenerate as read in Step 1 (sampler falls through to the same-camera branch; ICE's per-camera proxies collapse into one memory; 3C's `hd_camera` has one proxy per cluster). PPLR is run with its official **camera-free** script.
2. **256x128 recipe overrides every base's input size to 256x128** (PPLR's own default is 384x128; its three parts become three horizontal bands of the image). Test / evaluation is always our 224x224 evaluation transform, independent of training size.
3. **sq224** = `T.Resize((224,224))` (torchvision default interpolation, bilinear / antialias) for the training transform, the clustering feature loader and the evaluation, flip / Pad(10) / RandomCrop(224,224) / RandomErasing unchanged; the same change as `--train-input sq224` in `train_al.py:85-87,228-231`.
4. **Un-clustered images**: bases that drop un-clustered images keep dropping them. The hook converts the base's `-1` to unique singleton labels before AAS / NP3 (as `generate_pseudo_labels`, `train_al.py:635-648`), and converts **size-1 clusters of the returned labels back to `-1`** (the base's "un-clustered"). Trained-on image counts per epoch are logged.
5. **No SpCL reliability step** (R_indep / R_comp, `train_al.py:724-735`) in the hook: it is part of SpCL, not of AAS; ConSam's own DBSCAN + FINCH views, its uncertain regions and NP3 operate on the base's labels and on the Jaccard re-ranked distances computed by our function on the features the base clusters on.
6. **Single GPU, deterministic flags**: bases are run as released (`cudnn.deterministic` only where the script sets it); G-hook-off reports the largest difference instead of bit-equality where a base is not deterministic.
7. **3C K**: label-free (rule in the prompt). The estimator is the number of non-singleton-label clusters of a DBSCAN (eps 0.6, min_samples 4) on Jaccard-re-ranked distances of the same features at the start of the epoch, computed by `al_hook` / the 3C adapter from features only; `G-K` shows the code path and logs K per epoch.
8. **Selection of bases for Part 2** uses mean USL macro at sq224 over seeds 0-3 and nothing else.

## D. Seeds, tests, decision rules

As in section A (readings). Exact two-sided permutation test over the C(8,4) = 70 splits, minimum p = 0.0286; Hedges g reported with every test.
