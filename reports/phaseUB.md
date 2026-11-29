# Phase UB: do AAS's questions help on other unsupervised bases? (working report, Step 0-1 written; no GPU run yet)

Branch `ub-bases` (from `r-recipe` 8a408f5f5bc630f9692d32cc73d48cf049def49d), dev tree `/storage/dd25007/AAS-ideas-ub`. Prereg `reports/phaseUB_prereg.md`, sha256 `7a52fda2ae672e09b78c20bb5c1288aa36ade5fa251eb192b91464d08bc637c2` (`reports/phaseUB_prereg.sha256.txt`; `sha256sum -c` run from `reports/`: OK at the time of writing). Numbers will go to `/bhallukah/dd25007/phaseUB/ub_result.json`.

**State of this file:** Step 0 (prereg) and Step 1 (read-out of the six repositories, no GPU) are written. No gate beyond G-layout (upstream part) and the CPU part of G-data has run; no training run exists. Nothing below is a result.

## Where things are in our repo (file:line, tree `ub-bases` = `r-recipe`)

| item | location |
|---|---|
| WR10k split (split-seed 0, partition-seed 102, 80 / 20 known / unknown identities, 5 gallery images per known identity) | `spcl/datasets/wildlife.py:136` `process_split`, `:301` `get_representative_gallery_from_train` (cached by `gallery_cache.py`), `:481` `split_train_into_gallery_and_unknown`; `train_al.py:68` `get_data`. Measured now with `tools/partner_ub/wr10k_split.py`: pool 20,565 / query 7,626 / gallery 8,630 |
| camera id | `spcl/datasets/wildlife.py:131` `camid = 0  # don't have camid information use 0 for all`; measured: the set of camera ids over pool, query and gallery is {0} |
| evaluation (macro mAP over the 13 datasets, closed queries, eval transform 224x224 bilinear) | `utils.py:1132` `get_evaluation_results` -> `:1153` `_get_evaluation_results` (closed query features `:1186-1208`, per-dataset loop `:1282-1340`); eval transform `spcl/datasets/wildlife.py:67-73` (`T.Resize(size=(224, 224))`, bilinear); the run's own evaluation call is `train_al.py` (Evaluator) |
| ConSam sampler, FINCH second view, uncertain regions | `sampling/consistency.py:40` `ConsistencySampling`; DBSCAN view `:72-88`, FINCH view `:89-120`, inconsistency graph / uncertain regions `:159-250`, `:568` `select`; built at `train_al.py:310` |
| NP3 | `spcl/utils/constrained_clustering.py:102` `constrained_clustering` (method `"~DBSCAN"`); called at `train_al.py:748-755` (and again after merge answers `:788`) |
| merge-question module (Q30 path) | `infra/merge_oracle.py` (`limit_budget :152`, `cut_last :168`, `ask :293`, `add_answers :388`), `infra/merge_fuse.py:457` `cycle_step` (FUSE_U with the E1 scorer, DINOv2 view), call site `train_al.py:763-805` |
| full-supervision path | `train_al.py:442` (`if not args.full_supervision:` skips clustering), labels replaced by the ground truth `train_al.py:867-871` |
| sq224 flag | `train_al.py:85-87` (`_RESIZE_KW`), `:228-231` (height = width = 224, bicubic kwarg removed) |
| hybrid-memory loss of the SpCL base | `reports/hybrid_memory_loss_readout.md`, `spcl/models/hm.py` |

## Step 1: what each base does (read from the vendored code at the pinned commits; nothing was run)

Common to all six: ResNet-50 (ImageNet V1 weights; the file vendored in ClusterContrast, `resnet50-19c8e357.pth`, was compared tensor by tensor with the torchvision cache file `resnet50-0676ba61.pth` used by our SpCL: all tensors equal), Adam, weight decay 5e-4, `RandomMultipleGallerySampler` over the pseudo-labelled images, DBSCAN on Jaccard re-ranked distances, `RandomErasing` in the training transform. **No base has resume** (grep for `resume` in the training scripts finds only a loss-log reader in 3C, `CCC/utils/logger.py:76`), so each needs the resume patch. All pseudo-label-then-train loops recompute labels every epoch.

**Camera ids (all bases).** Our loader gives camera 0 to every image. `RandomMultipleGallerySampler` (ClusterContrast / PPLR / Purification / RTMem / 3C: `RandomMultipleGallerySampler`, e.g. `clustercontrast/utils/data/sampler.py:46-106`): `No_index(cams, i_cam)` is empty when all cameras are equal, so the sampler takes its other branch (`:94-103`): further instances of the same pseudo-identity at random, excluding the anchor; a pseudo-identity with a single image is skipped (`if not select_indexes: continue`). It degenerates to a plain P x K sampler. ~~ICE uses the same code~~ (struck: wrong, found while writing the ICE patches) ICE uses its own `MoreCameraSampler` (`ice/utils/data/sampler.py:189-250`): one random image per camera (here one), then the pseudo-identity's other images up to `num_instances`, sampled with replacement when it has fewer (a single-image pseudo-identity would be repeated; ICE drops un-clustered images before the sampler, so this does not arise from un-clustered images, only from clusters shrunk to one image). Camera-aware loss terms are listed per base.

### 1. ClusterContrast (`57b62e9`, MIT)
- Loss / memory: **cluster-centroid memory** (`clustercontrast/models/cm.py:82-100` `ClusterMemory`), centroids = mean of the cluster's features at the start of the epoch (`examples/cluster_contrast_train_usl.py:169-191`), updated per batch by momentum (`cm.py:29`, `momentum x old + (1 - momentum) x feature`, renormalised; README command `--momentum 0.1`, argparse default 0.2, `:264`); loss = cross-entropy over cluster centroids at temperature 0.05 (`cm.py:96-99`, `trainers.py:34`).
- Clustering: DBSCAN eps 0.6, min_samples 4 on Jaccard distance k1 30, k2 6 (`:154-160`, defaults `:254-258`); the same object is reused each epoch.
- Un-clustered (label -1): **dropped** (`:195-198`); no instance memory.
- Extra parts: none (a hard-mining variant `--use-hard`, off). Camera: only the sampler.
- Schedule: epochs 50 (`:270`), iters 400 by argparse default / 200 in the README command (`run_code.sh`), batch 256, 16 instances, lr 3.5e-4, StepLR 20 / 0.1 (`:141`), input 256x128 (`--height/--width` `:242-243`).
- Seed: `random`, `numpy`, `torch.manual_seed`, `cudnn.deterministic = True` (`:108-112`); `cudnn.benchmark = True` is then set in `main_worker`. Not bit-deterministic.
- Test feature: GeM pooling -> BN -> L2 normalisation in eval mode (`clustercontrast/models/resnet.py:72-91`).

### 2. ICE (`a206eb9`, MIT)
- Loss: `loss_ccl + loss_vcl + loss_cam + loss_kl` (`ice/trainers.py:161`): label-smoothed CE over cluster centres at tau_c 0.5 (centres = mean features, `unsupervised_train.py:166-170`), an instance-level view-contrastive term against the EMA model (`ViewContrastiveLoss`, tau_v 0.1), a cross-camera proxy term over per-camera cluster proxies with 50 hardest negatives (`ice/trainers.py:30-31,80-125`), and a KL term (scale 0.4). **Mean teacher**: EMA of the student with alpha 0.999, updated every iteration (`:167`); clustering features and evaluation come from the EMA model (`:156`, `:225`).
- Clustering: DBSCAN eps 0.55 (README default; `:286`), min_samples 4, Jaccard k1 30, k2 6, on EMA features.
- Un-clustered: **dropped** (`examples/unsupervised_train.py:182-186`, outliers only counted).
- Camera terms with camera 0 everywhere: the per-camera proxy memory (`ice/trainers.py:60-83`) holds one camera, so the cross-camera term is an ordinary proxy-contrast term between each image and the proxies of all clusters (positive = own cluster, negatives = 50 hardest); nothing in it is cross-camera.
- Schedule: epochs 40 (`:267`), iters 400, batch 32 (4 instances), lr 3.5e-4 with a 10-epoch linear warm-up and no decay (`WarmupMultiStepLR(..., gamma=1)`, `:147`, milestones empty).
- Seed: same pattern as ClusterContrast (`:111-119`). No resume.
- Test feature: EMA model, BN -> L2 (`ice/models/resnet.py:75-90`).

### 3. PPLR (`5337193`, MIT)
- Loss: classifier whose weights are **reset to the cluster centroids each epoch** (`train_pplr.py:222`, up to **3,000 classes**, `:155`; this is a hard ceiling: more than 3,000 clusters would index out of range), part-guided label refinement (PGLR) + agreement-aware label smoothing (AALS, from epoch 5) + soft-triplet (`pplr/trainers.py:57`). Three horizontal part features (`resnet50part`, `num_parts = 3`) give a cross-agreement score per image (`:104-125`, k = 20).
- Clustering: DBSCAN eps 0.5 (`:299`), min_samples 4, Jaccard 30 / 6 on the global feature (`compute_pseudo_labels`, `:181`).
- Un-clustered: **dropped** (`:194-198`).
- Camera: the camera-free script `train_pplr.py` is used (the `_cam` script adds a camera memory; with one camera it would equal an extra proxy CE and is not the official camera-free setting).
- Schedule: epochs 50, iters 400, batch 64, 4 instances, lr 3.5e-4, StepLR 20 / 0.1, **default input 384x128** (`:264`): the 256x128 recipe overrides it (design decision 2).
- Seed: `random` / `numpy` / `torch` / CUDA seeds, `cudnn.deterministic`, `benchmark False`, then overwritten by `cudnn.benchmark = True` in `main_worker`. No resume.
- Test feature: global BNneck feature, L2 (`pplr/models/resnet_part.py:75`).

### 4. PurificationReID (`de659b8`, no licence file in the repository)
- Two stages. **Teacher** (`examples/Purification_train_usl_teacher.py`): ClusterContrast-style centroid memory, but three features per image (global, upper half, lower half; `lambda2` 0.2): loss `(1 - 0.2) CE(global) + 0.2 CE(up) + 0.2 CE(down)` (`Purification/models/cm.py:113`), momentum 0.1. Clustering distance = `0.7 d_global + 0.15 d_up + 0.15 d_down` (Jaccard each, `:175`), DBSCAN eps 0.6, min_samples 4. 50 epochs.
- **Student** (`examples/Purification_train_usl.py`): loops `for epoch in range(-1, 50)` (`:164`); epoch -1 clusters with the **teacher's** features and trains 2 x iters at momentum 1.0 (`:171,241`, `cm.py:142-145`), then 50 epochs clustering with the student's features; loss adds an MSE distillation to the teacher's features, weight `mu` = 1.0 (`cm.py:156-159`).
- Un-clustered: **dropped**. Camera: the sampler only (`--no-cam` off).
- Schedule: teacher and student 50 epochs, iters 400 by default / 200 in the README, batch 256, 16 instances, lr 3.5e-4, StepLR 20.
- Pretrained weights: `Purification/models/resnet.py:34` loads `./pretrained/resnet50-19c8e357.pth` relative to the working directory (path patch needed). Seed handling as ClusterContrast. No resume. One run = teacher + student with the same seed (prompt).
- Test feature: global GeM -> BN -> L2.

### 5. RTMem (`c0220e1`, no licence file; the README names no paper)
- Memory / loss: `HybridMemory` over instances plus `ClusterMemory` over clusters, **but** in the released training step `loss_instance = loss_class` overwrites the instance term (`RTMem/trainers.py:49`) and the total is `loss_class + 1.2 loss_instance` = **2.2 x the cluster-memory cross-entropy** (`:50`); the cluster memory is initialised with **one random member per cluster** (`RTMem_train_usl.py:235`) and its momentum is set to 0.0 (`RTMem/models/cm.py:88`), so a slot is overwritten by the latest batch feature. The instance bank is initialised once from the ImageNet model (`:216-221`) and its labels are replaced every epoch with singleton ids for noise (`:243-252`, `:308`); under the released step it receives no gradient path (its loss is discarded) and no momentum update.
- Clustering: DBSCAN eps 0.5 (README), min_samples 4, Jaccard 30 / 6 (`:265`).
- Un-clustered: **dropped from the training loader** (`pseudo_labeled_dataset_label`, `:292-301`).
- Schedule: epochs 50, iters 400 default / 200 README, batch 256, 16 instances, lr 3.5e-4, StepLR 20.
- Seed: as ClusterContrast; evaluation each epoch (`--eval-step 1`) and best-checkpoint selection on test mAP are disabled in our runs. No resume. Test feature: GeM -> BN -> L2.

### 6. 3C (`00d76d9`, no licence file)
- Two phases: **10 warm-up epochs with DBSCAN** (eps 0.6, min_samples 4, Jaccard 30 / 6, `CCC/main.py:125,149-159`, `--warmup-with-dbscan`), then **HDC** (harmonic-discrepancy clustering: a k-means-like iteration on the Jaccard distance with k-means++ initialisation `kmeans_plusplus2` on the distance matrix, per-cluster peripheral-object (outlier) removal at mean + 1 sd of the harmonic discrepancy, `CCC/HDC/HDC_fix2.py:94,137`), then clusters with fewer than 4 images are removed (`CCC/utils/memory_table.py:41`).
- **How HDC chooses the number of clusters: it does not.** `n_clusters` is the constructor argument `args.num_clusters` (`main.py:128`, `HDC_fix2.py:68`; README: 750 for Market-1501, which has 751 training identities, 1,000 for MSMT17), a fixed hyper-parameter chosen close to the dataset's true identity count; the code contains no estimator of K. K is therefore label information in the released setup. **Label-free K rule (prompt):** K = number of non-singleton DBSCAN clusters (eps 0.6, min_samples 4, Jaccard-re-ranked) on the same features at the start of each HDC epoch (the warm-up epochs use DBSCAN directly). The oracle-K arm (K = 1,488) is run separately and read descriptively.
- Memory / loss: cluster memory, mode `hd_camera` (`CCC/models/cm.py:179`: a per-(cluster, camera) proxy, updated with the harmonic-discrepancy-selected feature, momentum 0.1), temperature 0.05; `--loss-with-camera` reweights each cluster's CE by `exp(entropy)` of its camera distribution, normalised over the batch (`cm.py:265-286`). With one camera every cluster has entropy 0, weight exactly 1 for all: plain cross-entropy. The README does not expand "CIE"; I cannot tie this term to that acronym from the repository alone, and I report only what the code does with camera 0.
- Un-clustered: **dropped** (`main.py:174-176`).
- Schedule: `--num-epochs 60`, warm-up 10, iters 200, batch 256, 16 instances, lr 3.5e-4, milestones every 20 epochs after the warm-up (`WarmupMultiStepLR`, `main.py:95-110`), GeM pooling, ResNet-50 V1 weights through torchvision's weights enum (`CCC/models/resnet.py:34-37`).
- Runtime problems read from the code: `HDC_fix2.py:2` imports **`daal4py`** unconditionally (Intel oneDAL; not in the `hitl` env), `HDC/_HDC_utils.pyx` and `utils/_rerank.pyx` are **Cython** extensions built by `setup.py` (Cython absent from the env), and `CCC/utils/memory_table.py:6` imports `from models.cm import ClusterMemory` (a path that only works with a particular `sys.path`). `daal4py` is only used for `init = k-means++` (the README's `k-means++2` does not call it), so a compat patch can make the import optional; the Cython extension has to be compiled (a build step with Cython available at build time only). Whether this needs a separate environment is decided at the first smoke.
- Seed: `random` / `numpy` / `torch` / CUDA, `cudnn.deterministic` (`main.py:241-256`); HDC init uses `np.random.RandomState()` unseeded (`HDC_fix2.py`, `kmeans_plusplus2`), so a run is not reproducible from `--seed` alone. No resume.
- Test feature: GeM -> BN -> L2.

## Design decisions fixed in the prereg (section C), summarised
Camera 0 everywhere; 256x128 recipe overrides every base's input size (PPLR: 384x128 default); sq224 = our `--train-input sq224`; hook converts `-1` to singleton labels and back (size-1 clusters = un-clustered, dropped as in the base); no SpCL reliability step inside the hook; the in-training evaluation and "best" checkpoint selection of every base are disabled; 3C uses the label-free K.

## Gates so far

- **G-layout (upstream part): PASS** (`tools/partner_ub/layout_check.py`): all six `upstream/` trees equal their pinned commit (`git status` and `git diff` against the clone's git dir, kept in `/bhallukah/dd25007/phaseUB/upstream_gitdirs/` so the outer repository can vendor the files), sha256 manifests in `baselines/<name>/upstream.manifest.sha256`. ~~First run FAIL~~: my checker compared the `commit:` line of `UPSTREAM.txt` with its trailing newline (`head_is_pinned False` for all six); a bug in the check, no file was altered; fixed and re-run. The `apply_patches.sh` half (fresh-copy apply) is not testable yet: no patch exists.
- **G-data (reference side only):** `tools/partner_ub/wr10k_split.py` builds the split from our repo's own code: counts 20,565 / 7,626 / 8,630 as required; sha256 of the sorted relative paths: pool `26f4db96…cfe9`, query `38e73ea6…b66b2`, gallery `e0c6dc54…1d51` (full values in `/bhallukah/dd25007/phaseUB/gates/`); camera ids {0}. No adapter exists yet, so no adapter has been compared.

## Not done yet (next steps, in prompt order)
Adapters, the six patch sets, `eval_external.py` + G-eval, `al_hook/`, the remaining gates, smokes, the cost estimate, then Part 1.


## Purification gate addendum (27 Nov 2026; owner decision after the Purification G-hook-off FAIL)

**Hash and code.** Addendum text (owner's decision verbatim + operational definitions): `reports/phaseUB_addendum_purif_gate.md`, sha256 `59742be57c3c0e0243cca8776e14772674740fa6ebeb27ff154f46b31a0a3f3c` (`reports/phaseUB_addendum_purif_gate.sha256.txt`), committed as `df82665` on 27 Nov 10:33 IST, before any run under it. Code: `d090df6` (label tap in `run_base.py`, env `UB_PROBE_LABELS`, default off; `run_job.py --probe-reps/--teacher-only/--save-labels`; `purif_gate.py` driver; `purif_gate_eval.py`; `gate_check.py` override for Purification only), `a57cfa6` (see deviations). The loss threshold (prereg line 82, deviation 6) is unchanged: 0.0578007698059082. Results: `/bhallukah/dd25007/phaseUB/gates/purif_addendum/{result.json,verdict.json,driver.log,grep_other_bases.txt}`.

**Why the gate failed first (Step A, read-only).** The 50 compared hook-off losses came from one clean attempt (attempt 7; attempts 0-6 died of CUDA OOM or a CUDA error, no attempt resumed, no argument changed). The difference started at iteration 0 (4.561 vs 4.895; 48 of 50 iterations above the 0.058 spread; maximum 1.119 at iteration 5). The hook is a no-op (`OffHook` returns the labels; `epoch0_labels_in` and `epoch0_labels_base` array-equal; call site after `fit_predict`; no RNG in `al_hook/*.py`). The hook-off run's epoch-0 clustering found 927 clusters, the three no-hook runs 928.

### Test 1: base non-determinism (no hook involved) -> **CONFIRMED-BASE-ND**
Six epoch-0 probes of the no-hook teacher build (`build_nohook`, 256x128, seed 0, same arguments as the hookoff2 no-hook runs, UB guard on, exit right after the first `DBSCAN.fit_predict`; arrays compared with `numpy.array_equal` by script):

| probe | card | clusters | un-clustered | array group |
|---|---|---|---|---|
| 0 | 1 | 927 | 4570 | X |
| 1 | 5 | 928 | 4566 | Y |
| 2 | 5 | 928 | 4566 | Y |
| 3 | 5 | 928 | 4566 | Y |
| 4 | 5 | 928 | 4566 | Y |
| 5 | 1 | 927 | 4570 | X |

Distinct label arrays: **2** (X = probes 0, 5; Y = probes 1-4). Pairwise: within a group 0 images differ; between X and Y 5,994 images have a different raw label (cluster ids shift) and **44 images change cluster membership** after matching clusters by overlap. (Probe 0's first attempt died of CUDA OOM at 13:40; the retry is the one counted.)
Information, by script: the hook-off gate run's 927 array (hookoff2, attempt 7) is array-equal to probe 0's 927 array; the round-1 hook-off 928 array is array-equal to probes 1-4 and to the tapped no-hook run of Test 2. **The hook-off and no-hook builds produce the same two label arrays; the difference between them in the failed comparison is which of the two arrays the run happened to draw.**
Not separable with this sample: card vs. run-to-run. In Test 1 the split coincides with the card (card 1: 927 twice, card 5: 928 four times), but the hookoff2 hook-off attempts, all pinned to card 0, gave 928, 928, 928, 927, 928, 927. Six probes on two cards cannot tell the two apart.
Script lines of the base: `Purification_train_usl_teacher.py:118-122` seeds and sets `cudnn.deterministic = True`, `:131` sets `cudnn.benchmark = True`; its clustering uses the faiss GPU kNN (`faiss_utils.py:19-100`) before DBSCAN.

### Test 2: matched-label gate -> **PASS**
Pair (first and only matched pair; the order of examination was fixed in code before any run): hook-off teacher run `gates/hookoff/purification/off` (round 1, 22 Nov, card 2, one clean attempt) and the new tapped no-hook teacher run `purif_addendum/t2_nohook_1` (27 Nov 13:05-13:30, card 2, teacher stage only, 50 losses). Epoch-0 label arrays array-equal (928 clusters); **max |hook-off - no-hook| over the first 50 losses = 0.0** <= 0.0578 (bit-identical). The new no-hook run against the old no-hook runs: A 0.0, B 0.0578, C 0.0 (information; B is the run that set the spread). Budget used: 1 of 6 no-hook runs, 0 of 6 new hook-off attempts.
Verdict files: `verdict.json` {test1: CONFIRMED-BASE-ND, test2: PASS}; `gates/PASS_purification` written by `gate_check.py` on 27 Nov 13:32 (replacing `FAIL_purification`; the earlier comparison stays in `gates/status/G-hook-off_purification.json` under `original`). Purification's Part 1 runs started the same day (sq224 s0 at 14:40; 256x128 s1-s3 later).
**Note for every Purification number in this report:** its epoch-0 clustering is non-deterministic (Test 1; `cudnn.benchmark = True` after `cudnn.deterministic = True`, lines 118-131; faiss GPU kNN), so two runs with the same seed can start from different pseudo-labels (44 images move). Its seed-to-seed sd is reported as usual; the base's code was not changed.
**Not measured:** a loss-matched pair at the 927 array (no loss-traced no-hook run drew 927; the hookoff2 hook-off run at 927 has no no-hook run with the same labels and a 50-loss trace); whether the card or run-to-run noise decides 927 vs 928; the same check for the student stage.

### Information item (no change made): other bases, `grep` (file:line in `grep_other_bases.txt`)
Every base's training script sets `cudnn.benchmark = True` after `cudnn.deterministic = True` (ClusterContrast `cluster_contrast_train_usl.py:116/125`, ICE `unsupervised_train.py:122/130`, PPLR `train_pplr.py:138-139` sets `benchmark = False` and `train_pplr_cam.py:143` sets it back to True, RTMem `RTMem_train_usl.py:131/172`, 3C `CCC/main.py:53/271`). All six compute the Jaccard distance through a faiss GPU kNN (`StandardGpuResources` / `bfKnn` in each `faiss_utils.py`) before DBSCAN or k-means. The non-determinism found in Purification is therefore plausible in all of them; it is a property of the bases as released, covered by reporting the spread over seeds 0-3.

### Deviations and notes for this addendum
1. Tie-break for several matched pairs ("the first pair in the examination order decides, all are reported") is in `purif_gate_eval.py`, committed (`d090df6`) before any run; it is not in the addendum text. (Moot: one pair.)
2. `a57cfa6`: `verdict.json` is written as soon as Test 2 is decided, without waiting for Test 1 (the addendum makes the PASS flag depend on Test 2 only). It was changed after Test 2 passed and before Test 1 finished; `result.json`/`verdict.json` were rewritten when the six probes were in.
3. The runs were launched by a detached driver, not through the scheduler (the running scheduler did not know the new flags); the wrapper's GPU rule applied (peak 25,000 MiB; measured teacher smoke peak 24,344 MiB). The wrapper moves between cards while waiting, so the cards of the probes were not chosen.
4. Cost: Test 2 no-hook run 25 min x 1 card; six probes about 8-60 min each (waiting for memory not counted), one OOM retry: about 1.5 GPU-h in total.

## Operational incident: the scheduler exited on 27 Nov 21:02 (found 28 Nov 12:22)
`sched.py` ends its loop when no job is pending; at 21:02 on 27 Nov every job of the list was launched or finished (the last launch: Purification 256x128 s3), so it logged "all jobs finished" and exited, which also stopped its two side jobs (`gate_check.py`, `auto_part2.py`, every 5 min) for 15 h. Running wrappers are independent and were not affected; no job was lost; Part 2 had not been due (the sq224 Part 1 runs were still open). Fix `2e5bc19`: the scheduler stays alive until `sched/part2_queued.txt` or `NEEDS_DECISION.txt` exists. Restarted on 28 Nov 12:26 after a `--dry` pass that launched nothing; it adopted the running wrappers. This was not noticed earlier because my watch on the scheduler's death had been replaced by a watch on the gate addendum.
