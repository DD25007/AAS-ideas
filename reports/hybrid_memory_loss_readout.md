# Hybrid-memory loss: read-out of the code (read-only, no runs)

Tree read: `/storage/dd25007/AAS-ideas-r-run` (HEAD `bc2727f`), files `spcl/models/hm.py` (73 lines), `spcl/trainers.py`
(`SpCLTrainer_USL`), `train_al.py` (1296 lines). Nothing was modified or executed. Line numbers are of that tree.
Defaults: `--temp 0.05` (`train_al.py:1082-1086`), `--momentum 0.2` (`train_al.py:1049-1053`), `-b 64`, feature dim 2048 (ResNet-50, `--features 0`).

## Short answer

The loss is a **cluster-level InfoNCE over a per-instance memory bank**: a batch feature is compared to every image in the pool,
the similarities are averaged within each pseudo-label cluster, and a softmax over clusters is taken at temperature 0.05.
There are **no explicit cluster centres**, **one loss term only**, and un-clustered images are singleton clusters (their own memory slot is their "centre").

## (1) Exact loss formula and temperature

`HybridMemory.forward(inputs, indexes)`, `hm.py:50-73`. With `f_i` the L2-normalised encoder output of batch image `i` (B = 64), `m_j` the memory slot of
pool image `j` (N = pool size), `C_c = {j : label_j = c}` the pseudo-label clusters, `τ = 0.05`:

```
s_{i,c} = (1 / (τ · |C_c|)) · Σ_{j ∈ C_c} f_i · m_j                 (hm.py:52-53, 65-70)
p_{i,c} = exp(s_{i,c}) · 1[|C_c|>0]  /  ( Σ_{c'} exp(s_{i,c'}) · 1[|C_c'|>0]  +  1e-6 )   (hm.py:56-60, 72)
L       = − (1/B) · Σ_i  log( p_{i, y_i} + 1e-6 ),   y_i = label of image i's own cluster   (hm.py:62, 73)
```

Line by line:
- `hm.py:52` `inputs = hm(inputs, indexes, self.features, self.momentum)`: `HM.forward` returns `inputs.mm(features.t())`, a B×N matrix of dot products (`hm.py:13`).
  Features are unit-norm on both sides (encoder in training mode applies `F.normalize` when `norm=True`, `spcl/models/resnet.py:104-105`, `train_al.py:192`; memory rows are re-normalised at update, `hm.py:27`), so these are cosines.
- `hm.py:53` `inputs /= self.temp`: temperature is applied to the raw similarities **before** the cluster average. Since the average is linear this equals dividing the averaged similarity by τ.
- `hm.py:65-70`: `index_add_` sums the B×N similarities into a (max_label+1)×B table by label and divides by cluster size `nums` (the mean over members). Empty label ids get `mask = 0`.
- `hm.py:56-60, 72`: masked softmax over clusters. `exp` is taken **without** max-subtraction (no overflow guard; logits are bounded by 1/τ = 20, so `exp` ≤ e^20, safe in fp32). `epsilon = 1e-6` is added to the denominator.
- `hm.py:73`: `F.nll_loss(torch.log(masked_sim + 1e-6), targets)`, mean over the batch. Positive is exactly the cluster of the query image; **all other clusters are negatives**, including the other clusters' singletons.
- The query's own memory slot is part of its positive cluster mean (the momentum update runs in backward, after the forward matmul, see (2)).

## (2) What the memory stores and its momentum

- Buffers (`hm.py:47-48`): `features` (N × 2048, float32) and `labels` (N, long). N = `len(dataset.train)`.
- **One L2-normalised feature vector per training image** (instance bank). It is initialised once, before epoch 0, from `extract_features` of the current (ImageNet-initialised) model, normalised (`train_al.py:349-371`).
  It is not re-initialised at later epochs or AL cycles (the `for cycle in range(1)` loop runs once, `train_al.py:342`); labels are replaced every epoch (`train_al.py:828`).
- **Momentum update**, `HM.backward`, `hm.py:24-27`, for every (feature x, index y) in the batch, sequentially:
  `m_y ← μ · m_y + (1 − μ) · x`, then `m_y ← m_y / ‖m_y‖`, with **μ = 0.2** (`--momentum`, `hm.py:39`, `train_al.py:1049-1053`, passed at `train_al.py:350-354`). So the memory takes 80 % of the new feature each time an image is seen.
  Note `x` is the live encoder output (autograd-saved `inputs`), not detached by the code; the update happens in place on the buffer (`ctx.features` is the buffer itself, `hm.py:10`), after the gradient has been computed with the pre-update memory (`hm.py:22`).
- The gradient to the encoder is `grad_outputs.mm(features)` (`hm.py:22`): memory is treated as a constant (no gradient to memory).
- The memory is also the feature source for the next epoch's re-ranking/DBSCAN (`features = memory.features.clone()`, `train_al.py:447`).

## (3) How cluster centres are computed

**They are not computed.** There is no centroid tensor anywhere. `train_al.py:634` still carries the comment `# generate new dataset and calculate cluster centers`, but the code below it only makes labels (`generate_pseudo_labels`, `train_al.py:635-648`) and the R_indep/R_comp bookkeeping.
The cluster "centre" is implicit and re-evaluated in every forward: **the mean of the query's similarities to all memory slots in the cluster** (`hm.py:65-70`). Because the memory rows are unit-norm, this equals `f_i · (mean of member memory rows)`, i.e. a dot product with the **un-normalised** mean of the members (norm ≤ 1, shrinks as members disagree). This is the SpCL hybrid-memory form, not the cluster-memory form that normalises a stored centroid.

Where the clusters themselves come from (for completeness): DBSCAN on Jaccard re-ranked distances (eps 0.6, min_samples 4, `train_al.py:507`) → tight/loose DBSCAN for R_comp / R_indep → demotion of unreliable images → constrained re-clustering with the ML/CL pairs (`constrained_clustering(..., "~DBSCAN", min_samples=4, ...)`, `train_al.py:748-755`) → `memory.labels = pseudo_labels.cuda()` (`train_al.py:828`).

## (4) How un-clustered images enter

All of them enter, as **singleton clusters with their own memory slot**:
- DBSCAN noise (`-1`) is given a fresh unique label each: `generate_pseudo_labels`, `train_al.py:635-648` (`labels.append(num + outliers)`; same for the tight/loose runs).
- Images inside a cluster that fail the reliability test `indep_score <= indep_thres and comp_score <= cluster_R_comp` (`train_al.py:724-727`) are also moved out to a unique label `len(cluster_R_indep) + outliers` (`train_al.py:730-735`).
- After the ML/CL step no `-1` remains; the number of clusters of size 1 is printed as "un-clustered instances" (`train_al.py:814-826`).
- In the loss: a singleton `{j}` has `s_{i,c} = f_i · m_j / τ`, so for the query image itself the positive is its own memory slot (pure instance-level contrast, as in SpCL); the singletons of *other* images are negatives with the same weight as any cluster (one term each, regardless of size).
- Nothing is dropped or masked: every image in the pool is in the loss's negative set and every image can be sampled as a query (the sampler is `RandomMultipleGallerySampler` over the pseudo-labelled set with `num_instances`, `train_al.py:118, 889`).
- `--full-supervision` (not used by AAS) replaces labels by ground-truth identities, `train_al.py:867-871`.

## (5) Other loss terms

**None.** The trainer computes `loss = self.memory(f_out, indexes)` and calls `loss.backward()` (`spcl/trainers.py:136-140`); this is the whole objective for `SpCLTrainer_USL`, which is the trainer used (`train_al.py:416`).
No triplet, ID/CE, regulariser, entropy or auxiliary term is added in `train_al.py` (`grep loss` finds only the temperature help string and the `--loss-trace` flag); `infra/determinism.py:172-177` only registers a forward hook that *records* the loss value. The constraints (ML/CL pairs, AL sampler) influence training only through the **labels** (`memory.labels`), not through a loss term.
Weight decay 5e-4 in Adam (`train_al.py:410`, `--weight-decay` `train_al.py:1056`) is the only other term in the update, and is an optimiser setting, not a loss.

## Caveats

- Read from source only; the numbers above (τ = 0.05, μ = 0.2, B = 64) are argparse defaults and the 56.19 reference run's flags (CLAUDE.md "How to run") do not override them. I did not check the logs of a specific run for the values actually used.
- The in-place `inputs /= self.temp` and `ctx.features` momentum update in `backward` are existing behaviours of the base code; they were read, not tested.
