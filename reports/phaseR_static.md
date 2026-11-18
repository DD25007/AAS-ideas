## Not measured, and why

- **Whether the sq224 gain is about the size or about the interpolation.** The prompt's flag moves both the input size (256x128 to 224x224) and the interpolation of the training / clustering resize (bicubic to bilinear); no arm varies one without the other, and idea-2's R50sq (bicubic at 224x224) is a different repo.
- **Whether the cluster-feature extractor (clustering and memory initialisation) at 224x224 matters separately from the training images.** The flag moves both together, as idea-2's `--input-size` does.
- **eps and every other hyper-parameter at sq224.** The repo default eps (0.6) is the eps* idea-2 found for R50sq; nothing was retuned, and nothing else (lr, schedule, batch) was changed for the 224x224 recipe.
- **Why Q30 does (or does not) close more of the C0-to-SKY gap in one recipe than the other, and which datasets carry it:** the per-dataset table shows where, with 4 seeds and per-dataset sds of 1-3 pp no per-dataset test was run.
- **The SKY ceiling is a ceiling of this training recipe at 50 epochs on the pool only (L0), with one seed pair of recipes per cell; it is not a ceiling of the architecture.** SKY-256's seed 0 is the old 63.06 run (code 4306b10, same flags); its seeds 1-3 are new.
- **Q45 / FRONT30 against C0 or in combination:** only Q45 - Q30 and FRONT30 - Q30 are read; a combination (larger Q with front-loaded rounds), other shares, other Q, yield-based stopping are later phases.
- **Bit-identity of resumed runs to uninterrupted ones** on the new paths (sq224, shares, full supervision) beyond what the smoke runs show (resume file at epoch 2, second attempt); a run with attempts > 1 is flagged in the per-run table.
- **Anything about other datasets, other splits (`--split-seed 0` only), other backbones, or levels above L0.**
- **Per-run peak memory above the 30-s sampling of `vram.csv`.**
- **The R1-removed macro for SKY-256 seed 0** (no saved features of the old run).

## Reproduce

```
source /bhallukah/dd25007/phaseV/env.sh
cd /storage/dd25007/AAS-ideas-r-run && nohup setsid $PY tools/partner_r/sched.py &       # gates, smokes, 27 runs + G-sup run + Q30 re-extractions (adopts running wrappers)
$PY tools/partner_r/monitor.py                                                           # read-only status
cd /storage/dd25007/AAS-ideas-r && $PY tools/partner_r/collect.py && $PY tools/partner_r/labelq.py && $PY tools/partner_r/r1.py && $PY tools/partner_r/build_report.py
# one run by hand (what the wrapper does):  bash tools/partner_r/run_job.sh <C0CUT|SKY256|SKYSQ|C0SQ|Q30SQ|Q45|FRONT30> <seed> <gpu>
# the per-run command lines are in /bhallukah/dd25007/phaseR/runs/<ARM>/s<S>/cmd.txt
```
