# baselines/ — the six official USL methods (Phase UB)

One folder per method. `upstream/` = the official code at the pinned commit, **unmodified** (checked by `tools/partner_ub/layout_check.py`, G-layout); every change to it lives in `patches/` as one `.patch` per purpose and is applied by `apply_patches.sh` to a copy, never to `upstream/`. `adapter/` = the `wr10k` dataset class (it imports `tools/partner_ub/wr10k_split.py`, i.e. our repo's split code), the sq224 transform, resume and the evaluation model loader. `configs/` = one file per recipe x mode.

| folder | method | URL | pinned commit | licence | patched for (status) |
|---|---|---|---|---|---|
| `clustercontrast/` | ClusterContrast | https://github.com/alibaba/cluster-contrast-reid | `57b62e95eb3ade3da4a464c5eead69ca7d5f4e1d` | MIT | not yet written |
| `ice/` | ICE | https://github.com/chenhao2345/ICE | `a206eb9a97ad431ab9d9cf38cdcf5ab6fdc6ad1c` | MIT | not yet written |
| `pplr/` | PPLR | https://github.com/yoonkicho/PPLR | `5337193c4a2c7d0870c558a37d28634744d5b6e5` | MIT | not yet written |
| `purification/` | PurificationReID | https://github.com/tengxiao14/Purification_ReID | `de659b885a7fa8c44705dc23ba45df46f9b74112` | no LICENSE file in the repository | not yet written |
| `rtmem/` | RTMem | https://github.com/PRIS-CV/RTMem | `c0220e15ae1217d7af21135734cadf9a57a881e4` | no LICENSE file in the repository | not yet written |
| `threec/` | 3C | https://github.com/stone5265/3C-reid | `00d76d98247bd56b8fb1ba013bbaadfb0a5ad7b2` | no LICENSE file in the repository | not yet written |

Large weight files in `upstream/` (`*.pth`, `*.pth.tar`; ClusterContrast ships ~380 MB of them) are in the working tree but not committed (`baselines/.gitignore`); `upstream.manifest.sha256` lists the sha256 of every file. The clones' git dirs are kept in `/bhallukah/dd25007/phaseUB/upstream_gitdirs/` (so the outer repository can vendor the files).
