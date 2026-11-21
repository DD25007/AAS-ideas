"""Phase UB adapter: the WR10k dataset in ClusterContrast's dataset protocol (`.train` / `.query` / `.gallery` lists of (path, pid, camid), `.images_dir`).
It is built by tools/partner_ub/ub_common.WR10k, which calls our repo's own split code (tools/partner_ub/wr10k_split.py -> train_al.get_data); there is no copy of the split.
The patched script (patches/01_compat_data_eval.patch) calls `UB.wr10k()` from `get_data`."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "tools", "partner_ub"))
from ub_common import WR10k as Dataset, wr10k   # noqa: F401
