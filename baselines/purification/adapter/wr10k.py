"""Phase UB adapter: the WR10k dataset in PurificationReID's dataset protocol (see ../../clustercontrast/adapter/wr10k.py): tools/partner_ub/ub_common.WR10k -> our repo's own split code."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "tools", "partner_ub"))
from ub_common import WR10k as Dataset, wr10k   # noqa: F401
