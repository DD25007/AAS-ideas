"""mode `gt`: ground-truth pool labels (the full-supervision ceiling of the base).  The labels are the identities of our repo's own pool (sorted(dataset.train) order), mapped to 0..K-1 with
np.unique (K = 1,488); no image is un-clustered.  Used only for the SKY arm; the base's clustering output is ignored."""
import numpy as np


class GTHook:
    mode = "gt"
    def __init__(self, **cfg):
        import sys, os
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools", "partner_ub"))
        import wr10k_split as W
        ds = W.load_ours(); self.gt = np.unique(np.array([pid for _, pid, _ in sorted(ds.train)]), return_inverse=True)[1].astype(np.int64)
    def __call__(self, epoch, features, labels, rerank_dist=None):
        assert len(self.gt) == len(labels)
        print(f"[hook-gt] epoch {epoch}: ground-truth labels, {len(set(self.gt.tolist()))} identities, {len(self.gt)} images trained on", flush=True)
        return self.gt.copy()
    def state_dict(self): return {}
    def load_state_dict(self, d): pass
    def finish(self): pass
