"""E0.2 FUSE: answer-calibrated scorer of P(same) for candidate unit pairs.  Inputs per pair are label-free (memory-bank / DINOv2 centroid cosine, rank of the pair in each
list, log unit sizes, min-linkage on the memory-bank rerank matrix); the only supervision is the answers the method itself has received.  There is NO ground-truth parameter in
this module: `fit(pair_ids, labels)` gets the answers, `scores()` gets nothing else."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

FEATURES = ["cos_mem", "cos_dino", "log_rank_mem", "log_rank_dino", "log_size_min", "log_size_max", "minlink_rerank"]


def build_features(st, pairs, R_mem, R_dino, minlink):
    """pairs (n, 2) int, u < v.  rank features: the smaller of the two directional ranks (1 = nearest same-dataset unit)."""
    u, v = pairs[:, 0], pairs[:, 1]
    rm = np.minimum(R_mem[u, v], R_mem[v, u]); rd = np.minimum(R_dino[u, v], R_dino[v, u])
    assert (rm > 0).all() and (rd > 0).all()
    sz = st["size"]
    X = np.stack([st["cm"][u, v], st["cd"][u, v], np.log(rm), np.log(rd), np.log(np.minimum(sz[u], sz[v])), np.log(np.maximum(sz[u], sz[v])), minlink], 1).astype(np.float64)
    return X


class Fuse:
    def __init__(self, X, species, min_per_class=30, C=1.0):
        self.X = X; self.species = np.asarray(species); self.sp_list = sorted(set(self.species.tolist())); self.min_per_class = min_per_class; self.C = C
        self.models = {}; self.pooled = None; self.last_fit = None

    def _lr(self):
        return LogisticRegression(C=self.C, max_iter=2000, solver="lbfgs")

    def fit(self, ids, y):
        """ids: indices into X of the answered pairs; y: 1 = same, 0 = different"""
        ids = np.asarray(ids); y = np.asarray(y, int)
        sp = self.species[ids]
        # pooled model with a species indicator (fallback for species with < min_per_class answers of either class)
        sc = StandardScaler().fit(self.X[ids])
        oh = lambda spp: np.stack([(spp == s).astype(float) for s in self.sp_list], 1)
        pm = self._lr().fit(np.hstack([sc.transform(self.X[ids]), oh(sp)]), y)
        self.pooled = (sc, pm); self.models = {}; info = {"n_answers": int(len(y)), "species": {}}
        for s in self.sp_list:
            m = sp == s; ns, nd = int((y[m] == 1).sum()), int((y[m] == 0).sum())
            if min(ns, nd) >= self.min_per_class:
                sc_s = StandardScaler().fit(self.X[ids][m]); mod = self._lr().fit(sc_s.transform(self.X[ids][m]), y[m])
                self.models[s] = (sc_s, mod)
                info["species"][s] = dict(model="species", n_same=ns, n_diff=nd, coef=dict(zip(FEATURES, mod.coef_[0].round(3).tolist())), intercept=round(float(mod.intercept_[0]), 3))
            else:
                info["species"][s] = dict(model="pooled", n_same=ns, n_diff=nd)
        info["pooled_coef"] = dict(zip(FEATURES + ["sp=" + s for s in self.sp_list], pm.coef_[0].round(3).tolist()))
        self.last_fit = info
        return info

    def scores(self, idx):
        """P(same) for the pairs idx (indices into X)"""
        idx = np.asarray(idx); out = np.zeros(len(idx)); sp = self.species[idx]
        sc, pm = self.pooled
        for s in self.sp_list:
            m = sp == s
            if not m.any(): continue
            if s in self.models:
                sc_s, mod = self.models[s]; out[m] = mod.predict_proba(sc_s.transform(self.X[idx[m]]))[:, 1]
            else:
                oh = np.zeros((int(m.sum()), len(self.sp_list))); oh[:, self.sp_list.index(s)] = 1
                out[m] = pm.predict_proba(np.hstack([sc.transform(self.X[idx[m]]), oh]))[:, 1]
        return out
