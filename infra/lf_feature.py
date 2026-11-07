"""LF0 scorer feature (Phase V1 part B-prep; default OFF -- nothing here runs unless --merge-lf DIR is given).
Feature 8 of the merge scorer = log1p(n_inliers) of the two units' MEDOID image pair, n_inliers = RANSAC-verified LightGlue(ALIKED) matches exactly as in Phase LF0
(tools/partner_v/lf_match_pairs.py = LF0's matcher, same parameters).  Image pair in canonical order (smaller pool index first); duplicate files are not treated specially.
The cache DIR holds append-only chunk files keyed by image pair, shared across rounds and seeds; missing pairs are computed by a matcher SUBPROCESS (own CUDA context, own RNG
and determinism settings, so the training process's deterministic state and RNG streams are untouched).  No ground truth anywhere."""
import glob
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

SHIFT = 32


def keys_of(pairs):
    """canonical int64 keys of image pairs (n, 2): (min << 32) | max"""
    p = np.asarray(pairs, np.int64).reshape(-1, 2)
    return (np.minimum(p[:, 0], p[:, 1]) << SHIFT) | np.maximum(p[:, 0], p[:, 1])


class LFCache:
    def __init__(self, path):
        self.path = path; os.makedirs(path, exist_ok=True)
        self.n_lookups = 0; self.n_computed = 0; self.compute_seconds = 0.0; self._load()

    def _load(self):
        ks, nm, ni = [], [], []
        for f in sorted(glob.glob(os.path.join(self.path, "chunk_*.npz"))):
            z = np.load(f); ks.append(z["key"]); nm.append(z["n_matches"]); ni.append(z["n_inliers"])
        if ks:
            k = np.concatenate(ks); o = np.argsort(k, kind="stable"); k = k[o]
            assert len(k) == len(np.unique(k)), "duplicate keys across chunk files"
            self.key, self.n_matches, self.n_inliers = k, np.concatenate(nm)[o], np.concatenate(ni)[o]
        else:
            self.key, self.n_matches, self.n_inliers = np.zeros(0, np.int64), np.zeros(0, np.int32), np.zeros(0, np.int32)

    def lookup(self, keys):
        """-> (n_inliers int32 (n,), found bool (n,))"""
        keys = np.asarray(keys, np.int64)
        i = np.searchsorted(self.key, keys); i[i >= len(self.key)] = 0
        found = (len(self.key) > 0) & (self.key[i] == keys) if len(self.key) else np.zeros(len(keys), bool)
        return np.where(found, self.n_inliers[i] if len(self.key) else 0, 0).astype(np.int32), found

    def ensure(self, pairs):
        """compute (by the matcher subprocess) every image pair of `pairs` that the cache does not hold; returns once all are present"""
        keys = np.unique(keys_of(pairs)); _, found = self.lookup(keys); miss = keys[~found]
        if len(miss) == 0:
            return 0
        tag = hashlib.sha256(miss.tobytes()).hexdigest()[:12]; todo = os.path.join(self.path, f"todo_{tag}.npy")
        np.save(todo, np.stack([miss >> SHIFT, miss & ((1 << SHIFT) - 1)], 1))
        t = time.time(); print(f"[lf] matching {len(miss)} missing image pairs ({len(keys)} needed) with the LF0 matcher subprocess", flush=True)
        script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "partner_v", "lf_match_pairs.py")
        r = subprocess.run([sys.executable, "-u", script, "--pairs", todo, "--cache", self.path], env=dict(os.environ, PYTHONHASHSEED="0"))
        assert r.returncode == 0, f"matcher subprocess failed ({r.returncode})"
        self._load(); _, found = self.lookup(keys); assert found.all(), "matcher left pairs unmatched"
        os.remove(todo); self.n_computed += len(miss); self.compute_seconds += time.time() - t
        print(f"[lf] matched {len(miss)} pairs in {time.time() - t:.0f} s ({len(miss) / max(time.time() - t, 1e-9):.2f} pairs/s)", flush=True)
        return len(miss)

    def column(self, medoid_pairs):
        """log1p(n_inliers) of image pairs (n, 2); every pair must be in the cache (call ensure first)"""
        v, found = self.lookup(keys_of(medoid_pairs)); assert found.all(), "pair missing from the LF cache"
        self.n_lookups += len(v)
        return np.log1p(v.astype(np.float64))

    def stats(self):
        return dict(path=self.path, cache_pairs=int(len(self.key)), lookups=int(self.n_lookups), computed_in_run=int(self.n_computed), compute_seconds=round(self.compute_seconds, 1))


def upgrade_history(hist, logd, epoch_of_cycle, cache):
    """7-column History (rows asked before the flag was on) -> 8 columns: the feature of every row = the medoid image pair of its question.  Row order of cycle c =
    the in_pool questions of that cycle in order (questions_epoch<E>.jsonl in `logd`); counts and answers are checked."""
    from infra.merge_fuse import History
    if hist.X.shape[1] != 7:
        return hist
    col = np.zeros(len(hist))
    for c in sorted(set(hist.cyc.tolist())):
        q = [json.loads(l) for l in open(os.path.join(logd, f"questions_epoch{epoch_of_cycle(c)}.jsonl"))]
        q = [x for x in q if x["in_pool"]]; rows = np.where(hist.cyc == c)[0]
        assert len(rows) == len(q), f"history rows of cycle {c} ({len(rows)}) != in_pool questions ({len(q)})"
        assert (np.array([x["answer"] for x in q], int) == hist.y[rows]).all(), "history answers differ from the question log"
        pr = np.array([[x["img_a"], x["img_b"]] for x in q], np.int64); cache.ensure(pr); col[rows] = cache.column(pr)
    return History(np.hstack([hist.X, col[:, None]]), hist.sp, hist.y, hist.cyc)
