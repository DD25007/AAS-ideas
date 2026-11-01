"""Phase CR library (CPU only).  Imports `infra` from THIS worktree first (so the K harness `klib` uses it), then the K harness unchanged (tools/partner_k/klib.py of this worktree;
klib itself still reads e2lib from the K worktree path, same commit babed51).  Ground truth is used only to answer questions (inside klib) and in the metrics."""
import sys, os, json, time, collections
CR = "/storage/dd25007/AAS-ideas-cr"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, CR)
import infra.merge_fuse, infra.merge_oracle                       # before klib / e2lib put another checkout on the path
sys.path.insert(0, CR + "/tools/partner_k")
import numpy as np
import klib as KL
from klib import MF, MO

OUT = "/bhallukah/dd25007/phaseCR"; os.makedirs(OUT, exist_ok=True)
STATES = KL.STATES
SEA = "SeaStarReID2023"


def cpu_seconds():
    t = os.times(); return t.user + t.system + t.children_user + t.children_system


# ------------------------------------------------------------------ addendum 1: holdings, candidate views, nested forest
from threadpoolctl import threadpool_limits
CLASSES = ("1-1", "1-many", "many-many")


def size_class(sa, sb):
    n1 = int(sa == 1) + int(sb == 1)
    return CLASSES[0] if n1 == 2 else CLASSES[1] if n1 == 1 else CLASSES[2]


class Holdings:
    """which units hold which GT identity (non-duplicate-file images only; addendum 1 item 1)"""

    def __init__(self, S):
        P = S.P; keep = ~P["dup"]; U = S.U
        key = P["gt"][keep].astype(np.int64) * U + S.unit[keep]; uk, cnt = np.unique(key, return_counts=True)
        ids, us = uk // U, uk % U
        self.hold = [dict() for _ in range(U)]; self.ident = collections.defaultdict(list)
        for i, u, c in zip(ids.tolist(), us.tolist(), cnt.tolist()):
            self.hold[u][i] = c; self.ident[i].append((u, c))
        first_img = {}
        for img in np.where(keep)[0]: first_img.setdefault(int(P["gt"][img]), int(P["ds"][img]))
        self.ident_ds = first_img
        self.multi = {i: v for i, v in self.ident.items() if len(v) >= 2}
        self.N = sum(len(v) - 1 for v in self.multi.values()); self.n_ds = len(P["ds_names"])
        self.N_by_ds = np.zeros(self.n_ds, int)
        for i, v in self.multi.items(): self.N_by_ds[first_img[i]] += len(v) - 1

    def edges_by_identity(self, pairs):
        """pairs (n,2) unit pairs -> {identity: [(u, v)]} for the pairs whose two units hold a common identity (only identities with >= 2 units)"""
        out = collections.defaultdict(list); hold = self.hold
        for u, v in np.asarray(pairs).tolist():
            hu, hv = hold[u], hold[v]
            if len(hu) > len(hv): hu, hv = hv, hu
            for i in hu:
                if i in hv: out[i].append((u, v))
        return out


def _comps(units, edges):
    parent = {u: u for u in units}
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for u, v in edges:
        ru, rv = find(u), find(v)
        if ru != rv: parent[rv] = ru
    return {u: find(u) for u in units}


def _rep(members, cnt):
    return max(members, key=lambda u: (cnt[u], -u))


def forest(H, size, cand_edges, ask_edges=None):
    """addendum 1 items 5 and 7.  cand_edges / ask_edges: {identity: [(u, v)]}.  -> per dataset dict(a, b, c, N, classes {part: {class: n}}), fragment coverage (a-level only)"""
    n = H.n_ds; res = {p: np.zeros(n, int) for p in "abc"}; cls = {p: {c: np.zeros(n, int) for c in CLASSES} for p in "abc"}
    frag_tot = np.zeros(n, int); frag_cov = np.zeros(n, int)
    for i, uc in H.multi.items():
        d = H.ident_ds[i]; units = [u for u, _ in uc]; cnt = dict(uc)
        ce = cand_edges.get(i, []); ae = ask_edges.get(i, []) if ask_edges is not None else []
        ce_all = ce + ae
        rc = _comps(units, ce_all); ra = _comps(units, ae)
        main = _rep(units, cnt)
        # fragment coverage (E0 style): a non-main unit with a candidate edge
        touched = set(); [touched.update(e) for e in ce_all]
        frag_tot[d] += len(units) - 1; frag_cov[d] += sum(1 for u in units if u != main and u in touched)
        by_c = collections.defaultdict(list); by_a = collections.defaultdict(list)
        for u in units: by_c[rc[u]].append(u); by_a[ra[u]].append(u)
        rep_c = {r: _rep(m, cnt) for r, m in by_c.items()}; rep_a = {r: _rep(m, cnt) for r, m in by_a.items()}
        for r, m in by_a.items():                                                   # (c): non-representatives of asked components
            for u in m:
                if u != rep_a[r]: res["c"][d] += 1; cls["c"][size_class(size[u], size[rep_a[r]])][d] += 1
        for r, m in by_c.items():                                                   # (b): asked components inside a candidate component
            top = rep_c[r]
            for ar in {ra[u] for u in m}:
                if rep_a[ar] != top and ra[top] != ar:
                    res["b"][d] += 1; cls["b"][size_class(size[rep_a[ar]], size[top])][d] += 1
            if r != rc[main]: res["a"][d] += 1; cls["a"][size_class(size[top], size[main])][d] += 1
    return dict(a=res["a"], b=res["b"], c=res["c"], N=H.N_by_ds.copy(), classes=cls, frag_tot=frag_tot, frag_cov=frag_cov)


def implied_mask(S, Q, pairs):
    """True where the pair is implied at round start (medoid images already ML-connected, or their components CL-blocked); no mutation (addendum 1 item 3)"""
    med = S.medoid; f = Q.iuf.find; bl = Q.blocks
    ra = np.array([f(int(med[a])) for a in pairs[:, 0]]); rb = np.array([f(int(med[b])) for b in pairs[:, 1]])
    same = ra == rb
    blocked = np.array([(rb[i] in bl[ra[i]]) if ra[i] in bl else False for i in range(len(pairs))])
    return same | blocked, same, blocked


def centroid_sims(S):
    """memory-bank and DINOv2 unit-centroid cosines exactly as _ask_fuse (single-threaded BLAS)"""
    with threadpool_limits(limits=1):
        g = S.g; dino = S.P["dino"]
        dc = np.stack([dino[m].mean(0) for m in g["members"]]); dc /= np.linalg.norm(dc, axis=1, keepdims=True)
        return g["cent"] @ g["cent"].T, dc @ dc.T, dc


def to_pairs(nb_lists, k):
    """symmetrised pair set of the k-prefixes of several neighbour lists -> sorted (n,2) array"""
    c = set()
    for nb in nb_lists:
        c |= MF.pair_set([x[:k] for x in nb])
    return np.array(sorted(c), dtype=np.int64).reshape(-1, 2)
