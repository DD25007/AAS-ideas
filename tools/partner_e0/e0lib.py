"""Phase E0 shared code (CPU).  State = a D1 seed's epoch-50 pool (features, final labels P, epoch-40 C0 constraints), the DINOv2 pool cache of D3, the species of each image.
Units, centroids, medoids, candidate rule and the question loop are those of the as-implemented D3 arms (infra/merge_oracle.py: unit_geometry, order_pairs, ask); the loop is
copied here (`DynLoop`) only so that the order of the not-yet-asked candidates can be re-planned every 250 answers (FUSE); with a fixed order it must reproduce `ask` exactly
(checked in run_e0.py).  Ground truth enters only through `gt[a] == gt[b]` in the answer step (or `forced_answers`)."""
import os, sys, json, hashlib, collections, csv
sys.path.insert(0, "/storage/dd25007/AAS-ideas"); sys.path.insert(0, "/storage/dd25007/AAS-ideas/tools/partner_d1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np
from infra import merge_oracle as MO
import sim_d1
from sim_d1 import make_state, load_constraints, pool_meta, OUT as D1OUT, PRIMARY, UF

E0 = "/bhallukah/dd25007/phaseE0"
DINO = "/bhallukah/dd25007/phaseD3/dino_pool.npy"
QS = (1250, 2500, 3750, 5000)


def dino_sha():
    return json.load(open(DINO + ".json"))["npy_sha256"]


def load_state(s, with_rerank=False):
    meta = pool_meta(); G, dset = meta["G"], meta["dset"]
    ml, cl = load_constraints(s)
    P = np.load(f"{D1OUT}/P_s{s}.npy"); feat = np.load(f"{D1OUT}/feat_s{s}.npy")
    S = make_state(P, G, dset, feat, ml, cl)
    gt = np.unique(G, return_inverse=True)[1]; ds_names = sorted(set(dset.tolist())); ds = np.unique(dset, return_inverse=True)[1]
    rows = list(csv.DictReader(open("/bhallukah/dd25007/phaseA/pool_sorted.csv")))
    assert len(rows) == len(dset) and all(r["dataset"] == d for r, d in zip(rows[:2000], dset[:2000])) and all(r["dataset"] == d for r, d in zip(rows, dset))
    species_img = np.array([r["species"] for r in rows])
    dino = np.load(DINO)
    st = dict(s=s, P=P, feat=feat, ml=ml, cl=cl, S=S, G=G, gt=gt, dset=dset, ds=ds, ds_names=ds_names, species_img=species_img, dino=dino)
    g = MO.unit_geometry(P, feat, ds); st["g"] = g
    members = g["members"]; U = g["U"]
    st["usp"] = np.array([collections.Counter(species_img[m].tolist()).most_common(1)[0][0] for m in members])     # unit species = majority species
    dc = np.stack([dino[m].mean(0) for m in members]); dc /= np.linalg.norm(dc, axis=1, keepdims=True)
    st["dc"] = dc
    st["cm"] = g["cent"] @ g["cent"].T            # memory-bank centroid cosine
    st["cd"] = dc @ dc.T                          # DINOv2 centroid cosine
    st["size"] = np.array([len(m) for m in members])
    if with_rerank:
        st["rerank"] = np.load(f"{E0}/rerank_s{s}.npy", mmap_mode="r")
    return st


def neighbours(sim, udom, k):
    """for each unit its k nearest same-dataset units by `sim` (stable order, ties by unit index) -> list of int arrays"""
    U = sim.shape[0]; out = []
    for u in range(U):
        same = np.where((udom == udom[u]) & (np.arange(U) != u))[0]
        out.append(same[np.argsort(-sim[u, same], kind="stable")[:k]])
    return out


def full_ranks(sim, udom):
    """rank[u][v] (1 = nearest) of v in u's list over all same-dataset units, as a dict-free dense int32 matrix (0 where not comparable)"""
    U = sim.shape[0]; R = np.zeros((U, U), np.int32)
    for u in range(U):
        same = np.where((udom == udom[u]) & (np.arange(U) != u))[0]
        o = same[np.argsort(-sim[u, same], kind="stable")]
        R[u, o] = np.arange(1, len(o) + 1)
    return R


def pair_set(nb):
    c = set()
    for u, vs in enumerate(nb):
        for v in vs.tolist(): c.add((min(u, v), max(u, v)))
    return c


def min_linkage(st, pairs):
    """min rerank distance over image pairs of two units, for each (u, v) in `pairs` (array n x 2).  Rows of the pool rerank matrix are read once per unit."""
    D = st["rerank"]; members = st["g"]["members"]
    out = np.zeros(len(pairs), np.float32)
    by_u = collections.defaultdict(list)
    for i, (u, v) in enumerate(pairs.tolist()): by_u[u].append(i)
    for u, idxs in by_u.items():
        rows = D[np.sort(members[u])]                       # (|u|, N) read once
        for i in idxs:
            v = pairs[i, 1]
            out[i] = rows[:, members[v]].min()
    return out


# ---------------------------------------------------------------------------------------------------------------- question loop
class DynLoop:
    """The loop of infra/merge_oracle.ask (closure over images and over units) with an order that can be replaced between answers.
    order: sequence of (A, B, pair_id).  `answer(A, B)` is the medoid-pair question; GT only here."""

    def __init__(self, st, forced=None):
        g = st["g"]; self.st = st; self.g = g; self.medoid = g["medoid"]; self.U = g["U"]; self.unit = g["unit"]; self.gt = st["gt"]; self.ds = st["ds"]
        self.iuf = MO._UF(len(st["P"])); self.blocks = collections.defaultdict(set)
        for a, b in st["ml"]:
            if a != b:
                ra, rb = self.iuf.find(a), self.iuf.find(b)
                if ra != rb: self.iuf.p[rb] = ra
        for a, b in st["cl"]:
            ra, rb = self.iuf.find(a), self.iuf.find(b)
            if ra != rb: self.blocks[ra].add(rb); self.blocks[rb].add(ra)
        self.cuf = MO._UF(self.U); self.cblocks = collections.defaultdict(set)
        self.answers = []                       # (a, b, same, pair_id)
        self.forced = forced; self.free = 0; self.skipped = 0
        self.snap = {}

    def step(self, A, B, pid):
        """one candidate pair; returns True if a question was asked"""
        cuf, cblocks, iuf, blocks, medoid = self.cuf, self.cblocks, self.iuf, self.blocks, self.medoid
        ca, cb = cuf.find(A), cuf.find(B)
        if ca == cb: return False
        if cb in cblocks[ca]: self.skipped += 1; return False
        a, b = int(medoid[A]), int(medoid[B]); ra, rb = iuf.find(a), iuf.find(b)
        if ra == rb:
            cuf.p[cb] = ca; self.free += 1
            for z in cblocks[cb]: cblocks[z].discard(cb); cblocks[z].add(ca); cblocks[ca].add(z)
            cblocks.pop(cb, None); return False
        if rb in blocks[ra]: self.skipped += 1; return False
        same = bool(self.gt[a] == self.gt[b]) if self.forced is None else bool(self.forced[len(self.answers)])
        self.answers.append((a, b, same, pid))
        if same:
            iuf.p[rb] = ra; blocks[ra] |= blocks.pop(rb, set())
            for z in blocks[ra]: blocks[z].discard(rb); blocks[z].add(ra)
            cuf.p[cb] = ca
            for z in cblocks[cb]: cblocks[z].discard(cb); cblocks[z].add(ca); cblocks[ca].add(z)
            cblocks.pop(cb, None)
        else:
            blocks[ra].add(rb); blocks[rb].add(ra); cblocks[ca].add(cb); cblocks[cb].add(ca)
        return True

    def snapshot(self, q):
        st = self.st; S = st["S"]; U = self.U
        comp = np.array([self.cuf.find(x) for x in range(U)])[self.unit]
        m = S["frag_counts"](comp)
        rec = {x: int(sum(S["m0"][g_] - m[g_] for g_ in np.unique(S["G"][S["dsi"][x]]))) for x in st["ds_names"]}
        dsn = {x: 0 for x in st["ds_names"]}; wd = {x: 0 for x in st["ds_names"]}
        for a, b, same, _ in self.answers:
            n = st["ds_names"][int(self.ds[a])]; dsn[n] += 1; wd[n] += int(not same)
        self.snap[q] = dict(queries=len(self.answers), wasted=sum(1 for x in self.answers if not x[2]), recovered=rec, asked_by_ds=dsn, wasted_by_ds=wd, free=self.free)

    def run(self, order, qmax=5000, replan=None, replan_every=250, replan_after=1250):
        """order: list of (A, B, pid).  replan(answers) -> new order (list) of the not-yet-asked pairs, called when len(answers) hits replan_after, +replan_every, ..."""
        i = 0; qs = list(QS); next_plan = replan_after
        while len(self.answers) < qmax:
            if i >= len(order): break
            A, B, pid = order[i]; i += 1
            asked = self.step(A, B, pid)
            if asked:
                n = len(self.answers)
                while qs and n >= qs[0]: self.snapshot(qs.pop(0))
                if replan is not None and n >= next_plan and n < qmax:
                    order = replan(self.answers); i = 0; next_plan += replan_every
        for q in qs: self.snapshot(q)         # exhausted before q (not expected)
        return self.snap


def static_order(st, mode):
    """the D3 / D2 orders (B = centroid20, R_DINO = dino20, ORACLE = oracle20) as (A, B, pid) lists, via infra/merge_oracle.order_pairs"""
    g = st["g"]
    ident = [set(st["gt"][m].tolist()) for m in g["members"]] if mode == "oracle20" else None
    iu0, iu1, o, n_first, n_cand, _ = MO.order_pairs(g, 20, mode, dino=st["dino"] if mode == "dino20" else None, ident=ident)
    return [(int(a), int(b), k) for k, (a, b) in enumerate(zip(iu0[o].tolist(), iu1[o].tolist()))]
