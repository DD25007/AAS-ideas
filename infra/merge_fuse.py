"""FUSE* merge questions (Phase E1; default OFF -- nothing here runs unless --merge-queries fuse_u | fuse_sel is given).  Code of tools/partner_e0 (FUSE / FUSE_U) moved
into the training path, with the question loop of infra/merge_oracle.ask (closure over images and over units, medoid questions inside the unit's majority dataset).

  --merge-queries fuse_u     candidates = union of every unit's 20 nearest same-dataset units by memory-bank centroid and by DINOv2 centroid; the first 1,250 answers of a RUN
                             are asked in R_DINO order (merge_oracle 'dino20' order); from then on the not-yet-asked candidate pairs are ordered by P(same) of an answer-fitted
                             logistic scorer (one model per species with >= 30 answers of each class, a pooled model with a species indicator for the others), refitted every 250
                             answers on ALL answers the run has received so far (accumulated across cycles).  Features are label-free; the only supervision is the answers.
  --merge-queries fuse_sel   as fuse_u, plus the E1.0 safeguard: at every refit, each species with >= 30 answers of each class uses the scorer with the highest 5-fold
                             out-of-fold AUC on its own answers among {full logistic model, DINOv2 cosine alone, memory-bank cosine alone}.
  --merge-routing yield      (needs a fuse mode and --human-pair-cap) the number of questions of a cycle is B_k = floor((cap - consumed - R_k) / (5 - k)), asked in batches of 250;
                             the first batch is always asked, then the next while the last batch's share of 'same' >= s_k = the share of 'same' among ConSam's own answers of the cycle.
                             Under routing the later cycles' merge questions are NOT reserved in the ConSam budget (the formula leaves R_k for ConSam instead).

  --merge-order macro_norm   (Phase CR-E; needs a fuse mode; default `p` = the order above, unchanged) from merge cycle 2 on, the not-yet-asked candidate pair asked next is the one
                             with the largest  P * |comp(A)| * |comp(B)| / M_d  (P = the current scorer probability, refitted every 250 answers; |comp| = size in images of the
                             transitive-closure component of the unit, recomputed after every answer; M_d = sum over the dataset's candidate pairs of P0 * |A| * |B| with the round-start
                             P0 and round-start unit sizes, constant during the round).  Same formula as tools/partner_cr/sim.py arm 'cr2'.  No ground truth in the score.
                             Cycle 1 (the R_DINO warm-up) and every cycle with the flag off are untouched.

  --merge-lf DIR            (Phase V1; default off) 8th scorer feature log1p(RANSAC inliers) of the two units' medoid images (infra/lf_feature.py, LF0 matcher); DIR = the image-pair cache.
                             Acts from the first cycle the scorer is used (R1 never uses it: its 1,250 questions are all asked in R_DINO order); answered pairs of earlier cycles get the feature too.

Ground truth enters only through `gt[a] == gt[b]` in the answer step (or `forced_answers`, an offline test hook).  Nothing here uses a random number generator except the
fixed-seed fold split of the E1.0 AUC (random_state=0).
"""
import collections
import hashlib
import json
import pickle

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from infra import merge_oracle as MO

MODES = ("fuse_u", "fuse_sel")
FEATURES = ["cos_mem", "cos_dino", "log_rank_mem", "log_rank_dino", "log_size_min", "log_size_max", "minlink_rerank"]
COS_MEM, COS_DINO = 0, 1
FIRST_N = 1250                     # answers asked in R_DINO order before the first fit (per run, not per cycle)
EVERY = 250                        # refit / routing batch
# ConSam pairs the LATER cycles will need (C_cut means, D4); key = AL cycle k.  Cycle 0 is used by the smoke test only (merge step forced at cycle 0).
R_RES = {0: 25176, 1: 14719, 2: 7025, 3: 2723, 4: 0}
N_CYCLES = 5
SPECIES_DEFAULT = "/bhallukah/dd25007/phaseE1/pool_species.npy"
ORDERS = ("p", "macro_norm")
MACRO_FIRST_CYCLE = 2              # --merge-order macro_norm acts from this AL cycle on (cycle 1 keeps the R_DINO warm-up order)


# ------------------------------------------------------------------ pool species
def load_species(path, paths):
    """per-image species of the training pool (rows in the pool order of train_al), checked against the sidecar's sha of the path list"""
    side = json.load(open(path + ".json"))
    sp = np.load(path)
    assert hashlib.sha256(open(path, "rb").read()).hexdigest() == side["npy_sha256"], "species cache does not match its recorded sha"
    psha = hashlib.sha256("\n".join(paths).encode()).hexdigest()
    assert sp.shape[0] == len(paths) and psha == side["paths_sha256"], "species cache rows are not the training pool order"
    return sp, {"species_cache": path, "species_cache_sha256": side["npy_sha256"]}


def unit_species(members, species_img):
    return np.array([collections.Counter(species_img[m].tolist()).most_common(1)[0][0] for m in members])


# ------------------------------------------------------------------ candidates and features (copy of tools/partner_e0/e0lib.py, numpy rerank matrix)
def neighbours(sim, udom, k):
    """for each unit its k nearest same-dataset units by `sim` (stable order, ties by unit index)"""
    U = sim.shape[0]
    out = []
    for u in range(U):
        same = np.where((udom == udom[u]) & (np.arange(U) != u))[0]
        out.append(same[np.argsort(-sim[u, same], kind="stable")[:k]])
    return out


def full_ranks(sim, udom):
    """rank[u][v] (1 = nearest) of v in u's list over all same-dataset units; 0 where not comparable"""
    U = sim.shape[0]
    R = np.zeros((U, U), np.int32)
    for u in range(U):
        same = np.where((udom == udom[u]) & (np.arange(U) != u))[0]
        o = same[np.argsort(-sim[u, same], kind="stable")]
        R[u, o] = np.arange(1, len(o) + 1)
    return R


def pair_set(nb):
    c = set()
    for u, vs in enumerate(nb):
        for v in vs.tolist():
            c.add((min(u, v), max(u, v)))
    return c


def min_linkage(D, members, pairs):
    """min rerank distance over image pairs of two units, for each (u, v) of `pairs` (n x 2)"""
    out = np.zeros(len(pairs), np.float32)
    by_u = collections.defaultdict(list)
    for i, (u, v) in enumerate(pairs.tolist()):
        by_u[u].append(i)
    for u, idxs in by_u.items():
        rows = D[np.sort(members[u])]
        for i in idxs:
            out[i] = rows[:, members[pairs[i, 1]]].min()
    return out


def build_features(cm, cd, R_mem, R_dino, size, pairs, minlink):
    u, v = pairs[:, 0], pairs[:, 1]
    rm = np.minimum(R_mem[u, v], R_mem[v, u])
    rd = np.minimum(R_dino[u, v], R_dino[v, u])
    assert (rm > 0).all() and (rd > 0).all()
    return np.stack([cm[u, v], cd[u, v], np.log(rm), np.log(rd), np.log(np.minimum(size[u], size[v])), np.log(np.maximum(size[u], size[v])), minlink], 1).astype(np.float64)


# ------------------------------------------------------------------ the scorer
class Fuse:
    """P(same) scorer.  `fit(X, sp, y)` gets feature rows, their species and the answers; `scores(X, sp)` gets nothing else: no ground-truth parameter anywhere.
    selection 'full'  = FUSE_U of E0 (species model, else pooled);  'sel' = FUSE_U-SEL of E1.0 (per species the best of full / DINOv2 cosine / memory-bank cosine by OOF AUC)."""

    def __init__(self, sp_list, selection="full", min_per_class=30, C=1.0, folds=5):
        assert selection in ("full", "sel")
        self.sp_list = sorted(sp_list); self.selection = selection; self.min_per_class = min_per_class; self.C = C; self.folds = folds
        self.models = {}; self.kind = {}; self.pooled = None; self.last_fit = None

    def _lr(self):
        return LogisticRegression(C=self.C, max_iter=2000, solver="lbfgs")

    def _oof_auc_full(self, Xs, ys):
        oof = np.zeros(len(ys))
        for tr, te in StratifiedKFold(self.folds, shuffle=True, random_state=0).split(Xs, ys):
            sc = StandardScaler().fit(Xs[tr])
            oof[te] = self._lr().fit(sc.transform(Xs[tr]), ys[tr]).predict_proba(sc.transform(Xs[te]))[:, 1]
        return float(roc_auc_score(ys, oof))

    def fit(self, X, sp, y):
        X = np.asarray(X); sp = np.asarray(sp); y = np.asarray(y, int)
        with threadpool_limits(limits=1):
            sc = StandardScaler().fit(X)
            oh = lambda spp: np.stack([(spp == s).astype(float) for s in self.sp_list], 1)
            pm = self._lr().fit(np.hstack([sc.transform(X), oh(sp)]), y)
            self.pooled = (sc, pm); self.models = {}; self.kind = {}
            info = {"n_answers": int(len(y)), "species": {}}
            for s in self.sp_list:
                m = sp == s; ns, nd = int((y[m] == 1).sum()), int((y[m] == 0).sum())
                if min(ns, nd) < self.min_per_class:
                    self.kind[s] = "pooled"; info["species"][s] = dict(model="pooled", scorer="pooled", n_same=ns, n_diff=nd)
                    continue
                Xs, ys = X[m], y[m]
                d = dict(model="species", n_same=ns, n_diff=nd)
                choice = "full"
                if self.selection == "sel":
                    auc = {"full": self._oof_auc_full(Xs, ys), "dino": float(roc_auc_score(ys, Xs[:, COS_DINO])), "mem": float(roc_auc_score(ys, Xs[:, COS_MEM]))}
                    d["auc"] = {k: round(v, 4) for k, v in auc.items()}
                    choice = max(auc, key=lambda k: (auc[k], -["full", "dino", "mem"].index(k)))      # highest AUC; a tie goes to full, then dino
                if choice == "full":
                    sc_s = StandardScaler().fit(Xs); mod = self._lr().fit(sc_s.transform(Xs), ys)
                    d["coef"] = dict(zip(FEATURES + (["log1p_inliers"] if X.shape[1] == len(FEATURES) + 1 else []), mod.coef_[0].round(3).tolist())); d["intercept"] = round(float(mod.intercept_[0]), 3)
                else:                                                                                  # one-feature logistic calibration: P(same) comparable across species
                    col = COS_DINO if choice == "dino" else COS_MEM
                    sc_s = StandardScaler().fit(Xs[:, [col]]); mod = self._lr().fit(sc_s.transform(Xs[:, [col]]), ys)
                    d["coef"] = {FEATURES[col]: round(float(mod.coef_[0][0]), 3)}; d["intercept"] = round(float(mod.intercept_[0]), 3)
                self.models[s] = (sc_s, mod, choice); self.kind[s] = choice; d["scorer"] = choice
                info["species"][s] = d
            names = FEATURES + (["log1p_inliers"] if X.shape[1] == len(FEATURES) + 1 else [])
            info["pooled_coef"] = dict(zip(names + ["sp=" + s for s in self.sp_list], pm.coef_[0].round(3).tolist()))
        self.last_fit = info
        return info

    def scores(self, X, sp):
        X = np.asarray(X); sp = np.asarray(sp); out = np.zeros(len(X))
        with threadpool_limits(limits=1):
            sc, pm = self.pooled
            for s in self.sp_list:
                m = sp == s
                if not m.any():
                    continue
                if s in self.models:
                    sc_s, mod, choice = self.models[s]
                    Xm = X[m] if choice == "full" else X[m][:, [COS_DINO if choice == "dino" else COS_MEM]]
                    out[m] = mod.predict_proba(sc_s.transform(Xm))[:, 1]
                else:
                    oh = np.zeros((int(m.sum()), len(self.sp_list))); oh[:, self.sp_list.index(s)] = 1
                    out[m] = pm.predict_proba(np.hstack([sc.transform(X[m]), oh]))[:, 1]
        return out

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump({"sp_list": self.sp_list, "selection": self.selection, "pooled": self.pooled, "models": self.models, "kind": self.kind, "info": self.last_fit, "features": FEATURES}, f)


# ------------------------------------------------------------------ accumulated answers (feature rows of every pair asked so far in the run)
class History:
    def __init__(self, X=None, sp=None, y=None, cyc=None):
        self.X = np.zeros((0, len(FEATURES))) if X is None else X; self.sp = np.array([], dtype="<U32") if sp is None else sp
        self.y = np.zeros(0, int) if y is None else y; self.cyc = np.zeros(0, int) if cyc is None else cyc

    def __len__(self):
        return len(self.y)

    def extended(self, X, sp, y, cyc):
        return History(np.vstack([self.X, X]), np.concatenate([self.sp, np.asarray(sp, dtype="<U32")]), np.concatenate([self.y, np.asarray(y, int)]), np.concatenate([self.cyc, np.full(len(y), cyc, int)]))

    def save(self, path):
        import os
        tmp = path + ".tmp.npz"
        np.savez(tmp, X=self.X, sp=self.sp, y=self.y, cyc=self.cyc)
        os.replace(tmp, path)

    @staticmethod
    def load(path):
        z = np.load(path)
        return History(z["X"], z["sp"], z["y"], z["cyc"])


# ------------------------------------------------------------------ the question loop
class Questioner:
    """loop body of infra/merge_oracle.ask for one candidate pair (closure over images and over units); same bookkeeping, order supplied by the caller"""

    def __init__(self, g, n_images, ml_pairs, cl_pairs, gt, forced=None):
        self.g = g; self.medoid = g["medoid"]; self.gt = gt; self.forced = forced
        self.iuf = MO._UF(n_images); self.blocks = collections.defaultdict(set)
        for a, b in ml_pairs:
            if a != b:
                ra, rb = self.iuf.find(a), self.iuf.find(b)
                if ra != rb:
                    self.iuf.p[rb] = ra
        for a, b in cl_pairs:
            ra, rb = self.iuf.find(a), self.iuf.find(b)
            if ra != rb:
                self.blocks[ra].add(rb); self.blocks[rb].add(ra)
        self.cuf = MO._UF(g["U"]); self.cblocks = collections.defaultdict(set)
        self.n = 0; self.free = 0; self.skipped = 0

    def step(self, A, B):
        """-> (a, b, same) if a question was asked, else None"""
        cuf, cblocks, iuf, blocks, medoid = self.cuf, self.cblocks, self.iuf, self.blocks, self.medoid
        ca, cb = cuf.find(A), cuf.find(B)
        if ca == cb:
            return None
        if cb in cblocks[ca]:
            self.skipped += 1; return None
        a, b = int(medoid[A]), int(medoid[B]); ra, rb = iuf.find(a), iuf.find(b)
        if ra == rb:
            cuf.p[cb] = ca; self.free += 1
            for z in cblocks[cb]:
                cblocks[z].discard(cb); cblocks[z].add(ca); cblocks[ca].add(z)
            cblocks.pop(cb, None)
            return None
        if rb in blocks[ra]:
            self.skipped += 1; return None
        same = bool(self.gt[a] == self.gt[b]) if self.forced is None else bool(self.forced[self.n])
        self.n += 1
        if same:
            iuf.p[rb] = ra; blocks[ra] |= blocks.pop(rb, set())
            for z in blocks[ra]:
                blocks[z].discard(rb); blocks[z].add(ra)
            cuf.p[cb] = ca
            for z in cblocks[cb]:
                cblocks[z].discard(cb); cblocks[z].add(ca); cblocks[ca].add(z)
            cblocks.pop(cb, None)
        else:
            blocks[ra].add(rb); blocks[rb].add(ra); cblocks[ca].add(cb); cblocks[cb].add(ca)
        return a, b, same


def routing_budget(cap, consumed, k):
    """B_k = floor((cap - consumed - R_k) / (5 - k)), never negative"""
    return max(0, (int(cap) - int(consumed) - R_RES[int(k)]) // (N_CYCLES - int(k)))


def _ask_fuse(labels, feats, ml_pairs, cl_pairs, gt, ds, ds_names, species_img, rerank, dino, history, q_max, selection="full", route=None, forced_answers=None, k_nn=20, cycle=0, dump=None, merge_order="p", lf=None, first_n=None, every=None):
    """-> dict(answers [(a, b, same)], stats, qlog, history (extended by this cycle's answers), model (final fit on history + this cycle), fits (every refit), routing).
    labels (N,) int, feats (N, D) float32 memory bank, gt (N,) int, ds (N,) int dataset index, ds_names list, species_img (N,) str, rerank (N, N) float32 numpy,
    dino (N, 1024) float32, history: History of earlier cycles.  q_max = number of questions (M_FU) or B_k (routing).
    route = None or dict(s_k=<share of same among ConSam's answers this cycle>): batches of 250, stop when the last batch's same-rate < s_k.
    merge_order 'p' (default) | 'macro_norm' (acts when cycle >= MACRO_FIRST_CYCLE and the scorer is in use; see the module docstring).  Ground truth only in the answer step."""
    assert merge_order in ORDERS
    FN = FIRST_N if first_n is None else int(first_n); EV = EVERY if every is None else int(every)      # Phase W: --merge-warmup / --merge-refit (defaults = E1)
    g = MO.unit_geometry(labels, feats, ds)
    U, members, udom, medoid = g["U"], g["members"], g["udom"], g["medoid"]
    usp = unit_species(members, species_img)
    size = np.array([len(m) for m in members])
    dc = np.stack([dino[m].mean(0) for m in members]); dc /= np.linalg.norm(dc, axis=1, keepdims=True)
    cm = g["cent"] @ g["cent"].T; cd = dc @ dc.T
    # R_DINO order (merge_oracle 'dino20'): mem-20 candidates by DINOv2 cosine, then every other same-dataset pair in centroid order
    iu0, iu1, o, n_first, n_cand_mem, _ = MO.order_pairs(g, k_nn, "dino20", dino=dino)
    static = list(zip(iu0[o].tolist(), iu1[o].tolist()))
    # candidate universe = union of the two 20-nearest lists
    nb_mem, nb_dino = neighbours(cm, udom, k_nn), neighbours(cd, udom, k_nn)
    cand = pair_set(nb_mem) | pair_set(nb_dino)
    pairs = np.array(sorted(cand), dtype=np.int64)
    pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0], -cm[pairs[:, 0], pairs[:, 1]]))]      # centroid order, ties by index (the pool index order)
    ml_link = min_linkage(rerank, members, pairs)
    X = build_features(cm, cd, full_ranks(cm, udom), full_ranks(cd, udom), size, pairs, ml_link)
    if lf is not None:                                       # --merge-lf: 8th column, filled lazily (NaN until needed); assert the history has 8 columns too
        assert history.X.shape[1] == X.shape[1] + 1, "history must carry the LF column"
        X = np.hstack([X, np.full((len(X), 1), np.nan)])

    def need_lf(ids):
        ids = np.asarray(ids, dtype=np.int64)
        if lf is None or len(ids) == 0:
            return
        ids = ids[np.isnan(X[ids, -1])]
        if len(ids) == 0:
            return
        mp = np.stack([medoid[pairs[ids, 0]], medoid[pairs[ids, 1]]], 1)
        lf.ensure(mp); X[ids, -1] = lf.column(mp)
    sp_pair = usp[pairs[:, 0]]
    key2i = {(int(u), int(v)): i for i, (u, v) in enumerate(pairs.tolist())}
    sp_list = sorted(set(sp_pair.tolist()) | set(history.sp.tolist()))
    model = Fuse(sp_list, selection)
    if dump is not None:                                     # [dump-merge-state] copies only; nothing below reads them
        dump.update(cand_pairs=pairs.copy(), cand_X=X.copy(), cand_species=np.asarray(sp_pair).astype("<U32"), unit=np.asarray(g["unit"]).copy(), unit_dataset=np.asarray(udom).copy(),
                    unit_species=np.asarray(usp).astype("<U32"), unit_size=size.copy(), medoid=np.asarray(medoid).copy(), scores=[])

    Q = Questioner(g, len(labels), ml_pairs, cl_pairs, gt, forced_answers)
    answers, qlog, fits, cur_ids, cur_y, cur_sp = [], [], [], [], [], []
    scores_last = np.full(len(pairs), np.nan)
    asked_pool = np.zeros(len(pairs), bool)
    state = dict(phase="static", order=static, i=0, tail_from=n_first)
    batch_rates, stop = [], None
    # --merge-order macro_norm (CR-E): arrays for the dynamic argmax; None = the ordinary precomputed order
    mn = None
    if merge_order == "macro_norm" and int(cycle) >= MACRO_FIRST_CYCLE:
        mn = dict(A=pairs[:, 0], B=pairs[:, 1], dead=np.zeros(len(pairs), bool), Md=None, last=-1, roots=None, csz=None, n_ds=len(ds_names), eff=np.full(len(pairs), np.nan))

    def fit_now():
        need_lf(cur_ids)
        Xa = np.vstack([history.X, X[cur_ids]]) if cur_ids else history.X
        sa = np.concatenate([history.sp, np.asarray(cur_sp, dtype="<U32")]) if cur_ids else history.sp
        ya = np.concatenate([history.y, np.asarray(cur_y, int)]) if cur_ids else history.y
        info = model.fit(Xa, sa, ya); info["n_this_cycle"] = len(cur_y); info["cycle"] = int(cycle); fits.append(info)

    def replan():
        fit_now()
        rem = np.where(~asked_pool)[0]
        need_lf(rem)
        sc = model.scores(X[rem], sp_pair[rem])
        scores_last[rem] = sc
        if dump is not None:
            dump["scores"].append((len(answers), scores_last.copy()))
        if mn is not None:
            if mn["Md"] is None:                              # round-start M_d (sim.py arm 'cr2'): sum over the dataset's candidate pairs of P0*|A|*|B|, round-start sizes, constant in the round
                w0 = scores_last * size[mn["A"]] * size[mn["B"]]; da = udom[mn["A"]]
                mn["Md"] = np.bincount(da, weights=w0, minlength=mn["n_ds"])[da]
            state.update(phase="fuse", order=[], i=0)
        else:
            state.update(phase="fuse", order=[(int(pairs[i, 0]), int(pairs[i, 1])) for i in rem[np.argsort(-sc, kind="stable")]], i=0)

    def macro_pick():
        """index of the not-yet-asked, not-dead candidate pair with the largest P*|comp(A)|*|comp(B)|/M_d, or None (first index on ties, as np.argmax in sim.py)"""
        if mn["last"] != Q.n + Q.free:
            mn["last"] = Q.n + Q.free; mn["roots"] = np.array([Q.cuf.find(u) for u in range(U)]); mn["csz"] = np.bincount(mn["roots"], weights=size, minlength=U)
        w = mn["csz"][mn["roots"][mn["A"]]] * mn["csz"][mn["roots"][mn["B"]]]
        eff = scores_last * w / mn["Md"]
        mn["eff"] = eff
        eff = np.where(asked_pool | mn["dead"], -np.inf, eff)
        pi = int(np.argmax(eff))
        return pi if np.isfinite(eff[pi]) else None

    def tail():                                              # only if the whole candidate pool is exhausted: the D3 tail (all other same-dataset pairs, centroid order)
        for A, B in static[n_first:]:
            if (A, B) not in key2i:
                yield A, B

    if len(history) >= FN:
        replan()
    tail_it = None
    while len(answers) < q_max:
        pm = macro_pick() if (mn is not None and state["phase"] == "fuse") else None
        if pm is not None:
            A, B = int(pairs[pm, 0]), int(pairs[pm, 1])
        elif state["i"] >= len(state["order"]):
            if tail_it is None and state["phase"] == "fuse":
                tail_it = tail()
            if tail_it is None:
                stop = "exhausted"; break
            nxt = next(tail_it, None)
            if nxt is None:
                stop = "exhausted"; break
            A, B = nxt
        else:
            A, B = state["order"][state["i"]]; state["i"] += 1
        r = Q.step(A, B)
        if r is None:
            if pm is not None:
                mn["dead"][pm] = True
            continue
        a, b, same = r
        key = (min(A, B), max(A, B)); pi = key2i.get(key)
        n0 = len(answers)
        scorer = "R_DINO" if state["phase"] == "static" else model.kind.get(usp[A], "pooled")
        p = float(scores_last[pi]) if (state["phase"] == "fuse" and pi is not None and not np.isnan(scores_last[pi])) else None
        qlog.append(dict(cycle=int(cycle), batch=n0 // EV, n=n0, unit_a=int(A), unit_b=int(B), img_a=a, img_b=b, dataset=ds_names[int(udom[A])], species=str(usp[A]),
                         scorer=scorer, p_same=p, answer=bool(same), in_pool=pi is not None))
        if pm is not None:
            qlog[-1]["merge_order"] = "macro_norm"; qlog[-1]["eff"] = float(mn["eff"][pm])
        answers.append((a, b, same))
        if pi is not None:
            asked_pool[pi] = True; cur_ids.append(pi); cur_y.append(int(same)); cur_sp.append(sp_pair[pi])
        n = len(answers)
        if n % EV == 0:                                         # batch boundary
            rate = sum(1 for x in answers[-EV:] if x[2]) / EV
            batch_rates.append(round(rate, 4))
            if n < q_max:
                if route is not None and rate < route["s_k"]:
                    stop = "yield"; break
                if len(history) + n >= FN:
                    replan()
    else:
        stop = "budget"
    partial = len(answers) % EV
    # end of cycle: scorer fitted on everything received so far (diagnostic; also what the next cycle starts from)
    if len(history) + len(answers) > 0 and (len(set(cur_y)) > 1 or len(set(history.y.tolist())) > 1):
        fit_now()
    new_hist = history.extended(X[cur_ids] if cur_ids else np.zeros((0, X.shape[1])), cur_sp, cur_y, cycle)
    if lf is not None and dump is not None:
        dump["cand_X"] = X.copy()                            # with the LF column as filled during the cycle (NaN where never needed)
    n_same = sum(1 for _, _, s in answers if s)
    by_ds = collections.defaultdict(lambda: [0, 0])
    for a, b, s in answers:
        by_ds[int(ds[a])][0 if s else 1] += 1
    prior = {frozenset((int(x), int(y))) for x, y in ml_pairs} | {frozenset((int(x), int(y))) for x, y in cl_pairs}
    seen, n_rep = set(), 0
    for x, y, _ in answers:
        k = frozenset((x, y)); n_rep += int(k in prior or k in seen); seen.add(k)
    stats = {"mode": "fuse_sel" if selection == "sel" else "fuse_u", "order_uses_gt": False,
             "order_sha256": hashlib.sha256(np.ascontiguousarray([[x[0], x[1]] for x in answers], dtype=np.int32).tobytes()).hexdigest(),
             "units_before": int(U), "candidate_pairs": len(pairs), "candidate_pairs_mem20": int(n_cand_mem), "asked": len(answers), "same": n_same, "different": len(answers) - n_same,
             "asked_outside_pool": int(sum(1 for q in qlog if not q["in_pool"])), "history_before": len(history),
             "free_merges_not_asked": Q.free, "skipped_implied_different": Q.skipped,
             "by_dataset_index": {str(k): {"same": v[0], "different": v[1]} for k, v in sorted(by_ds.items())},
             "checks": {"cross_dataset": int(sum(1 for x, y, _ in answers if ds[x] != ds[y])), "self_pair": int(sum(1 for x, y, _ in answers if x == y)), "repeated": n_rep}}
    if mn is not None:
        stats["merge_order"] = "macro_norm"; stats["macro_norm_dead_pairs"] = int(mn["dead"].sum())
        stats["macro_norm_Md_by_dataset"] = {ds_names[d]: (float(mn["Md"][np.where(udom[mn["A"]] == d)[0][0]]) if (udom[mn["A"]] == d).any() else None) for d in range(len(ds_names))} if mn["Md"] is not None else None
    if lf is not None:
        stats["lf"] = lf.stats()
    routing = None
    if route is not None:
        routing = dict(route, batch_same_rates=batch_rates, partial_batch=(partial, round(sum(1 for x in answers[-partial:] if x[2]) / partial, 4)) if partial else None,
                       stop_reason=stop, asked=len(answers))
    return dict(answers=answers, stats=stats, qlog=qlog, history=new_hist, model=model, fits=fits, routing=routing, stop=stop, unit_component=np.array([Q.cuf.find(x) for x in range(U)]))


def ask_fuse(*args, **kw):
    """_ask_fuse with BLAS limited to one thread: the near-ties of the centroid-cosine orders (float32 matrix products) depend on the BLAS thread count (seen in E1.0: 424 vs 425
    merges recovered at Q = 1,250 on one state with 1 vs 4 threads), so the in-run ordering and its offline replica are both computed single-threaded"""
    with threadpool_limits(limits=1):
        return _ask_fuse(*args, **kw)


def cycle_step(args, epoch, labels, feats, ml_pairs, cl_pairs, gt, ds, ds_names, species_img, rerank, dino, mlcl_before):
    """One merge cycle inside train_al: history of earlier cycles from <logs_dir>/merge_fuse, the questions (fixed number, or routed by yield), the per-question log,
    the routing log, the extended history and (with --merge-state-dir) the pre-merge labels, the memory bank (float16) and the fitted models.  -> (answers, stats)"""
    import os
    import torch
    k = MO.merge_cycle_index(args, epoch)                    # = (epoch - al_offset) // eval_step unless --merge-epochs (Phase W)
    sel = "sel" if args.merge_queries == "fuse_sel" else "full"
    logd = os.path.join(args.logs_dir, "merge_fuse"); os.makedirs(logd, exist_ok=True)
    prev = sorted(e for e in MO.merge_epochs(args) if e < epoch)
    if prev:
        hp = os.path.join(logd, f"hist_epoch{prev[-1]}.npz")
        assert os.path.exists(hp), f"merge history of epoch {prev[-1]} is missing: {hp}"
        hist = History.load(hp)
    else:
        hist = History()
    lf = None
    if getattr(args, "merge_lf", None):                      # --merge-lf: cache + history upgraded to 8 columns (the 7-column file of an earlier, flag-off cycle gets the feature of its answered pairs)
        from infra import lf_feature as _LF
        lf = _LF.LFCache(args.merge_lf)
        if len(hist) == 0:
            hist = History(np.zeros((0, len(FEATURES) + 1)))
        else:
            hist = _LF.upgrade_history(hist, logd, lambda c: int(args.al_offset) + int(c) * int(args.eval_step), lf)
    consumed = len(ml_pairs) + len(cl_pairs)
    route = None
    if getattr(args, "merge_routing", "off") == "yield":
        d_ml, d_cl = len(ml_pairs) - mlcl_before[0], len(cl_pairs) - mlcl_before[1]
        B = routing_budget(args.human_pair_cap, consumed, k)
        route = dict(k=k, cap=int(args.human_pair_cap), consumed_before=consumed, R_k=R_RES[k], B_k=B, s_k=(d_ml / (d_ml + d_cl)) if (d_ml + d_cl) else 0.0, consam_ml=d_ml, consam_cl=d_cl)
        q_max = B
    else:
        q_max = MO.merge_q(args, epoch)                      # = --merge-q-per-cycle unless --merge-q-list (Phase W)
    rr = rerank.cpu().numpy() if hasattr(rerank, "cpu") else rerank
    from infra import merge_dump as _MD
    dump = {} if _MD.on() else None
    out = ask_fuse(labels, feats, ml_pairs, cl_pairs, gt, ds, ds_names, species_img, rr, dino, hist, q_max, selection=sel, route=route, k_nn=20, cycle=k, dump=dump,
                    merge_order=getattr(args, "merge_order", "p"), lf=lf, first_n=getattr(args, "merge_warmup", None), every=getattr(args, "merge_refit", None))
    st, a = out["stats"], out["answers"]
    assert len(a) <= q_max, "more merge questions than the cycle's budget"
    if args.human_pair_cap is not None:
        assert consumed + len(a) <= int(args.human_pair_cap), "merge questions exceed the human-pair cap"
    if route is not None:
        assert len(a) <= route["B_k"]
        st["routing"] = out["routing"]
    st["stop_reason"] = out["stop"]; st["q_max"] = int(q_max)
    if dump is not None:
        _MD.put_fuse(dump, out, hist, feats, out["qlog"], st)
    with open(os.path.join(logd, f"questions_epoch{epoch}.jsonl"), "w") as f:
        for q in out["qlog"]:
            f.write(json.dumps(q) + "\n")
    out["history"].save(os.path.join(logd, f"hist_epoch{epoch}.npz"))
    st["fits_last"] = out["fits"][-1] if out["fits"] else None
    st["scorer_per_species_last_fit"] = {s: v.get("scorer") for s, v in out["fits"][-1]["species"].items()} if out["fits"] else None
    sd = getattr(args, "merge_state_dir", None)
    if sd:
        d = os.path.join(sd, f"epoch{epoch}"); os.makedirs(d, exist_ok=True)
        np.save(os.path.join(d, "labels_pre_merge.npy"), labels)
        np.save(os.path.join(d, "memory_bank_f16.npy"), feats.astype(np.float16))
        out["model"].save(os.path.join(d, "models.pkl"))
        json.dump(out["fits"], open(os.path.join(d, "fits.json"), "w"), indent=1, default=str)
    return a, st
