"""Phase V1 part A library (addendum 1 views: a = idea-2 ImageNet R50 V1 @224, b = osnet_x1_0, d/e = DINOv2-S/B, f = MiewID-msv3 @440 [not label-free]) (CPU only): the K harness with the second view swapped.  Imports `infra` from THIS worktree first, then the K harness (tools/partner_k/klib.py, unchanged).
Ground truth is used only to answer questions (inside Questioner) and in the metrics.  View arms: 'dino' (upper control), 'a', 'a2', 'b', 'c' (no second view = lower control)."""
import sys, os, json, collections
V = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, V)
import infra.merge_fuse, infra.merge_oracle                      # before klib / e2lib put another checkout on the path
sys.path.insert(0, V + "/tools/partner_k")
import numpy as np
import klib as KL
from klib import MF, MO
from threadpoolctl import threadpool_limits

PV = "/bhallukah/dd25007/phaseV"
E1 = "/bhallukah/dd25007/phaseE1"
VIEWS = ("dino", "a", "b", "d", "e", "f", "c")
I2 = "/bhallukah/dd25007/HITL-ReID-idea2-outputs/b10/views"
FILES = {"a": I2 + "/in.npy", "f": I2 + "/m3.npy", "b": PV + "/views/b.npy", "d": PV + "/views/dinos.npy", "e": PV + "/views/dinob.npy"}
STATES = KL.STATES


def load_view(name):
    """-> (N, d) float32 features in the pool order, or None for 'c'.  'dino' = the D3 cache that the runs used (KL.pool()['dino'])."""
    if name == "c": return None
    if name == "dino": return KL.pool()["dino"]
    import hashlib
    fn = FILES[name]; x = np.load(fn); assert x.shape[0] == KL.pool()["N"] and x.dtype == np.float32
    if name in ("a", "f"):                                       # idea-2 caches: sha256 of the sidecar checked at every load (row order was verified once, verify_views.py)
        assert hashlib.sha256(open(fn, "rb").read()).hexdigest() == json.load(open(fn + ".json"))["npy_sha256"]
    return x


def units_of(labels, ds):
    """members and majority dataset of the units of `labels` (same definitions as MO.unit_geometry, without centroids/medoids)"""
    unit = np.unique(labels, return_inverse=True)[1]; U = int(unit.max()) + 1
    cnt = np.bincount(unit); order = np.argsort(unit, kind="stable"); st = np.r_[0, np.cumsum(cnt)[:-1]]
    members = [order[st[u]:st[u] + cnt[u]] for u in range(U)]
    udom = np.array([collections.Counter(ds[m].tolist()).most_common(1)[0][0] for m in members])
    return unit, members, udom


def view_cent(vf, members):
    """unit centroids of a view, unit-normalised float32 (as _ask_fuse does for DINOv2)"""
    dc = np.stack([vf[m].mean(0) for m in members]); dc /= np.linalg.norm(dc, axis=1, keepdims=True); return dc


def past_cols(S, vf):
    """features 2 (view centroid cosine) and 4 (log view rank) of every history row, recomputed with the view at the unit state of the round the row was asked in.
    -> (cos (n,), logrank (n,)) aligned with S.hist rows.  History rows of cycle r = the in_pool questions of round r, in order (checked)."""
    P = S.P; H = S.hist; cos = np.zeros(len(H)); lr = np.zeros(len(H))
    for r in sorted(set(H.cyc.tolist())):
        ep = 10 * r
        labels = np.load(f"{E1}/state/M_FU_s{S.seed}/epoch{ep}/labels_pre_merge.npy")
        q = [json.loads(l) for l in open(f"{E1}/runs/M_FU/s{S.seed}/logs/merge_fuse/questions_epoch{ep}.jsonl")]
        q = [x for x in q if x["in_pool"]]
        rows = np.where(H.cyc == r)[0]; assert len(rows) == len(q), (r, len(rows), len(q))
        assert (np.array([x["answer"] for x in q], int) == H.y[rows]).all(), "history answers differ from the question log"
        unit, members, udom = units_of(labels, P["ds"])
        with threadpool_limits(limits=1):
            vc = view_cent(vf, members); cv = vc @ vc.T; R = MF.full_ranks(cv, udom)
        u = np.array([x["unit_a"] for x in q]); v = np.array([x["unit_b"] for x in q])
        cos[rows] = cv[u, v]; lr[rows] = np.log(np.minimum(R[u, v], R[v, u]))
    return cos, lr


def candidates(S, vf, k=20):
    """candidate pair array of the arm: memory-bank top-k union view top-k (c: memory bank only), in _ask_fuse's order.  -> pairs (n,2), and (cm, cv, R_mem, R_view, size)"""
    g = S.g; udom = S.udom
    with threadpool_limits(limits=1):
        cm = g["cent"] @ g["cent"].T
        nb_mem = MF.neighbours(cm, udom, k); cand = MF.pair_set(nb_mem)
        cv = Rv = None
        if vf is not None:
            vc = view_cent(vf, g["members"]); cv = vc @ vc.T; cand = cand | MF.pair_set(MF.neighbours(cv, udom, k))
        pairs = np.array(sorted(cand), dtype=np.int64)
        pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0], -cm[pairs[:, 0], pairs[:, 1]]))]
    return pairs, cm, cv


def arm_inputs(S, view, vf, ml_cache):
    """-> dict(pairs, X, sp_pair, hist) for the arm on state S.  ml_cache: dict (u,v) -> min rerank linkage, filled on demand (the same value for every arm)."""
    pairs, cm, cv = candidates(S, vf)
    need = np.array([p for p in map(tuple, pairs.tolist()) if p not in ml_cache], dtype=np.int64).reshape(-1, 2)
    if len(need):
        with threadpool_limits(limits=1):
            ml = MF.min_linkage(S.rerank, S.g["members"], need)
        ml_cache.update({tuple(p): float(x) for p, x in zip(need.tolist(), ml)})
    ml_link = np.array([ml_cache[tuple(p)] for p in pairs.tolist()], np.float32)
    with threadpool_limits(limits=1):
        Rm = MF.full_ranks(cm, S.udom)
        if vf is not None:
            Rv = MF.full_ranks(cv, S.udom)
            X = MF.build_features(cm, cv, Rm, Rv, S.size, pairs, ml_link)
        else:                                                       # (c): features 1, 3, 5, 6, 7 only (memory-bank cosine, its rank, the two sizes, the min linkage)
            u, v = pairs[:, 0], pairs[:, 1]; rm = np.minimum(Rm[u, v], Rm[v, u])
            X = np.stack([cm[u, v], np.log(rm), np.log(np.minimum(S.size[u], S.size[v])), np.log(np.maximum(S.size[u], S.size[v])), ml_link], 1).astype(np.float64)
    sp_pair = S.usp[pairs[:, 0]]
    H = S.hist; Xh = H.X.copy()
    if view == "dino":
        pass                                                         # the run's own history rows
    elif view == "c":
        Xh = np.delete(Xh, [1, 3], axis=1)
    else:
        cos, lr = past_cols(S, vf); Xh[:, 1] = cos; Xh[:, 3] = lr
    return dict(pairs=pairs, X=X, sp_pair=sp_pair, hist=MF.History(Xh, H.sp, H.y, H.cyc))


def run_control(S, inp, q_max=1250):
    """the K harness's 'control' question loop (klib.KState.run_arm, arm 'control') with injectable candidates, features and history"""
    P = S.P; gt = P["gt"]; pairs, X, sp_pair, hist = inp["pairs"], inp["X"], inp["sp_pair"], inp["hist"]
    sp_list = sorted(set(sp_pair.tolist()) | set(hist.sp.tolist()))
    model = MF.Fuse(sp_list, "full"); Q = MF.Questioner(S.g, P["N"], S.ml_b, S.cl_b, gt)
    npair = len(pairs); asked = np.zeros(npair, bool); dead = np.zeros(npair, bool); scores = np.full(npair, np.nan)
    cur_ids, cur_y, cur_sp = [], [], []; answers, qlog, fits = [], [], []; EVERY = MF.EVERY
    A, B = pairs[:, 0], pairs[:, 1]

    def replan():
        Xa = np.vstack([hist.X, X[cur_ids]]) if cur_ids else hist.X
        sa = np.concatenate([hist.sp, np.asarray(cur_sp, dtype="<U32")]) if cur_ids else hist.sp
        ya = np.concatenate([hist.y, np.asarray(cur_y, int)]) if cur_ids else hist.y
        with threadpool_limits(limits=1):
            info = model.fit(Xa, sa, ya); info["n_this_cycle"] = len(cur_y); fits.append(info)
            rem = np.where(~asked)[0]; scores[rem] = model.scores(X[rem], sp_pair[rem])

    replan()
    while len(answers) < q_max:
        eff = np.where(asked | dead, -np.inf, scores)
        pi = int(np.argmax(eff))
        if not np.isfinite(eff[pi]): break
        r = Q.step(int(A[pi]), int(B[pi]))
        if r is None:
            dead[pi] = True; continue
        a, b, same = r
        qlog.append(dict(unit_a=int(A[pi]), unit_b=int(B[pi]), img_a=a, img_b=b, p=float(scores[pi]), answer=bool(same), dataset=int(S.udom[A[pi]]), cand=pi))
        answers.append((a, b, same)); asked[pi] = True; cur_ids.append(pi); cur_y.append(int(same)); cur_sp.append(sp_pair[pi])
        if len(answers) % EVERY == 0 and len(answers) < q_max: replan()
    comp = np.array([Q.cuf.find(u) for u in range(S.U)])
    return dict(answers=answers, qlog=qlog, comp=comp, fits=fits, Q=Q)


# ------------------------------------------------------------------ R1 (epoch-10 state, float16 bank, static warm-up order)
class R1State:
    """the pre-R1 state of one seed from the E1 state directory (labels, float16 bank) and the resume file (ML/CL before the R1 answers); duck-types what klib.arm_summary uses"""
    def __init__(self, seed):
        import torch
        P = KL.pool(); self.P = P; self.seed = seed; self.epoch = 10
        d = f"{E1}/state/M_FU_s{seed}/epoch10"
        self.labels = np.load(f"{d}/labels_pre_merge.npy"); self.bank = np.load(f"{d}/memory_bank_f16.npy").astype(np.float32)
        self.q = [json.loads(l) for l in open(f"{E1}/runs/M_FU/s{seed}/logs/merge_fuse/questions_epoch10.jsonl")]
        st = torch.load(f"{E1}/runs/M_FU/s{seed}/logs/resume_epoch10.pth", map_location="cpu", weights_only=False)
        ml, cl = [tuple(map(int, x)) for x in st["sampler_ml"]], [tuple(map(int, x)) for x in st["sampler_cl"]]
        ans_s = [(x["img_a"], x["img_b"]) for x in self.q if x["answer"]]; ans_d = [(x["img_a"], x["img_b"]) for x in self.q if not x["answer"]]
        assert ml[len(ml) - len(ans_s):] == ans_s and cl[len(cl) - len(ans_d):] == ans_d, "tail of the resume lists is not the R1 answers"
        self.ml_b, self.cl_b = ml[:len(ml) - len(ans_s)], cl[:len(cl) - len(ans_d)]
        self.g = MO.unit_geometry(self.labels, self.bank, P["ds"]); self.unit = self.g["unit"]; self.U = self.g["U"]; self.udom = self.g["udom"]
        self.n_ds = len(P["ds_names"]); self.seastar = P["ds_names"].index("SeaStarReID2023")

    def metrics(self, comp_unit): return KL.partition_counts(self.P, comp_unit[self.unit])


def run_r1(S, view, vf, q_max=1250):
    """R1: static warm-up order.  view arms: memory-bank-20 candidates by the view's cosine, then the rest in centroid order (MO 'dino20' with the view's features);
    'c': centroid order (MO 'centroid20').  Same question loop as _ask_fuse's static phase."""
    P = S.P; g = S.g
    with threadpool_limits(limits=1):
        if view == "c": iu0, iu1, o, n_first, _, _ = MO.order_pairs(g, 20, "centroid20")
        else: iu0, iu1, o, n_first, _, _ = MO.order_pairs(g, 20, "dino20", dino=vf)
    Q = MF.Questioner(g, P["N"], S.ml_b, S.cl_b, P["gt"]); answers, qlog = [], []
    for A, B in zip(iu0[o].tolist(), iu1[o].tolist()):
        if len(answers) >= q_max: break
        r = Q.step(A, B)
        if r is None: continue
        a, b, same = r
        qlog.append(dict(unit_a=int(A), unit_b=int(B), img_a=a, img_b=b, p=float("nan"), answer=bool(same), dataset=int(S.udom[A]), cand=-1)); answers.append((a, b, same))
    comp = np.array([Q.cuf.find(u) for u in range(S.U)])
    return dict(answers=answers, qlog=qlog, comp=comp, fits=[], Q=Q)


def slim(summ):
    """JSON-able part of klib.arm_summary"""
    keep = ("n_questions", "same", "questions_by_dataset", "same_by_dataset", "macro_pair_recovery", "n_datasets_macro", "pooled_pair_recovery", "merges_recovered", "needed_base",
            "merges_recovered_share", "wrong_joins", "seastar_questions")
    d = {k: summ[k] for k in keep}; d["per_dataset"] = {k: {kk: (float(vv) if isinstance(vv, (np.floating, float)) else int(vv)) for kk, vv in v.items()} for k, v in summ["per_dataset"].items()}
    return d
