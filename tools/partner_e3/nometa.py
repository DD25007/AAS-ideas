"""NOMETA check (CPU): FUSE_U-NOMETA on the 12 saved E1 M_FU merge states of the E3 test bed (cycles 2-4, seeds 0-3, 1,250 GT-answered questions per state).
usage: nometa.py <seed> <epoch>  ->  /bhallukah/dd25007/nometa/state_s<seed>_ep<epoch>.json

FUSE_U-NOMETA = FUSE_U with every use of dataset and species metadata removed (list in reports/nometa_check.md):
  (1) candidates = union of each unit's 20 nearest units by memory-bank centroid cosine and by DINOv2 centroid cosine over ALL units (no dataset restriction); the two rank features
      (log rank in the memory-bank list / DINOv2 list) are ranks over all units;
  (2) medoid = the unit's member closest to its centroid, ignoring dataset (merge_oracle.unit_geometry called with one constant dataset index);
  (3) ONE pooled logistic model on the 7 features (standardised, C = 1, lbfgs, max_iter 2000 as FUSE_U), no species indicator, no per-species models; same history (the stored feature
      rows of the earlier cycles), refit before the first question and after every 250 answers.
FUSE_U is re-run on the same state through E3's loop (E.State.run_fuse('fuse_u')) as the reference and compared with E3's saved result.
Test-bed approximations as in E3 (CPU rerank, float16 bank, cycles independent); the logged medoid image is used for a unit only where it ties (<= 1e-5) with the NOMETA medoid in cosine to the centroid."""
import sys, json, time, collections
sys.path.insert(0, "/storage/dd25007/AAS-ideas/tools/partner_e3"); sys.path.insert(0, "/storage/dd25007/AAS-ideas/tools/partner_e2")
import e3lib as E
import e2lib as L
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from infra import merge_fuse as MF, merge_oracle as MO

OUT = "/bhallukah/dd25007/nometa"


class Pooled:
    """one logistic model, 7 features, no metadata"""
    def fit(self, X, y):
        with threadpool_limits(limits=1):
            self.sc = StandardScaler().fit(np.asarray(X))
            self.m = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs").fit(self.sc.transform(np.asarray(X)), np.asarray(y, int))
    def scores(self, X):
        with threadpool_limits(limits=1):
            return self.m.predict_proba(self.sc.transform(np.asarray(X)))[:, 1]


def nometa_geometry(S, P):
    N = len(P["gt"]); g = MO.unit_geometry(S.labels, S.bank, np.zeros(N, dtype=int))      # one constant dataset: medoid over all members
    assert (g["unit"] == S.g["unit"]).all() and g["U"] == S.g["U"]
    med = g["medoid"].copy(); bank = S.bank; ties = 0; used = 0
    for x in S.qlog:
        for u, im in ((x["unit_a"], x["img_a"]), (x["unit_b"], x["img_b"])):
            sim_log, sim_own = float(bank[im] @ g["cent"][u]), float(bank[med[u]] @ g["cent"][u])
            if abs(sim_log - sim_own) <= 1e-5 and im in set(g["members"][u].tolist()):
                ties += med[u] != im; med[u] = im; used += 1
    g["medoid"] = med
    return g


def build(S, P, g, k_nn=20):
    with threadpool_limits(limits=1):
        members, U = g["members"], g["U"]; udom0 = np.zeros(U, dtype=int)
        size = np.array([len(m) for m in members])
        dc = np.stack([P["dino"][m].mean(0) for m in members]); dc /= np.linalg.norm(dc, axis=1, keepdims=True)
        cm = g["cent"] @ g["cent"].T; cd = dc @ dc.T
        nb_mem, nb_dino = MF.neighbours(cm, udom0, k_nn), MF.neighbours(cd, udom0, k_nn)
        cand = MF.pair_set(nb_mem) | MF.pair_set(nb_dino)
        pairs = np.array(sorted(cand), dtype=np.int64)
        pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0], -cm[pairs[:, 0], pairs[:, 1]]))]
        D = np.load(f"{L.E2D}/rerank/{S.arm}_s{S.s}_ep{S.ep}.npy", mmap_mode="r")
        ml_link = MF.min_linkage(D, members, pairs)
        X = MF.build_features(cm, cd, MF.full_ranks(cm, udom0), MF.full_ranks(cd, udom0), size, pairs, ml_link)
    return pairs, X


def run_nometa(S, g, pairs, X, gt, q_max=E.Q_TOTAL, H0=None):
    model = Pooled(); H0 = S.H0 if H0 is None else H0
    Q = MF.Questioner(g, S.N, S.ml_b, S.cl_b, gt); out = []; asked = np.zeros(len(pairs), bool); cur, cury = [], []
    scores = np.full(len(pairs), np.nan); st = dict(order=None, ptr=0)
    def replan():
        Xa = np.vstack([H0.X, X[cur]]) if cur else H0.X; ya = np.concatenate([H0.y, np.asarray(cury, int)]) if cur else H0.y
        model.fit(Xa, ya); rem = np.where(~asked)[0]; sc = model.scores(X[rem]); scores[rem] = sc
        st["order"] = rem[np.argsort(-sc, kind="stable")]; st["ptr"] = 0
    replan(); stop = "budget"; last_n = 0
    while len(out) < q_max:
        if len(out) > 0 and len(out) % E.REFIT == 0 and len(out) != last_n: replan(); last_n = len(out)
        if st["ptr"] >= len(st["order"]): stop = "exhausted"; break
        pi = int(st["order"][st["ptr"]]); st["ptr"] += 1
        A, B = int(pairs[pi, 0]), int(pairs[pi, 1]); r = Q.step(A, B)
        if r is None: continue
        out.append(dict(n=len(out), A=A, B=B, a=r[0], b=r[1], same=r[2], p=float(scores[pi]))); asked[pi] = True; cur.append(pi); cury.append(int(r[2]))
    return out, stop


def history_all_unit_ranks(S, P):
    """sensitivity (arm NOMETA-RH): the stored history rows carry the two rank features as ranks within the dataset; recompute both over ALL units of the cycle's own state
    (labels_pre_merge + bank of that earlier cycle; cm, cd, sizes, minlink are unchanged by construction and checked against the stored columns)."""
    H = S.H0; X = H.X.copy(); checked = 0
    for c in sorted(set(H.cyc.tolist())):
        ep_c = 10 * c; q = L.questions(S.arm, S.s, ep_c); rows = np.where(H.cyc == c)[0]; assert len(rows) == len(q)
        labels, bank = L.load_labels(S.arm, S.s, ep_c), L.load_bank(S.arm, S.s, ep_c)
        with threadpool_limits(limits=1):
            g = MO.unit_geometry(labels, bank, np.zeros(len(labels), dtype=int)); members, U = g["members"], g["U"]; udom0 = np.zeros(U, dtype=int)
            dc = np.stack([P["dino"][m].mean(0) for m in members]); dc /= np.linalg.norm(dc, axis=1, keepdims=True)
            cm = g["cent"] @ g["cent"].T; cd = dc @ dc.T; Rm, Rd = MF.full_ranks(cm, udom0), MF.full_ranks(cd, udom0)
        u = np.array([x["unit_a"] for x in q]); v = np.array([x["unit_b"] for x in q])
        assert np.allclose(X[rows, 0], cm[u, v], atol=2e-3) and np.allclose(X[rows, 1], cd[u, v], atol=2e-3), "history rows are not in the question-log order"
        X[rows, 2] = np.log(np.minimum(Rm[u, v], Rm[v, u])); X[rows, 3] = np.log(np.minimum(Rd[u, v], Rd[v, u])); checked += len(rows)
    return MF.History(X, H.sp, H.y, H.cyc), checked


def cross(S, P, ans):
    ds, sp = P["ds"], S.species_img
    return dict(cross_dataset=int(sum(ds[x["a"]] != ds[x["b"]] for x in ans)), cross_species=int(sum(sp[x["a"]] != sp[x["b"]] for x in ans)),
                cross_dataset_same=int(sum(ds[x["a"]] != ds[x["b"]] and x["same"] for x in ans)))


if __name__ == "__main__":
    s, ep = int(sys.argv[1]), int(sys.argv[2]); T0 = time.time()
    log = lambda *a: print(f"[{time.time() - T0:5.0f}s] s{s} ep{ep}", *a, flush=True)
    P = L.pool(); gt = P["gt"]; S = E.State(P, s, ep); log("state built", S.g["U"], "units")
    res = dict(seed=s, epoch=ep, cycle=S.k, units=int(S.g["U"]), history=int(len(S.H0)), needed_pre=S.needed_pre(), arms={})
    ans, Q, stop = S.run_fuse("fuse_u", gt, train_seed=s); m = S.metrics(ans); m.update(cross(S, P, ans), stop=stop, candidate_pairs=int(len(S.pairs))); res["arms"]["FUSE_U"] = m
    log("FUSE_U", m["recovered"], m["same"], m["cross_dataset"], m["cross_species"])
    saved = json.load(open(f"{E.E3}/out/state_s{s}_ep{ep}.json"))["arms"]["FUSE_U"]
    res["fuse_u_equals_e3_saved"] = bool(saved["recovered"] == m["recovered"] and saved["same"] == m["same"])
    g = nometa_geometry(S, P); pairs, X = build(S, P, g); log("nometa candidates", len(pairs))
    ans2, stop2 = run_nometa(S, g, pairs, X, gt); m2 = S.metrics(ans2); m2.update(cross(S, P, ans2), stop=stop2, candidate_pairs=int(len(pairs)))
    ds, sp = P["ds"], S.species_img; ua, ub = pairs[:, 0], pairs[:, 1]
    m2["candidate_pairs_cross_dataset"] = int(sum(ds[g["medoid"][a]] != ds[g["medoid"][b]] for a, b in pairs)); m2["candidate_pairs_cross_species"] = int(sum(sp[g["medoid"][a]] != sp[g["medoid"][b]] for a, b in pairs))
    res["arms"]["FUSE_U-NOMETA"] = m2
    log("NOMETA", m2["recovered"], m2["same"], m2["cross_dataset"], m2["cross_species"], m2["stop"], m2["candidate_pairs"])
    Hrh, nchk = history_all_unit_ranks(S, P)
    ans3, stop3 = run_nometa(S, g, pairs, X, gt, H0=Hrh); m3 = S.metrics(ans3); m3.update(cross(S, P, ans3), stop=stop3, candidate_pairs=int(len(pairs)), history_rows_rank_recomputed=nchk)
    res["arms"]["FUSE_U-NOMETA-RH"] = m3; log("NOMETA-RH", m3["recovered"], m3["same"], m3["cross_dataset"], m3["cross_species"])
    json.dump(res, open(f"{OUT}/state_s{s}_ep{ep}.json", "w"), default=int); log("saved")
