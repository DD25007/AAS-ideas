"""K3 on one state: cross-round persistence features f8 (share of A u B's images that sat in one cluster of an earlier round's partition) and f9 (the Hungarian predecessors of A and B were a
candidate pair of that round), mean over the earlier rounds; the M_FU scorer on 10 columns (7 + f8, f9, has_prior), replayed as in K1.  Addendum 2.
usage: k3.py <seed> <epoch> -> /bhallukah/dd25007/phaseK/k3_s<seed>_ep<epoch>.json"""
import sys, json, time
sys.path.insert(0, "/storage/dd25007/AAS-ideas-k/tools/partner_k")
import klib as KL, numpy as np
from scipy.sparse import csr_matrix
from scipy.optimize import linear_sum_assignment
E1 = "/bhallukah/dd25007/phaseE1"


def unit_ids(labels): return np.unique(labels, return_inverse=True)[1]


def start_labels(seed, j): return np.load(f"{E1}/state/M_FU_s{seed}/epoch{10 * j}/labels_pre_merge.npy")


def contingency(unit_a, ua_n, unit_b, ub_n):
    N = len(unit_a); return csr_matrix((np.ones(N), (unit_a, unit_b)), shape=(ua_n, ub_n))


def align(unit_prev, n_prev, unit_next, n_next):
    """Hungarian matching of the clusters of two consecutive round-start partitions by IoU; -> pred[next cluster] = matched previous cluster or -1 (IoU 0)"""
    C = contingency(unit_prev, n_prev, unit_next, n_next).toarray(); a, b = C.sum(1), C.sum(0)
    iou = C / (a[:, None] + b[None, :] - C); r, c = linear_sum_assignment(-iou)
    pred = np.full(n_next, -1, np.int64); ok = iou[r, c] > 0; pred[c[ok]] = r[ok]; return pred


def candidate_keys(pairs, U): return np.sort(pairs[:, 0].astype(np.int64) * U + pairs[:, 1])


def round1_candidates(P, seed):
    """candidate pairs of round 1 (no dump exists): the candidate rule on the float16 bank of the E1 state"""
    bank = np.load(f"{E1}/state/M_FU_s{seed}/epoch10/memory_bank_f16.npy").astype(np.float32); lab = start_labels(seed, 1)
    return KL.L.rebuild(P, lab, bank)["pairs"]


class Rounds:
    """earlier rounds of one seed: unit ids of each round-start partition, candidate sets, consecutive alignments"""
    def __init__(self, seed, upto):
        self.P = KL.pool(); P = self.P; self.seed = seed
        self.lab = {j: start_labels(seed, j) for j in range(1, upto + 1)}; self.unit = {j: unit_ids(self.lab[j]) for j in self.lab}; self.n = {j: int(self.unit[j].max()) + 1 for j in self.lab}
        self.cand = {1: round1_candidates(P, seed)}
        for j in range(2, upto):
            z = np.load(f"{KL.REPLAY}/s{seed}_ep{10 * j}/dump/merge_state_s{seed}_epoch{10 * j}.npz"); self.cand[j] = z["cand_pairs"]
        self.keys = {j: candidate_keys(self.cand[j], self.n[j]) for j in self.cand}
        self.step = {j: align(self.unit[j - 1], self.n[j - 1], self.unit[j], self.n[j]) for j in range(2, upto + 1)}      # pred of round j's clusters in round j-1
        self.cont = {i: {j: contingency(self.unit[j], self.n[j], self.unit[i], self.n[i]) for j in self.lab if j > i} for i in self.lab}

    def features(self, j, pairs, size):
        """f8, f9 for unit pairs of round j (unit space of round j) over the rounds i < j"""
        f8, f9 = [], []
        for i in range(1, j):
            Cm = self.cont[i][j]; S = Cm[pairs[:, 0]] + Cm[pairs[:, 1]]
            f8.append(np.asarray(S.max(axis=1).todense()).ravel() / (size[pairs[:, 0]] + size[pairs[:, 1]]))
            p = np.arange(self.n[j])
            for t in range(j, i, -1): p = np.where(p >= 0, self.step[t][np.maximum(p, 0)], -1)
            pa, pb = p[pairs[:, 0]], p[pairs[:, 1]]; ok = (pa >= 0) & (pb >= 0) & (pa != pb)
            key = np.minimum(pa, pb).astype(np.int64) * self.n[i] + np.maximum(pa, pb); f9.append((ok & np.isin(key, self.keys[i])).astype(float))
        return np.mean(f8, 0), np.mean(f9, 0)


if __name__ == "__main__":
    s, ep = int(sys.argv[1]), int(sys.argv[2]); t0 = time.time(); k = ep // 10
    S = KL.KState(s, ep, with_rerank=False); R = Rounds(s, k); base = S.metrics(np.arange(S.U))
    assert (R.unit[k] == S.unit).all()
    # features of the current candidates, and of the history rows (rounds 1..k-1: pairs from the E1 question logs)
    f8, f9 = R.features(k, S.pairs, S.size); X10 = np.hstack([S.X, f8[:, None], f9[:, None], np.ones((len(S.X), 1))])
    rows, extra, checks = [], [], {}
    for j in range(1, k):
        ql = [json.loads(l) for l in open(f"{E1}/runs/M_FU/s{s}/logs/merge_fuse/questions_epoch{10 * j}.jsonl")]
        pj = np.array([[min(q["unit_a"], q["unit_b"]), max(q["unit_a"], q["unit_b"])] for q in ql]); sizej = np.bincount(R.unit[j])
        if j == 1: e8, e9, hp = np.zeros(len(pj)), np.zeros(len(pj)), np.zeros(len(pj))
        else:
            e8, e9 = R.features(j, pj, sizej); hp = np.ones(len(pj))
            zj = np.load(f"{KL.REPLAY}/s{s}_ep{10 * j}/dump/merge_state_s{s}_epoch{10 * j}.npz"); kk = {(int(a), int(b)): i for i, (a, b) in enumerate(zj["cand_pairs"].tolist())}
            rowsX = zj["cand_X"][[kk[(int(a), int(b))] for a, b in pj]]; checks[f"round{j}_rows_match_dump"] = bool(np.array_equal(rowsX, S.hist.X[S.hist.cyc == j]))
        extra.append(np.stack([e8, e9, hp], 1))
    extra = np.vstack(extra); assert len(extra) == len(S.hist)
    hist10 = KL.MF.History(np.hstack([S.hist.X, extra]), S.hist.sp, S.hist.y, S.hist.cyc)
    res = dict(seed=s, epoch=ep, cycle=S.cycle, dup_removed=KL.dup_removed(S), checks=checks, arms={},
               feature_stats=dict(f8_mean=float(f8.mean()), f9_mean=float(f9.mean()), f9_share_positive=float((f9 > 0).mean()), round1_candidates=int(len(R.cand[1]))))
    for name in ("control", "K3"):
        r = S.run_arm("control") if name == "control" else S.run_arm("control", X=X10, hist=hist10)
        a = KL.arm_summary(S, r, base); a["questions"] = [[x["unit_a"], x["unit_b"], int(x["answer"])] for x in r["qlog"]]; a["fit_last"] = r["fits"][-1]["species"] if name == "K3" else None; res["arms"][name] = a
        print(s, ep, name, "merges %d (%.4f of needed) macro pair rec %.4f same %d seastar %d (%.0fs)" % (a["merges_recovered"], a["merges_recovered_share"], a["macro_pair_recovery"], a["same"], a["seastar_questions"], time.time() - t0), flush=True)
    json.dump(res, open(f"/bhallukah/dd25007/phaseK/k3_s{s}_ep{ep}.json", "w"), default=str)
