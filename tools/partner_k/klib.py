"""Phase K library (CPU only).  One KState = one dumped merge cycle (Phase K-R: /bhallukah/dd25007/phaseK/dump/replay/s<seed>_ep<epoch>/dump/merge_state_*.npz): the exact float32 bank,
rerank matrix, labels, ML/CL, candidates, features and history of the run.  Ground truth is used only (a) to answer a question and (b) in the metrics.
`run_arm` is the question loop of infra/merge_fuse._ask_fuse (fuse phase) with an ordering hook; with arm='control' it must reproduce the logged questions (gate G1)."""
import sys, json, os, pickle, collections
K = "/storage/dd25007/AAS-ideas-k"
sys.path.insert(0, K)
import infra.merge_fuse as MF, infra.merge_oracle as MO                  # from this worktree, before e2lib puts the main checkout on the path
sys.path.insert(0, K + "/tools/partner_e2"); sys.path.insert(0, K + "/tools/partner_k")
import numpy as np
from threadpoolctl import threadpool_limits
import e2lib as L

PH = "/bhallukah/dd25007/phaseK"; REPLAY = PH + "/dump/replay"
STATES = [(s, e) for s in range(4) for e in (20, 30, 40)]
_P = {}


def pool():
    if "P" not in _P:
        P = L.pool()
        rows = L.csv.DictReader(open("/bhallukah/dd25007/phaseA/pool_sorted.csv")); rel = [r["rel"] for r in rows]
        S = json.load(open("/bhallukah/dd25007/dupcheck/splits.json")); H = json.load(open("/bhallukah/dd25007/dupcheck/sha256.json"))
        tr = sorted(p for p, _ in S["train"]); assert len(tr) == len(rel) and all(p.endswith(r) for p, r in zip(tr, rel))
        cnt = collections.Counter(H[p] for sp in ("train", "gallery", "query") for p, _ in S[sp])
        P["dup"] = np.array([cnt[H[p]] >= 2 for p in tr]); assert int(P["dup"].sum()) == 596
        P["N"] = len(P["gt"]); _P["P"] = P
    return _P["P"]


def load_fuse(path, sp_list):
    d = pickle.load(open(path, "rb")); m = MF.Fuse(d["sp_list"], d["selection"]); m.pooled, m.models, m.kind = d["pooled"], d["models"], d["kind"]
    return m


class KState:
    def __init__(self, seed, epoch, with_rerank=True):
        P = pool(); self.P = P; self.seed, self.epoch = seed, epoch; self.cycle = epoch // 10; self.dir = f"{REPLAY}/s{seed}_ep{epoch}"
        z = np.load(f"{self.dir}/dump/merge_state_s{seed}_epoch{epoch}.npz"); self.z = z
        self.labels = z["post_np3_before"]; self.bank = z["bank_f32"]; self.pre_np3 = z["pre_np3"]; self.post_after = z["post_np3_after"]
        self.rerank = z["rerank_f32"] if with_rerank else None
        self.ml_b = [tuple(x) for x in z["ml_before"].tolist()]; self.cl_b = [tuple(x) for x in z["cl_before"].tolist()]
        self.ml_a = z["ml_after"]; self.cl_a = z["cl_after"]
        self.hist = MF.History(z["hist_X"], z["hist_species"], z["hist_y"], z["hist_cycle"])
        self.pairs = z["cand_pairs"]; self.X = z["cand_X"]; self.sp_pair = z["cand_species"]; self.unit = z["unit"]; self.udom = z["unit_dataset"]; self.usp = z["unit_species"]
        self.size = z["unit_size"]; self.medoid = z["medoid"]; self.U = len(self.size)
        g = MO.unit_geometry(self.labels, self.bank, P["ds"]); assert (g["unit"] == self.unit).all() and (g["medoid"] == self.medoid).all() and (g["udom"] == self.udom).all()
        self.g = g
        self.sp_list = sorted(set(self.sp_pair.tolist()) | set(self.hist.sp.tolist()))
        self.fits = json.loads(bytes(z["json_fits"]).decode()); self.stats = json.loads(bytes(z["json_stats"]).decode())
        self.q = {k: z[k] for k in ("q_unit_a", "q_unit_b", "q_img_a", "q_img_b", "q_p", "q_answer")}
        self.n_ds = len(P["ds_names"]); self.seastar = P["ds_names"].index("SeaStarReID2023")
        self._final = None

    def final_model(self):
        if self._final is None:
            self._final = load_fuse(f"{self.dir}/state/epoch{self.epoch}/models.pkl", self.sp_list)
        return self._final

    # ------------------------------------------------------------------ the question loop
    def run_arm(self, arm="control", q_max=1250, hook=None, X=None, hist=None):
        """arm: 'control' (P order), 'sw' (P*|A|*|B| of the current closure components), 'sq' (P*sqrt(|A||B|)), or 'order' with hook(state) -> a priority vector (K4).
        -> dict(answers [(a,b,same)], qlog, comp (U,) closure component of every unit, fits)"""
        P = self.P; gt = P["gt"]; X = self.X if X is None else X; pairs, sp_pair = self.pairs, self.sp_pair
        model = MF.Fuse(self.sp_list, "full"); hist = self.hist if hist is None else hist
        Q = MF.Questioner(self.g, P["N"], self.ml_b, self.cl_b, gt)
        npair = len(pairs); asked = np.zeros(npair, bool); dead = np.zeros(npair, bool); scores = np.full(npair, np.nan)
        cur_ids, cur_y, cur_sp = [], [], []; answers, qlog, fits = [], [], []; EVERY = MF.EVERY
        csz = None; roots = None; last_change = -1
        A, B = pairs[:, 0], pairs[:, 1]
        dyn = {"state": None}

        def replan():
            Xa = np.vstack([hist.X, X[cur_ids]]) if cur_ids else hist.X
            sa = np.concatenate([hist.sp, np.asarray(cur_sp, dtype="<U32")]) if cur_ids else hist.sp
            ya = np.concatenate([hist.y, np.asarray(cur_y, int)]) if cur_ids else hist.y
            with threadpool_limits(limits=1):
                info = model.fit(Xa, sa, ya); info["n_this_cycle"] = len(cur_y); fits.append(info)
                rem = np.where(~asked)[0]; scores[rem] = model.scores(X[rem], sp_pair[rem])
            if hook is not None:
                dyn["prio"] = hook(self, Q, scores, asked, answers, cur_ids)

        def components():
            nonlocal csz, roots, last_change
            if last_change == Q.n + Q.free: return
            last_change = Q.n + Q.free; roots = np.array([Q.cuf.find(u) for u in range(self.U)]); csz = np.bincount(roots, weights=self.size, minlength=self.U)

        replan()
        while len(answers) < q_max:
            if arm == "control":
                eff = scores
            elif arm == "order":
                eff = dyn["prio"]
            else:
                components(); w = csz[roots[A]] * csz[roots[B]]
                eff = scores * (w if arm == "sw" else np.sqrt(w))
            eff = np.where(asked | dead, -np.inf, eff)
            pi = int(np.argmax(eff))
            if not np.isfinite(eff[pi]): break
            r = Q.step(int(A[pi]), int(B[pi]))
            if r is None:
                dead[pi] = True; continue
            a, b, same = r; n0 = len(answers)
            qlog.append(dict(unit_a=int(A[pi]), unit_b=int(B[pi]), img_a=a, img_b=b, p=float(scores[pi]), answer=bool(same), dataset=int(self.udom[A[pi]]), cand=pi))
            answers.append((a, b, same)); asked[pi] = True; cur_ids.append(pi); cur_y.append(int(same)); cur_sp.append(sp_pair[pi])
            if len(answers) % EVERY == 0 and len(answers) < q_max:
                replan()
        comp = np.array([Q.cuf.find(u) for u in range(self.U)])
        return dict(answers=answers, qlog=qlog, comp=comp, fits=fits, Q=Q)

    # ------------------------------------------------------------------ metrics (ground truth, duplicates removed)
    def metrics(self, comp_unit):
        """comp_unit: (U,) component id of every round-start unit.  -> per-dataset dict of counts (see below)"""
        return partition_counts(self.P, comp_unit[self.unit])


def _c2(n): return n * (n - 1) // 2


def partition_counts(P, lab_img):
    """per dataset (duplicate-file images removed): n, gt_pairs, pred_pairs, tp, needed (sum over identities of distinct labels - 1), bcubed P/R sums"""
    out = {}; gt = P["gt"]; keep0 = ~P["dup"]
    for di, dn in enumerate(P["ds_names"]):
        idx = np.where((P["ds"] == di) & keep0)[0]
        g = gt[idx]; l = lab_img[idx]
        gu, gi = np.unique(g, return_inverse=True); lu, li = np.unique(l, return_inverse=True)
        cont = np.zeros((len(gu), len(lu)), np.int64); np.add.at(cont, (gi, li), 1)
        ng, nl = cont.sum(1), cont.sum(0)
        tp = int(_c2(cont).sum()); gp = int(_c2(ng).sum()); pp = int(_c2(nl).sum())
        needed = int(((cont > 0).sum(1) - 1).sum())
        bp = float((cont[gi, li] / nl[li]).sum()); br = float((cont[gi, li] / ng[gi]).sum())
        out[dn] = dict(n=int(len(idx)), gt_pairs=gp, pred_pairs=pp, tp=tp, needed=needed, bc_p_sum=bp, bc_r_sum=br)
    return out


def derived(c):
    """precision, recall, F1, BCubed F1 from partition_counts of one dataset"""
    pr = c["tp"] / c["pred_pairs"] if c["pred_pairs"] else 1.0; rc = c["tp"] / c["gt_pairs"] if c["gt_pairs"] else 1.0
    f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    bp, br = c["bc_p_sum"] / c["n"], c["bc_r_sum"] / c["n"]; bf = 2 * bp * br / (bp + br) if bp + br else 0.0
    return dict(precision=pr, recall=rc, f1=f1, bcubed_f1=bf, needed=c["needed"], wrong_merge_pairs=c["pred_pairs"] - c["tp"])


def pooled(counts):
    """sum the counts over datasets (micro)"""
    keys = ("n", "gt_pairs", "pred_pairs", "tp", "needed", "bc_p_sum", "bc_r_sum")
    return {k: sum(c[k] for c in counts.values()) for k in keys}


def recovery(base, arm):
    """per dataset: pair recovery = (tp_arm - tp_base) / (gt_pairs - tp_base); wrong joins = newly joined negative pairs; merges recovered = needed_base - needed_arm"""
    out = {}
    for dn in base:
        b, a = base[dn], arm[dn]; miss = b["gt_pairs"] - b["tp"]; rec = a["tp"] - b["tp"]
        out[dn] = dict(missing=miss, recovered_pairs=rec, pair_recovery=(rec / miss) if miss > 0 else float("nan"), wrong_joins=(a["pred_pairs"] - b["pred_pairs"]) - rec, merges_recovered=b["needed"] - a["needed"])
    return out


# ------------------------------------------------------------------ arm result (K1 / K3 / K4 style: closure partition, same base as the control)
def arm_summary(S, r, base=None):
    """metrics of one arm's run on state S: per-dataset counts, pair recovery, merges recovered, questions per dataset, pooled and macro numbers"""
    P = S.P; base = base if base is not None else S.metrics(np.arange(S.U))
    cnt = S.metrics(r["comp"]); rec = recovery(base, cnt)
    qd = collections.Counter(P["ds_names"][x["dataset"]] for x in r["qlog"]); qs = collections.Counter(P["ds_names"][x["dataset"]] for x in r["qlog"] if x["answer"])
    pr = [v["pair_recovery"] for v in rec.values() if v["missing"] > 0]
    pb, pa = pooled(base), pooled(cnt)
    return dict(n_questions=len(r["qlog"]), same=int(sum(x["answer"] for x in r["qlog"])), questions_by_dataset=dict(qd), same_by_dataset=dict(qs),
                macro_pair_recovery=float(np.mean(pr)), n_datasets_macro=len(pr), pooled_pair_recovery=float((pa["tp"] - pb["tp"]) / (pb["gt_pairs"] - pb["tp"])),
                merges_recovered=int(pb["needed"] - pa["needed"]), needed_base=int(pb["needed"]), merges_recovered_share=float((pb["needed"] - pa["needed"]) / pb["needed"]),
                wrong_joins=int(sum(v["wrong_joins"] for v in rec.values())), per_dataset=rec, final=dict((d, derived(c)) for d, c in cnt.items()),
                final_pooled=derived(pa), seastar_questions=int(qd.get("SeaStarReID2023", 0)))


def dup_removed(S):
    """counts removed by the duplicate rule on this state: images, GT-positive pairs missing in the base, questions of the control touching a duplicated image"""
    P = S.P; lab = S.unit; out = {}
    keep_all = dict(P); keep_all["dup"] = np.zeros_like(P["dup"])
    a = partition_counts(keep_all, lab); b = partition_counts(P, lab)
    out["images_removed"] = int(P["dup"].sum()); out["images_removed_by_dataset"] = {d: a[d]["n"] - b[d]["n"] for d in a if a[d]["n"] != b[d]["n"]}
    out["gt_pairs_removed"] = int(sum(a[d]["gt_pairs"] - b[d]["gt_pairs"] for d in a)); out["missing_pairs_removed"] = int(sum((a[d]["gt_pairs"] - a[d]["tp"]) - (b[d]["gt_pairs"] - b[d]["tp"]) for d in a))
    out["questions_touching_dup_image"] = int(sum(P["dup"][S.q["q_img_a"]] | P["dup"][S.q["q_img_b"]]))
    return out


# ------------------------------------------------------------------ multicut through nifty (own env) and graph helpers
NIFTY_PY = "/bhallukah/dd25007/phaseK/nifty_env/bin/python"


def solve_nifty(n, eu, ev, ew, tag="g"):
    import subprocess, tempfile, shutil
    os.makedirs(PH + "/tmp", exist_ok=True); d = tempfile.mkdtemp(dir=PH + "/tmp")
    try:
        np.savez(f"{d}/in.npz", n=n, eu=np.asarray(eu, np.int64), ev=np.asarray(ev, np.int64), ew=np.asarray(ew, np.float64))
        subprocess.run([NIFTY_PY, K + "/tools/partner_k/nifty_solve.py", "solve", f"{d}/in.npz", f"{d}/out.npz"], check=True, capture_output=True)
        z = np.load(f"{d}/out.npz"); return z["labels"], float(z["energy"])
    finally:
        shutil.rmtree(d, ignore_errors=True)


def logit(p, lo=1e-4):
    p = np.clip(p, lo, 1 - lo); return np.log(p / (1 - p))


def cc_labels(n, eu, ev):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    if len(eu) == 0: return np.arange(n)
    g = coo_matrix((np.ones(len(eu)), (eu, ev)), shape=(n, n)); return connected_components(g, directed=False)[1]


def plurality_node(unit, node, U):
    """for every unit the node (label) holding the plurality of its images"""
    n_nodes = int(node.max()) + 1; key = unit.astype(np.int64) * n_nodes + node
    uk, cnt = np.unique(key, return_counts=True); uu, nn = uk // n_nodes, uk % n_nodes
    order = np.lexsort((-cnt, uu)); uu, nn, cnt = uu[order], nn[order], cnt[order]
    first = np.r_[True, uu[1:] != uu[:-1]]; out = np.zeros(U, np.int64); out[uu[first]] = nn[first]; return out
