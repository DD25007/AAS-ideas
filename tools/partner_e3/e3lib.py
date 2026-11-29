"""Phase E3 offline test bed (CPU).  One State = a saved E1 M_FU merge state (cycle 2, 3 or 4 of a seed): the labels the merge step received, the float16 memory bank, the ML/CL lists
before the cycle's merge answers, the run's answer history of the earlier cycles (feature rows as stored), the E2 CPU rerank for `minlink_rerank`, the D3 DINOv2 cache and the species cache.
On it: the M_FU candidate rule (union of the 20-NN lists), the closure of infra.merge_fuse.Questioner, medoids inside the unit's majority dataset; ground truth only answers.
The medoid image of every unit that the real run asked in that cycle is set to the logged image (the medoid of a size-2 unit is an exact tie that the float16 bank cannot resolve, E2.1);
this is applied to every arm.

Arms: FUSE_U (= infra.merge_fuse, selection 'full'), V1 POOL100, V2 PARTIAL, V3 ALLOC on V1, V4 ALLOC on V2; references R_DINO ('dino20' order), B ('centroid20'), ORACLE ('oracle20').
Variants are pre-registered in reports/phaseE3_offline.md's prompt (E3): V1 species model only with >= 100 answers in the species' minority class (else the pooled model with species indicators);
V2 one logistic model with species indicators and species x feature interactions, interactions with an extra L2 penalty C = 0.1 against the main effects' C = 1 (the interaction columns are
scaled by sqrt(0.1), which is the same as a 10x stronger penalty on their coefficients; same solver and settings as FUSE_U); V3/V4 split the 1,250 questions in batches of 50 across species by Thompson
sampling of Beta(1 + same, 1 + different) of the species' answers so far in the run (history + this cycle), numpy seed = the run's train-seed, only species with remaining candidates, inside a species by the
variant's P(same).  Every variant refits after every 250 answers (and before the first question: the history has >= 1,250 answers at cycles 2-4)."""
import sys, json, collections
sys.path.insert(0, "/storage/dd25007/AAS-ideas/tools/partner_e2")
import e2lib as L
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from infra import merge_fuse as MF, merge_oracle as MO

E3 = "/bhallukah/dd25007/phaseE3"
VARIANTS = ("fuse_u", "v1", "v2", "v3", "v4")
Q_TOTAL, BATCH, REFIT = 1250, 50, 250


class Partial:
    """V2: one logistic model on standardised features + species indicators + species x feature interactions (interactions scaled by sqrt(C_int / C): an L2 penalty C_int against C)"""

    def __init__(self, sp_list, C=1.0, C_int=0.1):
        self.sp_list = sorted(sp_list); self.C = C; self.scale = float(np.sqrt(C_int / C)); self.kind = {}

    def _design(self, Z, sp):
        oh = np.stack([(np.asarray(sp) == s).astype(float) for s in self.sp_list], 1)
        inter = np.hstack([Z * oh[:, [i]] for i in range(len(self.sp_list))]) * self.scale
        return np.hstack([Z, oh, inter])

    def fit(self, X, sp, y):
        with threadpool_limits(limits=1):
            X = np.asarray(X); self.sc = StandardScaler().fit(X)
            self.m = LogisticRegression(C=self.C, max_iter=2000, solver="lbfgs").fit(self._design(self.sc.transform(X), sp), np.asarray(y, int))
        self.kind = {s: "partial" for s in self.sp_list}

    def scores(self, X, sp):
        with threadpool_limits(limits=1):
            return self.m.predict_proba(self._design(self.sc.transform(np.asarray(X)), sp))[:, 1]


def make_model(variant, sp_list):
    if variant == "fuse_u": return MF.Fuse(sp_list, "full")
    if variant in ("v1", "v3"): return MF.Fuse(sp_list, "full", min_per_class=100)
    return Partial(sp_list)


def fit_model(model, X, sp, y):
    if isinstance(model, Partial): model.fit(X, sp, y)
    else: model.fit(X, sp, y)


class State:
    def __init__(self, P, s, ep, arm="M_FU"):
        self.P, self.s, self.ep, self.arm = P, s, ep, arm; k = L.CYCLE[ep]; self.k = k
        self.qlog = L.questions(arm, s, ep); Hf = L.hist(arm, s, ep); prev_n = int((Hf.cyc < k).sum()); self.H0 = MF.History(Hf.X[:prev_n], Hf.sp[:prev_n], Hf.y[:prev_n], Hf.cyc[:prev_n])
        labels, bank = L.load_labels(arm, s, ep), L.load_bank(arm, s, ep)
        ml, cl, _ = L.resume_cache(arm, s, ep); ns = sum(x["answer"] for x in self.qlog)
        self.ml_b = [tuple(x) for x in ml[:len(ml) - ns].tolist()]; self.cl_b = [tuple(x) for x in cl[:len(cl) - (len(self.qlog) - ns)].tolist()]
        rb = L.rebuild(P, labels, bank); self.rb = rb; g = rb["g"]; self.g = g
        med = g["medoid"].copy()
        for x in self.qlog: med[x["unit_a"]] = x["img_a"]; med[x["unit_b"]] = x["img_b"]
        g["medoid"] = med
        D = np.load(f"{L.E2D}/rerank/{arm}_s{s}_ep{ep}.npy", mmap_mode="r")
        self.minl = MF.min_linkage(D, g["members"], rb["pairs"]); self.X = np.hstack([rb["X6"], self.minl[:, None]]); self.pairs = rb["pairs"]; self.sp_pair = rb["sp_pair"]
        self.sp_list = sorted(set(self.sp_pair.tolist()) | set(self.H0.sp.tolist())); self.N = len(P["gt"]); self.labels = labels; self.bank = bank
        self.species_img = P["species_img"]; self.unit = g["unit"]
        self.sp_of_dataset = {}
        for d in P["ds_names"]: self.sp_of_dataset[d] = P["species_img"][np.where(P["dset"] == d)[0][0]]
        self.labels_unit_needed_pre = None

    # ------------------------------------------------------------------ orders for the references
    def static_order(self, mode):
        g = self.g; gt = self.P["gt"]
        ident = [set(gt[m].tolist()) for m in g["members"]] if mode == "oracle20" else None
        iu0, iu1, o, *_ = MO.order_pairs(g, 20, mode, dino=self.P["dino"] if mode == "dino20" else None, ident=ident)
        return list(zip(iu0[o].tolist(), iu1[o].tolist()))

    def new_Q(self, gt, forced=None):
        return MF.Questioner(self.g, self.N, self.ml_b, self.cl_b, gt, forced)

    def run_static(self, order, gt, q=Q_TOTAL, forced=None):
        Q = self.new_Q(gt, forced); out = []
        for A, B in order:
            if len(out) >= q: break
            r = Q.step(A, B)
            if r is None: continue
            out.append(dict(n=len(out), A=int(A), B=int(B), a=r[0], b=r[1], same=r[2], p=None))
        return out, Q

    # ------------------------------------------------------------------ the fused loop (FUSE_U and V1-V4)
    def run_fuse(self, variant, gt, forced=None, train_seed=0, q_max=Q_TOTAL):
        pairs, X, sp_pair, key2i = self.pairs, self.X, self.sp_pair, self.rb["key2i"]
        model = make_model(variant, self.sp_list); alloc = variant in ("v3", "v4"); rng = np.random.default_rng(train_seed)
        Q = self.new_Q(gt, forced); out = []; asked = np.zeros(len(pairs), bool); cur = []; curs = []; cury = []
        scores = np.full(len(pairs), np.nan); H0 = self.H0
        cnt = collections.defaultdict(lambda: [0, 0])                       # species -> [same, different] over the run so far
        for sp_, y_ in zip(H0.sp.tolist(), H0.y.tolist()): cnt[sp_][0 if y_ else 1] += 1
        st = dict(order=None, ptr=0, lists=None, ptrs=None)

        def replan():
            Xa = np.vstack([H0.X, X[cur]]) if cur else H0.X; sa = np.concatenate([H0.sp, np.asarray(curs, dtype="<U32")]) if cur else H0.sp; ya = np.concatenate([H0.y, np.asarray(cury, int)]) if cur else H0.y
            fit_model(model, Xa, sa, ya)
            rem = np.where(~asked)[0]; sc = model.scores(X[rem], sp_pair[rem]); scores[rem] = sc
            o = rem[np.argsort(-sc, kind="stable")]
            if alloc:
                st["lists"] = {s_: o[sp_pair[o] == s_] for s_ in self.sp_list}; st["ptrs"] = {s_: 0 for s_ in self.sp_list}
            else:
                st["order"] = o; st["ptr"] = 0

        def ask(pi):
            A, B = int(pairs[pi, 0]), int(pairs[pi, 1]); r = Q.step(A, B)
            if r is None: return False
            sp_ = sp_pair[pi]; out.append(dict(n=len(out), A=A, B=B, a=r[0], b=r[1], same=r[2], p=float(scores[pi]), species=str(sp_), dataset=self.P["ds_names"][int(self.g["udom"][A])]))
            asked[pi] = True; cur.append(pi); curs.append(sp_); cury.append(int(r[2])); cnt[sp_][0 if r[2] else 1] += 1
            return True

        replan(); stop = "budget"; last_n = 0
        while len(out) < q_max:
            if len(out) > 0 and len(out) % REFIT == 0 and len(out) != last_n: replan(); last_n = len(out)
            if not alloc:
                if st["ptr"] >= len(st["order"]): stop = "exhausted"; break
                ask(int(st["order"][st["ptr"]])); st["ptr"] += 1
            else:
                quota = min(BATCH, q_max - len(out)); n0 = len(out)
                el = [s_ for s_ in self.sp_list if st["ptrs"][s_] < len(st["lists"][s_])]
                if not el: stop = "exhausted"; break
                draws = {s_: rng.beta(1 + cnt[s_][0], 1 + cnt[s_][1]) for s_ in el}
                for s_ in sorted(el, key=lambda z: -draws[z]):
                    lst = st["lists"][s_]
                    while len(out) - n0 < quota and st["ptrs"][s_] < len(lst):
                        pi = int(lst[st["ptrs"][s_]]); st["ptrs"][s_] += 1; ask(pi)
                    if len(out) - n0 >= quota: break
        return out, Q, stop

    # ------------------------------------------------------------------ metrics
    def _needed(self, comp_img):
        """per species: sum over GT identities of (distinct components - 1)"""
        gt = self.P["gt"]; res = {}
        for sp_ in sorted(set(self.species_img.tolist())):
            m = np.where(self.species_img == sp_)[0]
            key = np.unique(np.stack([gt[m], comp_img[m]], 1), axis=0)
            res[sp_] = int(len(key) - len(np.unique(gt[m])))
        return res

    def needed_pre(self):
        if self.labels_unit_needed_pre is None: self.labels_unit_needed_pre = self._needed(self.unit)
        return self.labels_unit_needed_pre

    def metrics(self, answers):
        """merges recovered = fragments removed: units joined by the ML pairs and the 'same' answers, per species"""
        p = np.arange(self.g["U"])
        def find(x):
            while p[x] != x: p[x] = p[p[x]]; x = p[x]
            return x
        for a, b in self.ml_b:
            ra, rb = find(self.unit[a]), find(self.unit[b])
            if ra != rb: p[rb] = ra
        for x in answers:
            if x["same"]:
                ra, rb = find(self.unit[x["a"]]), find(self.unit[x["b"]])
                if ra != rb: p[rb] = ra
        comp = np.array([find(u) for u in range(self.g["U"])])[self.unit]
        post = self._needed(comp); pre = self.needed_pre()
        sp_q = collections.defaultdict(lambda: [0, 0])
        for x in answers: sp_q[self.species_img[x["a"]]][0 if x["same"] else 1] += 1
        per = {s_: dict(questions=sum(sp_q[s_]), same=sp_q[s_][0], recovered=pre[s_] - post[s_], needed_pre=pre[s_]) for s_ in pre}
        rates = [float(np.mean([x["same"] for x in answers[i:i + REFIT]])) for i in range(0, len(answers), REFIT) if len(answers[i:i + REFIT]) == REFIT]
        return dict(n=len(answers), same=int(sum(x["same"] for x in answers)), recovered=int(sum(pre.values()) - sum(post.values())), needed_pre=int(sum(pre.values())), cliffs=int(sum(r < 0.10 for r in rates)), batch_rates=[round(r, 3) for r in rates], per_species=per)


def logged_match(sim_pairs, qlog):
    """sim_pairs: list of (A, B); compares with the logged (unit_a, unit_b) of the real run"""
    lg = [(x["unit_a"], x["unit_b"]) for x in qlog]; n = min(len(lg), len(sim_pairs))
    eq = sum(1 for i in range(n) if lg[i] == sim_pairs[i]); first = next((i for i in range(n) if lg[i] != sim_pairs[i]), None)
    key = lambda t: (min(t), max(t))
    return dict(n_logged=len(lg), n_sim=len(sim_pairs), same_position=eq, first_divergence=first, set_overlap=len({key(t) for t in lg} & {key(t) for t in sim_pairs}))
