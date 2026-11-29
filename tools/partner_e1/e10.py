"""E1.0 (CPU): FUSE_U-SEL on the E0 setup (D1 states, same simulator DynLoop of tools/partner_e0/e0lib.py, same features and candidate union).  usage: e10.py <seed>
The scorer classes are those of infra/merge_fuse.py (the in-run code); the loop, the features and the candidate lists are E0's own, so the in-run question loop is tested against an
independent implementation (gate E1.3-1).  Variants: FUSE_U (selection 'full', regression against the E0 result), FUSE_U_SEL (selection 'sel').
Permuted-GT test (as run_e0.py, for FUSE_U_SEL, on every seed).  Output /bhallukah/dd25007/phaseE1/out/e10_s{seed}.json"""
import os, sys, json, time, inspect
sys.path.insert(0, "/storage/dd25007/AAS-ideas/tools/partner_e0")
from e0lib import *
import fuse as FU0                      # E0 feature builder
from infra import merge_fuse as MF
T0 = time.time()
def log(*a): print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)
s = int(sys.argv[1]); OUT = "/bhallukah/dd25007/phaseE1/out"
st = load_state(s, with_rerank=True); g = st["g"]; udom = g["udom"]
nb_mem = neighbours(st["cm"], udom, 20); nb_dino = neighbours(st["cd"], udom, 20)
cand_a = pair_set(nb_mem); cand_u = cand_a | pair_set(nb_dino)
pairs = np.array(sorted(cand_u), dtype=np.int64)
pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0], -st["cm"][pairs[:, 0], pairs[:, 1]]))]
R_mem = full_ranks(st["cm"], udom); R_dino = full_ranks(st["cd"], udom)
X = FU0.build_features(st, pairs, R_mem, R_dino, min_linkage(st, pairs))
sp_pair = st["usp"][pairs[:, 0]]; key2i = {(int(u), int(v)): i for i, (u, v) in enumerate(pairs.tolist())}
pid_key = lambda order: [(A, B, (min(A, B), max(A, B))) for A, B, _ in order]
log("pool pairs", len(pairs))

def run_variant(selection, loop_state=st, forced=None):
    model = MF.Fuse(sorted(set(sp_pair.tolist())), selection); fits = []
    first = pid_key(static_order(st, "dino20"))
    def replan(answers):
        ids = [key2i[a[3]] for a in answers]; y = [int(a[2]) for a in answers]
        info = model.fit(X[ids], sp_pair[ids], y); info["n_answers"] = len(y); fits.append(info)
        asked = set(ids); rem = np.array([i for i in range(len(pairs)) if i not in asked])
        sc = model.scores(X[rem], sp_pair[rem]); o = np.argsort(-sc, kind="stable")
        return [(int(pairs[i, 0]), int(pairs[i, 1]), (int(pairs[i, 0]), int(pairs[i, 1]))) for i in rem[o]]
    L = DynLoop(loop_state, forced=forced); snap = L.run(first, replan=replan)
    return L, snap, fits

res = dict(seed=s, n_pool_pairs=len(pairs))
E0r = json.load(open(f"/bhallukah/dd25007/phaseE0/out/e0_s{s}.json"))
runs = {}
for tag, sel in (("FUSE_U", "full"), ("FUSE_U_SEL", "sel")):
    L, snap, fits = run_variant(sel); runs[tag] = L
    res[tag] = {str(q): snap[q] for q in QS}; res[tag + "_fits"] = fits
    res[tag + "_questions"] = [(x[0], x[1], x[2], list(x[3])) for x in L.answers]
    log(tag, {q: (sum(snap[q]["recovered"].values()), snap[q]["wasted"]) for q in QS})
# regression: the infra scorer in E0's loop reproduces E0's FUSE_U
res["regression_FUSE_U_vs_E0"] = {str(q): (res["FUSE_U"][str(q)]["recovered"] == E0r["FUSE_U"][str(q)]["recovered"] and res["FUSE_U"][str(q)]["wasted"] == E0r["FUSE_U"][str(q)]["wasted"]) for q in QS}
log("FUSE_U equals E0's FUSE_U:", res["regression_FUSE_U_vs_E0"])
# permuted-GT test for FUSE_U_SEL
res["permtest"] = {"fit_signature": list(inspect.signature(MF.Fuse.fit).parameters), "scores_signature": list(inspect.signature(MF.Fuse.scores).parameters)}
assert not any("gt" in p.lower() for k in ("fit_signature", "scores_signature") for p in res["permtest"][k])
real = runs["FUSE_U_SEL"].answers; out = []
for seed in (1, 2, 3):
    st_p = dict(st); st_p["gt"] = st["gt"][np.random.default_rng(seed).permutation(len(st["gt"]))]
    Lp, _, _ = run_variant("sel", loop_state=st_p)
    Lf, _, _ = run_variant("sel", loop_state=st_p, forced=[x[2] for x in real])
    qr, qp, qf = [x[3] for x in real], [x[3] for x in Lp.answers], [x[3] for x in Lf.answers]
    fd = next((i for i, (x, y) in enumerate(zip(qr, qp)) if x != y), None); fa = next((i for i, (x, y) in enumerate(zip(real, Lp.answers)) if x[2] != y[2]), None)
    out.append(dict(perm_seed=seed, first_divergence_free=fd, first_changed_answer=fa, questions_identical_through_first_changed_answer=(fd is None) or (fa is None) or fd > fa,
                    forced_all_questions_identical=qf == qr, same_real=sum(x[2] for x in real), same_perm=sum(x[2] for x in Lp.answers)))
    log("permtest", out[-1])
res["permtest"]["runs"] = out
assert all(r["forced_all_questions_identical"] and r["questions_identical_through_first_changed_answer"] for r in out)
json.dump(res, open(f"{OUT}/e10_s{s}.json", "w"), indent=1, default=str)
log("saved")
