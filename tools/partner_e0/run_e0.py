"""E0.1 candidate recall + E0.2 FUSE / FUSE_U simulation for one D1 seed.  usage: run_e0.py <seed> [--permtest]
Output /bhallukah/dd25007/phaseE0/out/e0_s{seed}.json.  CPU (needs /bhallukah/dd25007/phaseE0/rerank_s{seed}.npy from rerank_gpu.py)."""
import os, sys, json, time, collections, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e0lib import *
import fuse as FU
from frag import fragment_rows
T0 = time.time()
def log(*a): print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)

ap = argparse.ArgumentParser(); ap.add_argument("seed", type=int); ap.add_argument("--permtest", action="store_true"); a = ap.parse_args()
s = a.seed
st = load_state(s, with_rerank=True)
g, S = st["g"], st["S"]; U, udom = g["U"], g["udom"]; ds_names = st["ds_names"]
res = dict(seed=s, n_units=int(U), dino_sha=dino_sha(), need_all=int(sum(S["need"].values())), need={k: int(v) for k, v in S["need"].items()})

# ---------------------------------------------------------------- candidate sets
nb_mem = neighbours(st["cm"], udom, 20); nb_dino = neighbours(st["cd"], udom, 20); nb_mem40 = neighbours(st["cm"], udom, 40)
cand_a = pair_set(nb_mem); cand_b = pair_set(nb_dino); cand_u = cand_a | cand_b; cand_d = pair_set(nb_mem40)
res["candidate_pairs"] = dict(a_mem20=len(cand_a), b_dino20=len(cand_b), c_union=len(cand_u), d_mem40=len(cand_d))
log("candidates", res["candidate_pairs"])

# ---------------------------------------------------------------- E0.1 recall
rows = [r for r in fragment_rows(S["u"], st["G"], st["dset"], ds_names) if r["partners"]]
def hit_dir(nb, r): return any(p in set(nb[r["unit"]].tolist()) for p in r["partners"])
def hit_sym(cs, r): return any((min(r["unit"], p), max(r["unit"], p)) in cs for p in r["partners"])
per = collections.defaultdict(lambda: collections.Counter())
for r in rows:
    for key in (r["dataset"], "ALL"):
        c = per[key]; c["n"] += 1
        c["a"] += hit_dir(nb_mem, r); c["b"] += hit_dir(nb_dino, r); c["c"] += hit_dir(nb_mem, r) or hit_dir(nb_dino, r); c["d"] += hit_dir(nb_mem40, r)
        c["a_sym"] += hit_sym(cand_a, r); c["b_sym"] += hit_sym(cand_b, r); c["c_sym"] += hit_sym(cand_u, r); c["d_sym"] += hit_sym(cand_d, r)
res["recall"] = {k: dict(v) for k, v in per.items()}
usz = [len(set(nb_mem[u].tolist()) | set(nb_dino[u].tolist())) for u in range(U)]
res["union_size_per_unit"] = dict(mean=float(np.mean(usz)), by_dataset={d: float(np.mean([usz[u] for u in range(U) if ds_names[udom[u]] == d])) for d in ds_names})
log("recall ALL", dict(per["ALL"]), "mean union size", res["union_size_per_unit"]["mean"])

# ---------------------------------------------------------------- static orders and validation against infra/merge_oracle.ask
gtj, dsj = st["gt"], st["ds"]
def pid_key(order): return [(A, B, (min(A, B), max(A, B))) for A, B, _ in order]
res["static"] = {}
for name, mode in (("B", "centroid20"), ("R_DINO", "dino20"), ("ORACLE", "oracle20")):
    order = pid_key(static_order(st, mode))
    L = DynLoop(st); snap = L.run(order)
    ans, stats = MO.ask(st["P"], st["feat"], st["ml"], st["cl"], gtj, dsj, 5000, mode=mode, dino=st["dino"] if mode == "dino20" else None)
    same_as_ask = [(x[0], x[1], x[2]) for x in L.answers] == [(int(x), int(y), bool(z)) for x, y, z in ans]
    assert same_as_ask, f"{name}: DynLoop != infra/merge_oracle.ask"
    res["static"][name] = {str(q): snap[q] for q in QS}; res["static"][name]["same_as_ask"] = same_as_ask
    log(name, "== ask:", same_as_ask, {q: (sum(snap[q]["recovered"].values()), snap[q]["wasted"]) for q in QS})

# ---------------------------------------------------------------- features for the candidate universe
pairs = np.array(sorted(cand_u), dtype=np.int64)
base_o = np.lexsort((pairs[:, 1], pairs[:, 0], -st["cm"][pairs[:, 0], pairs[:, 1]]))        # centroid order, ties by index
pairs = pairs[base_o]
R_mem = full_ranks(st["cm"], udom); R_dino = full_ranks(st["cd"], udom)
t = time.time(); ml_ = min_linkage(st, pairs); log("min-linkage for", len(pairs), "pairs", f"{time.time() - t:.0f}s")
X = FU.build_features(st, pairs, R_mem, R_dino, ml_)
sp_pair = st["usp"][pairs[:, 0]]
key2i = {(int(u), int(v)): i for i, (u, v) in enumerate(pairs.tolist())}
in_a = np.array([(int(u), int(v)) in cand_a for u, v in pairs.tolist()])
res["feature_summary"] = {FU.FEATURES[j]: [float(X[:, j].mean()), float(X[:, j].std())] for j in range(X.shape[1])}


def run_fuse(pool_mask, tag, loop_state=st, forced=None, record_fits=False):
    """first 1,250 questions in R_DINO order, then P(same) order of the remaining pool pairs, refit every 250 answers"""
    first = pid_key(static_order(st, "dino20"))
    model = FU.Fuse(X, sp_pair); fits = []
    pool_idx = np.where(pool_mask)[0]                  # indices into pairs (already in centroid order)

    def replan(answers):
        ids = [key2i[a[3]] for a in answers]; y = [int(a[2]) for a in answers]
        info = model.fit(ids, y)
        if record_fits: fits.append(info)
        asked = set(ids)
        rem = np.array([i for i in pool_idx if i not in asked])
        sc = model.scores(rem)
        o = np.argsort(-sc, kind="stable")
        return [(int(pairs[i, 0]), int(pairs[i, 1]), (int(pairs[i, 0]), int(pairs[i, 1]))) for i in rem[o]]

    L = DynLoop(loop_state, forced=forced)
    snap = L.run(first, replan=replan)
    return L, snap, fits

for tag, mask in (("FUSE", in_a), ("FUSE_U", np.ones(len(pairs), bool))):
    L, snap, fits = run_fuse(mask, tag, record_fits=(s == 0))
    res[tag] = {str(q): snap[q] for q in QS}
    if s == 0: res[tag + "_fits"] = fits
    res[tag + "_pool_pairs"] = int(mask.sum())
    log(tag, {q: (sum(snap[q]["recovered"].values()), snap[q]["wasted"]) for q in QS})
    if tag == "FUSE":
        fuse_answers = [(x[0], x[1], x[2], x[3]) for x in L.answers]

# ---------------------------------------------------------------- the permuted-GT test of D3.1, for FUSE
if a.permtest:
    import inspect
    res["permtest"] = {"fit_signature": list(inspect.signature(FU.Fuse.fit).parameters), "scores_signature": list(inspect.signature(FU.Fuse.scores).parameters),
                       "build_features_signature": list(inspect.signature(FU.build_features).parameters)}
    assert not any("gt" in p.lower() or p == "G" for k in ("fit_signature", "scores_signature", "build_features_signature") for p in res["permtest"][k])
    out = []
    for seed in (1, 2, 3):
        st_p = dict(st); st_p["gt"] = st["gt"][np.random.default_rng(seed).permutation(len(st["gt"]))]
        Lp, snp, _ = run_fuse(in_a, "FUSE", loop_state=st_p)                                         # permuted GT, free answers
        Lf, snf, _ = run_fuse(in_a, "FUSE", loop_state=st_p, forced=[x[2] for x in fuse_answers])    # permuted GT, the real answers fed in
        qs_real = [x[3] for x in fuse_answers]; qs_perm = [x[3] for x in Lp.answers]; qs_forced = [x[3] for x in Lf.answers]
        first_div = next((i for i, (x, y) in enumerate(zip(qs_real, qs_perm)) if x != y), None)
        first_ans = next((i for i, (x, y) in enumerate(zip(fuse_answers, Lp.answers)) if x[2] != y[2]), None)
        out.append(dict(perm_seed=seed, first_divergence_free=first_div, first_changed_answer=first_ans, questions_identical_through_first_changed_answer=(first_div is None) or (first_ans is None) or first_div > first_ans,
                        forced_all_questions_identical=qs_forced == qs_real, same_real=sum(x[2] for x in fuse_answers), same_perm=sum(x[2] for x in Lp.answers)))
        log("permtest", out[-1])
    res["permtest"]["runs"] = out
    assert all(r["forced_all_questions_identical"] and r["questions_identical_through_first_changed_answer"] for r in out)

json.dump(res, open(f"{E0}/out/e0_s{s}.json", "w"), indent=1, default=str)
log("saved", f"{E0}/out/e0_s{s}.json")
