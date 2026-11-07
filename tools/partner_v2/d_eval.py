"""Phase V2a part D, stage 1 evaluation (CPU): does matching more diverse photos per group add evidence beyond the 7 scorer features?  Specification: reports/phaseV2_prereg.md §2 items 11-18 with addendum 1 (grouped CV).
Reads the sample of d_prep.py (sample.pkl) and the matcher cache ($D/lf_cache).  Labels (ground truth) are read here and only here: label = the two units have the same plurality GT identity.
usage: d_eval.py [--synthetic]   (--synthetic: made-up inlier counts for every pair, plumbing test only; writes to $D/synthetic/)   -> $D/d_result.json, $D/d_tables.md"""
import os, sys, json, pickle, collections
V = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, V); sys.path.insert(0, os.path.join(V, "tools", "partner_v"))
import numpy as np
import vlib
from vlib import KL, MF
from infra.lf_feature import LFCache, keys_of
from threadpoolctl import threadpool_limits
from sklearn.metrics import average_precision_score, roc_auc_score

D = "/bhallukah/dd25007/phaseV2/D"; TAU = 20; SCHEMES = ("M", "N", "U", "F"); MODELS = ("base",) + SCHEMES
synth = "--synthetic" in sys.argv
OUT = D + ("/synthetic" if synth else ""); os.makedirs(OUT, exist_ok=True)


def plurality(gt, members):
    c = collections.Counter(gt[members].tolist()); top = max(c.values()); return min(k for k, v in c.items() if v == top)


def folds_of(rows, nfold=5):
    """addendum 1: Louvain communities (seed 0) of the unit graph of the sampled pairs -> folds (greedy by intra-community pair count).  -> (unit->fold dict, info)"""
    import networkx as nx
    from networkx.algorithms.community import louvain_communities
    G = nx.Graph(); G.add_edges_from(sorted({(min(r["u"], r["v"]), max(r["u"], r["v"])) for r in rows}))
    comms = louvain_communities(G, resolution=1, seed=0); cid = {u: i for i, c in enumerate(comms) for u in c}
    intra = collections.Counter(); 
    for r in rows:
        if cid[r["u"]] == cid[r["v"]]: intra[cid[r["u"]]] += 1
    order = sorted(range(len(comms)), key=lambda i: (-intra[i], min(comms[i]))); load = [0] * nfold; ufold = {}
    for i in order:
        f = min(range(nfold), key=lambda k: (load[k], k)); load[f] += intra[i]
        for u in comms[i]: ufold[u] = f
    return ufold, dict(n_communities=len(comms), intra_pairs_per_fold=load, _cid={int(u): int(c) for u, c in cid.items()})


def feats(inl):
    inl = np.asarray(inl, float)
    return [np.log1p(inl.max()), np.log1p(np.median(inl)), float((inl >= TAU).mean())]


def main():
    P = KL.pool(); gt = P["gt"]; ds_names = P["ds_names"]
    rows = pickle.load(open(f"{D}/sample.pkl", "rb")); cache = LFCache(f"{D}/lf_cache")
    allp = sorted({p for r in rows for sch in SCHEMES for p in r["pairs"][sch]}); k_all = keys_of(np.array(allp))
    v, found = cache.lookup(k_all)
    if synth: v = np.random.default_rng(0).integers(0, 200, len(k_all)).astype(np.int32); found[:] = True
    assert found.all(), f"{int((~found).sum())} of {len(found)} image pairs are not in the matcher cache"
    lut = dict(zip(k_all.tolist(), v.tolist()))
    res = dict(tau=TAU, synthetic=synth, states={}, n_pairs=len(rows)); per_model_scores = {m: [] for m in MODELS}; all_y = []; all_ds = []; all_state = []
    X10 = {}
    for seed in range(4):
        S = KL.KState(seed, 20, with_rerank=False); R = [r for r in rows if r["seed"] == seed]; n = len(R)
        sp = np.array([r["species"] for r in R]); cand = np.array([r["cand"] for r in R]); X7 = S.X[cand]
        maj = {}
        for r in R:
            for u in (r["u"], r["v"]):
                if u not in maj: maj[u] = plurality(gt, S.g["members"][u])
        y = np.array([int(maj[r["u"]] == maj[r["v"]]) for r in R]); ds = np.array([r["ds"] for r in R])
        F = {sch: np.array([feats([lut[int(a) << 32 | int(b)] for a, b in r["pairs"][sch]]) for r in R]) for sch in SCHEMES}
        ufold, finfo = folds_of(R); cidmap = finfo.pop("_cid"); fu = np.array([ufold[r["u"]] for r in R]); fv = np.array([ufold[r["v"]] for r in R]); tested = fu == fv
        sp_list = sorted(set(sp.tolist()) | set(S.hist.sp.tolist())); finfo["tested_pairs"] = int(tested.sum()); finfo["tested_frac"] = round(float(tested.mean()), 4)
        sc = {}
        for m in MODELS:
            X = X7 if m == "base" else np.hstack([X7, F[m]]); oof = np.full(n, np.nan)
            for f in range(5):
                te = tested & (fu == f); tr = (fu != f) & (fv != f)
                if te.sum() == 0: continue
                with threadpool_limits(limits=1):
                    mod = MF.Fuse(sp_list, "full"); mod.fit(X[tr], sp[tr], y[tr]); oof[te] = mod.scores(X[te], sp[te])
            sc[m] = oof
        finfo["train_sizes"] = [int(((fu != f) & (fv != f)).sum()) for f in range(5)]; finfo["unit_fold"] = {int(u): int(f) for u, f in ufold.items()}
        st = dict(n=n, n_tested=int(tested.sum()), n_same_tested=int(y[tested].sum()), folds=finfo, metrics={})
        top = int(round(0.4 * int(tested.sum())))
        for m in MODELS:
            yt, st_ = y[tested], sc[m][tested]; o = np.argsort(-st_, kind="stable")[:top]
            st["metrics"][m] = dict(AP=float(average_precision_score(yt, st_)), AUC=float(roc_auc_score(yt, st_)), same_in_top40=int(yt[o].sum()), top40_n=top)
        st["tested_mask"] = tested.tolist()
        np.savez(f"{OUT}/oof_s{seed}.npz", y=y, tested=tested, ds=ds, cid=np.array([cidmap[r["u"]] for r in R]), **{f"sc_{m}": sc[m] for m in MODELS})
        res["states"][seed] = st
        for m in MODELS: per_model_scores[m].append(sc[m][tested])
        all_y.append(y[tested]); all_ds.append(ds[tested]); all_state.append(np.full(int(tested.sum()), seed))
        # coverage / scheme differences
        st["both_ge3"] = float(np.mean([r["usable_u"] >= 3 and r["usable_v"] >= 3 for r in R]))
        X10[seed] = None
        print(f"state s{seed}: n={n} tested={int(tested.sum())} same={int(y[tested].sum())} AP " + " ".join(f"{m}={st['metrics'][m]['AP']:.4f}" for m in MODELS), flush=True)
    y = np.concatenate(all_y); ds = np.concatenate(all_ds); stt = np.concatenate(all_state); sc = {m: np.concatenate(per_model_scores[m]) for m in MODELS}
    pooled = {m: dict(AP=float(average_precision_score(y, sc[m])), AUC=float(roc_auc_score(y, sc[m]))) for m in MODELS}
    res["pooled"] = pooled; res["pooled_n_tested"] = int(len(y)); res["pooled_same"] = int(y.sum())
    dAP = {m: pooled[m]["AP"] - pooled["base"]["AP"] for m in SCHEMES}; dAUC = {m: pooled[m]["AUC"] - pooled["base"]["AUC"] for m in SCHEMES}
    res["delta_AP_pooled"] = dAP; res["delta_AUC_pooled"] = dAUC
    rule = {}
    for x in ("N", "U", "F"):
        wins = sum(res["states"][s]["metrics"][x]["AP"] > res["states"][s]["metrics"]["M"]["AP"] for s in range(4))
        c1 = dAP[x] - dAP["M"] >= 0.02; c2 = wins >= 3; c3 = dAP[x] >= 0.03
        rule[x] = dict(dAP_x=dAP[x], dAP_m=dAP["M"], diff=dAP[x] - dAP["M"], states_x_beats_m=int(wins), c1_diff_ge_0p02=bool(c1), c2_ge_3_of_4_states=bool(c2), c3_dAP_ge_0p03=bool(c3), ALIVE=bool(c1 and c2 and c3))
    res["rule"] = rule; res["alive"] = [x for x in rule if rule[x]["ALIVE"]]
    per_ds = {}
    for d in sorted(set(ds.tolist())):
        m_ = ds == d; npos = int(y[m_].sum()); row = dict(n=int(m_.sum()), n_pos=npos)
        if 0 < npos < m_.sum():
            ap = {m: float(average_precision_score(y[m_], sc[m][m_])) for m in MODELS}; row.update(AP=ap, dAP={m: ap[m] - ap["base"] for m in SCHEMES})
        per_ds[ds_names[d]] = row
    res["per_dataset"] = per_ds
    # coverage: both units >= 3 usable images; schemes differing from M / from each other (pairs where the member sets differ)
    cov = {}
    for r in rows:
        d = ds_names[r["ds"]]; c = cov.setdefault(d, dict(n=0, both_ge3=0, N_differs=0, U_differs=0, F_differs=0, U_differs_N=0, F_differs_N=0))
        c["n"] += 1; c["both_ge3"] += int(r["usable_u"] >= 3 and r["usable_v"] >= 3)
        for x in ("N", "U", "F"): c[f"{x}_differs"] += int(r["pairs"][x] != r["pairs"]["M"])
        c["U_differs_N"] += int(r["pairs"]["U"] != r["pairs"]["N"]); c["F_differs_N"] += int(r["pairs"]["F"] != r["pairs"]["N"])
    res["coverage"] = cov
    # matcher features, descriptive: mean n image pairs per scheme
    for s_ in res["states"].values(): s_.pop("tested_mask", None)
    json.dump(res, open(f"{OUT}/d_result.json", "w"), indent=1, default=float)
    L = ["| model | pooled AP | ΔAP vs 7 features | pooled AUC | ΔAUC | " + " | ".join(f"AP s{s}" for s in range(4)) + " | same in top 40% (s0/s1/s2/s3) |", "|---|---|---|---|---|" + "---|" * 4 + "---|"]
    for m in MODELS:
        L.append(f"| {'7 features' if m == 'base' else '7 + ' + m} | {pooled[m]['AP']:.4f} | {'' if m == 'base' else f'{dAP[m]:+.4f}'} | {pooled[m]['AUC']:.4f} | {'' if m == 'base' else f'{dAUC[m]:+.4f}'} | "
                 + " | ".join(f"{res['states'][s]['metrics'][m]['AP']:.4f}" for s in range(4)) + " | " + " / ".join(str(res['states'][s]['metrics'][m]['same_in_top40']) for s in range(4)) + " |")
    L.append(""); L.append("| scheme | ΔAP(X) | ΔAP(X) − ΔAP(M) | states where AP(X) > AP(M) | ΔAP(X) ≥ +0.03 | diff ≥ +0.02 | ≥ 3/4 states | ALIVE |"); L.append("|---|---|---|---|---|---|---|---|")
    for x in ("N", "U", "F"):
        r = rule[x]; L.append(f"| {x} | {r['dAP_x']:+.4f} | {r['diff']:+.4f} | {r['states_x_beats_m']}/4 | {r['c3_dAP_ge_0p03']} | {r['c1_diff_ge_0p02']} | {r['c2_ge_3_of_4_states']} | **{r['ALIVE']}** |")
    L.append(""); L.append("Per dataset (pooled over the 4 states): ΔAP vs the 7-feature model; blank = no positives or no negatives\n"); L.append("| dataset | pairs | same | base AP | ΔAP M | ΔAP N | ΔAP U | ΔAP F |"); L.append("|---|---|---|---|---|---|---|---|")
    for d, r in per_ds.items():
        if "AP" in r: L.append(f"| {d} | {r['n']} | {r['n_pos']} | {r['AP']['base']:.3f} | " + " | ".join(f"{r['dAP'][m]:+.3f}" for m in SCHEMES) + " |")
        else: L.append(f"| {d} | {r['n']} | {r['n_pos']} | | | | | |")
    L.append(""); L.append("Coverage (per dataset): sampled pairs; share with both units ≥ 3 usable images; share where the scheme's image pairs differ from M's; U and F differ from N\n"); L.append("| dataset | pairs | both ≥ 3 | N ≠ M | U ≠ M | F ≠ M | U ≠ N | F ≠ N |"); L.append("|---|---|---|---|---|---|---|---|")
    for d, c in cov.items(): L.append(f"| {d} | {c['n']} | {c['both_ge3'] / c['n']:.3f} | {c['N_differs'] / c['n']:.3f} | {c['U_differs'] / c['n']:.3f} | {c['F_differs'] / c['n']:.3f} | {c['U_differs_N'] / c['n']:.3f} | {c['F_differs_N'] / c['n']:.3f} |")
    L.append(""); L.append("Folds (addendum 1): " + "; ".join(f"s{s}: tested {res['states'][s]['n_tested']} of {res['states'][s]['n']}, " + str({k: v for k, v in res['states'][s]['folds'].items() if k != 'unit_fold'}) for s in range(4)))
    open(f"{OUT}/d_tables.md", "w").write("\n".join(L)); print("\n".join(L[:12]))


if __name__ == "__main__":
    main()
