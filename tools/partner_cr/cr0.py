"""CR0 on one state: (a)/(b)/(c) decomposition of the needed merges + k-sweep of the union recall (addendum 1 items 1-9).  usage: cr0.py <seed> <epoch> -> phaseCR/cr0_s<seed>_ep<epoch>.json"""
import sys
sys.path.insert(0, "/storage/dd25007/AAS-ideas-cr/tools/partner_cr")
import crlib as C
from crlib import KL, MF, np, json, time, collections
s, ep = int(sys.argv[1]), int(sys.argv[2]); t0 = time.time()
S = KL.KState(s, ep, with_rerank=False); P = S.P; dn = P["ds_names"]; n_ds = len(dn)
H = C.Holdings(S); base = S.metrics(np.arange(S.U)); assert H.N == KL.pooled(base)["needed"], (H.N, KL.pooled(base)["needed"])
assert all(base[d]["needed"] == int(H.N_by_ds[i]) for i, d in enumerate(dn))
cm, cd, dc = C.centroid_sims(S); udom = S.udom
nb_m = MF.neighbours(cm, udom, 80); nb_d = MF.neighbours(cd, udom, 80)
Q = MF.Questioner(S.g, P["N"], S.ml_b, S.cl_b, P["gt"])
res = dict(seed=s, epoch=ep, U=int(S.U), N=int(H.N), N_by_dataset={d: int(H.N_by_ds[i]) for i, d in enumerate(dn)}, sweep={}, views={})
# the k = 20 union is the dumped list
u20 = C.to_pairs([nb_m, nb_d], 20); res["union20_equals_dump"] = bool(u20.shape == S.pairs.shape and (u20[np.lexsort((u20[:, 1], u20[:, 0]))] == S.pairs[np.lexsort((S.pairs[:, 1], S.pairs[:, 0]))]).all())
assert res["union20_equals_dump"]
asked = np.stack([np.minimum(S.q["q_unit_a"], S.q["q_unit_b"]), np.maximum(S.q["q_unit_a"], S.q["q_unit_b"])], 1)
ask_e = H.edges_by_identity(asked)
for view, lists in (("mem", [nb_m]), ("dino", [nb_d]), ("union", [nb_m, nb_d])):
    for k in (10, 20, 40, 80):
        pr = C.to_pairs(lists, k); imp, same, blocked = C.implied_mask(S, Q, pr); keep = pr[~imp]
        ce = H.edges_by_identity(keep); f = C.forest(H, S.size, ce)
        id_all = sum(len(v) for v in H.edges_by_identity(pr).values()); id_keep = sum(len(v) for v in ce.values())
        res["sweep"][f"{view}_{k}"] = dict(n_pairs=int(len(pr)), n_dropped=int(imp.sum()), n_dropped_same=int(same.sum()), n_dropped_blocked=int(blocked.sum()), identity_pairs=int(id_all), identity_pairs_dropped=int(id_all - id_keep),
                                          a_by_dataset=f["a"].tolist(), frag_cov=f["frag_cov"].tolist(), frag_tot=f["frag_tot"].tolist())
# the decomposition on the k = 20 union, with the asked edges
pr = C.to_pairs([nb_m, nb_d], 20); imp, _, _ = C.implied_mask(S, Q, pr); keep = pr[~imp]; ce = H.edges_by_identity(keep)
f = C.forest(H, S.size, ce, ask_e)
asked_set = {tuple(x) for x in asked.tolist()}; keep_set = {tuple(x) for x in keep.tolist()}
res["asked_not_in_nondropped_union"] = int(len(asked_set - keep_set))
res["decomp"] = dict(a=f["a"].tolist(), b=f["b"].tolist(), c=f["c"].tolist(), N=f["N"].tolist(), classes={p: {c: v.tolist() for c, v in cl.items()} for p, cl in f["classes"].items()})
assert int(f["a"].sum() + f["b"].sum() + f["c"].sum()) == H.N
assert (f["a"] == np.array(res["sweep"]["union_20"]["a_by_dataset"])).all()
# yes rate of asked identity pairs
ident = np.array([bool(set(H.hold[a]) & set(H.hold[b])) for a, b in asked.tolist()]); ans = S.q["q_answer"]
res["asked"] = dict(n=int(len(asked)), identity_pairs=int(ident.sum()), yes_all=int(ans.sum()), yes_among_identity_pairs=int(ans[ident].sum()),
                    by_dataset={d: dict(n=int((S.udom[asked[:, 0]] == i).sum()), identity=int(ident[S.udom[asked[:, 0]] == i].sum()), yes=int(ans[S.udom[asked[:, 0]] == i].sum()), yes_identity=int(ans[ident & (S.udom[asked[:, 0]] == i)].sum())) for i, d in enumerate(dn)})
r = S.run_arm("control"); a = KL.arm_summary(S, r, base)
res["control"] = dict(merges_recovered=a["merges_recovered"], by_dataset={d: v["merges_recovered"] for d, v in a["per_dataset"].items()}, macro_pair_recovery=a["macro_pair_recovery"], same=a["same"])
res["seconds"] = round(time.time() - t0, 1); res["cpu_seconds"] = round(C.cpu_seconds(), 1)
json.dump(res, open(f"{C.OUT}/cr0_s{s}_ep{ep}.json", "w")); print("done", s, ep, res["seconds"], "N", H.N, "a/b/c", int(f["a"].sum()), int(f["b"].sum()), int(f["c"].sum()), "dropped20", res["sweep"]["union_20"]["n_dropped"])
