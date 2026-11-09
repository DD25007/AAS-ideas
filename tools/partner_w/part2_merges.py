"""Phase W Part 2, one K-R state: every needed merge (a forest edge of the Phase CR nested spanning-forest count, addendum 1 items 1, 5, 7) with its dataset, the size of the smaller of its two units,
whether it lies in the candidate union (not CR0 class (a)), whether it was asked (class (c)), and whether it is recovered in the labels after the last merge round of that seed's M_FU run (epoch 40).
CPU only; reuses tools/partner_cr (unchanged).  usage: part2_merges.py <seed> <epoch> -> /bhallukah/dd25007/phaseW/part2/merges_s<seed>_ep<epoch>.json"""
import sys, os
sys.path.insert(0, "/storage/dd25007/AAS-ideas-cr/tools/partner_cr")
import crlib as C
from crlib import KL, MF, np, json, time, collections
s, ep = int(sys.argv[1]), int(sys.argv[2]); t0 = time.time()
S = KL.KState(s, ep, with_rerank=False); P = S.P; dn = P["ds_names"]; n_ds = len(dn); U = S.U
H = C.Holdings(S); cm, cd, dc = C.centroid_sims(S); udom = S.udom
nb_m = MF.neighbours(cm, udom, 20); nb_d = MF.neighbours(cd, udom, 20)
Q = MF.Questioner(S.g, P["N"], S.ml_b, S.cl_b, P["gt"])
pr = C.to_pairs([nb_m, nb_d], 20); assert pr.shape == S.pairs.shape and (pr[np.lexsort((pr[:, 1], pr[:, 0]))] == S.pairs[np.lexsort((S.pairs[:, 1], S.pairs[:, 0]))]).all()
imp, _, _ = C.implied_mask(S, Q, pr); keep = pr[~imp]; ce = H.edges_by_identity(keep)
asked = np.stack([np.minimum(S.q["q_unit_a"], S.q["q_unit_b"]), np.maximum(S.q["q_unit_a"], S.q["q_unit_b"])], 1); ae = H.edges_by_identity(asked)

# labels after the last merge round (epoch 40) of the same seed: plurality final label of the non-duplicate images of identity i in unit u
fin = np.load(f"{KL.REPLAY}/s{s}_ep40/dump/merge_state_s{s}_epoch40.npz")["post_np3_after"]
keepimg = ~P["dup"]; key = P["gt"].astype(np.int64) * U + S.unit
plural = {}
idx = np.where(keepimg)[0]; order = idx[np.argsort(key[idx], kind="stable")]; ks = key[order]
starts = np.r_[0, np.where(ks[1:] != ks[:-1])[0] + 1, len(ks)]
for a, b in zip(starts[:-1], starts[1:]):
    lab, cnt = np.unique(fin[order[a:b]], return_counts=True); plural[int(ks[a])] = int(lab[np.argmax(cnt)])      # ties: smallest label
def final_label(u, i): return plural[int(i) * U + int(u)]

size = S.size; recs = []; cnt = {p: np.zeros(n_ds, int) for p in "abc"}
def add(cls, d, i, u, v):
    cnt[cls][d] += 1
    recs.append(dict(cls=cls, ds=int(d), ident=int(i), u=int(u), v=int(v), size_u=int(size[u]), size_v=int(size[v]), small=int(min(size[u], size[v])), in_union=cls != "a", asked=cls == "c",
                     recovered_e40=bool(final_label(u, i) == final_label(v, i))))
for i, uc in H.multi.items():                                   # the loop of crlib.forest, emitting the edges
    d = H.ident_ds[i]; units = [u for u, _ in uc]; ct = dict(uc)
    c_e = ce.get(i, []); a_e = ae.get(i, [])
    rc = C._comps(units, c_e + a_e); ra = C._comps(units, a_e); main = C._rep(units, ct)
    by_c = collections.defaultdict(list); by_a = collections.defaultdict(list)
    for u in units: by_c[rc[u]].append(u); by_a[ra[u]].append(u)
    rep_c = {r: C._rep(m, ct) for r, m in by_c.items()}; rep_a = {r: C._rep(m, ct) for r, m in by_a.items()}
    for r, m in by_a.items():
        for u in m:
            if u != rep_a[r]: add("c", d, i, u, rep_a[r])
    for r, m in by_c.items():
        top = rep_c[r]
        for ar in {ra[u] for u in m}:
            if rep_a[ar] != top and ra[top] != ar: add("b", d, i, rep_a[ar], top)
        if r != rc[main]: add("a", d, i, top, main)
f = C.forest(H, size, ce, ae)                                   # consistency with the CR0 decomposition (same code), and with the stored CR0 result
for p in "abc": assert (cnt[p] == f[p]).all(), (p, cnt[p], f[p])
cr0 = json.load(open(f"/bhallukah/dd25007/phaseCR/cr0_s{s}_ep{ep}.json"))["decomp"]
for p in "abc": assert cnt[p].tolist() == cr0[p], (p, cnt[p].tolist(), cr0[p])
assert len(recs) == H.N
res = dict(seed=s, epoch=ep, N=int(H.N), datasets=dn, n_units=int(U), final_labels="post_np3_after of the epoch-40 dump of the same seed", merges=recs, seconds=round(time.time() - t0, 1))
os.makedirs("/bhallukah/dd25007/phaseW/part2", exist_ok=True)
json.dump(res, open(f"/bhallukah/dd25007/phaseW/part2/merges_s{s}_ep{ep}.json", "w")); print("done", s, ep, "N", H.N, "a/b/c", [int(cnt[p].sum()) for p in "abc"], round(time.time() - t0, 1), "s")
