"""K2-IMG on one state (addendum 2): nodes = all pool images, edges = 20 nearest same-dataset images by float32 bank cosine plus the answered pairs, ML contracted, CL -1e6, cost = logit of a per-species
isotonic calibration of the cosine fitted on the state's answered pairs (pooled fallback when a class has < 50).  Compared with NP3 (dumped post-NP3 after the answers) by the K2 rule.
usage: k2img.py <seed> <epoch> -> /bhallukah/dd25007/phaseK/k2img_s<seed>_ep<epoch>.json"""
import sys, json, time
sys.path.insert(0, "/storage/dd25007/AAS-ideas-k/tools/partner_k")
import klib as KL, numpy as np
from sklearn.isotonic import IsotonicRegression
s, ep = int(sys.argv[1]), int(sys.argv[2]); t0 = time.time()
S = KL.KState(s, ep, with_rerank=False); P = S.P; N = P["N"]; bank = S.bank; ds = P["ds"]; sp_img = P["species_img"]
# edges: 20 nearest same-dataset images (union over both directions)
nbr = []
for d in range(len(P["ds_names"])):
    idx = np.where(ds == d)[0]; B = bank[idx]; k = min(20, len(idx) - 1)
    if k <= 0: continue
    for i0 in range(0, len(idx), 2048):
        sim = B[i0:i0 + 2048] @ B.T; sim[np.arange(sim.shape[0]), np.arange(i0, i0 + sim.shape[0])] = -np.inf
        top = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        for r in range(top.shape[0]): nbr.append(np.stack([np.full(k, idx[i0 + r]), idx[top[r]]], 1))
E = np.vstack(nbr); E = np.unique(np.sort(E, 1), axis=0)
cos = np.einsum("ij,ij->i", bank[E[:, 0]], bank[E[:, 1]])
# calibration on the answered pairs of the state
ml, cl = S.ml_a, S.cl_a; A = np.vstack([ml, cl]); y = np.r_[np.ones(len(ml)), np.zeros(len(cl))]; keep = A[:, 0] != A[:, 1]; A, y = A[keep], y[keep]
ca = np.einsum("ij,ij->i", bank[A[:, 0]], bank[A[:, 1]]); spa = sp_img[A[:, 0]]
iso_all = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(ca, y); iso = {}; fallback = []
for sp in sorted(set(sp_img.tolist())):
    m = spa == sp
    if (y[m] == 1).sum() >= 50 and (y[m] == 0).sum() >= 50: iso[sp] = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(ca[m], y[m])
    else: fallback.append(sp)
p = np.zeros(len(E)); spe = sp_img[E[:, 0]]
for sp in sorted(set(sp_img.tolist())):
    m = spe == sp; p[m] = (iso.get(sp) or iso_all).predict(cos[m])
w = KL.logit(np.clip(p, 1e-4, 1 - 1e-4))
# ML contraction and CL edges
parent = np.arange(N)
def find(x):
    while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
    return x
for a, b in ml.tolist():
    ra, rb = find(a), find(b)
    if ra != rb: parent[rb] = ra
rep = np.array([find(x) for x in range(N)]); rep = np.unique(rep, return_inverse=True)[1]; n2 = int(rep.max()) + 1
eu, ev, ew = rep[E[:, 0]], rep[E[:, 1]], w; cu, cv = rep[cl[:, 0]], rep[cl[:, 1]]; cself = int((cu == cv).sum()); cm = cu != cv
eu, ev, ew = np.r_[eu, cu[cm]], np.r_[ev, cv[cm]], np.r_[ew, np.full(int(cm.sum()), -1e6)]; k_ = eu != ev; eu, ev, ew = eu[k_], ev[k_], ew[k_]
lab, energy = KL.solve_nifty(n2, eu, ev, ew); comp_img = lab[rep]
base = S.metrics(np.arange(S.U)); res = dict(seed=s, epoch=ep, nodes=n2, edges=int(len(eu)), knn_edges=int(len(E)), species_pooled_fallback=fallback, cl_inside_one_contracted_node=cself, energy=energy, seconds=round(time.time() - t0, 1), arms={})
np3 = KL.partition_counts(P, S.post_after)
for name, cimg in (("NP3", S.post_after), ("IMG", comp_img)):
    cnt = KL.partition_counts(P, cimg); rec = KL.recovery(base, cnt); pooled = KL.pooled(cnt); pb = KL.pooled(base)
    res["arms"][name] = dict(clusters=int(len(np.unique(cimg))), violations_cl=int((cimg[cl[:, 0]] == cimg[cl[:, 1]]).sum()), violations_ml=int((cimg[ml[:, 0]] != cimg[ml[:, 1]]).sum()), pooled=KL.derived(pooled),
                             per_dataset={d: KL.derived(c) for d, c in cnt.items()}, counts=cnt, pooled_pair_recovery=float((pooled["tp"] - pb["tp"]) / (pb["gt_pairs"] - pb["tp"])))
    a = res["arms"][name]; print(s, ep, name, "needed %d precision %.4f recall %.4f F1 %.4f wrong-merge pairs %d viol cl/ml %d/%d clusters %d" % (a["pooled"]["needed"], a["pooled"]["precision"], a["pooled"]["recall"], a["pooled"]["f1"], a["pooled"]["wrong_merge_pairs"], a["violations_cl"], a["violations_ml"], a["clusters"]), flush=True)
json.dump(res, open(f"/bhallukah/dd25007/phaseK/k2img_s{s}_ep{ep}.json", "w")); print("done %.0fs" % (time.time() - t0))
