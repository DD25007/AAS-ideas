"""K2 on one state (addendum 1 + 2): NP3 (dumped post-NP3 after the answers) vs NP3+MC (multicut on NP3's units), NP3+TH50, NP3+TH90.
usage: k2.py <seed> <epoch> -> /bhallukah/dd25007/phaseK/k2_s<seed>_ep<epoch>.json"""
import sys, json, time, collections
sys.path.insert(0, "/storage/dd25007/AAS-ideas-k/tools/partner_k")
import klib as KL, numpy as np
s, ep = int(sys.argv[1]), int(sys.argv[2]); t0 = time.time()
S = KL.KState(s, ep, with_rerank=False); P = S.P; z = S.z
node = np.unique(S.post_after, return_inverse=True)[1]; nn = int(node.max()) + 1
plu = KL.plurality_node(S.unit, node, S.U)
model = S.final_model(); p = np.clip(model.scores(S.X, S.sp_pair), 1e-4, 1 - 1e-4); w = KL.logit(p)
key = {(int(a), int(b)): i for i, (a, b) in enumerate(S.pairs.tolist())}
asked = np.zeros(len(S.pairs), bool)
for a, b in zip(z["q_unit_a"].tolist(), z["q_unit_b"].tolist()): asked[key[(min(a, b), max(a, b))]] = True
ea, eb = plu[S.pairs[:, 0]], plu[S.pairs[:, 1]]; use = (~asked) & (ea != eb)
cl = S.cl_a; ml = S.ml_a
# ML contraction (NP3 honours ML; count any ML pair spanning two nodes and contract it)
ml_span = int((node[ml[:, 0]] != node[ml[:, 1]]).sum()); parent = np.arange(nn)
def find(x):
    while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
    return x
for a, b in ml[node[ml[:, 0]] != node[ml[:, 1]]].tolist():
    ra, rb = find(node[a]), find(node[b])
    if ra != rb: parent[rb] = ra
rep = np.array([find(x) for x in range(nn)]); rep = np.unique(rep, return_inverse=True)[1]; n2 = int(rep.max()) + 1       # contracted node ids
cna, cnb = rep[node[cl[:, 0]]], rep[node[cl[:, 1]]]; cl_self = int((cna == cnb).sum()); cm = cna != cnb
eu = np.r_[rep[ea[use]], cna[cm]]; ev = np.r_[rep[eb[use]], cnb[cm]]; ew = np.r_[w[use], np.full(int(cm.sum()), -1e6)]
keep = eu != ev; eu, ev, ew = eu[keep], ev[keep], ew[keep]
lab_nodes, energy = KL.solve_nifty(n2, eu, ev, ew); t_solve = time.time() - t0
import os
np_check = None
if os.environ.get("K2_NUMPY") == "1":                      # cross-check with the numpy solver (tools/partner_k/mc.py) on the same graph
    import mc as MYMC
    t1 = time.time(); l2, e2 = MYMC.solve(n2, eu, ev, ew, singleton_start=False); np_check = dict(energy_numpy=e2, energy_nifty=energy, clusters_numpy=int(l2.max()) + 1, clusters_nifty=int(lab_nodes.max()) + 1, seconds=round(time.time() - t1, 1))
    print("numpy solver cross-check:", np_check, flush=True)
# threshold baselines on the same edges (no constraint check)
def th(thr):
    m = use & (p > thr); return KL.cc_labels(n2, rep[ea[m]], rep[eb[m]])
arms_node = {"NP3": np.arange(n2), "MC": lab_nodes, "TH50": th(0.5), "TH90": th(0.9)}
base = S.metrics(np.arange(S.U)); res = dict(seed=s, epoch=ep, cycle=S.cycle, dup_removed=KL.dup_removed(S), nodes=nn, nodes_after_ml_contraction=n2, edges=int(len(eu)), candidate_edges=int(use.sum()), cl_edges=int(cm.sum()),
        ml_spanning_nodes=ml_span, numpy_check=np_check, cl_inside_one_node=cl_self, energy_mc=energy, seconds_solve=round(t_solve, 1), arms={})
cl_img = cl.copy()
for name, ln in arms_node.items():
    comp_img = ln[rep[node]]; cnt = KL.partition_counts(P, comp_img); rec = KL.recovery(base, cnt)
    pooled = KL.pooled(cnt); pb = KL.pooled(base)
    viol_cl = int((comp_img[cl_img[:, 0]] == comp_img[cl_img[:, 1]]).sum()); viol_ml = int((comp_img[ml[:, 0]] != comp_img[ml[:, 1]]).sum())
    res["arms"][name] = dict(clusters=int(len(np.unique(comp_img))), violations_cl=viol_cl, violations_ml=viol_ml, pooled=KL.derived(pooled), per_dataset={d: KL.derived(c) for d, c in cnt.items()},
                             counts=cnt, recovery=rec, macro_pair_recovery=float(np.nanmean([v["pair_recovery"] for v in rec.values()])), pooled_pair_recovery=float((pooled["tp"] - pb["tp"]) / (pb["gt_pairs"] - pb["tp"])))
    a = res["arms"][name]; print(s, ep, name, "needed %d precision %.4f recall %.4f F1 %.4f bcF1 %.4f wrong-merge pairs %d viol cl/ml %d/%d clusters %d" % (a["pooled"]["needed"], a["pooled"]["precision"], a["pooled"]["recall"], a["pooled"]["f1"], a["pooled"]["bcubed_f1"], a["pooled"]["wrong_merge_pairs"], viol_cl, viol_ml, a["clusters"]), flush=True)
# cliff-check inputs: species of every dataset and the end-of-round fit's minority count
sp_of = {d: str(P["species_img"][P["ds"] == i][0]) for i, d in enumerate(P["ds_names"])}; fit = S.fits[-1]["species"]
res["species_of_dataset"] = sp_of; res["fit_species"] = {k: dict(model=v["model"], n_same=v["n_same"], n_diff=v["n_diff"]) for k, v in fit.items()}
json.dump(res, open(f"/bhallukah/dd25007/phaseK/k2_s{s}_ep{ep}.json", "w")); print("done %.0fs" % (time.time() - t0))
