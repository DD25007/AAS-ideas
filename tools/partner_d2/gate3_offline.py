"""D2.1 gate 3: the in-run merge-question code (infra/merge_oracle.ask) applied offline to the D1 seed-0 epoch-50 state, Q = 1250 / 2500 / 5000, next to the D1.6
ORACLE row (tools/partner_d1/sim_d1.simulate on the same state, candidates from the fragment units' 20-nearest lists as in D1).  CPU only."""
import os, sys, json, collections
sys.path.insert(0, "/storage/dd25007/AAS-ideas"); sys.path.insert(0, "/storage/dd25007/AAS-ideas/tools/partner_d1")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import sim_d1
from sim_d1 import *                       # D1 simulator copy (state-parametrised sim_d3.simulate), frag helpers, pool_meta, load_constraints, OUT
from infra import merge_oracle as MO
OUT2 = "/bhallukah/dd25007/phaseD2/out"
meta = pool_meta(); G, dset = meta["G"], meta["dset"]; ds_names = sorted(set(dset.tolist()))
ml, cl = load_constraints(0)
P = np.load(f"{OUT}/P_s0.npy"); feat = np.load(f"{OUT}/feat_s0.npy")
S = make_state(P, G, dset, feat, ml, cl); u = S["u"]; unit = S["unit"]
gt = np.unique(G, return_inverse=True)[1]; ds = np.unique(dset, return_inverse=True)[1]
d16 = json.load(open(f"{OUT}/d16_s0.json"))
def recovered(answers, extra_units=()):
    """units merged by the 'same' answers -> recovered merges per dataset (as sim_d3: reduction of units per identity), pooled over all datasets"""
    cuf = UF(S["U"])
    for a, b, same in answers:
        if same: cuf.p[cuf.find(unit[b])] = cuf.find(unit[a])
    comp = np.array([cuf.find(x) for x in range(S["U"])])[unit]
    m = S["frag_counts"](comp)
    return int(sum(S["m0"][g] - m[g] for g in np.unique(G))), int(sum(S["m0"][g] - m[g] for g in np.unique(G[np.isin(dset, PRIMARY)])))
res = {"rows": [], "need_all": sum(S["need"].values())}
R = json.load(open(f"{OUT}/d13_s0.json"))["ranks"]
# D1.6 style simulation at the three budgets, ORACLE order
sim_d1.BUD[:] = [1250, 2500, 5000]
iu = within_pairs(S)
cand = set()
for r in R:
    for v in r["topk"]: cand.add((min(r["unit"], v), max(r["unit"], v)))
keyc = np.array([(a, b) in cand for a, b in zip(*iu)]); ident = [set(G[m].tolist()) for m in u["members"]]
share = np.array([bool(ident[a] & ident[b]) for a, b in zip(*iu)]); oB = np.argsort(S["Dc"][iu], kind="stable"); first = (keyc & share)[oB]
o = np.concatenate([oB[first], oB[~first]]); run = simulate(S, iu[0][o], iu[1][o])
for q in (1250, 2500, 5000):
    sn = run["snapshots"][q]; rec = sum(sn["recovered"].values())
    ans, st = MO.ask(P, feat, ml, cl, gt, ds, q)
    rc_all, rc_pri = recovered(ans)
    ans_d1, st_d1 = MO.ask(P, feat, ml, cl, gt, ds, q, cand_units={r["unit"] for r in R})           # replay of D1.6's candidate rule
    rc_d1, _ = recovered(ans_d1)
    res["rows"].append(dict(Q=q, sim_recovered=rec, sim_wasted=sn["wasted"], sim_queries=sn["queries"], sim_free=sn["free_merges"],
                            run_recovered=rc_all, run_wasted=st["different"], run_queries=st["asked"], run_free=st["free_merges_not_asked"], run_same=st["same"],
                            replay_recovered=rc_d1, replay_wasted=st_d1["different"], replay_queries=st_d1["asked"], replay_candidates=st_d1["candidate_pairs"], run_candidates=st["candidate_pairs"], run_sharing_candidates=st["candidate_pairs_sharing_identity"], run_asked_from_sharing=st["asked_from_sharing_candidates"],
                            d1_candidates=len(cand), d1_sharing_candidates=int((keyc & share).sum())))
    print(json.dumps(res["rows"][-1]), flush=True)
# prefix property: the 1250 answers are the first 1250 of the 5000
a1, _ = MO.ask(P, feat, ml, cl, gt, ds, 1250); a5, _ = MO.ask(P, feat, ml, cl, gt, ds, 5000); res["prefix_1250_of_5000"] = bool(a1 == a5[:1250])
# D1.6 stored ORACLE row for s0 at 5000 and the sim at the same budget from the stored file
s5 = d16["summary_5000"]["ORACLE"]; res["d16_stored_oracle_s0_5000"] = dict(recovered_all=s5["recovered_all"], needed_all=s5["needed_all"], wasted=s5["wasted"], queries=s5["queries"])
json.dump(res, open(f"{OUT2}/gate3_offline.json", "w"), indent=1)
print("prefix", res["prefix_1250_of_5000"], "stored D1.6 ORACLE s0 @5000:", res["d16_stored_oracle_s0_5000"])
