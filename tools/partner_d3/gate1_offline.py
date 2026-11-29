"""D3.1 gate 1: the in-loop orderings (infra/merge_oracle.ask, modes centroid20 / dino20) applied offline to the D1 seed-0 epoch-50 state at Q = 1250 / 2500 / 5000, next to
D1.6's B and R_DINO rows for s0 (recomputed with tools/partner_d1/sim_d1.simulate at those budgets on the same state; the stored d16_s0.json has budgets 500/1000/2000/5000/10000).
Three views per mode: (1) D1.6 row as stored in the simulation, (2) REPLAY = ask() with only the fragment units generating candidates (D1.6's candidate rule),
(3) AS-IMPLEMENTED = ask() with every unit generating its 20 nearest (the in-run design).  For centroid20 a fourth reference, D1 'B' restricted to the candidate pairs first
(order B_cand), measures the difference between D1's global B order and the candidate-first order.  CPU only.
usage: gate1_offline.py [--dino /bhallukah/dd25007/phaseD3/dino_pool.npy]"""
import os, sys, json, argparse
sys.path.insert(0, "/storage/dd25007/AAS-ideas"); sys.path.insert(0, "/storage/dd25007/AAS-ideas/tools/partner_d1")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import sim_d1
from sim_d1 import *
from infra import merge_oracle as MO
ap = argparse.ArgumentParser(); ap.add_argument("--dino", default="/bhallukah/dd25007/phaseD3/dino_pool.npy"); ap.add_argument("--out", default="/bhallukah/dd25007/phaseD3/out/gate1_offline.json")
a = ap.parse_args()
meta = pool_meta(); G, dset = meta["G"], meta["dset"]
ml, cl = load_constraints(0)
P = np.load(f"{OUT}/P_s0.npy"); feat = np.load(f"{OUT}/feat_s0.npy")
S = make_state(P, G, dset, feat, ml, cl); u = S["u"]; unit = S["unit"]; U = S["U"]
gt = np.unique(G, return_inverse=True)[1]; ds = np.unique(dset, return_inverse=True)[1]
dino = np.load(a.dino)
R = json.load(open(f"{OUT}/d13_s0.json"))["ranks"]; frag_units = {r["unit"] for r in R}
BUDS = (1250, 2500, 5000); sim_d1.BUD[:] = list(BUDS)

def recovered(stats):
    """merges recovered = reduction of units per identity, counting the answered merges AND the free (implied) merges, as D1.6's snapshot does"""
    comp = stats["_unit_component"][unit]; m = S["frag_counts"](comp)
    return int(sum(S["m0"][g] - m[g] for g in np.unique(G)))

# ---- D1.6 orders on the same state
iu = within_pairs(S); oB = np.argsort(S["Dc"][iu], kind="stable")
cand = set()
for r in R:
    for v in r["topk"]: cand.add((min(r["unit"], v), max(r["unit"], v)))
keyc = np.array([(x, y) in cand for x, y in zip(*iu)])
dc = np.stack([dino[m].mean(0) for m in u["members"]]); dc /= np.linalg.norm(dc, axis=1, keepdims=True); Dd = 1 - dc @ dc.T
k = keyc[oB]; cc = oB[k]; cc = cc[np.argsort(Dd[iu][cc], kind="stable")]
# REPLAY candidate set, written independently of order_pairs: the 20 nearest same-(majority-)dataset units of every FRAGMENT unit (D1's own lists use the dataset of the
# fragment's GT row instead, which differs for units whose majority dataset is not the identity's dataset; the two sets are compared below)
cand2 = set()
for x in frag_units:
    same = np.where((u["udom"] == u["udom"][x]) & (np.arange(U) != x))[0]
    for v in same[np.argsort(S["Dc"][x, same], kind="stable")[:20]].tolist(): cand2.add((min(x, v), max(x, v)))
keyc2 = np.array([(x, y) in cand2 for x, y in zip(*iu)]); k2 = keyc2[oB]; cc2 = oB[k2]; cc2 = cc2[np.argsort(Dd[iu][cc2], kind="stable")]
cand_diff = {"d1_pairs": len(cand), "replay_pairs": len(cand2), "only_in_d1": len(cand - cand2), "only_in_replay": len(cand2 - cand)}
print("candidate sets", cand_diff, flush=True)
orders = {"B": oB, "B_cand_first": np.concatenate([oB[k], oB[~k]]), "R_DINO": np.concatenate([cc, oB[~k]]),
          "B_replay_cands": np.concatenate([oB[k2], oB[~k2]]), "R_DINO_replay_cands": np.concatenate([cc2, oB[~k2]])}
# the same state with the in-run medoid rule (medoid among the images of the unit's MAJORITY dataset, D2.1 fix) instead of D1's medoid over all members
S2 = dict(S); S2["u"] = dict(S["u"]); S2["u"]["medoid"] = MO.unit_geometry(P, feat, np.unique(dset, return_inverse=True)[1])["medoid"]
res_medoid_changed = int((S2["u"]["medoid"] != S["u"]["medoid"]).sum())
print("units whose medoid differs between D1 (all members) and the in-run rule (majority dataset):", res_medoid_changed, "of", U, flush=True)
sims = {}
for name, o in list(orders.items()) + [(n + "@majority_medoid", o) for n, o in orders.items()]:
    SS = S2 if name.endswith("@majority_medoid") else S
    run = simulate(SS, iu[0][o], iu[1][o]); sims[name] = {q: (sum(run["snapshots"][q]["recovered"].values()), run["snapshots"][q]["wasted"], run["snapshots"][q]["queries"]) for q in BUDS}
    print(name, sims[name], flush=True)
res = {"candidate_sets": cand_diff, "units_with_different_medoid": res_medoid_changed, "n_units": U, "need_all": sum(S["need"].values()), "d16_candidate_unit_pairs": len(cand), "sim": {n: {str(q): v for q, v in d.items()}} if False else {n: {str(q): list(v) for q, v in d.items()} for n, d in sims.items()}, "rows": []}
for mode, d1name in (("centroid20", "B"), ("dino20", "R_DINO")):
    for q in BUDS:
        ans, st = MO.ask(P, feat, ml, cl, gt, ds, q, mode=mode, dino=dino if mode == "dino20" else None, want_comp=True)
        ans_r, st_r = MO.ask(P, feat, ml, cl, gt, ds, q, cand_units=frag_units, mode=mode, dino=dino if mode == "dino20" else None, want_comp=True)
        s = sims[d1name][q]; sc = sims["B_cand_first"][q]; sm = sims[d1name + "@majority_medoid"][q]; scm = sims["B_cand_first@majority_medoid"][q]
        row = dict(mode=mode, Q=q, d1_row=d1name, d1_recovered=s[0], d1_wasted=s[1], d1_queries=s[2],
                   replay_recovered=recovered(st_r), replay_wasted=st_r["different"], replay_queries=st_r["asked"], replay_candidates=st_r["candidate_pairs"], replay_free=st_r["free_merges_not_asked"],
                   asis_recovered=recovered(st), asis_wasted=st["different"], asis_queries=st["asked"], asis_candidates=st["candidate_pairs"],
                   asis_free=st["free_merges_not_asked"], order_uses_gt=st["order_uses_gt"], order_sha=st["order_sha256"][:16])
        rn = "B_replay_cands" if mode == "centroid20" else "R_DINO_replay_cands"; sr = sims[rn + "@majority_medoid"][q]
        row.update(d1_majority_medoid_recovered=sm[0], d1_majority_medoid_wasted=sm[1], sim_replay_cands_recovered=sr[0], sim_replay_cands_wasted=sr[1])
        if mode == "centroid20": row.update(bcand_recovered=sc[0], bcand_wasted=sc[1], bcand_queries=sc[2], bcand_majority_medoid_recovered=scm[0], bcand_majority_medoid_wasted=scm[1])
        res["rows"].append(row); print(json.dumps(row), flush=True)
prefix = {}
for mode in ("centroid20", "dino20"):
    dn = dino if mode == "dino20" else None
    a1, _ = MO.ask(P, feat, ml, cl, gt, ds, 1250, mode=mode, dino=dn); a5, _ = MO.ask(P, feat, ml, cl, gt, ds, 5000, mode=mode, dino=dn); prefix[mode] = bool(a1 == a5[:1250])
res["prefix_1250_of_5000"] = prefix
os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(res, open(a.out, "w"), indent=1)
print("prefix", prefix)
