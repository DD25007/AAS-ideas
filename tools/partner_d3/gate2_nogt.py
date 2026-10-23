"""D3.1 gate 2: no ground truth in the ordering of centroid20 / dino20.  On the D1 seed-0 epoch-50 state:
 (a) signature: order_pairs() has no ground-truth parameter (only `ident`, which must be None unless mode == oracle20, and which is asserted);
 (b) the ordering (sha256 of the whole ordered pair list) is identical when ask() is given the real GT and when it is given GT replaced by a random permutation
     (3 permutations); the stats say order_uses_gt = False;
 (c) the first 50 questions: identical with the real and the permuted GT?  Also TEACHER-FORCED: ask() with the permuted GT but the real run's answers fed in (hook forced_answers) must give
     the identical question sequence (all Q questions) -- GT then cannot have influenced anything but the answers.  The ORDER of candidate pairs is identical by (b); the questions asked can diverge after the first
     answer that differs, because a 'same'/'different' answer decides which later pairs are skipped as implied (transitive closure) -- so I report the index of the first
     divergence and the number of answers that changed, not an assumption.  A control: the oracle20 order DOES change with permuted GT.
usage: gate2_nogt.py [--dino ...]"""
import os, sys, json, inspect, argparse
sys.path.insert(0, "/storage/dd25007/AAS-ideas"); sys.path.insert(0, "/storage/dd25007/AAS-ideas/tools/partner_d1")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
from sim_d1 import *
from infra import merge_oracle as MO
ap = argparse.ArgumentParser(); ap.add_argument("--dino", default="/bhallukah/dd25007/phaseD3/dino_pool.npy"); ap.add_argument("--out", default="/bhallukah/dd25007/phaseD3/out/gate2_nogt.json")
a = ap.parse_args()
meta = pool_meta(); G, dset = meta["G"], meta["dset"]
ml, cl = load_constraints(0)
P = np.load(f"{OUT}/P_s0.npy"); feat = np.load(f"{OUT}/feat_s0.npy"); dino = np.load(a.dino)
gt = np.unique(G, return_inverse=True)[1]; ds = np.unique(dset, return_inverse=True)[1]
res = {"order_pairs_params": list(inspect.signature(MO.order_pairs).parameters)}
print("order_pairs parameters:", res["order_pairs_params"])
assert not any("gt" in p or p == "G" for p in res["order_pairs_params"])
Q = 1250
res["modes"] = {}
for mode in ("centroid20", "dino20", "oracle20"):
    dn = dino if mode == "dino20" else None
    ans0, st0 = MO.ask(P, feat, ml, cl, gt, ds, Q, mode=mode, dino=dn)
    r = {"order_sha": st0["order_sha256"][:16], "order_uses_gt": st0["order_uses_gt"], "perms": []}
    for seed in (1, 2, 3):
        gp = gt[np.random.default_rng(seed).permutation(len(gt))]
        ans1, st1 = MO.ask(P, feat, ml, cl, gp, ds, Q, mode=mode, dino=dn)
        n = min(len(ans0), len(ans1))
        qs0 = [(x, y) for x, y, _ in ans0]; qs1 = [(x, y) for x, y, _ in ans1]
        ansf, stf = MO.ask(P, feat, ml, cl, gp, ds, Q, mode=mode, dino=dn, forced_answers=[s for _, _, s in ans0])        # permuted GT, but the real run's answers fed in
        first_ans_diff = next((i for i in range(n) if ans0[i][2] != ans1[i][2]), None)
        first_div = next((i for i in range(n) if qs0[i] != qs1[i]), None)
        r["perms"].append(dict(seed=seed, order_sha_equal=st1["order_sha256"] == st0["order_sha256"], first50_questions_identical=qs0[:50] == qs1[:50],
                               n_identical_in_first50=sum(1 for i in range(50) if qs0[i] == qs1[i]), first_divergence_index=first_div, first_changed_answer_index=first_ans_diff,
                               questions_identical_through_first_changed_answer=(first_div is None) or (first_ans_diff is None) or first_div > first_ans_diff,
                               forced_answers_all_questions_identical=[(x, y) for x, y, _ in ansf] == qs0 and ansf == ans0,
                               answers_changed_in_first50=sum(1 for i in range(50) if ans0[i][2] != ans1[i][2]), same0=st0["same"], same1=st1["same"]))
    res["modes"][mode] = r
    print(mode, json.dumps(r), flush=True)
# direct call of the ordering with no GT at all
g = MO.unit_geometry(P, feat, ds)
for mode in ("centroid20", "dino20"):
    iu0, iu1, o, *_ = MO.order_pairs(g, 20, mode, dino=dino if mode == "dino20" else None)
    res["modes"][mode]["order_pairs_direct_sha_equal_ask"] = MO.order_sha(iu0, iu1, o)[:16] == res["modes"][mode]["order_sha"]
    try:
        MO.order_pairs(g, 20, mode, dino=dino if mode == "dino20" else None, ident=[set() for _ in range(g["U"])]); res["modes"][mode]["ident_rejected"] = False
    except AssertionError:
        res["modes"][mode]["ident_rejected"] = True
print(json.dumps({m: (res["modes"][m].get("order_pairs_direct_sha_equal_ask"), res["modes"][m].get("ident_rejected")) for m in ("centroid20", "dino20")}))
os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(res, open(a.out, "w"), indent=1)
