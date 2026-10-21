"""D2.1.a(3): does C5fix's budget mechanism (--al-cycle-caps: sampler.n = min(budget, cap), a smaller weighted draw) cut cycle 0 'in ConSam's own selection order'?
Real ConsistencySampling.select on the b0_det_A epoch-0 state (features + rerank saved by that run), same numpy seed, n = full budget vs full - 5000.
CPU only."""
import os, sys, json, argparse
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, "/storage/dd25007/AAS-ideas")
import numpy as np, torch
from spcl.sampling.consistency import ConsistencySampling
import spcl.utils.constrained_clustering as cc
cc.CANONICAL_PAIRS = True
B = "/bhallukah/dd25007/HITL-ReID-idea2-outputs/b0_det_A/state"
feat = torch.from_numpy(np.load(f"{B}/epoch0_features.npy")).float(); rr = np.load(f"{B}/epoch0_rerank.npy")
pool = np.load("/storage/dd25007/AAS-ideas/tools/fragment_sim/data/pool.npz"); gt = [str(x) for x in pool["pid"]]
args = argparse.Namespace(dataset="wildlife", consam_sim_thresh=0.3, consam_k=5, consam_eps=0.6)
def run(n_cut, seed):
    S = ConsistencySampling(thresh=0.6, min_samples=4, metric="precomputed", num_gt_ids_gallery=0, args=args)
    S.set_gt_labels(gt); base = S.n; S.n = base - n_cut
    np.random.seed(seed)
    S.select(features=feat, rerank_dist=rr)
    return base, S.n, [tuple(sorted(fs)) for fs, _ in S.last_selection_order], len(S.ml_pairs), len(S.cl_pairs)
out = {}
for seed in (0, 1):
    b, n_full, full, ml, cl = run(0, seed)
    _, n_cut, cut, ml2, cl2 = run(5000, seed)
    k = len(cut); pref = full[:k] == cut
    # overlap of the two sets
    inter = len(set(full[:len(full) - 5000]) & set(cut))
    out[seed] = dict(budget=b, n_full=n_full, produced_full=len(full), ml_full=ml, cl_full=cl, n_cut=n_cut, produced_cut=len(cut), ml_cut=ml2, cl_cut=cl2,
                     cut_is_prefix_of_full=bool(pref), overlap_cut_vs_full_minus_last5000=inter, produced_full_minus_5000=len(full) - 5000)
    print(json.dumps(out[seed]), flush=True)
json.dump(out, open("/bhallukah/dd25007/phaseD2/out/c5fix_prefix_test.json", "w"), indent=1)
