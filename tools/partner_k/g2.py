"""Gate G2 (addendum 1): standalone NP3 (spcl.utils.constrained_clustering.constrained_clustering, method '~DBSCAN', min_samples=4, canonical pairs on, per-cluster skip off, as train_al.py sets
them) on the DUMPED pre-NP3 labels, rerank matrix and ML/CL lists must reproduce the dumped post-NP3 labels exactly (identical partition up to label names), both for the lists before the
merge answers (= what the merge step received) and after them (= what the memory bank is given).  usage: g2.py <seed> <epoch> -> /bhallukah/dd25007/phaseK/g2_s<seed>_ep<epoch>.json"""
import sys, json, time, io, contextlib, numpy as np
sys.path.insert(0, "/storage/dd25007/AAS-ideas-k/tools/partner_k")
import klib as KL
import spcl.utils.constrained_clustering as cc
cc.CANONICAL_PAIRS = True; cc.NP3_PER_CLUSTER_SKIP = False
s, ep = int(sys.argv[1]), int(sys.argv[2]); t0 = time.time()
S = KL.KState(s, ep); z = S.z

def same_partition(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape: return False
    ua, ia = np.unique(a, return_inverse=True); ub, ib = np.unique(b, return_inverse=True)
    if len(ua) != len(ub): return False
    return len(np.unique(ia.astype(np.int64) * len(ub) + ib)) == len(ua)

res = dict(seed=s, epoch=ep)
# the recorded calls of the run itself: the NP3 calls' inputs are the dumped pre-NP3 labels
meths = [str(z[f"cc{i}_method"]) for i in range(int(json.loads(bytes(z["json_meta"]).decode())["n_cc_calls"]))]; res["recorded_calls"] = meths
np3 = [i for i, m in enumerate(meths) if m.strip("~") == "DBSCAN" and m.startswith("~")]; res["np3_call_indices"] = np3
res["pre_np3_equals_recorded_np3_inputs"] = [bool(np.array_equal(z[f"cc{i}_in"], z["pre_np3"])) for i in np3]
for tag, ml, cl, ref in (("before_answers", z["ml_before"], z["cl_before"], z["post_np3_before"]), ("after_answers", z["ml_after"], z["cl_after"], z["post_np3_after"])):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        lab = cc.constrained_clustering(z["pre_np3"].astype(np.int64).copy(), S.rerank, "~DBSCAN", min_samples=4, ml_pairs=[tuple(x) for x in ml.tolist()], cl_pairs=[tuple(x) for x in cl.tolist()])
    lab = np.asarray(lab)
    res[tag] = dict(identical_partition=bool(same_partition(lab, ref)), identical_labels=bool(np.array_equal(lab, ref)), clusters_recomputed=int(len(np.unique(lab))), clusters_dumped=int(len(np.unique(ref))),
                    n_ml=int(len(ml)), n_cl=int(len(cl)))
res["G2_pass"] = bool(res["before_answers"]["identical_partition"] and res["after_answers"]["identical_partition"])
res["seconds"] = round(time.time() - t0, 1)
json.dump(res, open(f"/bhallukah/dd25007/phaseK/g2_s{s}_ep{ep}.json", "w"), indent=1); print(json.dumps(res))
