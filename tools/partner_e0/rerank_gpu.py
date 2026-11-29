"""E0 (GPU, the only GPU step): the fast k-reciprocal Jaccard rerank distance matrix of each D1 seed's epoch-50 pool features, exactly as
tools/partner_d1/common.final_labels computes it (compute_jaccard_distance_fast(features, k1=30, k2=6), L2-normalised features).
Output /bhallukah/dd25007/phaseE0/rerank_s{s}.npy (float32, 20565 x 20565).  usage: rerank_gpu.py [seeds]"""
import os, sys, time
sys.path.insert(0, "/storage/dd25007/AAS-ideas")
import numpy as np, torch, torch.nn.functional as F
from infra.fast_rerank import compute_jaccard_distance_fast
seeds = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "0,1,2,3").split(",")]
for s in seeds:
    out = f"/bhallukah/dd25007/phaseE0/rerank_s{s}.npy"
    if os.path.exists(out): print("exists", out); continue
    t0 = time.time()
    f = torch.from_numpy(np.load(f"/bhallukah/dd25007/phaseD1/out/feat_s{s}.npy")).cuda()
    f = F.normalize(f, dim=1)
    d = compute_jaccard_distance_fast(f.clone(), k1=30, k2=6)
    d = np.asarray(d, dtype=np.float32)
    np.save(out, d)
    print("seed", s, d.shape, d.dtype, "min/max", float(d.min()), float(d.max()), f"{time.time() - t0:.0f}s", flush=True)
