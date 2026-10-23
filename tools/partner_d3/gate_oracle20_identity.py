"""D3 check: oracle20 after the D3 refactor of infra/merge_oracle.py gives the same questions, answers and counts as the D2 version (git 3275d70), at Q = 1250 / 2500 / 5000
on the D1 seed-0 epoch-50 state and on the D1 seed-1..3 states.  CPU only."""
import os, sys, json, subprocess, importlib.util
sys.path.insert(0, "/storage/dd25007/AAS-ideas"); sys.path.insert(0, "/storage/dd25007/AAS-ideas/tools/partner_d1")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
from sim_d1 import pool_meta, load_constraints, OUT
from infra import merge_oracle as NEW
src = subprocess.check_output(["git", "show", "3275d70:infra/merge_oracle.py"], cwd="/storage/dd25007/AAS-ideas").decode()
tmp = "/tmp/claude-40294/-storage-dd25007-AAS-ideas/8f7f8bfc-8a0b-4a51-befc-d322a9fd921b/scratchpad/merge_oracle_d2.py"; open(tmp, "w").write(src)
spec = importlib.util.spec_from_file_location("merge_oracle_d2", tmp); OLD = importlib.util.module_from_spec(spec); spec.loader.exec_module(OLD)
meta = pool_meta(); G, dset = meta["G"], meta["dset"]
gt = np.unique(G, return_inverse=True)[1]; ds = np.unique(dset, return_inverse=True)[1]
out = []
for s in range(4):
    ml, cl = load_constraints(s); P = np.load(f"{OUT}/P_s{s}.npy"); feat = np.load(f"{OUT}/feat_s{s}.npy")
    for q in (1250, 2500, 5000):
        a0, s0 = OLD.ask(P, feat, ml, cl, gt, ds, q); a1, s1 = NEW.ask(P, feat, ml, cl, gt, ds, q, mode="oracle20")
        keys = set(s0) & set(s1)
        same_stats = all(s0[k] == s1[k] for k in keys)
        r = dict(seed=s, Q=q, answers_identical=a0 == a1, common_stats_identical=same_stats, n_common_stats=len(keys), asked=len(a1))
        out.append(r); print(json.dumps(r), flush=True)
assert all(r["answers_identical"] and r["common_stats_identical"] for r in out)
json.dump(out, open("/bhallukah/dd25007/phaseD3/out/gate_oracle20_identity.json", "w"), indent=1); print("oracle20 identical to D2 in all", len(out), "cases")
