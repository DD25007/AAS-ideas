"""E1.3 gate 3, the monitor checks on the smoke tests (no resume file exists in a smoke run): ConSam's cycle-0 pairs of the smoke run are rebuilt from M_B seed 0's epoch-10 resume file
(its first 37,282 pairs = cycle 0 with the cut; accepted only if their sha256 equals the smoke run's pre-merge [record] sha), then the merge questions are checked as in
tools/partner_d2/monitor.py::validity: within-dataset, no self-pair, not implied by the existing ML/CL (union-find + CL between components), not repeated, answer == ground truth;
cap respected; per-question log consistent; M_FR's questions are a prefix of M_FU's."""
import json, sys, collections, re
import numpy as np, torch
sys.path.insert(0, "/storage/dd25007/AAS-ideas")
from spcl.utils.run_record import _pairs_sha
pool = np.load("/storage/dd25007/AAS-ideas/tools/fragment_sim/data/pool.npz"); dset, pid = pool["dset"], pool["pid"]
st = torch.load("/bhallukah/dd25007/phaseD3/runs/M_B/s0/logs/resume_epoch10.pth", map_location="cpu", weights_only=False)
ml0 = [tuple(map(int, p)) for p in st["ml_pairs"]][:12078]; cl0 = [tuple(map(int, p)) for p in st["cl_pairs"]][:25204]
G = "/bhallukah/dd25007/phaseE1/gates"
out = {}; Q = {}
for arm in ("M_FU", "M_FR"):
    log = open(f"{G}/smoke_{arm}/attempt_0.log").read().splitlines()
    pre = [json.loads(l.split("[record] ", 1)[1]) for l in log if "[record] " in l and "after_merge" not in l][0]
    post = [json.loads(l.split("[record] ", 1)[1]) for l in log if "[record] " in l and "after_merge" in l][0]
    sha_ok = _pairs_sha(ml0) == pre["ml_sha256"] and _pairs_sha(cl0) == pre["cl_sha256"]
    qs = [json.loads(l) for l in open(f"{G}/smoke_{arm}/logs/merge_fuse/questions_epoch0.jsonl")]; Q[arm] = qs
    p = np.arange(len(dset))
    def find(x):
        while p[x] != x: p[x] = p[p[x]]; x = p[x]
        return x
    for a, b in ml0:
        if a != b:
            ra, rb = find(a), find(b)
            if ra != rb: p[rb] = ra
    blocks = set()
    for a, b in cl0:
        ra, rb = find(a), find(b)
        if ra != rb: blocks.add((min(ra, rb), max(ra, rb)))
    prior = {frozenset(x) for x in ml0 + cl0}
    c = collections.Counter(); seen = set()
    for q in qs:
        a, b = q["img_a"], q["img_b"]
        c["self_pair"] += int(a == b); c["cross_dataset"] += int(dset[a] != dset[b])
        ra, rb = find(a), find(b); c["implied"] += int(ra == rb) + int((min(ra, rb), max(ra, rb)) in blocks)
        k = frozenset((a, b)); c["repeated"] += int(k in prior or k in seen); seen.add(k)
        c["matches_GT"] += int((pid[a] == pid[b]) == q["answer"])
    out[arm] = dict(prior_sha_matches_smoke_pre_merge_record=sha_ok, n_questions=len(qs), **c, consumed_after=post["consumed_total"], cap=67358, cap_ok=post["consumed_total"] <= 67358,
                    scorers=dict(collections.Counter(q["scorer"] for q in qs)))
out["M_FR_prefix_of_M_FU"] = [(q["img_a"], q["img_b"], q["answer"]) for q in Q["M_FR"]] == [(q["img_a"], q["img_b"], q["answer"]) for q in Q["M_FU"][:len(Q["M_FR"])]]
print(json.dumps(out, indent=1)); json.dump(out, open(f"{G}/smoke_check.json", "w"), indent=1)
