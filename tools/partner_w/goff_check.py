"""Gate G-off (Phase W prereg section 1): the M_FU launch with the Phase W flags absent, run from epoch 0 to the end of epoch 10, equals the original E1 M_FU seed 0:
(1) the epoch-10 question list (all fields, in order), the answers, the labels the merge step received (post-NP3 before the merge, `labels_pre_merge.npy`) and the memory bank (float16) equal the original's;
(2) every tensor / array / list / RNG state of the new resume_epoch10.pth is bit-equal to E1's resume_epoch10.pth (all leaves; includes the post-merge NP3 labels `memory_labels`, the ML/CL lists, the sampler lists);
(3) the cycle-0 record of the run (ML/CL sha256 and totals) equals E1's.   usage: goff_check.py [seed=0]  -> /bhallukah/dd25007/phaseW/runs/GOFF/s<seed>/goff_check.json  (key "G_off_pass")"""
import sys, json, re, numpy as np, torch
s, ep = int(sys.argv[1]) if len(sys.argv) > 1 else 0, 10
O = f"/bhallukah/dd25007/phaseE1/runs/M_FU/s{s}/logs"; OS = f"/bhallukah/dd25007/phaseE1/state/M_FU_s{s}/epoch{ep}"
R = f"/bhallukah/dd25007/phaseW/runs/GOFF/s{s}"; res = dict(seed=s, epoch=ep, original=O, rerun=R + "/logs")
q0 = [json.loads(l) for l in open(f"{O}/merge_fuse/questions_epoch{ep}.jsonl")]; q1 = [json.loads(l) for l in open(f"{R}/logs/merge_fuse/questions_epoch{ep}.jsonl")]
res["questions"] = dict(n_orig=len(q0), n_rerun=len(q1), identical_all_fields=q0 == q1, p_exact=all(a["p_same"] == b["p_same"] for a, b in zip(q0, q1)), answers_identical=[x["answer"] for x in q0] == [x["answer"] for x in q1])
res["labels_pre_merge_identical"] = bool(np.array_equal(np.load(f"{OS}/labels_pre_merge.npy"), np.load(f"{R}/state/epoch{ep}/labels_pre_merge.npy")))
res["bank_f16_identical"] = bool(np.array_equal(np.load(f"{OS}/memory_bank_f16.npy"), np.load(f"{R}/state/epoch{ep}/memory_bank_f16.npy")))
def rec(d):
    r = json.load(open(f"{d}/run_record.json")); return [(c["epoch"], c["ml_sha256"], c["cl_sha256"], c["ml_total"], c["cl_total"], c["consumed_total"]) for c in r["cycles"]]
a_rec, b_rec = rec(O), rec(R + "/logs"); res["records_epoch0_10"] = dict(original=a_rec[:2], rerun=b_rec[:2], identical=a_rec[:2] == b_rec[:2])
a = torch.load(f"{O}/resume_epoch{ep}.pth", map_location="cpu", weights_only=False); b = torch.load(f"{R}/logs/resume_epoch{ep}.pth", map_location="cpu", weights_only=False)
bad, n = [], [0]
def cmp(x, y, path):
    if isinstance(x, torch.Tensor):
        n[0] += 1
        if not (isinstance(y, torch.Tensor) and x.dtype == y.dtype and x.shape == y.shape and x.contiguous().numpy().tobytes() == y.contiguous().numpy().tobytes()): bad.append(path)
    elif isinstance(x, dict):
        if set(x) != set(y): bad.append(path + ":keys"); return
        for k in x: cmp(x[k], y[k], f"{path}/{k}")
    elif isinstance(x, (list, tuple)):
        if len(x) != len(y): bad.append(path + ":len"); return
        for i, (u, v) in enumerate(zip(x, y)): cmp(u, v, f"{path}[{i}]")
    elif isinstance(x, np.ndarray):
        n[0] += 1
        if not (x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()): bad.append(path)
    elif isinstance(x, float):
        n[0] += 1
        if np.float64(x).tobytes() != np.float64(y).tobytes(): bad.append(path)
    else:
        n[0] += 1
        if x != y: bad.append(path)
cmp(a, b, "resume")
res["resume"] = dict(leaves_compared=n[0], mismatches=bad[:20], n_mismatches=len(bad), memory_labels_identical=bool(torch.equal(a["memory_labels"], b["memory_labels"])), args_equal=a["args"] == b["args"])
res["G_off_pass"] = bool(res["questions"]["identical_all_fields"] and res["labels_pre_merge_identical"] and res["bank_f16_identical"] and res["records_epoch0_10"]["identical"] and not bad
                         and res["resume"]["memory_labels_identical"])      # args_equal is reported, as in G-pre of V2a (not a pass condition)
json.dump(res, open(f"{R}/goff_check.json", "w"), indent=1); print(json.dumps(res, indent=1))
