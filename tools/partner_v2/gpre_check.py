"""Gate G-pre (Phase V2a prereg): from pre_r1 (= the rerun's resume_epoch9.pth) with the default view (DINOv2-L), the run through the end of epoch 10 reproduces the original E1 M_FU:
(1) the R1 question list (all fields, in order), answers, the labels the merge step received and the post-NP3 labels equal the original run's; (2) every tensor / array / list / RNG state of the new
resume_epoch10.pth is bit-equal to E1's resume_epoch10.pth (all leaves).   usage: gpre_check.py <seed>  -> /bhallukah/dd25007/phaseV2/runs/GPRE/s<seed>/gpre_check.json  (key "G_pre_pass")"""
import sys, json, numpy as np, torch
s, ep = int(sys.argv[1]), 10
O = f"/bhallukah/dd25007/phaseE1/runs/M_FU/s{s}/logs"; OS = f"/bhallukah/dd25007/phaseE1/state/M_FU_s{s}/epoch{ep}"
R = f"/bhallukah/dd25007/phaseV2/runs/GPRE/s{s}"; res = dict(seed=s, epoch=ep, pre_r1=f"/bhallukah/dd25007/phaseV2/runs/PRE/s{s}/logs/resume_epoch9.pth")
q0 = [json.loads(l) for l in open(f"{O}/merge_fuse/questions_epoch{ep}.jsonl")]; q1 = [json.loads(l) for l in open(f"{R}/logs/merge_fuse/questions_epoch{ep}.jsonl")]
res["questions"] = dict(n_orig=len(q0), n_rerun=len(q1), identical_all_fields=q0 == q1, p_exact=all(a["p_same"] == b["p_same"] for a, b in zip(q0, q1)), answers_identical=[x["answer"] for x in q0] == [x["answer"] for x in q1])
res["labels_pre_merge_identical"] = bool(np.array_equal(np.load(f"{OS}/labels_pre_merge.npy"), np.load(f"{R}/state/epoch{ep}/labels_pre_merge.npy")))
res["bank_f16_identical"] = bool(np.array_equal(np.load(f"{OS}/memory_bank_f16.npy"), np.load(f"{R}/state/epoch{ep}/memory_bank_f16.npy")))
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
res["G_pre_pass"] = bool(res["questions"]["identical_all_fields"] and res["labels_pre_merge_identical"] and res["bank_f16_identical"] and not bad and res["resume"]["memory_labels_identical"])
json.dump(res, open(f"{R}/gpre_check.json", "w"), indent=1); print(json.dumps(res, indent=1))
