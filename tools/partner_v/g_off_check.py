"""Gate G-off (Phase V1 prereg): the epoch-20 segment replayed from the M_FU run's resume_epoch10.pth with the flag OFF (--merge-order not given) and --dump-merge-state on equals the original run:
(1) questions (all fields, in order), answers, the labels the merge step received and the post-NP3 labels equal the original run's; (2) every tensor / array / list / RNG state of the new resume_epoch20.pth is bit-equal to the original.
This is tools/partner_k/d0_check.py (K-R D0) with the replay directory of this phase.
usage: g_off_check.py <seed> <epoch>   -> /bhallukah/dd25007/phaseV/gates/g_off_s<seed>_ep<epoch>/g_off.json"""
import sys, json, numpy as np, torch
s, ep = int(sys.argv[1]), int(sys.argv[2])
O = f"/bhallukah/dd25007/phaseE1/runs/M_FU/s{s}/logs"; OS = f"/bhallukah/dd25007/phaseE1/state/M_FU_s{s}/epoch{ep}"
R = f"/bhallukah/dd25007/phaseV/gates/g_off_s{s}_ep{ep}"; res = dict(seed=s, epoch=ep); import subprocess; res["gpu_model_this_run"] = open(f"{R}/cmd.txt").read().split("gpu_model=")[1].split(" git=")[0].strip(chr(34) + " ")
q0 = [json.loads(l) for l in open(f"{O}/merge_fuse/questions_epoch{ep}.jsonl")]; q1 = [json.loads(l) for l in open(f"{R}/logs/merge_fuse/questions_epoch{ep}.jsonl")]
res["questions"] = dict(n_orig=len(q0), n_replay=len(q1), identical_all_fields=q0 == q1, p_exact=all(a["p_same"] == b["p_same"] for a, b in zip(q0, q1)), answers_identical=[x["answer"] for x in q0] == [x["answer"] for x in q1])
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
res["resume"] = dict(leaves_compared=n[0], mismatches=bad[:20], n_mismatches=len(bad), memory_labels_identical=bool(torch.equal(a["memory_labels"], b["memory_labels"])),
                     keys=sorted(a.keys()))
z = np.load(f"{R}/dump/merge_state_s{s}_epoch{ep}.npz")
res["dump_post_np3_after_equals_resume_labels"] = bool(np.array_equal(z["post_np3_after"].astype(np.int64), a["memory_labels"].numpy()))
res["dump_post_np3_before_equals_labels_pre_merge"] = bool(np.array_equal(z["post_np3_before"], np.load(f"{OS}/labels_pre_merge.npy")))
res["G_off_pass"] = bool(res["questions"]["identical_all_fields"] and res["labels_pre_merge_identical"] and res["bank_f16_identical"] and not bad and res["resume"]["memory_labels_identical"] and res["dump_post_np3_after_equals_resume_labels"] and res["dump_post_np3_before_equals_labels_pre_merge"])
json.dump(res, open(f"{R}/g_off.json", "w"), indent=1); print(json.dumps(res, indent=1))
