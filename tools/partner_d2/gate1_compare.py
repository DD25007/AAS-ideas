"""D2.1 gate 1: resume_epoch10.pth of the flag-off run with the new code vs the archived C0 s0 resume_epoch10.pth: ML/CL (order, content, repo _pairs_sha), model tensors
(max abs diff per tensor group), optimizer state, memory bank features / labels, python/numpy/torch RNG state."""
import sys, json, collections
sys.path.insert(0, "/storage/dd25007/AAS-ideas")
import numpy as np, torch
from spcl.utils.run_record import _pairs_sha
A = sys.argv[1]                      # new run's resume_epoch10.pth
B = sys.argv[2] if len(sys.argv) > 2 else "/bhallukah/dd25007/archive/idea-1/runs/C0_consam_det/logs/resume_epoch10.pth"
a = torch.load(A, map_location="cpu", weights_only=False); b = torch.load(B, map_location="cpu", weights_only=False)
res = {"new": A, "ref": B, "epoch": (a["epoch"], b["epoch"])}
for k in ("ml_pairs", "cl_pairs", "sampler_ml", "sampler_cl"):
    res[k] = {"n": (len(a[k]), len(b[k])), "identical_list": [tuple(map(int, x)) for x in a[k]] == [tuple(map(int, x)) for x in b[k]], "sha": (_pairs_sha(a[k]), _pairs_sha(b[k]))}
def tdiff(x, y):
    if x.dtype.is_floating_point or x.dtype.is_complex: return float((x.double() - y.double()).abs().max()) if x.numel() else 0.0
    return float((x != y).sum())
grp = collections.defaultdict(lambda: [0, 0.0, 0])        # group -> [tensors, max abs diff, not bit-equal]
for k in a["model"]:
    g = ".".join(k.split(".")[:3]) if k.count(".") >= 2 else k
    d = tdiff(a["model"][k], b["model"][k]); grp[g][0] += 1; grp[g][1] = max(grp[g][1], d); grp[g][2] += int(not torch.equal(a["model"][k], b["model"][k]))
res["model_groups"] = {g: {"tensors": v[0], "max_abs_diff": v[1], "not_bit_equal": v[2]} for g, v in sorted(grp.items())}
res["model_all_bit_equal"] = all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"]) and set(a["model"]) == set(b["model"])
res["model_max_abs_diff"] = max(v[1] for v in grp.values())
for k in ("memory_features", "memory_labels"):
    res[k] = {"bit_equal": bool(torch.equal(a[k], b[k])), "max_abs_diff": tdiff(a[k], b[k])}
def tree_equal(x, y):
    if isinstance(x, torch.Tensor): return isinstance(y, torch.Tensor) and torch.equal(x, y)
    if isinstance(x, dict): return set(x) == set(y) and all(tree_equal(x[k], y[k]) for k in x)
    if isinstance(x, (list, tuple)): return len(x) == len(y) and all(tree_equal(p, q) for p, q in zip(x, y))
    if isinstance(x, np.ndarray): return np.array_equal(x, y)
    return x == y
for k in ("optimizer", "lr_scheduler", "rng_torch", "rng_cuda", "rng_numpy", "rng_python", "best_mAP", "indep_thres"):
    try: res[k + "_equal"] = bool(tree_equal(a[k], b[k]))
    except Exception as e: res[k + "_equal"] = f"error {e}"
res["PASS"] = bool(all(res[k]["identical_list"] for k in ("ml_pairs", "cl_pairs", "sampler_ml", "sampler_cl")) and res["model_all_bit_equal"] and res["memory_features"]["bit_equal"] and res["memory_labels"]["bit_equal"])
print(json.dumps(res, indent=1, default=str))
json.dump(res, open("/bhallukah/dd25007/phaseD2/out/gate1_compare.json", "w"), indent=1, default=str)
