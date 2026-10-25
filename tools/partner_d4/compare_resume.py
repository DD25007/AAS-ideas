"""D4.1: compare two resume files (a replay's resume_epoch20.pth against the original D3 run's resume_epoch20.pth).
Reports: ML/CL lists element for element and their _pairs_sha (ml_pairs, cl_pairs, sampler_ml, sampler_cl), every model tensor (max abs diff per group, count of tensors not
bit-equal), memory bank features / labels, optimizer, lr scheduler, RNG states (python, numpy, torch, cuda, loader generator), best_mAP, indep_thres, and EVERY other top-level
key of the file with a recursive bit-equality test (so nothing in the file is left uncompared).
usage: compare_resume.py <replay.pth> <original.pth> <out.json>"""
import sys, json, collections
sys.path.insert(0, "/storage/dd25007/AAS-ideas")
import numpy as np, torch
from spcl.utils.run_record import _pairs_sha
A, B, OUT = sys.argv[1:4]
a = torch.load(A, map_location="cpu", weights_only=False); b = torch.load(B, map_location="cpu", weights_only=False)
res = {"replay": A, "original": B, "epoch": (a["epoch"], b["epoch"]), "keys_equal": sorted(a) == sorted(b), "keys": sorted(a)}
for k in ("ml_pairs", "cl_pairs", "sampler_ml", "sampler_cl"):
    la, lb = [tuple(map(int, x)) for x in a[k]], [tuple(map(int, x)) for x in b[k]]
    first = next((i for i, (x, y) in enumerate(zip(la, lb)) if x != y), None if len(la) == len(lb) else min(len(la), len(lb)))
    res[k] = {"n": (len(la), len(lb)), "identical_list": la == lb, "first_difference_index": first, "sha": (_pairs_sha(a[k]), _pairs_sha(b[k])), "sha_equal": _pairs_sha(a[k]) == _pairs_sha(b[k])}
def tdiff(x, y):
    if x.dtype.is_floating_point or x.dtype.is_complex: return float((x.double() - y.double()).abs().max()) if x.numel() else 0.0
    return float((x != y).sum())
grp = collections.defaultdict(lambda: [0, 0.0, 0])
for k in a["model"]:
    g = ".".join(k.split(".")[:3]) if k.count(".") >= 2 else k
    d = tdiff(a["model"][k], b["model"][k]); grp[g][0] += 1; grp[g][1] = max(grp[g][1], d); grp[g][2] += int(not torch.equal(a["model"][k], b["model"][k]))
res["model_groups"] = {g: {"tensors": v[0], "max_abs_diff": v[1], "not_bit_equal": v[2]} for g, v in sorted(grp.items())}
res["model_n_tensors"] = len(a["model"]); res["model_all_bit_equal"] = set(a["model"]) == set(b["model"]) and all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])
res["model_max_abs_diff"] = max(v[1] for v in grp.values())
for k in ("memory_features", "memory_labels"):
    res[k] = {"bit_equal": bool(torch.equal(a[k], b[k])), "max_abs_diff": tdiff(a[k], b[k])}
def tree_equal(x, y):
    if isinstance(x, torch.Tensor): return isinstance(y, torch.Tensor) and x.dtype == y.dtype and torch.equal(x, y)
    if isinstance(x, dict): return set(x) == set(y) and all(tree_equal(x[k], y[k]) for k in x)
    if isinstance(x, (list, tuple)): return type(x) == type(y) and len(x) == len(y) and all(tree_equal(p, q) for p, q in zip(x, y))
    if isinstance(x, np.ndarray): return isinstance(y, np.ndarray) and np.array_equal(x, y)
    return x == y
other = {}
for k in sorted(set(a) | set(b)):
    if k in ("model", "ml_pairs", "cl_pairs", "sampler_ml", "sampler_cl", "memory_features", "memory_labels"): continue
    try: other[k] = bool(tree_equal(a[k], b[k]))
    except Exception as e: other[k] = f"error {e}"
res["other_keys_bit_equal"] = other
res["PASS"] = bool(res["keys_equal"] and all(res[k]["identical_list"] and res[k]["sha_equal"] for k in ("ml_pairs", "cl_pairs", "sampler_ml", "sampler_cl")) and res["model_all_bit_equal"]
                   and res["memory_features"]["bit_equal"] and res["memory_labels"]["bit_equal"] and all(v is True for v in other.values()))
print(json.dumps({k: v for k, v in res.items() if k not in ("model_groups", "keys")}, indent=1, default=str))
json.dump(res, open(OUT, "w"), indent=1, default=str)
