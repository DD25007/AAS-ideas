#!/usr/bin/env python3
"""Cycle-0 numbers of an unfixed reference run and a --consam-fixes smoke run, side by side.

    smoke_report.py <ref_run_dir> <smoke_run_dir>

Both logs: first `pairs pos, neg` (U_us entries) and `cross_pairs pos, neg` (U_os entries, incl. self-pairs / dups), the epoch-0 [record] (ML, CL, shortfall, ...),
`[consam-fixes]` lines (smoke only).  Self-pairs asked in the reference = pairs (a, a) among the first ml_total entries of the ML list in its resume_epoch10.pth.
The smoke run's own count comes from its `[consam-fixes] asked ..., self-pairs asked ...` line.
"""
import json, os, re, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "scripts"))
import compare_runs as C

def first(d, pat):
    for ln in C.lines(d):
        m = re.search(pat, ln)
        if m:
            return m
ref, smk = sys.argv[1:3]
def grab(d):
    out = {}
    m = first(d, r"pairs pos, neg, pos/\(pos\+neg\): (\d+) (\d+) ([\d.]+)"); out["U_us entries (pos, neg, same-share)"] = (int(m.group(1)), int(m.group(2)), float(m.group(3))) if m else None
    m = first(d, r"cross_pairs pos, neg, pos/\(pos\+neg\): (\d+) (\d+) ([\d.]+)"); out["U_os entries (pos, neg, same-share)"] = (int(m.group(1)), int(m.group(2)), float(m.group(3))) if m else None
    m = first(d, r"Budget not completely utilized! (\d+)"); out["budget shortfall"] = int(m.group(1)) if m else 0
    m = first(d, r"\[consam-fixes\] U_os pairs.*"); out["fixes: U_os line"] = m.group(0) if m else None
    m = first(d, r"\[consam-fixes\] asked.*"); out["fixes: asked line"] = m.group(0) if m else None
    r = C.parse_records(d).get(0, [None])[0]
    out["record epoch 0"] = {k: r[k] for k in ("ml_total", "cl_total", "n_regions", "images_covered", "shortfall")} if r else None
    return out
a, b = grab(ref), grab(smk)
for k in a:
    print(f"{k}\n   ref : {a[k]}\n   new : {b[k]}")
# self-pairs asked by the reference at cycle 0
for f in ("resume_epoch10.pth", "resume_epoch20.pth"):
    p = os.path.join(ref, "logs", f)
    if os.path.exists(p):
        s = torch.load(p, map_location="cpu", weights_only=False)
        r0 = a["record epoch 0"]
        ml = s["ml_pairs"][: r0["ml_total"]]; cl = s["cl_pairs"][: r0["cl_total"]]
        sp = sum(1 for x, y in ml if int(x) == int(y)) + sum(1 for x, y in cl if int(x) == int(y))
        print(f"self-pairs asked at cycle 0 in the reference ({f}, first {r0['ml_total']} ML + {r0['cl_total']} CL): {sp}")
        break
