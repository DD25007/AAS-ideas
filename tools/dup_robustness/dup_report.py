"""Tables for reports/dup_robustness.md from /bhallukah/dd25007/dupeval/{C0,M_FU}_s{0..3}.json.  Prints markdown; writes $OUT/dup_summary.json.  usage: dup_report.py"""
import json, sys, importlib.util
import numpy as np
OUT = "/bhallukah/dd25007/dupeval"; CAT = "CatIndividualImages"
sp = importlib.util.spec_from_file_location("e2", "/storage/dd25007/AAS-ideas/tools/partner_d2/evaluate.py"); E2 = importlib.util.module_from_spec(sp); sp.loader.exec_module(E2)
R = {f"{a}_s{s}": json.load(open(f"{OUT}/{a}_s{s}.json")) for a in ("C0", "M_FU") for s in range(4)}
info = json.load(open(f"{OUT}/removal_info.json"))
names = list(R["C0_s0"]["as_is"]["per_dataset"])
def metric(r, ver, m):
    d = r[ver]["per_dataset"]
    return float(np.mean([d[n] for n in names])) if m == "macro" else (r[ver]["micro"] if m == "micro" else d[CAT])
M = {(a, ver, m): np.array([metric(R[f"{a}_s{s}"], ver, m) for s in range(4)]) * 100 for a in ("C0", "M_FU") for ver in ("as_is", "removed") for m in ("macro", "micro", "cat")}
ms = lambda x: f"{x.mean():.2f} ± {x.std(ddof=1):.2f}"
L = []
L.append("| arm | metric | version | s0 | s1 | s2 | s3 | mean ± sd |\n|---|---|---|---|---|---|---|---|")
for a in ("C0", "M_FU"):
    for m, mn in (("macro", "macro mAP"), ("micro", "micro mAP"), ("cat", "Cat mAP")):
        for ver in ("as_is", "removed"):
            x = M[(a, ver, m)]; L.append(f"| {a} | {mn} | {ver.replace('_', '-')} | " + " | ".join(f"{v:.2f}" for v in x) + f" | {ms(x)} |")
L.append("")
L.append("| arm | metric | removed − as-is, per seed (pp) | mean (pp) |\n|---|---|---|---|")
for a in ("C0", "M_FU"):
    for m, mn in (("macro", "macro"), ("micro", "micro"), ("cat", "Cat")):
        d = M[(a, "removed", m)] - M[(a, "as_is", m)]; L.append(f"| {a} | {mn} | " + ", ".join(f"{v:+.2f}" for v in d) + f" | {d.mean():+.2f} |")
L.append("")
L.append("| metric | version | M_FU − C0 (pp), mean | per seed (pp) | exact p (70 splits) | Hedges g | M_FU above C0 on every seed |\n|---|---|---|---|---|---|---|")
cmp = {}
for m, mn in (("macro", "macro mAP"), ("micro", "micro mAP"), ("cat", "Cat mAP")):
    for ver in ("as_is", "removed"):
        x, y = M[("M_FU", ver, m)], M[("C0", ver, m)]; d = x - y; p, n = E2.perm_p(x, y); g = E2.hedges_g(x, y)
        cmp[f"{m}_{ver}"] = dict(diff_pp=float(d.mean()), per_seed=[float(v) for v in d], p=p, splits=n, hedges_g=float(g), all_seeds_positive=bool((d > 0).all()))
        L.append(f"| {mn} | {ver.replace('_', '-')} | {d.mean():+.2f} | " + ", ".join(f"{v:+.2f}" for v in d) + f" | {p:.4f} | {g:.2f} | {bool((d > 0).all())} |")
# the other datasets (check: removing Cat query images should not move them) and the gate
other = {}
for r_ in R:
    a, b = R[r_]["as_is"]["per_dataset"], R[r_]["removed"]["per_dataset"]
    other[r_] = max(abs(a[n] - b[n]) for n in names if n != CAT)
gate = [(k, v["gate"]["reproduced"], v["gate"]["max_abs_diff"], v["gate"]["checkpoint_50_equals_model_best"], v["gate"]["logged"]["source"]) for k, v in R.items()]
json.dump(dict(M={f"{k[0]}|{k[1]}|{k[2]}": v.tolist() for k, v in M.items()}, comparisons=cmp, max_abs_change_other_datasets=other, gate=gate, info=info), open(f"{OUT}/dup_summary.json", "w"), indent=1)
print("\n".join(L)); print(); print("GATE", gate); print("max |removed - as-is| over the 12 non-Cat datasets:", other)
print("per-model seconds:", {k: [round(v["as_is"]["seconds"]), round(v["removed"]["seconds"])] for k, v in R.items()})
