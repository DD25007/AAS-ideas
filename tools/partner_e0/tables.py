"""E0 tables from the per-seed JSONs (CPU).  Prints markdown; also writes /bhallukah/dd25007/phaseE0/out/e0_summary.json (decision inputs)."""
import json, numpy as np
E0 = "/bhallukah/dd25007/phaseE0"
R = {s: json.load(open(f"{E0}/out/e0_s{s}.json")) for s in range(4)}
DS = list(R[0]["need"])
ms = lambda x, k=100.0, f="{:.1f}": (f + " ± " + f).format(np.mean(x) * k, np.std(x, ddof=1) * k)
QS = ["1250", "2500", "3750", "5000"]
def get(s, method, q):
    return R[s]["static"][method][q] if method in R[0]["static"] else R[s][method][q]
METHODS = ["B", "R_DINO", "FUSE", "FUSE_U", "ORACLE"]
def snap(s, m, q):
    return R[s]["static"][m][q] if m in R[s]["static"] else R[s][m][q]
rec = lambda s, m, q: sum(snap(s, m, q)["recovered"].values()) / R[s]["need_all"]
was = lambda s, m, q: snap(s, m, q)["wasted"] / snap(s, m, q)["queries"]
print("## E0.1 candidate recall (fragments with a partner in their dataset; mean ± sd over seeds of the share with a true partner in the list)\n")
print("| dataset | fragments (mean) | (a) mem-20 | (b) DINO-20 | (c) union | (d) mem-40 | (c) − (d) pp | union size per unit |\n|---|---|---|---|---|---|---|---|")
summ = {"recall": {}}
for d in ["ALL"] + DS:
    n = [R[s]["recall"].get(d, {"n": 0})["n"] for s in range(4)]
    if np.mean(n) == 0: continue
    cols = []
    for k in "abcd":
        v = [R[s]["recall"][d][k] / R[s]["recall"][d]["n"] for s in range(4)]; cols.append(v)
    us = [R[s]["union_size_per_unit"]["mean"] if d == "ALL" else R[s]["union_size_per_unit"]["by_dataset"][d] for s in range(4)]
    summ["recall"][d] = dict(n=float(np.mean(n)), a=float(np.mean(cols[0])), b=float(np.mean(cols[1])), c=float(np.mean(cols[2])), d=float(np.mean(cols[3])))
    print(f"| {d} | {np.mean(n):.0f} | " + " | ".join(ms(c) for c in cols) + f" | {100 * (np.mean(cols[2]) - np.mean(cols[3])):+.1f} | {np.mean(us):.1f} |")
print("\n(Symmetric as-implemented candidate rule, a pair counts if either unit lists the other: ALL (a) %s, (b) %s, (c) %s, (d) %s.)" % tuple(ms([R[s]["recall"]["ALL"][k + "_sym"] / R[s]["recall"]["ALL"]["n"] for s in range(4)]) for k in "abcd"))
print("\n| candidate pairs (mean over seeds) | (a) mem-20 | (b) DINO-20 | (c) union | (d) mem-40 |\n|---|---|---|---|---|")
print("| pairs | " + " | ".join(f"{np.mean([R[s]['candidate_pairs'][k] for s in range(4)]):.0f}" for k in ("a_mem20", "b_dino20", "c_union", "d_mem40")) + " |")
print("\n## E0.2 recovery (merges recovered / needed merges, pooled over the 13 datasets) and wasted share (answers 'different' / questions), mean ± sd over 4 seeds, %\n")
print("| method | Q=1,250 | Q=2,500 | Q=3,750 | Q=5,000 | wasted @1,250 | @2,500 | @3,750 | @5,000 |\n|---|---|---|---|---|---|---|---|---|")
for m in METHODS:
    print(f"| {m} | " + " | ".join(ms([rec(s, m, q) for s in range(4)]) for q in QS) + " | " + " | ".join(ms([was(s, m, q) for s in range(4)]) for q in QS) + " |")
print("\nPer seed at Q=5,000 (recovery %): " + "; ".join(f"{m} " + ", ".join(f"{100 * rec(s, m, '5000'):.1f}" for s in range(4)) for m in METHODS))
print("\n### Per dataset, recovery % at Q=5,000 (mean over seeds; needed merges = mean per dataset)\n")
print("| dataset | needed | B | R_DINO | FUSE | FUSE_U | ORACLE | FUSE_U − R_DINO pp |\n|---|---|---|---|---|---|---|---|")
for d in DS:
    need = np.mean([R[s]["need"][d] for s in range(4)])
    vals = {m: np.mean([snap(s, m, "5000")["recovered"][d] / R[s]["need"][d] for s in range(4) if R[s]["need"][d]]) for m in METHODS}
    print(f"| {d} | {need:.0f} | " + " | ".join(f"{100 * vals[m]:.1f}" for m in METHODS) + f" | {100 * (vals['FUSE_U'] - vals['R_DINO']):+.1f} |")
print("\n### Per dataset, wasted share % at Q=5,000 (answers 'different' / questions asked in that dataset; mean over seeds)\n")
print("| dataset | R_DINO | FUSE | FUSE_U | questions FUSE_U |\n|---|---|---|---|---|")
for d in DS:
    def w(m):
        x = [snap(s, m, "5000")["wasted_by_ds"][d] / max(1, snap(s, m, "5000")["asked_by_ds"][d]) for s in range(4)]; return 100 * np.mean(x)
    print(f"| {d} | {w('R_DINO'):.1f} | {w('FUSE'):.1f} | {w('FUSE_U'):.1f} | {np.mean([snap(s, 'FUSE_U', '5000')['asked_by_ds'][d] for s in range(4)]):.0f} |")
# kill rule
rD = [rec(s, "R_DINO", "5000") for s in range(4)]
dec = {}
for m in ("FUSE", "FUSE_U"):
    x = [rec(s, m, "5000") for s in range(4)]
    dec[m] = dict(mean=float(np.mean(x)), gain_pp=float((np.mean(x) - np.mean(rD)) * 100), per_seed_gain_pp=[float((x[s] - rD[s]) * 100) for s in range(4)], above_every_seed=all(x[s] > rD[s] for s in range(4)))
best = max(dec, key=lambda m: dec[m]["mean"])
alive = dec[best]["gain_pp"] >= 3.0 and dec[best]["above_every_seed"]
summ["decision"] = dict(R_DINO_mean=float(np.mean(rD)), variants=dec, best=best, alive=bool(alive))
for dsn in ("CatIndividualImages", "MultiCamCows2024"):
    summ.setdefault("descriptive", {})[dsn] = {m: float(np.mean([snap(s, m, '5000')['recovered'][dsn] / R[s]['need'][dsn] for s in range(4)])) for m in METHODS}
print("\n## E0.3 decision inputs\n")
print(json.dumps(summ["decision"], indent=1)); print(json.dumps(summ["descriptive"], indent=1))
json.dump(summ, open(f"{E0}/out/e0_summary.json", "w"), indent=1)
print("\n## FUSE fits, seed 0\n")
for tag in ("FUSE", "FUSE_U"):
    f = R[0][tag + "_fits"]
    for k in (0, len(f) - 1):
        print(f"{tag} fit after {f[k]['n_answers']} answers: ")
        for sp, v in f[k]["species"].items(): print("  ", sp, json.dumps(v))
        print("   pooled", json.dumps(f[k]["pooled_coef"]))
