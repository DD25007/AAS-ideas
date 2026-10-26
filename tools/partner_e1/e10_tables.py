"""E1.0 tables + the pre-registered adoption rule (CPU).  Output markdown to stdout and /bhallukah/dd25007/phaseE1/out/e10_summary.json"""
import json, numpy as np
O = "/bhallukah/dd25007/phaseE1/out"; E0 = "/bhallukah/dd25007/phaseE0/out"
R = {s: json.load(open(f"{O}/e10_s{s}.json")) for s in range(4)}; R0 = {s: json.load(open(f"{E0}/e0_s{s}.json")) for s in range(4)}
DS = list(R0[0]["need"]); QS = ["1250", "2500", "3750", "5000"]
ms = lambda x, k=100.0, f="{:.1f}": (f + " ± " + f).format(np.mean(x) * k, np.std(x, ddof=1) * k)
def snap(s, m, q): return R0[s]["static"][m][q] if m == "R_DINO" else R[s][m][q]
need = lambda s: R0[s]["need_all"]
rec = lambda s, m, q: sum(snap(s, m, q)["recovered"].values()) / need(s)
was = lambda s, m, q: snap(s, m, q)["wasted"] / snap(s, m, q)["queries"]
M = ["R_DINO", "FUSE_U", "FUSE_U_SEL"]
print("## E1.0 recovery (merges recovered / needed merges) and wasted share, pooled, mean ± sd over 4 seeds, %\n")
print("| method | Q=1,250 | Q=2,500 | Q=3,750 | Q=5,000 | wasted @1,250 | @2,500 | @3,750 | @5,000 |\n|---|---|---|---|---|---|---|---|---|")
for m in M:
    print(f"| {m} | " + " | ".join(ms([rec(s, m, q) for s in range(4)]) for q in QS) + " | " + " | ".join(ms([was(s, m, q) for s in range(4)]) for q in QS) + " |")
print("\nPer seed at Q=5,000 (recovery %): " + "; ".join(f"{m} " + ", ".join(f"{100 * rec(s, m, '5000'):.1f}" for s in range(4)) for m in M))
print("\n### Per dataset at Q=5,000: recovery % (mean over seeds) and wasted share %\n")
print("| dataset | needed | R_DINO | FUSE_U | FUSE_U_SEL | SEL − FUSE_U pp | SEL − R_DINO pp | wasted R_DINO | wasted FUSE_U | wasted SEL | questions SEL |\n|---|---|---|---|---|---|---|---|---|---|---|")
per = {}
for d in DS:
    nd = np.mean([R0[s]["need"][d] for s in range(4)])
    v = {m: np.mean([snap(s, m, "5000")["recovered"][d] / R0[s]["need"][d] for s in range(4) if R0[s]["need"][d]]) for m in M}
    w = {m: 100 * np.mean([snap(s, m, "5000")["wasted_by_ds"][d] / max(1, snap(s, m, "5000")["asked_by_ds"][d]) for s in range(4)]) for m in M}
    per[d] = dict(v=v, w=w)
    print(f"| {d} | {nd:.0f} | " + " | ".join(f"{100 * v[m]:.1f}" for m in M) + f" | {100 * (v['FUSE_U_SEL'] - v['FUSE_U']):+.1f} | {100 * (v['FUSE_U_SEL'] - v['R_DINO']):+.1f} | " + " | ".join(f"{w[m]:.1f}" for m in M) + f" | {np.mean([snap(s, 'FUSE_U_SEL', '5000')['asked_by_ds'][d] for s in range(4)]):.0f} |")
rD = [rec(s, "R_DINO", "5000") for s in range(4)]; fu = [rec(s, "FUSE_U", "5000") for s in range(4)]; se = [rec(s, "FUSE_U_SEL", "5000") for s in range(4)]
ss = lambda m: np.mean([snap(s, m, "5000")["recovered"]["SeaStarReID2023"] / R0[s]["need"]["SeaStarReID2023"] for s in range(4)])
c1 = (np.mean(se) - np.mean(fu)) * 100 >= -1.0
c2 = (ss("FUSE_U_SEL") - ss("R_DINO")) * 100 >= -5.0
adopt = bool(c1 and c2)
dec = dict(R_DINO=float(np.mean(rD)), FUSE_U=float(np.mean(fu)), FUSE_U_SEL=float(np.mean(se)), sel_minus_fuseu_pp=float((np.mean(se) - np.mean(fu)) * 100), cond1_pooled_ge_fuseu_minus_1=bool(c1),
           seastar=dict(R_DINO=float(ss("R_DINO")), FUSE_U=float(ss("FUSE_U")), FUSE_U_SEL=float(ss("FUSE_U_SEL")), sel_minus_rdino_pp=float((ss("FUSE_U_SEL") - ss("R_DINO")) * 100)), cond2_seastar_ge_rdino_minus_5=bool(c2), ADOPT_SEL=adopt,
           FUSE_STAR="FUSE_U_SEL" if adopt else "FUSE_U", per_seed_sel_minus_fuseu_pp=[float((se[s] - fu[s]) * 100) for s in range(4)])
print("\n## Adoption rule (pre-registered)\n"); print(json.dumps(dec, indent=1))
print("\n## Selected scorer per species per refit, seed 0 (FUSE_U_SEL). 'model' = species model (>= 30 answers of each class), else pooled; AUC = 5-fold out-of-fold (full) / direct (cosines)\n")
for f in R[0]["FUSE_U_SEL_fits"]:
    row = []
    for sp, v in f["species"].items():
        if v["model"] == "species": row.append(f"{sp}: **{v['scorer']}** (full {v['auc']['full']:.3f} / dino {v['auc']['dino']:.3f} / mem {v['auc']['mem']:.3f}; n {v['n_same']}+{v['n_diff']})")
        else: row.append(f"{sp}: pooled (n {v['n_same']}+{v['n_diff']})")
    print(f"- after {f['n_answers']} answers: " + "; ".join(row))
cnt = {}
for s in range(4):
    for f in R[s]["FUSE_U_SEL_fits"]:
        for sp, v in f["species"].items(): cnt.setdefault(sp, {}).setdefault(v["scorer"], 0); cnt[sp][v["scorer"]] += 1
print("\nScorer chosen over all refits of all 4 seeds (count of refits):", json.dumps(cnt))
pt = [r for s in range(4) for r in R[s]["permtest"]["runs"]]
print("\nPermuted-GT test (FUSE_U_SEL), seeds 0-3 x 3 permutations:", f"{len(pt)} runs, forced-answers questions identical in all: {all(r['forced_all_questions_identical'] for r in pt)}; identical through the first changed answer in all: {all(r['questions_identical_through_first_changed_answer'] for r in pt)}")
print("Regression: infra FUSE_U in E0's loop equals E0's FUSE_U at every Q on every seed:", all(all(R[s]['regression_FUSE_U_vs_E0'].values()) for s in range(4)))
dec["per_dataset"] = {d: dict(v={m: float(x) for m, x in per[d]["v"].items()}, w=per[d]["w"]) for d in DS}
json.dump(dec, open(f"{O}/e10_summary.json", "w"), indent=1, default=float)
