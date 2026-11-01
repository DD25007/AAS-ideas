"""Phase K aggregation: reads the per-state JSONs in /bhallukah/dd25007/phaseK, applies the preregistered rules mechanically (prereg + addenda 1, 2), writes
/bhallukah/dd25007/phaseK/k_result.json and /bhallukah/dd25007/phaseK/report_tables.md.   usage: aggregate.py"""
import json, os, sys, glob, collections
import numpy as np
PH = "/bhallukah/dd25007/phaseK"; STATES = [(s, e) for s in range(4) for e in (20, 30, 40)]
ld = lambda pat, s, e: json.load(open(f"{PH}/{pat}_s{s}_ep{e}.json")) if os.path.exists(f"{PH}/{pat}_s{s}_ep{e}.json") else None
R = dict(); T = []
def tab(head, rows): return "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n" + "\n".join("| " + " | ".join(str(c) for c in r) + " |" for r in rows) + "\n"
f4 = lambda x: "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.4f}"
f1_ = lambda x: f"{x:.1f}"
SEA = "SeaStarReID2023"

# ---------------------------------------------------------------- gates
g1 = {st: ld("g1", *st) for st in STATES}; g2 = {st: ld("g2", *st) for st in STATES}
R["G1"] = dict(states=len([1 for v in g1.values() if v]), pass_strict=sum(1 for v in g1.values() if v and v["G1_pass_strict"]), pass_fallback=sum(1 for v in g1.values() if v and v["G1_pass_fallback"]),
               per_state={f"s{s}_ep{e}": v for (s, e), v in g1.items() if v}, max_p_diff=max([max(v["infra"]["p_max_abs_diff"], v["kloop"]["p_max_abs_diff"]) for v in g1.values() if v] or [None]))
R["G2"] = dict(states=len([1 for v in g2.values() if v]), pass_=sum(1 for v in g2.values() if v and v["G2_pass"]), per_state={f"s{s}_ep{e}": v for (s, e), v in g2.items() if v})
T.append("### G1 (per state)\n" + tab(["seed", "epoch", "questions", "infra: pairs / answers / P max diff / candidates bitwise", "K loop: pairs / answers / P max diff", "strict"],
    [[s, e, v["n_logged"], f'{v["infra"]["pairs_identical"]} / {v["infra"]["answers_identical"]} / {v["infra"]["p_max_abs_diff"]:.1e} / {v["infra"]["candidates_bitwise"]}', f'{v["kloop"]["pairs_identical"]} / {v["kloop"]["answers_identical"]} / {v["kloop"]["p_max_abs_diff"]:.1e}', v["G1_pass_strict"]] for (s, e), v in g1.items() if v]))
T.append("### G2 (per state)\n" + tab(["seed", "epoch", "clusters before answers (dumped / recomputed)", "clusters after answers (dumped / recomputed)", "identical labels (before / after)", "pass"],
    [[s, e, f'{v["before_answers"]["clusters_dumped"]} / {v["before_answers"]["clusters_recomputed"]}', f'{v["after_answers"]["clusters_dumped"]} / {v["after_answers"]["clusters_recomputed"]}', f'{v["before_answers"]["identical_labels"]} / {v["after_answers"]["identical_labels"]}', v["G2_pass"]] for (s, e), v in g2.items() if v]))

# ---------------------------------------------------------------- K1 / K4 / K3 (closure arms)
def closure_family(pat, arms, ctrl="control", label=""):
    D = {st: ld(pat, *st) for st in STATES}; D = {k: v for k, v in D.items() if v}; out = {}
    if not D: return out
    cs = sum(v["arms"][ctrl]["seastar_questions"] for v in D.values()); cn = sum(v["arms"][ctrl]["n_questions"] for v in D.values())
    for a in arms:
        n_ok = 0; rows = []
        for (s, e), v in sorted(D.items()):
            c, x = v["arms"][ctrl], v["arms"][a]; ok = x["macro_pair_recovery"] >= 1.05 * c["macro_pair_recovery"]; n_ok += ok
            rows.append([s, e, f4(c["macro_pair_recovery"]), f4(x["macro_pair_recovery"]), f'{x["macro_pair_recovery"] / c["macro_pair_recovery"]:.3f}', ok, c["merges_recovered"], x["merges_recovered"], c["seastar_questions"], x["seastar_questions"]])
        xs = sum(v["arms"][a]["seastar_questions"] for v in D.values()); xn = sum(v["arms"][a]["n_questions"] for v in D.values())
        shr_c, shr_x = cs / cn, xs / xn; guard = shr_x >= 0.8 * shr_c
        out[a] = dict(states=len(D), states_ge_1p05=int(n_ok), seastar_share_control=shr_c, seastar_share_arm=shr_x, seastar_ratio=shr_x / shr_c if shr_c else None, guard=bool(guard), ALIVE=bool(n_ok >= 10 and guard and len(D) == 12),
                      macro_pair_recovery_mean=dict(control=float(np.mean([v["arms"][ctrl]["macro_pair_recovery"] for v in D.values()])), arm=float(np.mean([v["arms"][a]["macro_pair_recovery"] for v in D.values()]))),
                      merges_recovered_mean=dict(control=float(np.mean([v["arms"][ctrl]["merges_recovered"] for v in D.values()])), arm=float(np.mean([v["arms"][a]["merges_recovered"] for v in D.values()]))),
                      wrong_joins_mean=dict(control=float(np.mean([v["arms"][ctrl]["wrong_joins"] for v in D.values()])), arm=float(np.mean([v["arms"][a]["wrong_joins"] for v in D.values()]))))
        T.append(f"### {label} {a} vs {ctrl} (macro pair recovery per state)\n" + tab(["seed", "epoch", "control", a, "ratio", ">= 1.05", "merges ctrl", f"merges {a}", "SeaStar q ctrl", f"SeaStar q {a}"], rows) +
                 f"\nStates with ratio >= 1.05: **{n_ok} of {len(D)}**. SeaStar share of questions (pooled): control {shr_c:.4f}, {a} {shr_x:.4f}, ratio {shr_x / shr_c:.3f} (needs >= 0.80): **{'pass' if guard else 'fail'}**.\n")
    # per-dataset means of pair recovery
    dsn = sorted(next(iter(D.values()))["arms"][ctrl]["per_dataset"].keys()); rows = []
    for d in dsn:
        r = [d]
        for a in [ctrl] + arms:
            vals = [v["arms"][a]["per_dataset"][d]["pair_recovery"] for v in D.values()]; r.append(f4(float(np.nanmean(vals))) if not np.all(np.isnan(vals)) else "—")
        for a in [ctrl] + arms: r.append(f1_(np.mean([v["arms"][a]["questions_by_dataset"].get(d, 0) for v in D.values()])))
        rows.append(r)
    T.append(f"### {label} per-dataset mean over the states: pair recovery, then questions per state\n" + tab(["dataset"] + [f"rec {a}" for a in [ctrl] + arms] + [f"q {a}" for a in [ctrl] + arms], rows))
    return out
R["K1"] = closure_family("k1", ["sw", "sq"], label="K1"); R["K4"] = closure_family("k4", ["K4-V", "K4-U"], label="K4")
# K3: merges recovered share, pp difference
D3 = {st: ld("k3", *st) for st in STATES}; D3 = {k: v for k, v in D3.items() if v}
if D3:
    rows = []; n_ok = 0
    for (s, e), v in sorted(D3.items()):
        c, x = v["arms"]["control"], v["arms"]["K3"]; d = 100 * (x["merges_recovered_share"] - c["merges_recovered_share"]); ok = d >= 2.0; n_ok += ok
        rows.append([s, e, f'{100 * c["merges_recovered_share"]:.2f}', f'{100 * x["merges_recovered_share"]:.2f}', f"{d:+.2f}", ok, c["merges_recovered"], x["merges_recovered"], c["seastar_questions"], x["seastar_questions"]])
    R["K3"] = dict(states=len(D3), states_ge_2pp=int(n_ok), ALIVE=bool(n_ok >= 10 and len(D3) == 12), mean_diff_pp=float(np.mean([100 * (v["arms"]["K3"]["merges_recovered_share"] - v["arms"]["control"]["merges_recovered_share"]) for v in D3.values()])),
                   excluded_states=[], checks={f"s{s}_ep{e}": v["checks"] for (s, e), v in D3.items()}, feature_stats={f"s{s}_ep{e}": v["feature_stats"] for (s, e), v in D3.items()})
    T.append("### K3 vs control (merges recovered as % of the needed merges at round start)\n" + tab(["seed", "epoch", "control %", "K3 %", "diff pp", ">= 2.0 pp", "merges ctrl", "merges K3", "SeaStar q ctrl", "SeaStar q K3"], rows) + f"\nStates with diff >= 2.0 pp: **{n_ok} of {len(D3)}**.\n")

# ---------------------------------------------------------------- K2
D2 = {st: ld("k2", *st) for st in STATES}; D2 = {k: v for k, v in D2.items() if v}
def k2_rule(name, get, label):
    rows = []; n_ok = 0; n_f1 = 0
    for (s, e), v in sorted(get.items()):
        a = v["arms"]; np3, x = a["NP3"]["pooled"], a[name]["pooled"]
        fall = (np3["needed"] - x["needed"]) / np3["needed"]; dprec = x["precision"] - np3["precision"]; ok = fall >= 0.15 and dprec >= -0.005; n_ok += ok
        th = max(a["TH50"]["pooled"]["f1"], a["TH90"]["pooled"]["f1"]) if "TH50" in a else None; f1ok = (x["f1"] > th) if th is not None else None; n_f1 += bool(f1ok)
        rows.append([s, e, np3["needed"], x["needed"], f"{100 * fall:.1f}", f4(np3["precision"]), f4(x["precision"]), f"{100 * dprec:+.2f}", ok, f4(np3["f1"]), f4(x["f1"]), f4(th) if th is not None else "—", f1ok if f1ok is not None else "—"])
    alive = n_ok >= 10 and len(get) == 12
    out = dict(states=len(get), states_rule=int(n_ok), ALIVE=bool(alive), states_f1_gt_better_TH=int(n_f1) if "TH50" in next(iter(get.values()))["arms"] else None)
    if alive and out["states_f1_gt_better_TH"] is not None: out["label"] = "MATH NEEDED" if n_f1 >= 10 else "THRESHOLD SUFFICES"
    T.append(f"### {label}: pooled counts per state (needed merges remaining, pairwise precision, F1)\n" + tab(["seed", "epoch", "needed NP3", f"needed {name}", "fall %", "prec NP3", f"prec {name}", "d prec pp", "rule", "F1 NP3", f"F1 {name}", "F1 better TH", "F1 > TH"], rows) +
             f"\nStates passing (fall >= 15 % and precision >= NP3 - 0.5 pp): **{n_ok} of {len(get)}**" + (f"; F1 above the better threshold baseline on **{n_f1}**" if out["states_f1_gt_better_TH"] is not None else "") + ".\n")
    return out
if D2:
    R["K2_MC"] = k2_rule("MC", D2, "K2-MC (NP3+MC vs NP3)")
    R["G3_real"] = dict(mc_violations_cl=sum(v["arms"]["MC"]["violations_cl"] for v in D2.values()), mc_violations_ml=sum(v["arms"]["MC"]["violations_ml"] for v in D2.values()), states=len(D2),
                        ml_spanning_nodes=sum(v["ml_spanning_nodes"] for v in D2.values()), cl_inside_one_node=sum(v["cl_inside_one_node"] for v in D2.values()),
                        th50_cl_violations=sum(v["arms"]["TH50"]["violations_cl"] for v in D2.values()), th90_cl_violations=sum(v["arms"]["TH90"]["violations_cl"] for v in D2.values()), np3_violations=sum(v["arms"]["NP3"]["violations_cl"] + v["arms"]["NP3"]["violations_ml"] for v in D2.values()))
    # macro (dataset-mean) versions and per-dataset means
    rows = []
    for (s, e), v in sorted(D2.items()):
        r = [s, e]
        for nm in ("NP3", "MC", "TH50", "TH90"):
            pd_ = v["arms"][nm]["per_dataset"]; r += [f4(float(np.mean([x["precision"] for x in pd_.values()]))), f4(float(np.mean([x["f1"] for x in pd_.values()])))]
        rows.append(r)
    T.append("### K2 macro (mean over the 13 datasets) precision / F1 per state (not in the verdict)\n" + tab(["seed", "epoch", "prec NP3", "F1 NP3", "prec MC", "F1 MC", "prec TH50", "F1 TH50", "prec TH90", "F1 TH90"], rows))
    rows = []
    for nm in ("NP3", "MC", "TH50", "TH90"):
        a = lambda k: np.mean([v["arms"][nm]["pooled"][k] for v in D2.values()])
        rows.append([nm, f1_(a("needed")), f4(a("precision")), f4(a("recall")), f4(a("f1")), f4(a("bcubed_f1")), f1_(a("wrong_merge_pairs")), f1_(np.mean([v["arms"][nm]["clusters"] for v in D2.values()])), f4(np.mean([v["arms"][nm]["pooled_pair_recovery"] for v in D2.values()])), f4(np.mean([v["arms"][nm]["macro_pair_recovery"] for v in D2.values()]))])
    T.append("### K2 means over the states (pooled counts)\n" + tab(["arm", "needed merges remaining", "precision", "recall", "F1", "BCubed F1", "wrong-merge pairs", "clusters", "pooled pair recovery", "macro pair recovery"], rows))
    dsn = sorted(next(iter(D2.values()))["arms"]["NP3"]["per_dataset"].keys()); rows = []
    for d in dsn:
        r = [d]
        for nm in ("NP3", "MC", "TH50", "TH90"):
            r += [f"{np.mean([v['arms'][nm]['per_dataset'][d]['needed'] for v in D2.values()]):.1f}", f4(np.mean([v["arms"][nm]["per_dataset"][d]["precision"] for v in D2.values()])), f4(np.mean([v["arms"][nm]["per_dataset"][d]["f1"] for v in D2.values()]))]
        rows.append(r)
    T.append("### K2 per-dataset means over the states: needed merges remaining / precision / F1\n" + tab(["dataset"] + [f"{nm} {m}" for nm in ("NP3", "MC", "TH50", "TH90") for m in ("needed", "prec", "F1")], rows))
    # cliff check
    grp = collections.defaultdict(lambda: collections.Counter())
    for (s, e), v in D2.items():
        for d, sp in v["species_of_dataset"].items():
            fs = v["fit_species"].get(sp); g_ = "pooled model" if fs is None or fs["model"] != "species" else ("young (<100 minority)" if min(fs["n_same"], fs["n_diff"]) < 100 else "mature (>=100 minority)")
            c3, cm_ = v["arms"]["NP3"]["counts"][d], v["arms"]["MC"]["counts"][d]
            grp[g_]["dataset_states"] += 1; grp[g_]["np3_wrong_pairs"] += c3["pred_pairs"] - c3["tp"]; grp[g_]["mc_wrong_pairs"] += cm_["pred_pairs"] - cm_["tp"]
            grp[g_]["mc_new_joined"] += cm_["pred_pairs"] - c3["pred_pairs"]; grp[g_]["mc_new_wrong"] += (cm_["pred_pairs"] - cm_["tp"]) - (c3["pred_pairs"] - c3["tp"])
            grp[g_]["mc_new_correct"] += cm_["tp"] - c3["tp"]
    R["cliff_check"] = {k: dict(v) for k, v in grp.items()}
    T.append("### Cliff check: false-merge pairs newly created by NP3+MC beyond NP3, by the model type of the species in the end-of-round fit (summed over the 12 states)\n" +
             tab(["group", "dataset-states", "NP3 wrong-merge pairs", "NP3+MC wrong-merge pairs", "pairs newly joined by MC", "of which wrong", "wrong share of new joins", "new correct pairs"],
                 [[k, v["dataset_states"], v["np3_wrong_pairs"], v["mc_wrong_pairs"], v["mc_new_joined"], v["mc_new_wrong"], f4(v["mc_new_wrong"] / v["mc_new_joined"]) if v["mc_new_joined"] else "—", v["mc_new_correct"]] for k, v in sorted(grp.items())]))
    R["dup_removed"] = {f"s{s}_ep{e}": v["dup_removed"] for (s, e), v in D2.items()}
DI = {st: ld("k2img", *st) for st in STATES}; DI = {k: v for k, v in DI.items() if v}
if DI:
    R["K2_IMG"] = k2_rule("IMG", DI, "K2-IMG (image-level multicut vs NP3)")
    R["K2_IMG"]["violations"] = dict(cl=sum(v["arms"]["IMG"]["violations_cl"] for v in DI.values()), ml=sum(v["arms"]["IMG"]["violations_ml"] for v in DI.values()))
g3 = json.load(open(f"{PH}/g3_selftest.json")); R["G3"] = {k: v for k, v in g3.items() if k != "rows"}
R["G3"]["real_state_violations"] = R.get("G3_real")
T.append("### G3 multicut solver (200 random graphs, <= 8 nodes, brute force over all partitions)\n" + tab(["solver", "solved exactly", "share", "mean energy gap", "max energy gap"], [["nifty GAEC+KL (used)", g3["nifty_exact"], g3["nifty_share"], f'{g3["nifty_mean_gap"]:.4f}', f'{g3["nifty_max_gap"]:.3f}'], ["numpy GAEC+multi-way KL (cross-check)", g3["numpy_exact"], g3["numpy_share"], f'{g3["numpy_mean_gap"]:.4f}', f'{g3["numpy_max_gap"]:.3f}']]) + f"\nnifty never below the optimum: {g3['nifty_never_below_opt']}. Real states: K2-MC violations CL {R['G3_real']['mc_violations_cl']}, ML {R['G3_real']['mc_violations_ml']}.\n")
json.dump(R, open(f"{PH}/k_result.json", "w"), indent=1, default=str); open(f"{PH}/report_tables.md", "w").write("\n".join(T))
print(json.dumps({k: ({kk: vv for kk, vv in v.items() if kk not in ("per_state", "checks", "feature_stats")} if isinstance(v, dict) else v) for k, v in R.items() if k not in ("dup_removed",)}, default=str, indent=1)[:4000])
