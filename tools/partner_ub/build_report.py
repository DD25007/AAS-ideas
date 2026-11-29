"""Phase UB: tables for the report from <UB>/ub_result.json (collect.py), <UB>/labelq.json (labelq.py) and <UB>/gates/status/*.json (gate_check.py).
Writes reports/phaseUB_tables.md (long tables) and reports/phaseUB_verdicts.md (one verdict line per reading + the selection + gates, for pasting into reports/phaseUB.md).  CPU only.
usage: build_report.py [--result FILE] [--interim]   (--interim: only the Part 1 / sq224 content, for the INTERIM section)"""
import os, sys, json, glob
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import jobs as J
UB = J.UB; REPO = os.path.dirname(os.path.dirname(HERE)); BASES = list(J.BASES)
NAME = dict(clustercontrast="ClusterContrast", ice="ICE", pplr="PPLR", purification="PurificationReID", rtmem="RTMem", threec="3C", spcl="SpCL USL (ours)")
f = lambda x, n=2: "-" if x is None else f"{x:.{n}f}"


def table(head, rows):
    return "| " + " | ".join(head) + " |\n|" + "|".join("---" for _ in head) + "|\n" + "\n".join("| " + " | ".join(str(c) for c in r) + " |" for r in rows) + "\n"


def main():
    rf = sys.argv[sys.argv.index("--result") + 1] if "--result" in sys.argv else f"{UB}/ub_result.json"; interim = "--interim" in sys.argv
    R = json.load(open(rf)); runs = R["runs"]; T = []; V = []
    lq = json.load(open(f"{UB}/labelq.json")) if os.path.exists(f"{UB}/labelq.json") else {}
    # ---- Part 1
    rows = []
    for k, v in R["part1"].items():
        b, rc = k.split("/"); rows.append([NAME[b], rc, v["n"], f(v["mean"]), f(v["sd"]), f(v["micro_mean"]), f(v["table1"]) if rc == "256x128" else "-", f(v["vs_table1"]) if v["vs_table1"] is not None else "-",
                                           "FLAG (> 5 pp)" if v["flag_5pp"] else "", f(v["compute_hours_mean"], 1), v["vram_peak_mib"]])
    T.append("## Part 1: every base alone (hook off), mean and sd over seeds 0-3\n\nmacro / micro mAP x100, final epoch, all closed queries. Table 1 = AAS (AAAI-26) Table 1 mean over the 13 datasets (input size not stated there).\n\n" +
             table(["base", "recipe", "n", "macro", "sd", "micro", "AAS Table 1", "diff", "flag", "compute h / run", "VRAM peak MiB"], rows))
    rows = [[NAME[b], f(t["diff"]), f"{t['p']:.4f}", f(t["hedges_g"]), f(t["mean_a"]), f(t["sd_a"]), f(t["mean_b"]), f(t["sd_b"]), t["verdict"]] for b, t in R["BASE-VS-SPCL"].items()]
    T.append("## BASE-VS-SPCL (sq224): B-USL - SpCL-USL-SQ\n\n" + table(["base", "diff", "p", "Hedges g", "B mean", "B sd", "SpCL mean", "SpCL sd", "verdict"], rows))
    ps = R["part1"]; rows = []
    for k, v in ps.items():
        rows.append([k, ", ".join(f"s{s}: {x:.2f}" for s, x in sorted(v["per_seed"].items(), key=lambda z: int(z[0])))])
    T.append("## Part 1 per seed\n\n" + table(["base/recipe", "macro by seed"], rows))
    # per dataset
    PD = R["per_dataset_mean"]; ds = sorted(next(iter(PD.values())))
    keys = [k for k in PD if k.startswith("part1/") or k.startswith("phaseR/") or (not interim and k.startswith("part2/"))]
    T.append("## Per-dataset mAP (mean of the finished seeds)\n\n" + table(["arm"] + [d[:14] for d in ds], [[k] + [f(PD[k][d], 1) for d in ds] for k in keys]))
    tv = R["turtles_vs_other9"]; T.append("## Turtles (4 datasets) vs the other nine\n\n" + table(["arm", "turtles", "other nine"], [[k, f(tv[k]["turtles"]), f(tv[k]["other9"])] for k in keys if k in tv]))
    # runtime
    rows = []
    for k, d in runs.items():
        if not k.startswith("part1/") and interim: continue
        for s, r in sorted(d.items(), key=lambda z: int(z[0])):
            rows.append([k, f"s{s}", f(r["macro"]), f(r["micro"]), r.get("pairs") or "-", r.get("merge_questions") or "-", r.get("cut") or "-", r["attempts"], r.get("resumed", 0), r.get("moves", 0), f(r["compute_hours"], 1), f(r.get("wall_hours"), 1), ",".join(r.get("cards", [])), r.get("vram_peak_mib", "-")])
    T.append("## Every finished run\n\n" + table(["run", "seed", "macro", "micro", "pairs", "merge questions", "cut", "attempts", "resumed", "card moves", "compute h", "wall h", "cards", "VRAM MiB"], rows))
    # K per epoch for 3C
    for k, d in runs.items():
        for s, r in sorted(d.items(), key=lambda z: int(z[0])):
            if "K_per_epoch" in r and s in (0, "0"): T.append(f"## 3C K per epoch ({k} s{s})\n\n" + ", ".join(f"e{e}: {v['K']} ({v['rule']})" for e, v in sorted(r["K_per_epoch"].items(), key=lambda z: int(z[0]))) + "\n")
    if "oracleK" in R: V.append(f"3C oracle-K arm (descriptive, outside every reading): oracle {R['oracleK']['oracle']} vs label-free {R['oracleK']['labelfree']}, diff {R['oracleK']['diff']:+.2f}")
    # label quality
    if lq:
        rows = []
        for k, v in sorted(lq.items()):
            E = v["n_epochs"]; ep = [e for e in (0, 10, 20, 30, 40, E - 1) if str(e) in v["epochs"]]
            rows.append([k, "PASS" if v["gate_pass"] else "FAIL"] + [f"{v['epochs'][str(e)]['macro_T']:.3f} / {v['epochs'][str(e)]['macro_P']:.3f}" for e in ep])
        T.append("## Label quality (macro T / macro P, scope pool without the 596 byte-identical images) at epochs 0, 10, 20, 30, 40 and the last; gate = label counts equal the log\n\n" + table(["run", "count gate", "e0", "e10", "e20", "e30", "e40", "last"], [r + [""] * (8 - len(r)) for r in rows]))
    # ---- selection / readings
    sel = R.get("selection")
    if sel: V.append(f"SELECTION (top two by mean sq224 macro): {sel['selected']}; means: " + ", ".join(f"{b} {f(v['mean_macro'])}" for b, v in sel["per_base"].items()))
    for b, t in R["BASE-VS-SPCL"].items(): V.append(f"BASE-VS-SPCL {NAME[b]}: {t['verdict']} (diff {t['diff']:+.2f}, p {t['p']:.4f}, g {t['hedges_g']:.2f})")
    if not interim:
        if "AAS-HELPS-SPCL" in R["readings"]: t = R["readings"]["AAS-HELPS-SPCL"]; V.append(f"AAS-HELPS-SPCL (reference): {t['verdict']} (C0-SQ - SpCL-USL-SQ {t['diff']:+.2f}, p {t['p']:.4f})")
        if "NODQ30-ON-SPCL" in R["readings"]: t = R["readings"]["NODQ30-ON-SPCL"]; V.append(f"NODQ30-ON-SPCL (reference): {t['verdict']} (NOD-Q30-SQ - C0-SQ {t['diff']:+.2f}, p {t['p']:.4f}, g {t['hedges_g']:.2f})")
        rows = []
        for b, x in R["readings"].items():
            if not isinstance(x, dict) or b in ("AAS-HELPS-SPCL", "NODQ30-ON-SPCL"): continue
            for nm in ("AAS-HELPS-B", "BASE-UNDER-AL", "BASE-UNDER-NODQ30", "NODQ30-ON-B"):
                if nm in x: t = x[nm]; V.append(f"{nm} {NAME[b]}: {t['verdict']} (diff {t['diff']:+.2f}, p {t['p']:.4f}, g {t['hedges_g']:.2f})"); rows.append([NAME[b], nm, f(t["diff"]), f"{t['p']:.4f}", f(t["hedges_g"]), f(t["mean_a"]), f(t["mean_b"]), t["verdict"]])
            if "gap_closed" in x: V.append(f"gap closed {NAME[b]}: " + ", ".join(f"{k} {v:.2f}" for k, v in x["gap_closed"].items()) + (f"; SpCL: " + ", ".join(f"{k} {v:.2f}" for k, v in x["gap_closed_spcl"].items()) if "gap_closed_spcl" in x else ""))
            if "pairs_asked_AAS" in x: V.append(f"pairs asked by AAS {NAME[b]}: {x['pairs_asked_AAS']['base']:.0f} vs {x['pairs_asked_AAS']['spcl_C0SQ']:.0f} on SpCL (C0-SQ)")
        # owner addendum 1: AAS and the ceiling on every runnable base
        rows = []; row_s = R["readings"].get("AAS-HELPS-SPCL")
        for b, x in R["readings"].items():
            if not isinstance(x, dict) or b in ("AAS-HELPS-SPCL", "NODQ30-ON-SPCL"): continue
            a, u = x.get("AAS-HELPS-B"), x.get("BASE-UNDER-AL"); gc, ce = x.get("aas_gap_closed"), x.get("ceiling")
            rows.append([NAME[b], f(a["mean_b"]) if a else "-", f(a["mean_a"]) if a else "-", f(a["diff"]) if a else "-", f"{a['p']:.4f}" if a else "-", a["verdict"] if a else "-", u["verdict"] if u else "-", f(u["diff"]) if u else "-",
                         f(gc["ratio_of_means"], 3) if gc and gc["ratio_of_means"] is not None else "-", f(gc["mean_over_seeds"], 3) if gc and gc["mean_over_seeds"] is not None else "-", f(ce["sky_mean"]) if ce else "-", f(ce["sky_sd"]) if ce else "-", f(ce["room"]) if ce else "-"])
            if gc and gc["ratio_of_means"] is not None: V.append(f"AAS-GAP-CLOSED {NAME[b]}: {gc['ratio_of_means']:.3f} (ratio of means; mean over seeds {f(gc['mean_over_seeds'], 3)}); CEILING {NAME[b]}: SKY {f(ce['sky_mean'])} sd {f(ce['sky_sd'])}, room {f(ce['room'])} (SKY-SQ {f(ce['sky_sq'])})")
        if row_s:
            gs = (R["BASE-VS-SPCL"], None); g_sp = R["readings"].get("AAS-HELPS-SPCL"); sp_gc = next((x.get("gap_closed_spcl") for x in R["readings"].values() if isinstance(x, dict) and x.get("gap_closed_spcl")), None)
            rows.append(["SpCL (C0-SQ, Phase R)", f(row_s["mean_b"]), f(row_s["mean_a"]), f(row_s["diff"]), f"{row_s['p']:.4f}", row_s["verdict"], "-", "-", f(sp_gc["AAS"], 3) if sp_gc else "-", "-", "-", "-", "-"])
        if rows: T.append("## Addendum 1: AAS and the full-label ceiling on every runnable base (tests are per base, not corrected for multiple comparisons)\n\n" + table(["base", "B-USL", "B-AAS", "gain", "p", "AAS-HELPS-B", "BASE-UNDER-AL", "B-AAS - C0-SQ", "gap closed (ratio of means)", "gap closed (mean over seeds)", "B-SKY", "SKY sd", "room (SKY - USL)"], rows))
        ab = R.get("across_bases")
        if ab and ab.get("points"):
            T.append("## Across bases (descriptive, Spearman rho only, no test)\n\n" + table(["base", "USL mean", "AAS gain", "room (SKY - USL)"], [[NAME[k], f(p["usl"]), f(p["gain"]), f(p["room"])] for k, p in ab["points"].items()]) +
                     f"\nn = {ab['n']} points; rho(gain, USL) = {f(ab.get('rho_gain_vs_usl'), 3)}; rho(gain, room) = {f(ab.get('rho_gain_vs_room'), 3)}; needed merges (Phase UB-D): not available here.\n")
            V.append(f"ACROSS BASES (n = {ab['n']}, descriptive): rho(AAS gain, USL) = {f(ab.get('rho_gain_vs_usl'), 3)}; rho(AAS gain, room) = {f(ab.get('rho_gain_vs_room'), 3)}")
        if R.get("selection") and R["selection"].get("skipped"): V.append("SKIPPED bases (addendum 1 skip rule): " + "; ".join(f"{NAME[b]}: {w}" for b, w in R["selection"]["skipped"].items()))
        T.append("## Part 2 tests\n\n" + table(["base", "reading", "diff", "p", "Hedges g", "mean A", "mean B", "verdict"], rows))
        rows = []
        for k, d in runs.items():
            if k.startswith("part2/") and k.endswith("/nodq30"):
                for r_ in range(4):
                    q = [d[s]["rounds"][r_]["asked"] for s in d if len(d[s]["rounds"]) == 4]; sm = [d[s]["rounds"][r_]["same"] for s in d if len(d[s]["rounds"]) == 4]
                    if q: rows.append([k, r_ + 1, sum(q), sum(sm), f(sum(sm) / sum(q), 3)])
        if rows: T.append("## Questions per round (NOD-Q30 arms, pooled over seeds)\n\n" + table(["arm", "round", "questions", "same", "same rate"], rows))
    # ---- DINOv2 guard (addendum 2)
    rows = []
    for k, d in sorted(runs.items()):
        gs = [d[s].get("guard", {}) for s in sorted(d, key=int)]
        rows.append([k, len(gs), sum(1 for g in gs if g.get("dino_access_zero")), sum(1 for g in gs if g.get("status") == "pre-guard, code-path verified"), sorted({v for g in gs for v in g.get("final_values", [])})])
    T.append("## DINOv2 guard (addendum 2): runs with `DINO_ACCESS=0` logged at the end (and at every question round) / runs that started before the guard existed\n\n" + table(["arm", "runs", "DINO_ACCESS=0 logged", "pre-guard, code-path verified", "final values seen"], rows))
    # ---- gates
    G = []
    for fn in sorted(glob.glob(f"{UB}/gates/status/*.json")):
        d = json.load(open(fn)); G.append([os.path.basename(fn)[:-5], d.get("ok"), json.dumps({k: v for k, v in d.items() if k not in ("gate", "ok", "labelfree_branch_names", "K_per_epoch", "reference", "recipes")})[:200]])
    T.append("## Gate status files\n\n" + table(["file", "ok", "details"], G))
    open(f"{REPO}/reports/phaseUB_tables.md", "w").write("# Phase UB tables (generated by tools/partner_ub/build_report.py from ub_result.json)\n\n" + "\n".join(T))
    open(f"{REPO}/reports/phaseUB_verdicts.md", "w").write("\n".join("- " + v for v in V) + "\n"); print("\n".join(V)); print("tables ->", f"{REPO}/reports/phaseUB_tables.md")


main()
