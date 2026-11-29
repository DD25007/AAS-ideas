"""Phase W collect: the pre-registered rules (reports/phaseW_prereg.md section 3) applied mechanically to the arms E, Q15, Q30 (4 seeds each) against C0 and the frozen M_FU of E1.
usage: collect.py [--arms E Q15 Q30] [--out /bhallukah/dd25007/phaseW/w_result.json]   (an arm with an unfinished seed is skipped with a note; the verdicts then say which arms were available)
Macro = mean of the 13 per-dataset mAPs of the final test table of the run's last attempt log (checkpoint_50 must exist, final micro asserted equal to the epoch-49 micro).  Tests: exact two-sided
permutation over the 70 splits of 4+4, Hedges g, paired per-seed difference.  Pairs used = consumed_total of the last cycle record (merge questions included) against N_s (the C0 total)."""
import argparse, glob, importlib.util, json, os, re
import numpy as np


def _load(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
E2 = _load("eval_d2", "/storage/dd25007/AAS-ideas/tools/partner_d2/evaluate.py")
CAP = E2.C0_TOTAL; SEEDS = range(4); PW = "/bhallukah/dd25007/phaseW"; E1 = "/bhallukah/dd25007/phaseE1/runs/M_FU"
PLAN = json.load(open(f"{PW}/plan.json")); ORDER = ["E", "Q15", "Q30"]; MDE = 0.80


def rounds_from_logs(d):
    """per merge round (epoch): asked / same / q_max / stop_reason / units before-after, from the '[merge-queries]' lines (the last occurrence of an epoch over all attempts); cut amounts"""
    by, cut = {}, None
    for f in sorted(glob.glob(f"{d}/attempt_*.log"), key=lambda f: int(re.findall(r"attempt_(\d+)", f)[0])):
        for l in open(f, errors="replace"):
            if "[merge-queries] " in l:
                m = json.loads(l.split("[merge-queries] ", 1)[1]); by[m["epoch"]] = dict(epoch=m["epoch"], asked=m["asked"], same=m["same"], different=m["different"], q_max=m.get("q_max"), stop=m.get("stop_reason"),
                                                                                         units_before=m.get("units_before"), units_after=m.get("units_after"))
            elif "[consam-cycle0-cut] " in l and cut is None:
                cut = json.loads(l.split("[consam-cycle0-cut] ", 1)[1])
    return [by[e] for e in sorted(by)], cut


def load_arm(arm):
    mo, tot, chk, rnd = {}, {}, {}, {}
    for s in SEEDS:
        d = f"{PW}/runs/{arm}/s{s}"
        if not (os.path.exists(f"{d}/run.done") and open(f"{d}/run.done").read().strip() == "FINISHED"): return None, f"{arm} s{s}: not finished"
        files = sorted(glob.glob(f"{d}/attempt_*.log"), key=lambda f: int(re.findall(r"attempt_(\d+)", f)[0])); b = E2.blocks(files[-1]); t = E2.final_table(d)
        assert t is not None and os.path.exists(f"{d}/logs/checkpoint_50.pth.tar")
        assert len(b) >= 2 and abs(t["micro"] - b[-1][0][1]) < 1e-12, f"{arm} s{s}: final-table micro != last block"
        r = E2.records_from_logs(d); mo[s] = t; tot[s] = r["cycles"][-1]["consumed_total"]; rr, cut = rounds_from_logs(d)
        pl = PLAN[f"{arm}_s{s}"]
        rnd[s] = dict(rounds=rr, planned=pl["q_rounds"], planned_epochs=pl["merge_epochs"], cut=cut, Q=pl["Q"], N=pl["N"], cycles=[(c["epoch"], c["consumed_total"]) for c in r["cycles"]])
        chk[s] = dict(attempts=len(files), tracebacks=sum(open(f, errors="replace").read().count("Traceback") for f in files), micro_final=t["micro"],
                      max_consumed_over_cap=max((c["consumed_total"] - CAP[s] for c in r["cycles"]), default=None),
                      rounds_as_planned=[x["epoch"] for x in rr] == pl["merge_epochs"] and all(x["asked"] <= q for x, q in zip(rr, pl["q_rounds"])))
    return (mo, tot, chk, rnd), None


def verdict(d, p):
    """ADOPT-eligible / WORSE / NO CHANGE per arm (the adoption choice among arms is made below)"""
    return d, p


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--arms", nargs="*", default=ORDER); ap.add_argument("--out", default=PW + "/w_result.json"); a = ap.parse_args()
    C0 = json.load(open(E2.C0_TABLE)); T = {"C0": {s: {"micro": C0[f"C0_s{s}"]["micro"], "mAP": C0[f"C0_s{s}"]["mAP"]} for s in SEEDS}}
    T["M_FU"] = {s: E2.final_table(f"{E1}/s{s}") for s in SEEDS}; P = {"C0": dict(CAP), "M_FU": {s: E2.records_from_logs(f"{E1}/s{s}")["cycles"][-1]["consumed_total"] for s in SEEDS}}
    res = dict(arms={}, notes=[], prereg_sha256=open("/storage/dd25007/AAS-ideas-w/reports/phaseW_prereg.sha256.txt").read().split()[0])
    ds = sorted(T["C0"][0]["mAP"]); macro = lambda t: float(np.mean([t["mAP"][k] for k in ds]))
    Mm = {n: [macro(T[n][s]) * 100 for s in SEEDS] for n in T}
    for arm in a.arms:
        got, why = load_arm(arm)
        if got is None: res["notes"].append(why); print("skip:", why); continue
        mo, tot, chk, rnd = got; T[arm] = mo; P[arm] = tot; Mm[arm] = [macro(mo[s]) * 100 for s in SEEDS]
        d, p, g, paired = {}, {}, {}, {}
        for ref in ("C0", "M_FU"):
            d[ref] = float(np.mean(Mm[arm]) - np.mean(Mm[ref])); p[ref], _ = E2.perm_p(Mm[arm], Mm[ref]); g[ref] = float(E2.hedges_g(Mm[arm], Mm[ref])); paired[ref] = [round(Mm[arm][s] - Mm[ref][s], 3) for s in SEEDS]
        pairs_ok = all(tot[s] <= CAP[s] for s in SEEDS); pmin = 2 / 70 + 1e-9
        adopt_ok = bool(d["M_FU"] >= MDE and p["M_FU"] <= pmin and all(Mm[arm][i] > max(Mm["M_FU"]) for i in SEEDS) and pairs_ok)
        v = "ADOPT-ELIGIBLE" if adopt_ok else ("WORSE" if (d["M_FU"] <= -0.5 and p["M_FU"] < 0.05) else "NO CHANGE (cannot exclude effects up to 0.80 pp)")
        perds = {k: {ref: float((np.mean([mo[s]["mAP"][k] for s in SEEDS]) - np.mean([T[ref][s]["mAP"][k] for s in SEEDS])) * 100) for ref in ("C0", "M_FU")} for k in ds}
        res["arms"][arm] = dict(macro_per_seed=Mm[arm], macro_mean=float(np.mean(Mm[arm])), diff_pp=d, p=p, hedges_g=g, paired_per_seed_diff_pp=paired, pairs_used=tot, pairs_cap=dict(CAP), pairs_ok=pairs_ok,
                                pairs_headroom=[CAP[s] - tot[s] for s in SEEDS], verdict_vs_M_FU=v, all_seeds_above_all_M_FU=all(Mm[arm][i] > max(Mm["M_FU"]) for i in SEEDS),
                                rounds={s: rnd[s] for s in SEEDS}, per_dataset_mAP_pct={k: [mo[s]["mAP"][k] * 100 for s in SEEDS] for k in ds}, per_dataset_diff_pp=perds, checks=chk)
        print(f"{arm}: macro per seed {[round(x, 3) for x in Mm[arm]]} mean {np.mean(Mm[arm]):.3f}; vs C0 {d['C0']:+.3f} (p {p['C0']:.4f}, g {g['C0']:.2f}); vs M_FU {d['M_FU']:+.3f} (p {p['M_FU']:.4f}, g {g['M_FU']:.2f}); pairs {tot} (cap ok {pairs_ok}) -> {v}")
    elig = [x for x in a.arms if x in res["arms"] and res["arms"][x]["verdict_vs_M_FU"] == "ADOPT-ELIGIBLE"]
    if elig:
        best = max(res["arms"][x]["diff_pp"]["M_FU"] for x in elig); close = [x for x in ORDER if x in elig and res["arms"][x]["diff_pp"]["M_FU"] >= best - 0.2]
        res["decision"] = dict(adopt=close[0], eligible=elig, rule="largest mean diff; arms within 0.2 pp of it: first of E, Q15, Q30")
    else:
        res["decision"] = dict(adopt=None, eligible=[], rule="no arm qualifies" if all(x in res["arms"] for x in ORDER) else f"no available arm qualifies (missing: {[x for x in ORDER if x not in res['arms']]})")
    # budget curve: macro vs Q (per seed Q/N); M_FU = E1 at Q = 5,000
    curve = {"M_FU (E1)": dict(Q=[5000] * 4, Q_over_N=[5000 / CAP[s] for s in SEEDS], macro_per_seed=Mm["M_FU"], macro_mean=float(np.mean(Mm["M_FU"])), pairs_used=[P["M_FU"][s] for s in SEEDS])}
    for arm in ("Q15", "Q30", "E"):
        if arm in res["arms"]: curve[arm] = dict(Q=[PLAN[f"{arm}_s{s}"]["Q"] for s in SEEDS], Q_over_N=[PLAN[f"{arm}_s{s}"]["Q_over_N"] for s in SEEDS], macro_per_seed=Mm[arm], macro_mean=res["arms"][arm]["macro_mean"], pairs_used=[P[arm][s] for s in SEEDS])
    res["budget_curve"] = curve; res["macro_references"] = {n: Mm[n] for n in ("C0", "M_FU")}
    print("decision:", res["decision"]); print("budget curve (Q/N mean, macro mean):", {k: (round(100 * float(np.mean(v["Q_over_N"])), 2), round(v["macro_mean"], 3)) for k, v in curve.items()})
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    base = json.load(open(a.out)) if os.path.exists(a.out) else {}                   # w_result.json also holds the launch numbers (plan, gates, Part 2): merged, not overwritten
    base.update(res); json.dump(base, open(a.out, "w"), indent=1, default=float); print("->", a.out)


if __name__ == "__main__":
    main()
