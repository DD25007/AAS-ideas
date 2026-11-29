"""Phase V2a collect: the pre-registered verdicts for M_S, M_B (DINOv2-S / -B as the second view) and M_LF (LF0 end-to-end), applied mechanically (reports/phaseV2_prereg.md §1, §2 items 9-10).
usage: collect.py [--arms M_S M_B M_LF] [--out /bhallukah/dd25007/phaseV2/out/collect.json]   (arms with unfinished seeds are skipped with a note)
Macro = mean of the 13 per-dataset mAPs of the final test table (phaseD2 evaluate.final_table of the run's last attempt log); micro of the final table is asserted equal to the epoch-49 micro; checkpoint_50 must exist.
Comparators: M_FU = the E1 final tables; C0 = the C0 table of phaseD2.  Tests: exact two-sided permutation over the 70 splits of 4+4, Hedges g, paired per-seed difference."""
import argparse, glob, importlib.util, json, os, re, sys
import numpy as np


def _load(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
E2 = _load("eval_d2", "/storage/dd25007/AAS-ideas/tools/partner_d2/evaluate.py")
CAP = E2.C0_TOTAL; SEEDS = range(4); PV2 = "/bhallukah/dd25007/phaseV2"; E1 = "/bhallukah/dd25007/phaseE1/runs/M_FU"
RUN = {"M_S": PV2 + "/runs/M_S", "M_B": PV2 + "/runs/M_B", "M_LF": PV2 + "/runs/M_LF"}


def load_arm(arm):
    mo, tot, chk = {}, {}, {}
    for s in SEEDS:
        d = f"{RUN[arm]}/s{s}"
        if not (os.path.exists(f"{d}/run.done") and open(f"{d}/run.done").read().strip() == "FINISHED"): return None, f"{arm} s{s}: not finished"
        files = sorted(glob.glob(f"{d}/attempt_*.log"), key=lambda f: int(re.findall(r"attempt_(\d+)", f)[0])); b = E2.blocks(files[-1]); t = E2.final_table(d)
        assert t is not None and os.path.exists(f"{d}/logs/checkpoint_50.pth.tar")
        assert len(b) >= 2 and abs(t["micro"] - b[-1][0][1]) < 1e-12, f"{arm} s{s}: final-table micro != last block"
        r = E2.records_from_logs(d)
        # B seed 0 continues the V1 G-on segment: its cycles 1 and 2 are in that segment's attempt log and in E1's
        if arm == "M_LF" and s == 0: r = E2.records_from_logs(f"{PV2}/../phaseV/gates/g_on_s0_ep20") if not r["cycles"] else r
        mo[s] = t; tot[s] = r["cycles"][-1]["consumed_total"] if r["cycles"] else None
        chk[s] = dict(attempts=len(files), tracebacks=sum(open(f, errors="replace").read().count("Traceback") for f in files), micro_final=t["micro"],
                      max_consumed_over_cap=max((c["consumed_total"] - CAP[s] for c in r["cycles"]), default=None), cycles_logged=len(r["cycles"]))
    return (mo, tot, chk), None


def verdicts(arm, d, p, pairs_ok):
    out = {}
    out["vs_C0"] = "BEATS AAS" if (d["C0"] >= 2.5 and p["C0"] <= 2 / 70 + 1e-9) else "does not beat AAS (needs mean diff >= +2.5 pp and p = 0.0286)"
    if arm == "M_LF":
        x = d["M_FU"]; out["vs_M_FU"] = ("FALSE KILL (LF0 reported as an optional add-on; re-examine the offline bars of the other killed ideas)" if (x >= 0.5 and p["M_FU"] < 0.05)
                                         else ("NO FALSE KILL DETECTED -- underpowered: cannot exclude effects up to 0.80 pp" if x < 0.5 else "INCONCLUSIVE"))
    else:
        x = d["M_FU"]; out["vs_M_FU"] = ("SAME (underpowered: MDE 0.80 pp)" if abs(x) < 0.5 else ("WORSE" if (x <= -0.5 and p["M_FU"] < 0.05) else "INCONCLUSIVE"))
    out["pairs_condition"] = "pairs used <= C0 cap for every seed" if pairs_ok else "PAIRS CONDITION VIOLATED (a seed used more pairs than its C0 seed)"
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--arms", nargs="*", default=["M_S", "M_B", "M_LF"]); ap.add_argument("--out", default=PV2 + "/out/collect.json"); a = ap.parse_args()
    C0 = json.load(open(E2.C0_TABLE)); T = {"C0": {s: {"micro": C0[f"C0_s{s}"]["micro"], "mAP": C0[f"C0_s{s}"]["mAP"]} for s in SEEDS}}
    T["M_FU"] = {s: E2.final_table(f"{E1}/s{s}") for s in SEEDS}; P = {"C0": dict(CAP), "M_FU": {}}
    for s in SEEDS: P["M_FU"][s] = E2.records_from_logs(f"{E1}/s{s}")["cycles"][-1]["consumed_total"]
    res = dict(arms={}, notes=[]); ds = sorted(T["C0"][0]["mAP"]); macro = lambda t: float(np.mean([t["mAP"][k] for k in ds]))
    Mm = {n: [macro(T[n][s]) * 100 for s in SEEDS] for n in T}
    for arm in a.arms:
        got, why = load_arm(arm)
        if got is None: res["notes"].append(why); print("skip:", why); continue
        mo, tot, chk = got; T[arm] = mo; P[arm] = tot; Mm[arm] = [macro(mo[s]) * 100 for s in SEEDS]
        d, p, g, paired = {}, {}, {}, {}
        for ref in ("C0", "M_FU"):
            d[ref] = float(np.mean(Mm[arm]) - np.mean(Mm[ref])); p[ref], _ = E2.perm_p(Mm[arm], Mm[ref]); g[ref] = float(E2.hedges_g(Mm[arm], Mm[ref])); paired[ref] = [round(Mm[arm][s] - Mm[ref][s], 3) for s in SEEDS]
        pairs_ok = all(tot[s] is not None and tot[s] <= CAP[s] for s in SEEDS)
        perds = {k: {ref: float((np.mean([mo[s]["mAP"][k] for s in SEEDS]) - np.mean([T[ref][s]["mAP"][k] for s in SEEDS])) * 100) for ref in ("C0", "M_FU")} for k in ds}
        res["arms"][arm] = dict(macro_per_seed=Mm[arm], macro_mean=float(np.mean(Mm[arm])), diff_pp=d, p=p, hedges_g=g, paired_per_seed_diff_pp=paired, pairs=tot, pairs_cap=CAP, pairs_ok=pairs_ok,
                                verdicts=verdicts(arm, d, p, pairs_ok), per_dataset_diff_pp=perds, checks=chk)
        print(f"{arm}: macro per seed {[round(x, 3) for x in Mm[arm]]} mean {np.mean(Mm[arm]):.3f}; vs C0 {d['C0']:+.3f} (p {p['C0']:.4f}, g {g['C0']:.2f}); vs M_FU {d['M_FU']:+.3f} (p {p['M_FU']:.4f}, g {g['M_FU']:.2f}); pairs {tot} ok={pairs_ok}")
        print("  ", res["arms"][arm]["verdicts"])
    res["macro_references"] = {n: Mm[n] for n in ("C0", "M_FU")}
    os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(res, open(a.out, "w"), indent=1, default=float); print("->", a.out)


if __name__ == "__main__":
    main()
