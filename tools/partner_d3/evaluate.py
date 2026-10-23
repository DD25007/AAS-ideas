"""Phase D3 evaluation: M_B (centroid20) and M_DINO (dino20) vs C0 and vs each other, the pre-registered rules applied mechanically.
usage: evaluate.py [--runs-root /bhallukah/dd25007/phaseD3/runs] [--out /bhallukah/dd25007/phaseD3/out/evaluate.json] [--selftest]
C0 and M_orc per-seed values: /bhallukah/dd25007/phaseD2/out/evaluate.json (tools/partner_d2/evaluate.py, unchanged).  Arm finals / records are parsed with the same functions
(final table = the last 14-row 'combined' table in a run's logs; per-cycle records from the [record] log lines, which survive a resume).

RULES (pre-registered, verbatim in reports/phaseD3_1_gate.md).  Macro mAP over 13 datasets, seeds 0-3; exact two-sided permutation test, 70 splits; pairs condition = every
seed's total pairs <= its C0 seed's total.
 Arm vs C0 (M_B and M_DINO separately): WINS if the difference >= +1.0 pp, p < 0.05 and the pairs condition holds; FAILS if the difference < +0.5 pp; otherwise inconclusive.
 Captured share of the bound: (arm - C0) / (M_orc - C0), M_orc = 59.69 and C0 = 56.19.  Descriptive.
 M_DINO vs M_B: DINO adds if the difference >= +1.0 pp and p < 0.05; no added value if the difference < +0.5 pp; otherwise inconclusive."""
import argparse, importlib.util, json, os, sys
import numpy as np
_sp = importlib.util.spec_from_file_location("eval_d2", "/storage/dd25007/AAS-ideas/tools/partner_d2/evaluate.py"); E2 = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(E2)

TURTLES = E2.TURTLES; C0_TOTAL = E2.C0_TOTAL
ARMS = {"M_B": "centroid20", "M_DINO": "dino20"}


def load_arm(root, arm):
    mo, tot, rec = {}, {}, {}
    for s in range(4):
        d = f"{root}/{arm}/s{s}"
        if not os.path.exists(f"{d}/run.done") or open(f"{d}/run.done").read().strip() != "RUN_DONE":
            sys.exit(f"{arm} seed {s}: run not finished (no RUN_DONE in {d})")
        t = E2.final_table(d)
        if t is None: sys.exit(f"{arm} seed {s}: no final per-dataset table")
        mo[s] = t
        r = E2.records_from_logs(d); rec[s] = r
        tot[s] = r["cycles"][-1]["consumed_total"]
        assert r["cycles"][-1]["ml_total"] + r["cycles"][-1]["cl_total"] == tot[s], f"{arm} seed {s}: ml+cl != consumed_total"
    return mo, tot, rec


def arm_vs_c0(Ma, Cm, pairs_ok):
    diff = (np.mean(Ma) - np.mean(Cm)) * 100; p, n = E2.perm_p(Ma, Cm)
    v = "WINS" if (diff >= 1.0 and p < 0.05 and pairs_ok) else ("FAILS" if diff < 0.5 else "INCONCLUSIVE")
    return dict(diff_pp=diff, p=p, splits=n, hedges_g=E2.hedges_g(Ma, Cm), pairs_ok=pairs_ok, verdict=v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", default="/bhallukah/dd25007/phaseD3/runs"); ap.add_argument("--out", default="/bhallukah/dd25007/phaseD3/out/evaluate.json")
    ap.add_argument("--selftest", action="store_true", help="M_B = M_DINO = M_orc (code check only; writes nothing)")
    a = ap.parse_args()
    C0 = json.load(open(E2.C0_TABLE)); c0 = {s: {"micro": C0[f"C0_s{s}"]["micro"], "mAP": C0[f"C0_s{s}"]["mAP"]} for s in range(4)}
    D2 = json.load(open("/bhallukah/dd25007/phaseD2/out/evaluate.json")); ds = sorted(c0[0]["mAP"])
    orc = {s: {"micro": D2["micro_M_orc"][s], "mAP": {k: D2["per_dataset"][k]["M_orc"][s] for k in ds}} for s in range(4)}
    arms, tot, rec = {}, {}, {}
    if a.selftest:
        print("SELFTEST: M_B = M_DINO = M_orc; not a result")
        for arm in ARMS: arms[arm] = orc; tot[arm] = {s: D2["pairs_M_orc"][str(s)] for s in range(4)}; rec[arm] = {}
    else:
        for arm in ARMS: arms[arm], tot[arm], rec[arm] = load_arm(a.runs_root, arm)
    macro = lambda t: float(np.mean([t["mAP"][k] for k in ds]))
    seeds = range(4)
    Cm = [macro(c0[s]) for s in seeds]; Om = [macro(orc[s]) for s in seeds]
    Mm = {arm: [macro(arms[arm][s]) for s in seeds] for arm in ARMS}
    Mu = {arm: [arms[arm][s]["micro"] for s in seeds] for arm in ARMS}; Cu = [c0[s]["micro"] for s in seeds]; Ou = [orc[s]["micro"] for s in seeds]
    res = {"macro_C0": Cm, "macro_M_orc": Om, "micro_C0": Cu, "micro_M_orc": Ou, "macro": Mm, "micro": Mu, "pairs": {k: [v[s] for s in seeds] for k, v in tot.items()}, "pairs_C0": [C0_TOTAL[s] for s in seeds]}
    print(f"C0      macro {E2.ms(Cm)}  micro {E2.ms(Cu)}\nM_orc   macro {E2.ms(Om)}  micro {E2.ms(Ou)}   (D2, for reference)")
    for arm in ARMS:
        pairs_ok = all(tot[arm][s] <= C0_TOTAL[s] for s in seeds)
        r = arm_vs_c0(Mm[arm], Cm, pairs_ok)
        pm, _ = E2.perm_p(Mu[arm], Cu)
        r["micro_diff_pp"] = (np.mean(Mu[arm]) - np.mean(Cu)) * 100; r["micro_p"] = pm
        r["captured_share_prereg_constants"] = (np.mean(Mm[arm]) * 100 - 56.19) / (59.69 - 56.19)
        r["captured_share_exact"] = (np.mean(Mm[arm]) - np.mean(Cm)) / (np.mean(Om) - np.mean(Cm))
        res[arm] = r
        print(f"\n{arm}: macro {E2.ms(Mm[arm])}  micro {E2.ms(Mu[arm])}\n  vs C0: diff {r['diff_pp']:+.2f} pp, exact two-sided permutation p = {r['p']:.4f} ({r['splits']} splits), Hedges g = {r['hedges_g']:.2f}; "
              f"micro diff {r['micro_diff_pp']:+.2f} pp (p = {pm:.4f})\n  per-seed macro {[round(100 * x, 2) for x in Mm[arm]]}  (C0 {[round(100 * x, 2) for x in Cm]})\n"
              f"  total pairs {[tot[arm][s] for s in seeds]} vs C0 {[C0_TOTAL[s] for s in seeds]}: every seed <= C0: {pairs_ok}\n"
              f"  captured share of the bound: {100 * r['captured_share_prereg_constants']:.1f}% (with 59.69 / 56.19), {100 * r['captured_share_exact']:.1f}% (exact means)\n  VERDICT vs C0: {r['verdict']}")
    dd = (np.mean(Mm["M_DINO"]) - np.mean(Mm["M_B"])) * 100; p, n = E2.perm_p(Mm["M_DINO"], Mm["M_B"])
    v = "DINO ADDS" if (dd >= 1.0 and p < 0.05) else ("NO ADDED VALUE" if dd < 0.5 else "INCONCLUSIVE")
    pmu, _ = E2.perm_p(Mu["M_DINO"], Mu["M_B"])
    res["DINO_vs_B"] = dict(diff_pp=dd, p=p, splits=n, hedges_g=E2.hedges_g(Mm["M_DINO"], Mm["M_B"]), micro_diff_pp=(np.mean(Mu["M_DINO"]) - np.mean(Mu["M_B"])) * 100, micro_p=pmu, verdict=v)
    print(f"\nM_DINO vs M_B: diff {dd:+.2f} pp, p = {p:.4f} ({n} splits), Hedges g = {res['DINO_vs_B']['hedges_g']:.2f}; micro diff {res['DINO_vs_B']['micro_diff_pp']:+.2f} pp (p = {pmu:.4f})\n  VERDICT: {v}")
    res["per_dataset"] = {k: {"C0": [c0[s]["mAP"][k] for s in seeds], "M_orc": [orc[s]["mAP"][k] for s in seeds], **{arm: [arms[arm][s]["mAP"][k] for s in seeds] for arm in ARMS}} for k in ds}
    print(f"\n{'dataset':32s} {'C0':>13s} {'M_orc':>13s} {'M_B':>13s} {'M_DINO':>13s} {'DINO-B pp':>10s}")
    for k in ds:
        r = res["per_dataset"][k]
        print(f"{k + (' (turtle)' if k in TURTLES else ''):32s} {E2.ms(r['C0']):>13s} {E2.ms(r['M_orc']):>13s} {E2.ms(r['M_B']):>13s} {E2.ms(r['M_DINO']):>13s} {(np.mean(r['M_DINO']) - np.mean(r['M_B'])) * 100:+10.2f}")
    if not a.selftest:
        res["merge_share"] = {}
        for arm in ARMS:
            tq, ts = {}, {}
            print(f"\n{arm}: merge questions per cycle (asked / same / different), per seed:")
            for s in seeds:
                for c in rec[arm][s]["cycles"]:
                    mq = c.get("merge")
                    if mq:
                        print(f"  s{s} epoch {c['epoch']}: {mq['asked']} / {mq['same']} / {mq['different']}  units {mq['units_before']}->{mq['units_after']}  consumed_total {c['consumed_total']}")
                        for k, v_ in mq["by_dataset"].items(): tq[k] = tq.get(k, 0) + v_["same"] + v_["different"]; ts[k] = ts.get(k, 0) + v_["same"]
            qs, ss = sum(tq.values()) or 1, sum(ts.values()) or 1
            print(f"{'dataset':32s} {'share of merge questions':>26s} {'share of same answers':>22s}")
            for k in ds: print(f"{k + (' (turtle)' if k in TURTLES else ''):32s} {100 * tq.get(k, 0) / qs:>25.1f}% {100 * ts.get(k, 0) / ss:>21.1f}%")
            res["merge_share"][arm] = {"questions": tq, "same": ts}
        os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
