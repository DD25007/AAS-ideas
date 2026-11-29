"""Phase D4.2 evaluation: C_cut (ConSam with the cycle-0 cut of 5,000 pairs and no merge questions) against C0, and M_B / M_DINO (D3) against C_cut; the pre-registered rules applied mechanically.
usage: evaluate.py [--out /bhallukah/dd25007/phaseD4/out/evaluate.json]
RULES (pre-registered, verbatim in reports/phaseD4_1_gate.md).  Macro mAP over 13 datasets, seeds 0-3, exact two-sided permutation test (70 splits).
 Cut effect, C_cut vs C0: 'the cut helps' if the difference >= +1.0 pp and p < 0.05; 'no cut gain' if < +0.5 pp; otherwise inconclusive.
 Merge-question effect, M_B vs C_cut and M_DINO vs C_cut (each separately): ESTABLISHED if >= +1.0 pp and p < 0.05; NOT ESTABLISHED if < +0.5 pp; otherwise inconclusive.
Final tables are taken from the attempt logs in NUMERIC attempt order and each run's final-table micro mAP is checked against its epoch-49 evaluation."""
import argparse, glob, importlib.util, json, os, re, sys
import numpy as np
def _load(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
E3 = _load("eval_d3", "/storage/dd25007/AAS-ideas/tools/partner_d3/evaluate.py"); E2 = E3.E2
TURTLES = E2.TURTLES; C0_TOTAL = E2.C0_TOTAL
D3 = "/bhallukah/dd25007/phaseD3/runs"; D4 = "/bhallukah/dd25007/phaseD4/runs"


def load(root, arm):
    mo, tot, rec = {}, {}, {}
    for s in range(4):
        d = f"{root}/{arm}/s{s}"
        if open(f"{d}/run.done").read().strip() != "RUN_DONE": sys.exit(f"{arm} s{s}: not finished")
        files = sorted(glob.glob(f"{d}/attempt_*.log"), key=lambda f: int(re.findall(r"attempt_(\d+)", f)[0]))
        b = E2.blocks(files[-1]); t = E2.final_table(d)
        assert len(b) >= 2 and abs(b[-1][0][1] - b[-2][0][1]) < 1e-12 and abs(t["micro"] - b[-1][0][1]) < 1e-12, f"{arm} s{s}: final-table micro != epoch-49 micro"
        assert os.path.exists(f"{d}/logs/checkpoint_50.pth.tar")
        mo[s] = t; r = E2.records_from_logs(d); rec[s] = r; tot[s] = r["cycles"][-1]["consumed_total"]
        assert r["cycles"][-1]["ml_total"] + r["cycles"][-1]["cl_total"] == tot[s]
    return mo, tot, rec


def verdict_cut(diff, p):
    return "the cut helps" if (diff >= 1.0 and p < 0.05) else ("no cut gain" if diff < 0.5 else "inconclusive")
def verdict_merge(diff, p):
    return "ESTABLISHED" if (diff >= 1.0 and p < 0.05) else ("NOT ESTABLISHED" if diff < 0.5 else "inconclusive")


def per_cycle(rec):
    out, prev = [], 0
    for c in rec["cycles"]:
        before = c.get("consam_consumed_total_before_merge", c["consumed_total"]); out.append(before - prev); prev = c["consumed_total"]
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="/bhallukah/dd25007/phaseD4/out/evaluate.json"); a = ap.parse_args()
    C0 = json.load(open(E2.C0_TABLE)); c0 = {s: {"micro": C0[f"C0_s{s}"]["micro"], "mAP": C0[f"C0_s{s}"]["mAP"]} for s in range(4)}
    ds = sorted(c0[0]["mAP"]); seeds = range(4)
    arms = {"C_cut": load(D4, "C_cut"), "M_B": load(D3, "M_B"), "M_DINO": load(D3, "M_DINO")}
    macro = lambda t: float(np.mean([t["mAP"][k] for k in ds]))
    Mm = {n: [macro(v[0][s]) for s in seeds] for n, v in arms.items()}; Mu = {n: [v[0][s]["micro"] for s in seeds] for n, v in arms.items()}
    Cm = [macro(c0[s]) for s in seeds]; Cu = [c0[s]["micro"] for s in seeds]
    res = {"macro": Mm, "micro": Mu, "macro_C0": Cm, "micro_C0": Cu, "pairs": {n: [v[1][s] for s in seeds] for n, v in arms.items()}, "pairs_C0": [C0_TOTAL[s] for s in seeds]}
    print(f"C0      macro {E2.ms(Cm)}  micro {E2.ms(Cu)}")
    for n in arms: print(f"{n:7s} macro {E2.ms(Mm[n])}  micro {E2.ms(Mu[n])}   per-seed macro {[round(100 * x, 2) for x in Mm[n]]}")
    def cmp(x, y, name):
        d = (np.mean(Mm[x] if x != "C0" else Cm) - np.mean(Mm[y] if y != "C0" else Cm)) * 100
        X = Mm[x] if x != "C0" else Cm; Y = Mm[y] if y != "C0" else Cm
        p, n = E2.perm_p(X, Y); g = E2.hedges_g(X, Y)
        XU = Mu[x] if x != "C0" else Cu; YU = Mu[y] if y != "C0" else Cu
        pu, _ = E2.perm_p(XU, YU)
        r = dict(diff_pp=d, p=p, splits=n, hedges_g=g, micro_diff_pp=(np.mean(XU) - np.mean(YU)) * 100, micro_p=pu)
        res[name] = r
        return r
    r = cmp("C_cut", "C0", "cut_vs_C0"); r["verdict"] = verdict_cut(r["diff_pp"], r["p"])
    r["pairs_le_C0"] = all(res["pairs"]["C_cut"][s] <= C0_TOTAL[s] for s in seeds)
    print(f"\nCUT EFFECT  C_cut - C0: {r['diff_pp']:+.2f} pp, exact two-sided p = {r['p']:.4f} ({r['splits']} splits), Hedges g = {r['hedges_g']:.2f}; micro {r['micro_diff_pp']:+.2f} pp (p = {r['micro_p']:.4f})  ->  {r['verdict']}")
    for n in ("M_B", "M_DINO"):
        r = cmp(n, "C_cut", f"{n}_vs_C_cut"); r["verdict"] = verdict_merge(r["diff_pp"], r["p"])
        print(f"MERGE EFFECT {n} - C_cut: {r['diff_pp']:+.2f} pp, p = {r['p']:.4f} ({r['splits']} splits), Hedges g = {r['hedges_g']:.2f}; micro {r['micro_diff_pp']:+.2f} pp (p = {r['micro_p']:.4f})  ->  {r['verdict']}")
    for n in ("M_B", "M_DINO"):                                  # for reference: the D3 comparison with C0
        r = cmp(n, "C0", f"{n}_vs_C0")
    print("\ntotal pairs per seed  C0", res["pairs_C0"], " C_cut", res["pairs"]["C_cut"], " M_B", res["pairs"]["M_B"], " M_DINO", res["pairs"]["M_DINO"])
    print("C_cut within the C0 total on every seed:", res["cut_vs_C0"]["pairs_le_C0"])
    res["per_dataset"] = {k: {"C0": [c0[s]["mAP"][k] for s in seeds], **{n: [v[0][s]["mAP"][k] for s in seeds] for n, v in arms.items()}} for k in ds}
    print(f"\n{'dataset':32s} {'C0':>13s} {'C_cut':>13s} {'M_B':>13s} {'M_DINO':>13s} {'Ccut-C0':>8s} {'MB-Ccut':>8s} {'MD-Ccut':>8s}")
    for k in ds:
        x = res["per_dataset"][k]; m = lambda n: np.mean(x[n]) * 100
        print(f"{k + (' (turtle)' if k in TURTLES else ''):32s} {E2.ms(x['C0']):>13s} {E2.ms(x['C_cut']):>13s} {E2.ms(x['M_B']):>13s} {E2.ms(x['M_DINO']):>13s} {m('C_cut') - m('C0'):+8.2f} {m('M_B') - m('C_cut'):+8.2f} {m('M_DINO') - m('C_cut'):+8.2f}")
    print("\nConSam's own pair count per AL cycle (epochs 0 / 10 / 20 / 30 / 40), merge questions excluded:")
    res["per_cycle"] = {}
    for n in ("C_cut", "M_B", "M_DINO"):
        res["per_cycle"][n] = {s: per_cycle(arms[n][2][s]) for s in seeds}
        for s in seeds: print(f"  {n:7s} s{s}: {res['per_cycle'][n][s]}  sum {sum(res['per_cycle'][n][s])}")
    for s in seeds:                                              # C0: cycle 0 is 42,282 pairs (budget 42,289, shortfall 7; the same in every seed); cycles 1-4 from the cumulative totals of the Phase A constraint files
        cum = [len(np.load(f"/bhallukah/dd25007/phaseA/constraints/C0_s{s}_e{e}.npz")["ml"]) + len(np.load(f"/bhallukah/dd25007/phaseA/constraints/C0_s{s}_e{e}.npz")["cl"]) for e in (10, 20, 30, 40)]
        pc = [42282, cum[0] - 42282, cum[1] - cum[0], cum[2] - cum[1], cum[3] - cum[2]]
        assert sum(pc) == C0_TOTAL[s], (s, pc)
        res.setdefault("per_cycle", {}).setdefault("C0", {})[s] = pc
        print(f"  C0      s{s}: {pc}  sum {sum(pc)}")
    os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
