"""Phase E1.2 evaluation: M_FU and M_FR (E1) against C0 and M_DINO (D3), the pre-registered rules applied mechanically.
usage: evaluate.py [--out /bhallukah/dd25007/phaseE1/out/evaluate.json]
RULES (pre-registered, verbatim in reports/phaseE1_1_gate.md).  Macro mAP over 13 datasets, seeds 0-3, exact two-sided permutation test (70 splits).  The pairs condition is that
every seed's total pairs <= its C0 seed's total (applied here to both arms of a comparison; C0 itself is the reference).  For each comparison:
 POSITIVE if the difference >= +1.0 pp, p < 0.05 and the pairs condition holds; NEGATIVE if the difference < +0.5 pp; otherwise inconclusive.
 1. M_FR vs C0   2. M_FR vs M_DINO (D3)   3. M_FU vs M_DINO   4. M_FR vs M_FU
Final tables are taken from the attempt logs in NUMERIC attempt order; each run's final-table micro mAP must equal its epoch-49 micro mAP (asserted)."""
import argparse, glob, importlib.util, json, os, re, sys
import numpy as np


def _load(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
E2 = _load("eval_d2", "/storage/dd25007/AAS-ideas/tools/partner_d2/evaluate.py")
TURTLES = E2.TURTLES; C0_TOTAL = E2.C0_TOTAL
D3 = "/bhallukah/dd25007/phaseD3/runs"; E1 = "/bhallukah/dd25007/phaseE1/runs"
ROOT = {"M_DINO": D3, "M_FU": E1, "M_FR": E1}
SEEDS = range(4)


def load(arm):
    mo, tot, rec, chk = {}, {}, {}, {}
    for s in SEEDS:
        d = f"{ROOT[arm]}/{arm}/s{s}"
        if not os.path.exists(f"{d}/run.done") or open(f"{d}/run.done").read().strip() != "RUN_DONE": sys.exit(f"{arm} s{s}: not finished")
        files = sorted(glob.glob(f"{d}/attempt_*.log"), key=lambda f: int(re.findall(r"attempt_(\d+)", f)[0]))
        b = E2.blocks(files[-1]); t = E2.final_table(d)
        assert len(b) >= 2 and abs(b[-1][0][1] - b[-2][0][1]) < 1e-12 and abs(t["micro"] - b[-1][0][1]) < 1e-12, f"{arm} s{s}: final-table micro != epoch-49 micro"
        assert os.path.exists(f"{d}/logs/checkpoint_50.pth.tar")
        r = E2.records_from_logs(d); mo[s] = t; rec[s] = r; tot[s] = r["cycles"][-1]["consumed_total"]
        assert r["cycles"][-1]["ml_total"] + r["cycles"][-1]["cl_total"] == tot[s], f"{arm} s{s}: ml+cl != consumed_total"
        chk[s] = dict(attempts=len(files), tracebacks=sum(open(f, errors="replace").read().count("Traceback") for f in files), tables_in_last_attempt=len(b),
                      micro_final=t["micro"], micro_epoch49=b[-2][0][1],
                      max_consumed_over_cap=max(c["consumed_total"] - C0_TOTAL[s] for c in r["cycles"]))
    return mo, tot, rec, chk


def verdict(diff, p, pairs_ok):
    return "POSITIVE" if (diff >= 1.0 and p < 0.05 and pairs_ok) else ("NEGATIVE" if diff < 0.5 else "INCONCLUSIVE")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="/bhallukah/dd25007/phaseE1/out/evaluate.json"); a = ap.parse_args()
    C0 = json.load(open(E2.C0_TABLE)); c0 = {s: {"micro": C0[f"C0_s{s}"]["micro"], "mAP": C0[f"C0_s{s}"]["mAP"]} for s in SEEDS}
    D2 = json.load(open("/bhallukah/dd25007/phaseD2/out/evaluate.json")); ds = sorted(c0[0]["mAP"])
    Om = [float(np.mean([D2["per_dataset"][k]["M_orc"][s] for k in ds])) for s in SEEDS]
    arms = ["M_DINO", "M_FU", "M_FR"]; T, P, R, K = {}, {}, {}, {}
    for arm in arms: T[arm], P[arm], R[arm], K[arm] = load(arm)
    T["C0"] = c0; P["C0"] = dict(C0_TOTAL)
    macro = lambda t: float(np.mean([t["mAP"][k] for k in ds]))
    Mm = {n: [macro(T[n][s]) for s in SEEDS] for n in T}; Mu = {n: [T[n][s]["micro"] for s in SEEDS] for n in T}
    res = {"macro": Mm, "micro": Mu, "pairs": {n: [P[n][s] for s in SEEDS] for n in T}, "checks": K, "macro_M_orc": Om}
    pok = {n: all(P[n][s] <= C0_TOTAL[s] for s in SEEDS) for n in T}
    print("CHECKS (Prompt 2 step 1):")
    for arm in arms:
        for s in SEEDS:
            k = K[arm][s]; print(f"  {arm} s{s}: attempts {k['attempts']}, tracebacks {k['tracebacks']}, final-table micro {k['micro_final']:.6f} == epoch-49 micro {k['micro_epoch49']:.6f}, max (consumed - cap) over cycles {k['max_consumed_over_cap']:+d}, final pairs {P[arm][s]} (cap {C0_TOTAL[s]})")
    print("\nMACRO / MICRO (mean ± sd, ddof=1)")
    for n in ["C0"] + arms: print(f"  {n:7s} macro {E2.ms(Mm[n])}  micro {E2.ms(Mu[n])}   per-seed macro {[round(100 * x, 2) for x in Mm[n]]}  pairs {[P[n][s] for s in SEEDS]}  every seed <= C0: {pok[n]}")
    print(f"  M_orc   macro {E2.ms(Om)}  (D2 reference)")
    comps = [("1. M_FR vs C0", "M_FR", "C0"), ("2. M_FR vs M_DINO", "M_FR", "M_DINO"), ("3. M_FU vs M_DINO", "M_FU", "M_DINO"), ("4. M_FR vs M_FU", "M_FR", "M_FU")]
    res["comparisons"] = {}
    for name, x, y in comps:
        d = (np.mean(Mm[x]) - np.mean(Mm[y])) * 100; p, n = E2.perm_p(Mm[x], Mm[y]); g = E2.hedges_g(Mm[x], Mm[y]); ok = pok[x] and pok[y]
        du = (np.mean(Mu[x]) - np.mean(Mu[y])) * 100; pu, _ = E2.perm_p(Mu[x], Mu[y]); v = verdict(d, p, ok)
        res["comparisons"][name] = dict(diff_pp=d, p=p, splits=n, hedges_g=g, pairs_ok=ok, micro_diff_pp=du, micro_p=pu, verdict=v)
        print(f"\n{name}: diff {d:+.2f} pp, exact two-sided p = {p:.4f} ({n} splits), Hedges g = {g:.2f}; pairs condition (both arms) {ok}; micro diff {du:+.2f} pp (p = {pu:.4f})\n  VERDICT: {v}")
    for x in ("M_DINO", "M_FU", "M_FR"):
        cs = (np.mean(Mm[x]) * 100 - 56.19) / (59.69 - 56.19); ce = (np.mean(Mm[x]) - np.mean(Mm["C0"])) / (np.mean(Om) - np.mean(Mm["C0"]))
        res.setdefault("captured", {})[x] = dict(prereg_constants=cs, exact=ce); print(f"captured share of the bound, {x}: {100 * cs:.1f}% (59.69 / 56.19), {100 * ce:.1f}% (exact means)")
    pdw = {k: {n: [T[n][s]["mAP"][k] for s in SEEDS] for n in T} for k in ds}; res["per_dataset"] = pdw
    print(f"\n{'dataset':32s} {'C0':>13s} {'M_DINO':>13s} {'M_FU':>13s} {'M_FR':>13s} {'FU-DINO':>8s} {'FR-DINO':>8s} {'FR-FU':>7s}")
    for k in ds:
        r = pdw[k]; m = lambda n: np.mean(r[n]) * 100
        print(f"{k + (' (turtle)' if k in TURTLES else ''):32s} {E2.ms(r['C0']):>13s} {E2.ms(r['M_DINO']):>13s} {E2.ms(r['M_FU']):>13s} {E2.ms(r['M_FR']):>13s} {m('M_FU') - m('M_DINO'):+8.2f} {m('M_FR') - m('M_DINO'):+8.2f} {m('M_FR') - m('M_FU'):+7.2f}")
    print("\nPER-SEED per-dataset differences vs M_DINO (pp), for SeaStarReID2023 and CatIndividualImages")
    for k in ("SeaStarReID2023", "CatIndividualImages"):
        for x in ("M_FU", "M_FR"): print(f"  {k} {x}-M_DINO per seed: {[round((pdw[k][x][s] - pdw[k]['M_DINO'][s]) * 100, 2) for s in SEEDS]}")
    # merge statistics
    res["merge"] = {}; res["routing"] = {}; res["share"] = {}
    for arm in arms:
        tq, ts = {}, {}; res["merge"][arm] = {}
        print(f"\n{arm}: merge questions per cycle (asked / same / different, same-rate), per seed")
        for s in SEEDS:
            row = []
            for c in R[arm][s]["cycles"]:
                mq = c.get("merge")
                if mq:
                    row.append(dict(epoch=c["epoch"], asked=mq["asked"], same=mq["same"], different=mq["different"], units_before=mq["units_before"], units_after=mq["units_after"], consumed_total=c["consumed_total"]))
                    for k, v_ in mq["by_dataset"].items(): tq[k] = tq.get(k, 0) + v_["same"] + v_["different"]; ts[k] = ts.get(k, 0) + v_["same"]
            res["merge"][arm][s] = row
            print(f"  s{s}: " + "; ".join(f"ep{r_['epoch']} {r_['asked']}/{r_['same']}/{r_['different']} ({r_['same'] / r_['asked']:.3f}) units {r_['units_before']}->{r_['units_after']}" for r_ in row) + f"; total asked {sum(r_['asked'] for r_ in row)}")
        a_ = [sum(res['merge'][arm][s][c]['asked'] for s in SEEDS) for c in range(4)]; sm_ = [sum(res['merge'][arm][s][c]['same'] for s in SEEDS) for c in range(4)]
        print(f"  all seeds, per cycle: asked {a_}, same-rate {[round(x / y, 3) for x, y in zip(sm_, a_)]}; total {sum(a_)}")
        res["share"][arm] = {"questions": tq, "same": ts}
    print("\nSHARE of merge questions / of 'same' answers by dataset (pooled over seeds and cycles)")
    print(f"{'dataset':32s}" + "".join(f"{arm + ' q':>12s}{arm + ' same':>12s}" for arm in arms))
    for k in ds:
        line = f"{k + (' (turtle)' if k in TURTLES else ''):32s}"
        for arm in arms: q = sum(res["share"][arm]["questions"].values()) or 1; sm = sum(res["share"][arm]["same"].values()) or 1; line += f"{100 * res['share'][arm]['questions'].get(k, 0) / q:>11.1f}%{100 * res['share'][arm]['same'].get(k, 0) / sm:>11.1f}%"
        print(line)
    print("\nM_FR routing per seed and cycle: B_k, R_k, consumed before, s_k, batch same-rates, partial batch, stop, asked")
    for s in SEEDS:
        res["routing"][s] = []
        for c in R["M_FR"][s]["cycles"]:
            mq = c.get("merge")
            if mq and "routing" in mq:
                r_ = mq["routing"]; res["routing"][s].append(r_)
                print(f"  s{s} ep{c['epoch']}: B_k {r_['B_k']}, R_k {r_['R_k']}, consumed_before {r_['consumed_before']}, s_k {r_['s_k']:.4f}, batches {r_['batch_same_rates']}, partial {r_['partial_batch']}, stop {r_['stop_reason']}, asked {r_['asked']}")
    # scorer used per cycle (share of questions asked by R_DINO order vs the fitted scorer)
    print("\nQuestions asked in R_DINO order vs by the fitted scorer (from questions_epoch*.jsonl), pooled over seeds, per cycle")
    res["scorer_share"] = {}
    for arm in ("M_FU", "M_FR"):
        res["scorer_share"][arm] = {}
        for ep in (10, 20, 30, 40):
            n_r = n_f = 0
            for s in SEEDS:
                for l in open(f"{E1}/{arm}/s{s}/logs/merge_fuse/questions_epoch{ep}.jsonl"):
                    q = json.loads(l); n_r += q["scorer"] == "R_DINO"; n_f += q["scorer"] != "R_DINO"
            res["scorer_share"][arm][ep] = (n_r, n_f); print(f"  {arm} epoch {ep}: R_DINO {n_r}, fitted scorer {n_f}")
    os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(res, open(a.out, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
