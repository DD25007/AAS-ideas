"""Phase D2.1/D2.2 evaluation of the 4-seed M_orc runs against C0 (existing runs), with the pre-registered decision rule applied mechanically.
usage: evaluate.py [--runs-dir /bhallukah/dd25007/phaseD2/runs/M_orc] [--out /bhallukah/dd25007/phaseD2/out/evaluate.json] [--selftest]

Final tables: as Phase A A4b (/bhallukah/dd25007/phaseA/scripts/parse_finals.py): the last 14-row 'combined' table in a run's logs (the one printed after
'Test with the best model'), per-dataset mAP, macro = mean over the 13 datasets, micro = the 'combined' row.  C0 values are read from
/bhallukah/dd25007/phaseA/final_map_per_dataset.json (the A4b table, unchanged).

RULE (pre-registered, verbatim in reports/phaseD2_1_gate.md):  BOUND PASSES if mean(M_orc) - mean(C0) >= +1.0 pp AND exact two-sided permutation p < 0.05
(70 splits, 4 + 4) AND every M_orc seed's total pairs <= its C0 seed's total.  DIRECTION CLOSED if mean(M_orc) - mean(C0) < +0.5 pp.  Otherwise inconclusive.
"""
import argparse, glob, itertools, json, os, re, sys
import numpy as np

C0_TOTAL = {0: 67358, 1: 68413, 2: 66129, 3: 67358}                    # Phase A A4c (consumed_total of the C0 seeds)
C0_TABLE = "/bhallukah/dd25007/phaseA/final_map_per_dataset.json"
TURTLES = ["AmvrakikosTurtles", "ReunionTurtles", "SouthernProvinceTurtles", "ZakynthosTurtles"]
rowre = re.compile(r"^([A-Za-z0-9]+),(-?[\d.]+),(-?[\d.]+),(-?[\d.]+),(-?[\d.]+),([\d.]+),([\d.]+),([\d.]+),([\d.]+),([\d.]+),([\d.]+)\s*$")


def blocks(path):
    out, cur = [], []
    for line in open(path, errors="replace"):
        line = re.sub(r"^\d{4}-\d\d-\d\dT[\d:]+ ", "", line)
        m = rowre.match(line)
        if m and m.group(1) not in ("mean", "std"):
            cur.append((m.group(1), float(m.group(6))))
        elif line.startswith("mean,"):
            if len(cur) == 14 and cur[0][0] == "combined":
                out.append(cur)
            cur = []
    return out


def records_from_logs(run_dir):
    """cycles = last '[record]' line per epoch over all attempt logs, the after_merge one where there is one; the merge stats are folded in as c['merge']"""
    by = {}
    files = sorted(glob.glob(f"{run_dir}/attempt_*.log"), key=lambda f: int(re.findall(r"attempt_(\d+)", f)[0]))
    for f in files:
        for l in open(f, errors="replace"):
            if "[record] " in l:
                r = json.loads(l.split("[record] ", 1)[1])
                if r["epoch"] not in by or r.get("stage") == "after_merge" or by[r["epoch"]].get("stage") != "after_merge":
                    by[r["epoch"]] = r
    return {"cycles": [by[e] for e in sorted(by)]}


def final_table(run_dir):
    best = None
    for f in sorted(glob.glob(f"{run_dir}/attempt_*.log"), key=lambda f: int(re.findall(r"attempt_(\d+)", f)[0])):      # numeric order: attempt_12 comes after attempt_9
        b = blocks(f)
        if b:
            best = b[-1]
    if best is None:
        return None
    return {"micro": best[0][1], "mAP": dict(best[1:])}


def perm_p(a, b):
    """exact two-sided permutation test on the difference of means, all C(8,4) = 70 splits"""
    x = np.array(list(a) + list(b), float); n = len(a)
    obs = abs(np.mean(a) - np.mean(b)); cnt = 0; tot = 0
    for idx in itertools.combinations(range(len(x)), n):
        m = np.zeros(len(x), bool); m[list(idx)] = True
        tot += 1
        if abs(x[m].mean() - x[~m].mean()) >= obs - 1e-12:
            cnt += 1
    return cnt / tot, tot


def hedges_g(a, b):
    a, b = np.array(a, float), np.array(b, float); na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return (a.mean() - b.mean()) / sp * (1 - 3 / (4 * (na + nb) - 9)) if sp > 0 else float("nan")


def ms(x, f="{:.2f}", k=100.0):
    x = np.array(x, float) * k
    return (f + " ± " + f).format(x.mean(), x.std(ddof=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="/bhallukah/dd25007/phaseD2/runs/M_orc")
    ap.add_argument("--out", default="/bhallukah/dd25007/phaseD2/out/evaluate.json")
    ap.add_argument("--selftest", action="store_true", help="use C0 as both arms (code check only; prints a warning and writes nothing)")
    a = ap.parse_args()
    C0 = json.load(open(C0_TABLE))
    c0 = {s: {"micro": C0[f"C0_s{s}"]["micro"], "mAP": C0[f"C0_s{s}"]["mAP"]} for s in range(4)}
    seeds = range(4)
    if a.selftest:
        mo = {s: c0[s] for s in seeds}; tot_m = dict(C0_TOTAL); rec = {}
        print("SELFTEST: C0 used as both arms; not a result")
    else:
        mo, tot_m, rec = {}, {}, {}
        for s in seeds:
            d = f"{a.runs_dir}/s{s}"
            if not os.path.exists(f"{d}/run.done") or open(f"{d}/run.done").read().strip() != "RUN_DONE":
                sys.exit(f"seed {s}: run not finished (no RUN_DONE in {d}); run tools/partner_d2/status.sh")
            t = final_table(d)
            if t is None:
                sys.exit(f"seed {s}: no final per-dataset table in {d}/attempt_*.log")
            mo[s] = t
            r = records_from_logs(d); rec[s] = r                    # run_record.json is rebuilt on a resume (seed 1 resumed at epoch 40): use the [record] log lines
            tot_m[s] = r["cycles"][-1]["consumed_total"]
            assert r["cycles"][-1]["ml_total"] + r["cycles"][-1]["cl_total"] == tot_m[s], f"seed {s}: ml+cl != consumed_total"
    ds = sorted(c0[0]["mAP"])
    macro = lambda t: float(np.mean([t["mAP"][k] for k in ds]))
    Mm, Cm = [macro(mo[s]) for s in seeds], [macro(c0[s]) for s in seeds]
    Mu, Cu = [mo[s]["micro"] for s in seeds], [c0[s]["micro"] for s in seeds]
    diff = (np.mean(Mm) - np.mean(Cm)) * 100
    p, nsplit = perm_p(Mm, Cm)
    pm, _ = perm_p(Mu, Cu)
    pairs_ok = all(tot_m[s] <= C0_TOTAL[s] for s in seeds)
    if diff >= 1.0 and p < 0.05 and pairs_ok:
        verdict = "BOUND PASSES"
    elif diff < 0.5:
        verdict = "DIRECTION CLOSED"
    else:
        verdict = "INCONCLUSIVE"
    res = {"macro_M_orc": Mm, "macro_C0": Cm, "micro_M_orc": Mu, "micro_C0": Cu, "diff_macro_pp": diff, "perm_p_macro": p, "splits": nsplit, "perm_p_micro": pm,
           "hedges_g_macro": hedges_g(Mm, Cm), "pairs_M_orc": tot_m, "pairs_C0": C0_TOTAL, "pairs_ok": pairs_ok, "verdict": verdict,
           "per_dataset": {k: {"M_orc": [mo[s]["mAP"][k] for s in seeds], "C0": [c0[s]["mAP"][k] for s in seeds]} for k in ds}}
    print(f"macro mAP  M_orc {ms(Mm)}  C0 {ms(Cm)}  diff {diff:+.2f} pp  exact two-sided permutation p = {p:.4f} ({nsplit} splits)  Hedges g = {res['hedges_g_macro']:.2f}")
    print(f"micro mAP  M_orc {ms(Mu)}  C0 {ms(Cu)}  diff {(np.mean(Mu) - np.mean(Cu)) * 100:+.2f} pp  p = {pm:.4f}")
    print("per seed macro  M_orc", [round(100 * x, 2) for x in Mm], " C0", [round(100 * x, 2) for x in Cm])
    print("total pairs     M_orc", [tot_m[s] for s in seeds], " C0", [C0_TOTAL[s] for s in seeds], " every M_orc seed <= C0 seed:", pairs_ok)
    print(f"{'dataset':26s} {'M_orc':>14s} {'C0':>14s} {'diff pp':>8s}")
    for k in ds:
        m_, c_ = res["per_dataset"][k]["M_orc"], res["per_dataset"][k]["C0"]
        print(f"{k + (' (turtle)' if k in TURTLES else ''):26s} {ms(m_):>14s} {ms(c_):>14s} {(np.mean(m_) - np.mean(c_)) * 100:+8.2f}")
    # merge questions per cycle / dataset (from the run records)
    if rec:
        tot_q = {}; tot_same = {}
        print("\nmerge questions per cycle (asked / same / different), per seed:")
        for s in seeds:
            for c in rec[s]["cycles"]:
                mq = c.get("merge")
                if mq:
                    print(f"  s{s} epoch {c['epoch']}: {mq['asked']} / {mq['same']} / {mq['different']}  units {mq['units_before']}->{mq['units_after']}  consumed_total {c['consumed_total']}")
                    for k, v in mq["by_dataset"].items():
                        tot_q[k] = tot_q.get(k, 0) + v["same"] + v["different"]; tot_same[k] = tot_same.get(k, 0) + v["same"]
        qs, ss = sum(tot_q.values()) or 1, sum(tot_same.values()) or 1
        print(f"{'dataset':26s} {'share of merge questions':>26s} {'share of same answers':>22s}")
        for k in ds:
            print(f"{k + (' (turtle)' if k in TURTLES else ''):26s} {100 * tot_q.get(k, 0) / qs:>25.1f}% {100 * tot_same.get(k, 0) / ss:>21.1f}%")
        res["merge_share"] = {"questions": tot_q, "same": tot_same}
    print(f"\nRULE: BOUND PASSES needs diff >= +1.0 pp, p < 0.05, every M_orc seed's pairs <= C0's; DIRECTION CLOSED if diff < +0.5 pp.\nVERDICT: {verdict}")
    if not a.selftest:
        os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
