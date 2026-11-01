"""Phase CR-E evaluation: M_CR2 (this phase) against M_FU (E1) and C0, the pre-registered rule applied mechanically (reports/phaseCRE_prereg.md, addendum 1).
usage: evaluate.py [--out /bhallukah/dd25007/phaseCRE/cre_result.json]
RULE: ADOPT (M_FU v2) iff (M_CR2 - M_FU macro mAP, 4-seed means) >= +0.5 pp AND exact two-sided permutation p < 0.05 over the 70 splits AND pairs <= the C0 cap on every seed.
      NEGATIVE iff the difference <= -0.5 pp with p < 0.05.  Otherwise INCONCLUSIVE (M_FU stays).
Descriptive: micro (a drop >= 0.5 pp is flagged), per-dataset mAP, the 4-turtle mean, merges recovered / wrong joins / questions per dataset per cycle (from the in-run question logs and the pre-merge labels)."""
import argparse, glob, importlib.util, json, os, re, sys, collections
import numpy as np
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
CRE = "/storage/dd25007/AAS-ideas-cre"


def _load(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
E2 = _load("eval_d2", CRE + "/tools/partner_d2/evaluate.py")
TURTLES = E2.TURTLES; C0_TOTAL = E2.C0_TOTAL
RUNS = {"M_FU": "/bhallukah/dd25007/phaseE1/runs/M_FU", "M_CR2": "/bhallukah/dd25007/phaseCRE/runs/M_CR2"}
STATE = {"M_FU": "/bhallukah/dd25007/phaseE1/state/M_FU_s{s}", "M_CR2": "/bhallukah/dd25007/phaseCRE/runs/M_CR2/s{s}/state"}
SEEDS = range(4); CYCLES = (10, 20, 30, 40)


def load(arm):
    mo, tot, chk, cyc = {}, {}, {}, {}
    for s in SEEDS:
        d = f"{RUNS[arm]}/s{s}"
        if not os.path.exists(f"{d}/run.done") or open(f"{d}/run.done").read().strip() != "RUN_DONE": sys.exit(f"{arm} s{s}: not finished")
        files = sorted(glob.glob(f"{d}/attempt_*.log"), key=lambda f: int(re.findall(r"attempt_(\d+)", f)[0]))
        b = E2.blocks(files[-1]); t = E2.final_table(d)
        assert len(b) >= 2 and abs(b[-1][0][1] - b[-2][0][1]) < 1e-12 and abs(t["micro"] - b[-1][0][1]) < 1e-12, f"{arm} s{s}: final-table micro != epoch-49 micro"
        assert os.path.exists(f"{d}/logs/checkpoint_50.pth.tar")
        r = E2.records_from_logs(d); mo[s] = t; tot[s] = r["cycles"][-1]["consumed_total"]; cyc[s] = {c["epoch"]: c["consumed_total"] for c in r["cycles"]}
        assert r["cycles"][-1]["ml_total"] + r["cycles"][-1]["cl_total"] == tot[s], f"{arm} s{s}: ml+cl != consumed_total"
        chk[s] = dict(attempts=len(files), tracebacks=sum(open(f, errors="replace").read().count("Traceback") for f in files), micro_final=t["micro"], micro_epoch49=b[-2][0][1],
                      max_consumed_over_cap=max(v - C0_TOTAL[s] for v in cyc[s].values()))
    return mo, tot, chk, cyc


def merge_stats(arm):
    """per seed, per cycle: questions / same / different per dataset, merges recovered and wrong joins of the cycle's 'same' answers (closure over the round-start units; ground truth in the metric only).
    M_CR2's cycle 1 (epoch 10) is M_FU's (the flag acts from cycle 2; the run starts from M_FU's resume_epoch10.pth)."""
    sys.path.insert(0, CRE); import infra.merge_fuse, infra.merge_oracle
    sys.path.insert(0, CRE + "/tools/partner_k"); import klib as KL
    P = KL.pool(); out = {}
    for s in SEEDS:
        out[s] = {}
        for E in CYCLES:
            a = "M_FU" if (arm == "M_CR2" and E == 10) else arm
            qs = [json.loads(l) for l in open(f"{RUNS[a]}/s{s}/logs/merge_fuse/questions_epoch{E}.jsonl")]
            lab = np.load(f"{STATE[a].format(s=s)}/epoch{E}/labels_pre_merge.npy"); unit = np.unique(lab, return_inverse=True)[1]; U = int(unit.max()) + 1
            par = list(range(U))
            def find(x):
                while par[x] != x: par[x] = par[par[x]]; x = par[x]
                return x
            for q in qs:
                if q["answer"]:
                    ra, rb = find(int(unit[q["img_a"]])), find(int(unit[q["img_b"]]))
                    if ra != rb: par[rb] = ra
            comp = np.array([find(u) for u in range(U)])
            base = KL.partition_counts(P, unit); cnt = KL.partition_counts(P, comp[unit]); rec = KL.recovery(base, cnt)
            by = collections.defaultdict(lambda: [0, 0])
            for q in qs: by[q["dataset"]][0 if q["answer"] else 1] += 1
            out[s][E] = dict(asked=len(qs), same=int(sum(q["answer"] for q in qs)), by_dataset={d: dict(same=v[0], different=v[1]) for d, v in sorted(by.items())},
                             merges_recovered=int(sum(v["merges_recovered"] for v in rec.values())), wrong_joins=int(sum(v["wrong_joins"] for v in rec.values())),
                             merges_recovered_by_dataset={d: int(v["merges_recovered"]) for d, v in rec.items()}, wrong_joins_by_dataset={d: int(v["wrong_joins"]) for d, v in rec.items()},
                             needed_before=int(sum(c["needed"] for c in base.values())))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="/bhallukah/dd25007/phaseCRE/cre_result.json"); ap.add_argument("--no-merge-stats", action="store_true"); a = ap.parse_args()
    C0 = json.load(open(E2.C0_TABLE)); c0 = {s: {"micro": C0[f"C0_s{s}"]["micro"], "mAP": C0[f"C0_s{s}"]["mAP"]} for s in SEEDS}
    T, P, K, CY = {}, {}, {}, {}
    for arm in ("M_FU", "M_CR2"): T[arm], P[arm], K[arm], CY[arm] = load(arm)
    T["C0"] = c0; P["C0"] = dict(C0_TOTAL); ds = sorted(c0[0]["mAP"])
    macro = lambda t: float(np.mean([t["mAP"][k] for k in ds]))
    Mm = {n: [macro(T[n][s]) for s in SEEDS] for n in T}; Mu = {n: [T[n][s]["micro"] for s in SEEDS] for n in T}
    res = {"macro": Mm, "micro": Mu, "pairs": {n: [P[n][s] for s in SEEDS] for n in T}, "caps": [C0_TOTAL[s] for s in SEEDS], "checks": K,
           "per_cycle_consumed": {n: {str(s): CY[n][s] for s in SEEDS} for n in CY}}
    pok = {n: all(P[n][s] <= C0_TOTAL[s] for s in SEEDS) for n in T}
    for n in ("M_FU", "M_CR2"): pok[n] = pok[n] and all(K[n][s]["max_consumed_over_cap"] <= 0 for s in SEEDS)
    print("CHECKS:")
    for arm in ("M_FU", "M_CR2"):
        for s in SEEDS:
            k = K[arm][s]; print(f"  {arm} s{s}: attempts {k['attempts']}, tracebacks {k['tracebacks']}, final-table micro {k['micro_final']:.6f} == epoch-49 micro {k['micro_epoch49']:.6f}, max (consumed - cap) {k['max_consumed_over_cap']:+d}, final pairs {P[arm][s]} (cap {C0_TOTAL[s]})")
    print("\nMACRO / MICRO (mean ± sd, ddof=1)")
    for n in ("C0", "M_FU", "M_CR2"): print(f"  {n:6s} macro {E2.ms(Mm[n])}  micro {E2.ms(Mu[n])}  per-seed macro {[round(100 * x, 2) for x in Mm[n]]}  pairs {[P[n][s] for s in SEEDS]}  every seed <= cap: {pok[n]}")
    x, y = "M_CR2", "M_FU"
    d = (np.mean(Mm[x]) - np.mean(Mm[y])) * 100; p, n = E2.perm_p(Mm[x], Mm[y]); g = E2.hedges_g(Mm[x], Mm[y]); du = (np.mean(Mu[x]) - np.mean(Mu[y])) * 100; pu, _ = E2.perm_p(Mu[x], Mu[y])
    verdict = "ADOPT (M_FU v2)" if (d >= 0.5 and p < 0.05 and pok[x]) else ("NEGATIVE" if (d <= -0.5 and p < 0.05) else "INCONCLUSIVE (M_FU stays)")
    res["primary"] = dict(diff_pp=d, p=p, splits=n, hedges_g=g, pairs_ok_M_CR2=pok[x], pairs_ok_M_FU=pok[y], micro_diff_pp=du, micro_p=pu, micro_drop_flag=bool(du <= -0.5),
                          per_seed_diff_pp=[(Mm[x][s] - Mm[y][s]) * 100 for s in SEEDS], verdict=verdict,
                          cond=dict(diff_ge_0_5=bool(d >= 0.5), p_lt_0_05=bool(p < 0.05), pairs_le_cap_every_seed=bool(pok[x]), diff_le_minus_0_5=bool(d <= -0.5)))
    print(f"\nM_CR2 vs M_FU: macro diff {d:+.2f} pp, exact two-sided p = {p:.4f} ({n} splits), Hedges g = {g:.2f}; pairs <= cap every seed (M_CR2) {pok[x]}; micro diff {du:+.2f} pp (p = {pu:.4f}){'  [MICRO DROP >= 0.5 pp: trade-off]' if du <= -0.5 else ''}")
    print(f"per-seed macro diff (pp): {[round(v, 2) for v in res['primary']['per_seed_diff_pp']]}\nVERDICT: {verdict}")
    pdw = {k: {nm: [T[nm][s]["mAP"][k] for s in SEEDS] for nm in T} for k in ds}; res["per_dataset"] = pdw
    print(f"\n{'dataset':32s} {'C0':>13s} {'M_FU':>13s} {'M_CR2':>13s} {'CR2-FU':>8s}")
    for k in ds:
        r = pdw[k]; print(f"{k + (' (turtle)' if k in TURTLES else ''):32s} {E2.ms(r['C0']):>13s} {E2.ms(r['M_FU']):>13s} {E2.ms(r['M_CR2']):>13s} {(np.mean(r['M_CR2']) - np.mean(r['M_FU'])) * 100:+8.2f}")
    tm = {nm: [float(np.mean([T[nm][s]["mAP"][k] for k in TURTLES])) for s in SEEDS] for nm in T}; res["turtle4"] = tm
    pt, _ = E2.perm_p(tm["M_CR2"], tm["M_FU"])
    print(f"\n4-turtle mean: C0 {E2.ms(tm['C0'])}  M_FU {E2.ms(tm['M_FU'])}  M_CR2 {E2.ms(tm['M_CR2'])}  diff {(np.mean(tm['M_CR2']) - np.mean(tm['M_FU'])) * 100:+.2f} pp (descriptive; p = {pt:.4f})")
    res["turtle4_diff_pp"] = (np.mean(tm["M_CR2"]) - np.mean(tm["M_FU"])) * 100
    if not a.no_merge_stats:
        res["merge"] = {arm: merge_stats(arm) for arm in ("M_FU", "M_CR2")}
        print("\nMERGE STEP (pooled over the 4 seeds), per cycle: asked / same | merges recovered | wrong joins")
        for E in CYCLES:
            for arm in ("M_FU", "M_CR2"):
                m = [res["merge"][arm][s][E] for s in SEEDS]
                print(f"  epoch {E} {arm:6s}: asked {sum(v['asked'] for v in m):5d} same {sum(v['same'] for v in m):5d} | merges recovered {sum(v['merges_recovered'] for v in m):5d} | wrong joins {sum(v['wrong_joins'] for v in m):6d}")
    json.dump(res, open(a.out, "w"), indent=1, default=float); print("\nwritten", a.out)


if __name__ == "__main__":
    main()
