"""Sampler-fixed evaluation: AAS-fixed (stage 1) and M_FU-fixed (stage 2), the pre-registered rule applied mechanically; descriptive tables for C0, M_FU, AAS-fixed, M_FU-fixed.
usage: evaluate.py [--out /bhallukah/dd25007/phaseSF/out/evaluate.json]
RULE (pre-registered in the task): macro mAP over 13 datasets, seeds 0-3, exact two-sided permutation test (70 splits); pairs condition = every seed of the method arm <= its comparison seed's total pairs.
 M_FU-fixed vs AAS-fixed: POSITIVE if the difference >= +1.0 pp, p < 0.05 and the pairs condition holds; NEGATIVE if < +0.5 pp; else inconclusive.
 AAS-fixed vs C0 and M_FU-fixed vs M_FU: descriptive (difference, p).
Final tables come from the attempt logs in NUMERIC attempt order; each run's final-table micro mAP must equal its epoch-49 micro mAP (asserted), checkpoint_50 must exist."""
import argparse, glob, importlib.util, json, os, re, sys
import numpy as np


def _load(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
E2 = _load("eval_d2", "/storage/dd25007/AAS-ideas/tools/partner_d2/evaluate.py")
TURTLES = E2.TURTLES; C0_TOTAL = E2.C0_TOTAL
SF = "/bhallukah/dd25007/phaseSF/runs"; E1 = "/bhallukah/dd25007/phaseE1/runs"
ROOT = {"AAS_fixed": f"{SF}/AAS_fixed", "MFU_fixed": f"{SF}/MFU_fixed", "M_FU": f"{E1}/M_FU"}
SEEDS = range(4)
EPOCHS = (0, 10, 20, 30, 40)


def attempt_files(d):
    return sorted(glob.glob(f"{d}/attempt_*.log"), key=lambda f: int(re.findall(r"attempt_(\d+)", f)[0]))


def load(arm):
    mo, tot, rec, chk = {}, {}, {}, {}
    for s in SEEDS:
        d = f"{ROOT[arm]}/s{s}"
        if not os.path.exists(f"{d}/run.done") or open(f"{d}/run.done").read().strip() != "RUN_DONE": sys.exit(f"{arm} s{s}: not finished")
        files = attempt_files(d)
        b = E2.blocks(files[-1]); t = E2.final_table(d)
        assert len(b) >= 2 and abs(b[-1][0][1] - b[-2][0][1]) < 1e-12 and abs(t["micro"] - b[-1][0][1]) < 1e-12, f"{arm} s{s}: final-table micro != epoch-49 micro"
        assert os.path.exists(f"{d}/logs/checkpoint_50.pth.tar")
        r = E2.records_from_logs(d); mo[s] = t; rec[s] = r; tot[s] = r["cycles"][-1]["consumed_total"]
        assert r["cycles"][-1]["ml_total"] + r["cycles"][-1]["cl_total"] == tot[s], f"{arm} s{s}: ml+cl != consumed_total"
        chk[s] = dict(attempts=len(files), tracebacks=sum(open(f, errors="replace").read().count("Traceback") for f in files), tables_in_last_attempt=len(b),
                      micro_final=t["micro"], micro_epoch49=b[-2][0][1], macro_final=float(np.mean(list(t["mAP"].values()))))
    return mo, tot, rec, chk


def cycle_log(arm, s):
    """per epoch: ConSam pairs asked, merge questions, cap lines (last attempt that printed the epoch wins)."""
    d = f"{ROOT[arm]}/s{s}"; out = {}; pend = {}
    for f in attempt_files(d):
        for l in open(f, errors="replace"):
            m = re.search(r"\[consam-fixes\] U_os pairs (\d+) \(self-pairs (\d+)\), U_us entries (\d+) \(p>0: (\d+)\)", l)
            if m: pend.update(u_os=int(m[1]), self_os=int(m[2]), u_us=int(m[3]), u_us_pos=int(m[4]))
            m = re.search(r"\[consam-fixes\] asked (\d+), self-pairs asked (\d+)", l)
            if m: pend.update(asked=int(m[1]), self_asked=int(m[2]))
            m = re.search(r"\[human-pair-cap\] (\{.*\})", l)
            if m: pend["cap"] = json.loads(m[1])
            m = re.search(r"\[consam-cycle0-cut\] (\{.*\})", l)
            if m: pend["cut"] = json.loads(m[1])
            m = re.search(r"\[merge-queries\] (\{.*\})", l)
            if m:
                q = json.loads(m[1]); pend["merge"] = {k: q.get(k) for k in ("asked", "same", "different", "q_max", "stop_reason", "candidate_pairs")}
            m = re.search(r"\[record\] (\{.*\})", l)
            if m:
                r = json.loads(m[1]); e = r["epoch"]
                out.setdefault(e, {}).update(pend); pend = {}
                out[e]["rec"] = {k: r[k] for k in ("ml_total", "cl_total", "consumed_total")}   # the last record of the epoch (after the merge step where there is one)
    return out


def cap_table(arm):
    """rows: seed, epoch, ConSam asked (net of the cycle-0 cut), merge asked, cap dropped (ConSam / merge), consumed after"""
    rows = []
    for s in SEEDS:
        cl = cycle_log(arm, s); prev = 0
        for e in EPOCHS:
            c = cl.get(e)
            if c is None: continue
            tot = c["rec"]["ml_total"] + c["rec"]["cl_total"]
            mq = c.get("merge") or {}; merge_asked = mq.get("asked") or 0
            consam_net = tot - prev - merge_asked
            cap = c.get("cap"); pos = c.get("u_us_pos", 0) + c.get("u_os", 0)
            would = min(cap["base_budget"], pos) if cap else None            # entries the draw could take with the uncapped budget (before the repeat filter)
            taken = min(cap["sampler_budget"], pos) if cap else None
            drop_c = (would - taken) if cap else 0
            drop_m = (1250 - mq["q_max"]) if mq and mq.get("q_max") is not None else 0
            rows.append(dict(arm=arm, seed=s, epoch=e, consam_drawn=c.get("asked"), cut=(c.get("cut") or {}).get("cut", 0), consam_net=consam_net, merge_asked=merge_asked, merge_q_max=mq.get("q_max"),
                             merge_stop=mq.get("stop_reason"), pos_entries=pos, cap_allowed=(cap or {}).get("allowed"), cap_sampler_budget=(cap or {}).get("sampler_budget"),
                             dropped_consam=drop_c, dropped_merge=drop_m, binds=(drop_c > 0 or drop_m > 0), consumed_after=tot, self_asked=c.get("self_asked")))
            prev = tot
    return rows


def verdict(diff, p, pairs_ok):
    return "POSITIVE" if (diff >= 1.0 and p < 0.05 and pairs_ok) else ("NEGATIVE" if diff < 0.5 else "INCONCLUSIVE")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="/bhallukah/dd25007/phaseSF/out/evaluate.json"); a = ap.parse_args()
    C0 = json.load(open(E2.C0_TABLE)); c0 = {s: {"micro": C0[f"C0_s{s}"]["micro"], "mAP": C0[f"C0_s{s}"]["mAP"]} for s in SEEDS}
    ds = sorted(c0[0]["mAP"]); arms = ["M_FU", "AAS_fixed", "MFU_fixed"]; T, P, R, K = {}, {}, {}, {}
    for arm in arms: T[arm], P[arm], R[arm], K[arm] = load(arm)
    T["C0"] = c0; P["C0"] = dict(C0_TOTAL)
    macro = lambda t: float(np.mean([t["mAP"][k] for k in ds]))
    Mm = {n: [macro(T[n][s]) for s in SEEDS] for n in T}; Mu = {n: [T[n][s]["micro"] for s in SEEDS] for n in T}
    res = {"macro": Mm, "micro": Mu, "pairs": {n: [P[n][s] for s in SEEDS] for n in T}, "checks": K}
    print("CHECKS:")
    for arm in arms:
        for s in SEEDS:
            k = K[arm][s]; print(f"  {arm} s{s}: attempts {k['attempts']}, tracebacks {k['tracebacks']}, final-table micro {k['micro_final']:.6f} == epoch-49 micro {k['micro_epoch49']:.6f}, macro {100 * k['macro_final']:.4f}, final pairs {P[arm][s]}")
    print("\nFOUR ARMS (mean ± sd, ddof=1)")
    for n in ["C0", "M_FU", "AAS_fixed", "MFU_fixed"]:
        print(f"  {n:10s} macro {E2.ms(Mm[n])}  micro {E2.ms(Mu[n])}  per-seed macro {[round(100 * x, 2) for x in Mm[n]]}  pairs {[P[n][s] for s in SEEDS]} (mean {np.mean([P[n][s] for s in SEEDS]):.1f})")
    pok_main = all(P["MFU_fixed"][s] <= P["AAS_fixed"][s] for s in SEEDS)
    comps = [("MAIN  M_FU-fixed vs AAS-fixed", "MFU_fixed", "AAS_fixed", pok_main), ("desc  AAS-fixed vs C0", "AAS_fixed", "C0", None), ("desc  M_FU-fixed vs M_FU", "MFU_fixed", "M_FU", None)]
    res["comparisons"] = {}
    for name, x, y, ok in comps:
        d = (np.mean(Mm[x]) - np.mean(Mm[y])) * 100; p, n = E2.perm_p(Mm[x], Mm[y]); g = E2.hedges_g(Mm[x], Mm[y])
        du = (np.mean(Mu[x]) - np.mean(Mu[y])) * 100; pu, _ = E2.perm_p(Mu[x], Mu[y])
        r_ = dict(diff_pp=d, p=p, splits=n, hedges_g=g, micro_diff_pp=du, micro_p=pu, per_seed_macro_diff_pp=[(Mm[x][s] - Mm[y][s]) * 100 for s in SEEDS])
        if ok is not None: r_.update(pairs_ok=ok, verdict=verdict(d, p, ok))
        res["comparisons"][name] = r_
        print(f"\n{name}: macro diff {d:+.2f} pp, exact two-sided p = {p:.4f} ({n} splits), Hedges g = {g:.2f}; micro diff {du:+.2f} pp (p = {pu:.4f}); per-seed macro diff {[round(v, 2) for v in r_['per_seed_macro_diff_pp']]}")
        if ok is not None: print(f"  pairs of {x} <= pairs of {y} on every seed: {ok}  -> VERDICT: {r_['verdict']}")
    pdw = {k: {n: [T[n][s]["mAP"][k] for s in SEEDS] for n in T} for k in ds}; res["per_dataset"] = pdw
    print(f"\n{'dataset':32s} {'C0':>13s} {'M_FU':>13s} {'AAS_fixed':>13s} {'MFU_fixed':>13s} {'MFUf-AASf':>9s} {'AASf-C0':>8s} {'MFUf-MFU':>8s}")
    for k in ds:
        r = pdw[k]; m = lambda n: np.mean(r[n]) * 100
        print(f"{k + (' (turtle)' if k in TURTLES else ''):32s} {E2.ms(r['C0']):>13s} {E2.ms(r['M_FU']):>13s} {E2.ms(r['AAS_fixed']):>13s} {E2.ms(r['MFU_fixed']):>13s} {m('MFU_fixed') - m('AAS_fixed'):+9.2f} {m('AAS_fixed') - m('C0'):+8.2f} {m('MFU_fixed') - m('M_FU'):+8.2f}")
    # pairs per seed and cycle, cap and merge
    res["cap"] = {}
    for arm in ("AAS_fixed", "MFU_fixed"):
        rows = cap_table(arm); res["cap"][arm] = rows
        print(f"\n{arm}: per seed and cycle. drawn = ConSam draw (before the cycle-0 cut), net = ConSam pairs kept, merge = merge questions asked (q_max), pos = pool entries with p>0 (U_us p>0 + U_os), "
              f"cap = ConSam sampler budget under --human-pair-cap, drop C/M = pairs the cap removed (ConSam: min(base budget, pos) - min(capped budget, pos); merge: 1250 - q_max)")
        for r in rows:
            print(f"  s{r['seed']} ep{r['epoch']:>2}: drawn {r['consam_drawn']}, cut {r['cut']}, net {r['consam_net']}, merge {r['merge_asked']} (q_max {r['merge_q_max']}, {r['merge_stop']}), pos {r['pos_entries']}, cap-budget {r['cap_sampler_budget']}, "
                  f"drop C/M {r['dropped_consam']}/{r['dropped_merge']}, consumed after {r['consumed_after']}, self-pairs asked {r['self_asked']}")
        if arm == "MFU_fixed":
            for s in SEEDS:
                first = next((r['epoch'] for r in rows if r['seed'] == s and r['binds']), None)
                print(f"  s{s}: cap first binds at epoch {first}" if first is not None else f"  s{s}: cap never binds")
    # merge questions
    print("\nM_FU-fixed merge questions per cycle (asked / same / different, same-rate), per seed; M_FU (E1) for reference")
    for arm in ("MFU_fixed", "M_FU"):
        res.setdefault("merge", {})[arm] = {}
        for s in SEEDS:
            row = [c["merge"] for c in R[arm][s]["cycles"] if c.get("merge")]
            res["merge"][arm][s] = [dict(asked=m_["asked"], same=m_["same"], different=m_["different"]) for m_ in row]
            print(f"  {arm} s{s}: " + "; ".join(f"{m_['asked']}/{m_['same']}/{m_['different']} ({m_['same'] / max(1, m_['asked']):.3f})" for m_ in row))
    os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(res, open(a.out, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
