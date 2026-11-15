"""Phase Q collect: the pre-registered readings (reports/phaseQ_prereg.md "Readings" + addendum 1 item 8-9) applied mechanically.
Sets (8 runs each): C0 = seeds 0-3 (archive text logs) + 4-7 (this phase); M_FU = E1 seeds 0-3 + 4-7; Q30 = Phase W seeds 0-3 + 4-7.  Macro / micro = the epoch-49 evaluation block of the last attempt log.
usage: collect.py [--out /bhallukah/dd25007/phaseQ/q_result.json]   (runs of seeds 4-7 that are not FINISHED are skipped; the readings then print 'pending' and are not evaluated)"""
import argparse, collections, glob, itertools, json, os, re, sys
import numpy as np
from scipy import stats as sps, optimize

PQ = "/bhallukah/dd25007/phaseQ"; PQR = "/storage/dd25007/phaseQ_runs"
TAR = "/bhallukah/dd25007/phaseA/tar_idea1/idea1_archive_20261004/idea-1/runs/C0_consam_det"
OLD = {"C0": {0: TAR, 1: f"{TAR}/s1", 2: f"{TAR}/s2", 3: f"{TAR}/s3"}, "M_FU": {s: f"/bhallukah/dd25007/phaseE1/runs/M_FU/s{s}" for s in range(4)}, "Q30": {s: f"/bhallukah/dd25007/phaseW/runs/Q30/s{s}" for s in range(4)}}
CAP = {0: 67358, 1: 68413, 2: 66129, 3: 67358}
TURT = ["AmvrakikosTurtles", "ReunionTurtles", "SouthernProvinceTurtles", "ZakynthosTurtles"]
rowre = re.compile(r"^([A-Za-z0-9]+),(-?[\d.]+),(-?[\d.]+),(-?[\d.]+),(-?[\d.]+),([\d.]+),([\d.]+),([\d.]+),([\d.]+),([\d.]+),([\d.]+)\s*$")
ARMS = ["C0", "M_FU", "Q30"]; SEEDS = range(8); PMIN = 0.05


def attempts(d): return sorted(glob.glob(f"{d}/attempt_*.log"), key=lambda f: int(re.findall(r"attempt_(\d+)", f)[0]))
TEST = os.environ.get("PHASEQ_TEST") == "1"      # test mode: seeds 4-7 are read as copies of seeds 0-3 (checks the pipeline before any run exists; never used for a result)
def rd(arm, s): return OLD[arm][s % 4] if (s < 4 or TEST) else f"{PQR}/{arm}/s{s}"


def blocks(path):
    out, cur = [], []
    for line in open(path, errors="replace"):
        line = re.sub(r"^\d{4}-\d\d-\d\dT[\d:]+ ", "", line)
        m = rowre.match(line)
        if m and m.group(1) not in ("mean", "std"): cur.append((m.group(1), float(m.group(6))))
        elif line.startswith("mean,"):
            if len(cur) == 14 and cur[0][0] == "combined": out.append(cur)
            cur = []
    return out


def records(files):
    by = {}
    for f in files:
        for l in open(f, errors="replace"):
            if "[record] " in l:
                r = json.loads(l.split("[record] ", 1)[1])
                if r["epoch"] not in by or r.get("stage") == "after_merge" or by[r["epoch"]].get("stage") != "after_merge": by[r["epoch"]] = r
    return [by[e] for e in sorted(by)]


def rounds(files):
    by, cut = {}, None
    for f in files:
        for l in open(f, errors="replace"):
            if "[merge-queries] " in l:
                m = json.loads(l.split("[merge-queries] ", 1)[1]); by[m["epoch"]] = dict(epoch=m["epoch"], asked=m["asked"], same=m["same"], units_before=m.get("units_before"), units_after=m.get("units_after"))
            elif "[consam-cycle0-cut] " in l and cut is None: cut = json.loads(l.split("[consam-cycle0-cut] ", 1)[1])
    return [by[e] for e in sorted(by)], cut


def load_run(arm, s):
    d = rd(arm, s); files = attempts(d)
    if not files: return None, f"{arm} s{s}: no logs"
    if s >= 4 and not TEST and not (os.path.exists(f"{d}/run.done") and open(f"{d}/run.done").read().strip() == "FINISHED"): return None, f"{arm} s{s}: not finished"
    b = blocks(files[-1]); assert len(b) >= 2, f"{arm} s{s}: fewer than 2 evaluation blocks in the last attempt log"
    e49 = b[-2]; assert abs(b[-1][0][1] - b[-2][0][1]) >= 0 and e49[0][0] == "combined"
    rec = records(files); rr, cut = rounds(files)
    r = dict(arm=arm, seed=s, dir=d, macro=100 * float(np.mean([v for k, v in e49[1:]])), micro=100 * e49[0][1], per_dataset={k: 100 * v for k, v in e49[1:]},
             final_table_macro=100 * float(np.mean([v for k, v in b[-1][1:]])), best_is_last=(b[-1] == b[-2]), pairs=int(rec[-1]["consumed_total"]) if rec else None, cap=CAP.get(s % 4 if TEST else s),
             attempts=len(files), tracebacks=sum(open(f, errors="replace").read().count("Traceback") for f in files), rounds=rr, merge_questions=sum(x["asked"] for x in rr), cut=cut, cycles=[(c["epoch"], c["consumed_total"]) for c in rec])
    ts = lambda f, last: re.search(r"^(\d{4}-\d\d-\d\dT[\d:]+) ", (lambda L: L[-1 if last else 0])([l for l in open(f, errors="replace") if re.match(r"\d{4}-\d\d-\d\dT", l)])) if os.path.getsize(f) else None
    try:
        import datetime
        dur = 0.0
        for f in files:
            a, z = ts(f, False), ts(f, True)
            if a and z: dur += (datetime.datetime.fromisoformat(z.group(1)) - datetime.datetime.fromisoformat(a.group(1))).total_seconds()
        r["compute_hours_sum_of_attempts"] = dur / 3600
        w = f"{d}/wrapper.log"
        if os.path.exists(w):
            L = [l.split()[0] for l in open(w) if re.match(r"\d{4}-\d\d-\d\dT", l)]
            r["wall_hours_first_launch_to_last_log_line"] = (datetime.datetime.fromisoformat(L[-1]) - datetime.datetime.fromisoformat(L[0])).total_seconds() / 3600
    except Exception as e: r["timing_error"] = repr(e)
    cm = f"{d}/cmd.txt"
    if os.path.exists(cm): r["cards"] = sorted(set(re.findall(r"\bgpu=(\d+)", open(cm).read())))
    vc = f"{d}/vram.csv"
    if os.path.exists(vc): r["vram_peak_mib"] = max(int(float(l.split(",")[1])) for l in open(vc) if "," in l)
    pj = f"{d}/logs/wildlife/combined/evaluation/evaluation_metrics_50.json"
    if os.path.exists(pj):
        j = json.load(open(pj))["mAP"]; r["check_json_macro_equal_log"] = bool(abs(100 * float(np.mean(j)) - r["macro"]) < 1e-3)
    return r, None


# ---- statistics ------------------------------------------------------------------------------------------------------------------------------------------------------------
def perm_p(a, b):
    x = np.array(list(a) + list(b), float); n = len(a); obs = abs(np.mean(a) - np.mean(b)); tot = cnt = 0
    for idx in itertools.combinations(range(len(x)), n):
        m = np.zeros(len(x), bool); m[list(idx)] = True; tot += 1; cnt += abs(x[m].mean() - x[~m].mean()) >= obs - 1e-12
    return cnt / tot, tot


def signflip_p(d):
    d = np.asarray(d, float); obs = abs(d.mean()); fl = [abs(np.mean(d * np.array(sg))) for sg in itertools.product([1, -1], repeat=len(d))]
    return float(np.mean([f >= obs - 1e-12 for f in fl])), len(fl)


def hedges_g(a, b):
    a, b = np.array(a, float), np.array(b, float); sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / sp * (1 - 3 / (4 * (len(a) + len(b)) - 9))) if sp > 0 else float("nan")


def mde80(a, b, alpha=0.05):
    """smallest true difference detected with 80% power by a two-sided two-sample t-test with len(a) + len(b) runs and the observed pooled sd (noncentral t)"""
    na, nb = len(a), len(b); sp = np.sqrt(((na - 1) * np.var(a, ddof=1) + (nb - 1) * np.var(b, ddof=1)) / (na + nb - 2)); df = na + nb - 2; tc = sps.t.ppf(1 - alpha / 2, df); se = sp * np.sqrt(1 / na + 1 / nb)
    pw = lambda delta: (1 - sps.nct.cdf(tc, df, delta / se)) + sps.nct.cdf(-tc, df, delta / se) - 0.8
    return float(optimize.brentq(pw, 1e-6, 20 * se)), float(sp)


def compare(a, b, ra=None, rb=None):
    p, tot = perm_p(a, b); d = np.array(a) - np.array(b); sf, nsf = signflip_p(d) if len(a) == len(b) else (None, None)
    return dict(diff=float(np.mean(a) - np.mean(b)), p=p, n_splits=tot, hedges_g=hedges_g(a, b), paired_diffs=[round(float(x), 3) for x in d], paired_positive=int((d > 0).sum()), signflip_p=sf, n_signs=nsf)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=f"{PQ}/q_result.json"); a = ap.parse_args()
    R = {arm: {} for arm in ARMS}; notes = []
    for arm in ARMS:
        for s in SEEDS:
            r, why = load_run(arm, s)
            if r is None: notes.append(why)
            else: R[arm][s] = r
    res = dict(notes=notes, runs={arm: {s: R[arm][s] for s in R[arm]} for arm in ARMS}, prereg_sha256=open("/storage/dd25007/AAS-ideas-q/reports/phaseQ_prereg.sha256.txt").read().split()[0],
               addendum1_sha256=open("/storage/dd25007/AAS-ideas-q/reports/phaseQ_prereg_addendum1.sha256.txt").read().split()[0])
    complete = all(len(R[arm]) == 8 for arm in ARMS)
    res["complete"] = complete
    for arm in ARMS: print(arm, "macro", {s: round(R[arm][s]["macro"], 3) for s in R[arm]}, "attempts", {s: R[arm][s]["attempts"] for s in R[arm]})
    # sanity: the old 4+4 references vs the figures in the Phase W / G1 reports
    ref = dict(C0=[56.204, 55.901, 56.160, 56.508], M_FU=[59.412, 58.968, 59.304, 59.632], Q30=[59.883, 59.581, 60.542, 61.148])
    res["reference_check_vs_earlier_reports"] = {arm: [round(R[arm][s]["macro"] - ref[arm][s], 3) for s in range(4) if s in R[arm]] for arm in ARMS}
    print("reference check (this extraction - earlier report, pp):", res["reference_check_vs_earlier_reports"])
    if complete:
        M = {arm: [R[arm][s]["macro"] for s in SEEDS] for arm in ARMS}; m = {arm: float(np.mean(M[arm])) for arm in ARMS}; sd = {arm: float(np.std(M[arm], ddof=1)) for arm in ARMS}
        res["macro"] = dict(per_seed=M, mean=m, sd=sd, micro={arm: [R[arm][s]["micro"] for s in SEEDS] for arm in ARMS})
        cmp_ = {"Q30_vs_M_FU": compare(M["Q30"], M["M_FU"]), "M_FU_vs_C0": compare(M["M_FU"], M["C0"]), "Q30_vs_C0": compare(M["Q30"], M["C0"])}
        for k, (x, y) in {"Q30_vs_M_FU": ("Q30", "M_FU"), "M_FU_vs_C0": ("M_FU", "C0"), "Q30_vs_C0": ("Q30", "C0")}.items(): cmp_[k]["mde80"], cmp_[k]["pooled_sd"] = mde80(M[x], M[y])
        res["tests"] = cmp_
        # N_s of seeds 4-7 = C0's own pairs
        N = {s: (CAP[s] if s < 4 else R["C0"][s]["pairs"]) for s in SEEDS}; res["N_s"] = N
        for arm in ("M_FU", "Q30"):
            for s in SEEDS: R[arm][s]["cap"] = N[s]
        pairs_q = {s: R["Q30"][s]["pairs"] for s in SEEDS}; pairs_ok = all(pairs_q[s] <= N[s] for s in SEEDS); res["pairs_Q30"] = dict(pairs=pairs_q, N=N, ok=pairs_ok, all_arms_le_cap={arm: all(R[arm][s]["pairs"] <= N[s] for s in SEEDS) for arm in ARMS})
        t = cmp_["Q30_vs_M_FU"]
        verdict = "Q30-CONFIRMED" if (t["diff"] >= 0.5 and t["p"] <= PMIN and pairs_ok) else ("Q30-WORSE" if (t["diff"] <= -0.5 and t["p"] <= PMIN) else "NOT CONFIRMED")
        unq = [R["Q30"][s]["macro"] for s in SEEDS if R["Q30"][s]["attempts"] == 1]; unm = [R["M_FU"][s]["macro"] for s in SEEDS if R["M_FU"][s]["attempts"] == 1]
        rob = dict(Q30_uninterrupted_seeds=[s for s in SEEDS if R["Q30"][s]["attempts"] == 1], M_FU_uninterrupted_seeds=[s for s in SEEDS if R["M_FU"][s]["attempts"] == 1], n_Q30=len(unq), n_M_FU=len(unm))
        if unq and unm: rob.update(diff=float(np.mean(unq) - np.mean(unm)), mean_Q30=float(np.mean(unq)), mean_M_FU=float(np.mean(unm)), holds=bool(np.mean(unq) - np.mean(unm) >= 0.5), p_descriptive=perm_p(unq, unm)[0] if len(unq) + len(unm) <= 22 else None)
        else: rob.update(diff=None, holds=False, note="not evaluable: an arm has no uninterrupted run")
        res["readings"] = dict(Q30_reading=verdict, robustness=rob, ADOPT_Q30=bool(verdict == "Q30-CONFIRMED" and rob["holds"]))
        ds = sorted(R["C0"][0]["per_dataset"]); PD = {arm: {k: [R[arm][s]["per_dataset"][k] for s in SEEDS] for k in ds} for arm in ARMS}
        res["per_dataset"] = dict(mean={arm: {k: float(np.mean(PD[arm][k])) for k in ds} for arm in ARMS}, sd={arm: {k: float(np.std(PD[arm][k], ddof=1)) for k in ds} for arm in ARMS}, values=PD)
        grp = lambda arm, ks: float(np.mean([np.mean(PD[arm][k]) for k in ks])); oth = [k for k in ds if k not in TURT]
        res["turtles_vs_other"] = {arm: dict(turtles=grp(arm, TURT), other9=grp(arm, oth)) for arm in ARMS}
        res["turtles_vs_other"]["Q30_minus_M_FU"] = dict(turtles=grp("Q30", TURT) - grp("M_FU", TURT), other9=grp("Q30", oth) - grp("M_FU", oth))
        # per round, 8 seeds pooled
        rt = {}
        for arm in ("M_FU", "Q30"):
            rt[arm] = []
            for r in range(4):
                q = sum(R[arm][s]["rounds"][r]["asked"] for s in SEEDS); sm = sum(R[arm][s]["rounds"][r]["same"] for s in SEEDS); mg = sum(R[arm][s]["rounds"][r]["units_before"] - R[arm][s]["rounds"][r]["units_after"] for s in SEEDS)
                rt[arm].append(dict(round=r + 1, epoch=[10, 20, 30, 40][r], questions=q, same=sm, same_rate=sm / q, units_merged_away=mg))
        res["per_round"] = rt
        qs = {}
        for arm in ("M_FU", "Q30"):
            c = collections.Counter(); tot = 0
            for s in SEEDS:
                for f in glob.glob(f"{rd(arm, s)}/logs/merge_fuse/questions_epoch*.jsonl"):
                    for l in open(f): q = json.loads(l); c[q["dataset"]] += 1; tot += 1
            qs[arm] = dict(counts=dict(c), total=tot)
        res["question_share"] = qs
        plans = {s: json.load(open(f"{rd('Q30', s)}/plan.json")) for s in range(4, 8) if os.path.exists(f"{rd('Q30', s)}/plan.json")}; res["Q30_plan_seeds4_7"] = plans
    os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(res, open(a.out, "w"), indent=1, default=float); print("->", a.out)
    if complete: print(json.dumps(dict(readings=res["readings"], tests=res["tests"]), indent=1, default=float))


if __name__ == "__main__": main()
