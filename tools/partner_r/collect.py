"""Phase R collect: the pre-registered readings (reports/phaseR_prereg.md "Readings" + addendum 1 section 6) applied mechanically.
Comparators (seeds 0-3): C0 = E1 / Phase Q's C0 (read from /bhallukah/dd25007/phaseQ/q_result.json), Q30 = Phase W's Q30 (same file), SKY-256 seed 0 = the existing 63.06 run (tools/fragment_sim/ref_metrics).
New runs: /bhallukah/dd25007/phaseR/runs/<ARM>/s<S> (FINISHED only).  Macro / micro = the epoch-49 evaluation block (evaluation_metrics_50.json / micro_metrics_50.json of the run).
usage: collect.py [--out /bhallukah/dd25007/phaseR/r_result.json] [--interim]   (--interim: seed 0 only, descriptive, no tests)"""
import argparse, collections, datetime, glob, itertools, json, os, re, sys
import numpy as np
from scipy import stats as sps, optimize

PR = os.environ.get("PHASER_ROOT", "/bhallukah/dd25007/phaseR"); QJ = "/bhallukah/dd25007/phaseQ/q_result.json"
REF_SKY = "/storage/dd25007/AAS-ideas-r/tools/fragment_sim/ref_metrics/skyline_evaluation_metrics_50.json"; SKY0_MICRO = 68.99      # micro of the 63.06 run: H1 report (skyline50 63.06 / 68.99); its micro_metrics JSON is not on disk
CAP = {0: 67358, 1: 68413, 2: 66129, 3: 67358}
TURT = ["AmvrakikosTurtles", "ReunionTurtles", "SouthernProvinceTurtles", "ZakynthosTurtles"]
NEW = ["C0CUT", "SKY256", "SKYSQ", "C0SQ", "Q30SQ", "Q45", "FRONT30"]; ALL = ["C0", "Q30", "SKY256", "SKYSQ", "C0CUT", "C0SQ", "Q30SQ", "Q45", "FRONT30"]
NAME = {"C0": "C0", "Q30": "Q30", "SKY256": "SKY-256", "SKYSQ": "SKY-SQ", "C0CUT": "C0-cut30", "C0SQ": "C0-SQ", "Q30SQ": "Q30-SQ", "Q45": "Q45", "FRONT30": "FRONT30", "GSUP": "G-sup (SKY-256 s0 rerun)"}
SEEDS_OF = {"SKY256": (1, 2, 3)}; PMIN = 0.0286


def attempts(d): return sorted(glob.glob(f"{d}/attempt_*.log"), key=lambda f: int(re.findall(r"attempt_(\d+)", f)[0]))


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


def hours(files):
    dur = 0.0
    for f in files:
        L = [l[:19] for l in open(f, errors="replace") if re.match(r"\d{4}-\d\d-\d\dT", l)]
        if len(L) > 1: dur += (datetime.datetime.fromisoformat(L[-1]) - datetime.datetime.fromisoformat(L[0])).total_seconds() / 3600
    return dur


def load_run(arm, s):
    d = f"{PR}/runs/{arm}/s{s}"; files = attempts(d)
    if not files or not (os.path.exists(f"{d}/run.done") and open(f"{d}/run.done").read().strip() == "FINISHED"): return None
    ev = f"{d}/logs/wildlife/combined/evaluation"; e = json.load(open(f"{ev}/evaluation_metrics_50.json")); m = json.load(open(f"{ev}/micro_metrics_50.json"))
    ds = json.load(open(f"{d}/dataset_order.json")) if os.path.exists(f"{d}/dataset_order.json") else None
    rec = records(files); rr, cut = rounds(files); plan = json.load(open(f"{d}/plan.json")) if os.path.exists(f"{d}/plan.json") else {}
    r = dict(arm=arm, seed=s, dir=d, macro=100 * float(np.mean(e["mAP"])), micro=100 * m["mAP"], mAP_list=[100 * x for x in e["mAP"]], pairs=int(rec[-1]["consumed_total"]) if rec else None,
             attempts=len(files), tracebacks=sum(open(f, errors="replace").read().count("Traceback") for f in files), rounds=rr, merge_questions=sum(x["asked"] for x in rr), cut=(cut or {}).get("cut"),
             cycles=[(c["epoch"], c["consumed_total"]) for c in rec], plan={k: plan.get(k) for k in ("N", "Q", "q_rounds", "warmup", "refit", "cap_note", "shares", "cycle0_consam_draw")}, compute_hours=hours(files))
    r["consam_pairs"] = (r["pairs"] - r["merge_questions"]) if r["pairs"] is not None else None
    w = f"{d}/wrapper.log"
    if os.path.exists(w):
        L = [l.split()[0] for l in open(w) if re.match(r"\d{4}-\d\d-\d\dT", l)]; r["wall_hours"] = (datetime.datetime.fromisoformat(L[-1]) - datetime.datetime.fromisoformat(L[0])).total_seconds() / 3600
    if os.path.exists(f"{d}/cmd.txt"): r["cards"] = sorted(set(re.findall(r"\bgpu=(\d+)", open(f"{d}/cmd.txt").read())))
    if os.path.exists(f"{d}/vram.csv"): r["vram_peak_mib"] = max(int(float(l.split(",")[1])) for l in open(f"{d}/vram.csv") if "," in l)
    if os.path.exists(f"{d}/embed_gate.json"): r["embed_gate"] = json.load(open(f"{d}/embed_gate.json"))
    r["best_is_last"] = None
    return r


def old_runs():
    Q = json.load(open(QJ))["runs"]; out = {"C0": {}, "Q30": {}}
    for arm in out:
        for s in range(4):
            x = Q[arm][str(s)]; out[arm][s] = dict(arm=arm, seed=s, macro=x["macro"], micro=x["micro"], mAP_list=[x["per_dataset"][k] for k in sorted(x["per_dataset"])], per_dataset=x["per_dataset"], pairs=x["pairs"], attempts=x["attempts"],
                rounds=x["rounds"], merge_questions=x["merge_questions"], cut=(x["cut"] or {}).get("cut") if isinstance(x["cut"], dict) else x["cut"], consam_pairs=x["pairs"] - x["merge_questions"], compute_hours=x.get("compute_hours_sum_of_attempts"), cards=x.get("cards"), vram_peak_mib=x.get("vram_peak_mib"), source="Phase Q q_result.json (E1 / Phase W logs)")
    return out


# ---- statistics (as Phase Q) -----------------------------------------------------------------------------------------------------------------------------------------
def perm_p(a, b):
    x = np.array(list(a) + list(b), float); n = len(a); obs = abs(np.mean(a) - np.mean(b)); tot = cnt = 0
    for idx in itertools.combinations(range(len(x)), n):
        m = np.zeros(len(x), bool); m[list(idx)] = True; tot += 1; cnt += abs(x[m].mean() - x[~m].mean()) >= obs - 1e-12
    return cnt / tot, tot


def hedges_g(a, b):
    a, b = np.array(a, float), np.array(b, float); sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / sp * (1 - 3 / (4 * (len(a) + len(b)) - 9))) if sp > 0 else float("nan")


def compare(a, b):
    p, tot = perm_p(a, b); d = np.array(a) - np.array(b)
    return dict(diff=float(np.mean(a) - np.mean(b)), p=p, n_splits=tot, hedges_g=hedges_g(a, b), paired_diffs=[round(float(x), 3) for x in d], paired_positive=int((d > 0).sum()))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=f"{PR}/r_result.json"); ap.add_argument("--interim", action="store_true"); a = ap.parse_args()
    R = old_runs(); notes = []
    for arm in NEW + ["GSUP"]:
        R[arm] = {}
        for s in ((0,) if arm == "GSUP" else SEEDS_OF.get(arm, range(4))):
            r = load_run(arm, s)
            if r is None: notes.append(f"{arm} s{s}: not finished")
            else: R[arm][s] = r
    ref = json.load(open(REF_SKY)); ds_names = sorted(R["C0"][0]["per_dataset"])
    R["SKY256"][0] = dict(arm="SKY256", seed=0, macro=100 * float(np.mean(ref["mAP"])), micro=SKY0_MICRO, mAP_list=[100 * x for x in ref["mAP"]], pairs=None, attempts=None, rounds=[], merge_questions=0, cut=None, source="existing 63.06 run (H1 skyline50, repo 4306b10); micro from the H1 report")
    for arm in R:
        for s, r in R[arm].items():
            if "per_dataset" not in r: r["per_dataset"] = dict(zip(ds_names, r["mAP_list"]))
    res = dict(notes=notes, runs={arm: {s: R[arm][s] for s in sorted(R[arm])} for arm in R}, prereg_sha256=open("/storage/dd25007/AAS-ideas-r/reports/phaseR_prereg.sha256.txt").read().split()[0],
               addendum1_sha256=open("/storage/dd25007/AAS-ideas-r/reports/phaseR_prereg_addendum1.sha256.txt").read().split()[0])
    for arm in ALL + ["GSUP"]: print(f"{arm:8s} macro", {s: round(R[arm][s]["macro"], 3) for s in sorted(R[arm])}, "attempts", {s: R[arm][s].get("attempts") for s in sorted(R[arm])})
    full = lambda arm: sorted(R[arm]) == (sorted(SEEDS_OF.get(arm, range(4))) if arm != "SKY256" else [0, 1, 2, 3])
    M = {arm: [R[arm][s]["macro"] for s in sorted(R[arm])] for arm in R}; res["complete"] = {arm: full(arm) for arm in ALL}
    N = {s: CAP[s] for s in range(4)}; Nsq = {s: R["C0SQ"][s]["pairs"] for s in R["C0SQ"]}; res["N_s"] = N; res["N_s_sq"] = Nsq
    res["macro"] = {arm: dict(per_seed={s: R[arm][s]["macro"] for s in sorted(R[arm])}, mean=float(np.mean(M[arm])) if M[arm] else None, sd=float(np.std(M[arm], ddof=1)) if len(M[arm]) > 1 else None) for arm in R}
    if a.interim:
        json.dump(res, open(a.out, "w"), indent=1, default=float); print("-> (interim)", a.out); return
    T = {}; verd = {}
    pairs_le = lambda arm, cap: all(R[arm][s]["pairs"] <= cap[s] for s in sorted(R[arm]))
    if full("Q30") and full("C0CUT"):
        t = compare(M["Q30"], M["C0CUT"]); t["pairs_ok"] = True; T["Q30_vs_C0CUT"] = t; verd["QUESTIONS-NOT-CUT-L0"] = dict(**t, verdict=("YES" if (t["diff"] >= 0.80 and t["p"] <= PMIN) else "NO"), descriptive_C0CUT_minus_C0=compare(M["C0CUT"], M["C0"]))
    if full("C0SQ") and full("Q30SQ"):
        t = compare(M["Q30SQ"], M["C0SQ"]); ok = pairs_le("Q30SQ", Nsq); t["pairs_le_Nsq"] = ok; T["Q30SQ_vs_C0SQ"] = t; verd["SQ-WIN"] = dict(**t, verdict=("YES" if (t["diff"] >= 0.80 and t["p"] <= PMIN and ok) else "NO"))
    for arm in ("Q45", "FRONT30"):
        if full(arm):
            t = compare(M[arm], M["Q30"]); ok = pairs_le(arm, N); t["pairs_le_N"] = ok; T[f"{arm}_vs_Q30"] = t
            v = "ADOPT" if (t["diff"] >= 0.80 and t["p"] <= PMIN and ok) else ("WORSE" if (t["diff"] <= -0.5 and t["p"] < 0.05) else "NO DIFFERENCE DETECTED"); verd[arm] = dict(**t, verdict=v)
    if "Q45" in verd and "FRONT30" in verd: verd["BOTH-ADOPT"] = bool(verd["Q45"]["verdict"] == "ADOPT" and verd["FRONT30"]["verdict"] == "ADOPT")
    # descriptive comparisons
    for x, y in (("C0CUT", "C0"), ("Q30", "C0"), ("C0SQ", "C0"), ("Q30SQ", "C0SQ"), ("SKYSQ", "SKY256"), ("Q45", "C0"), ("FRONT30", "C0")):
        if full(x) and full(y): T[f"{x}_vs_{y}"] = compare(M[x], M[y])
    res["tests"] = T; res["readings"] = verd
    # CEILING (descriptive)
    ce = {}
    for rec, sky, c0, q in (("256x128", "SKY256", "C0", "Q30"), ("sq224", "SKYSQ", "C0SQ", "Q30SQ")):
        if full(sky) and full(c0) and full(q):
            S, C, Qm = np.mean(M[sky]), np.mean(M[c0]), np.mean(M[q]); ce[rec] = dict(sky_mean=float(S), sky_sd=float(np.std(M[sky], ddof=1)), c0_mean=float(C), q30_mean=float(Qm), gap_c0=float(S - C), gap_q30=float(S - Qm), share_closed=float((Qm - C) / (S - C)),
                per_dataset={k: dict(sky=float(np.mean([R[sky][s]["per_dataset"][k] for s in R[sky]])), c0=float(np.mean([R[c0][s]["per_dataset"][k] for s in R[c0]])), q30=float(np.mean([R[q][s]["per_dataset"][k] for s in R[q]]))) for k in ds_names})
    res["ceiling"] = ce
    # per dataset (mean of 4), turtles vs other nine
    PD = {arm: {k: [R[arm][s]["per_dataset"][k] for s in sorted(R[arm])] for k in ds_names} for arm in R if R[arm]}
    res["per_dataset"] = dict(mean={arm: {k: float(np.mean(v)) for k, v in PD[arm].items()} for arm in PD}, sd={arm: {k: (float(np.std(v, ddof=1)) if len(v) > 1 else None) for k, v in PD[arm].items()} for arm in PD})
    oth = [k for k in ds_names if k not in TURT]; res["turtles_vs_other"] = {arm: dict(turtles=float(np.mean([np.mean(PD[arm][k]) for k in TURT])), other9=float(np.mean([np.mean(PD[arm][k]) for k in oth]))) for arm in PD}
    # per round pooled
    rt = {}
    for arm in ("Q30", "Q45", "FRONT30", "Q30SQ"):
        if not R[arm] or any(len(R[arm][s]["rounds"]) != 4 for s in R[arm]): continue
        rt[arm] = []
        for r in range(4):
            q = sum(R[arm][s]["rounds"][r]["asked"] for s in R[arm]); sm = sum(R[arm][s]["rounds"][r]["same"] for s in R[arm]); mg = sum(R[arm][s]["rounds"][r]["units_before"] - R[arm][s]["rounds"][r]["units_after"] for s in R[arm])
            rt[arm].append(dict(round=r + 1, epoch=[10, 20, 30, 40][r], questions=q, same=sm, same_rate=sm / q if q else None, units_merged_away=mg))
    res["per_round"] = rt
    res["g_sup"] = json.load(open(f"{PR}/gates/g_sup.json")) if os.path.exists(f"{PR}/gates/g_sup.json") else None
    res["r1"] = json.load(open(f"{PR}/r1.json")) if os.path.exists(f"{PR}/r1.json") else None
    res["labelq"] = os.path.exists(f"{PR}/labelq.json")
    json.dump(res, open(a.out, "w"), indent=1, default=float); print("->", a.out); print(json.dumps(verd, indent=1, default=float))


if __name__ == "__main__": main()
