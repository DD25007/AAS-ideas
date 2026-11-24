"""Phase UB collect: every finished run of Part 1 / Part 1 oracle-K / Part 2, the statistics and the readings of the prereg ("Readings"), applied mechanically.  CPU only.
Macro / micro: <run>/eval_external.json (macro_mAP over the 13 datasets, closed queries, final-epoch model, x100) and <run>/eval/evaluation_metrics_*.json (per dataset).
Comparators of our repo (Phase R, seeds 0-3, not rerun): C0-SQ (SpCL + AAS), SKY-SQ; NOD-Q30-SQ = our own part2/spcl/sq224/nodq30 runs (addendum 2) from /bhallukah/dd25007/phaseR/r_result.json; SpCL-USL-SQ = our own Part 1 SpCL runs.
Tests: exact two-sided permutation test, 4 + 4 (minimum p 0.0286), Hedges g.  Three-way rule: BETTER if diff >= +0.80 and p <= 0.0286, WORSE if <= -0.80 and p <= 0.0286, else NO DIFFERENCE DETECTED.
Output <UB>/ub_result.json.   usage: collect.py [--out FILE]"""
import os, sys, re, json, glob, itertools, datetime, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import jobs as J
UB = J.UB; PR = "/bhallukah/dd25007/phaseR/r_result.json"; REPO = os.path.dirname(os.path.dirname(HERE)); PMIN = 0.0286 + 1e-9; MDE = 0.80
BASES = list(J.BASES); SEEDS = (0, 1, 2, 3); TURT = ["AmvrakikosTurtles", "ReunionTurtles", "SouthernProvinceTurtles", "ZakynthosTurtles"]
TABLE1 = dict(pplr=51.23, purification=51.15, ice=48.70, rtmem=48.00, clustercontrast=45.92, spcl=44.95, spcl_aas=56.14, threec=None)       # AAS (AAAI-26) Table 1, mean mAP over the 13 datasets (prereg)
NAME = dict(clustercontrast="ClusterContrast", ice="ICE", pplr="PPLR", purification="PurificationReID", rtmem="RTMem", threec="3C", spcl="SpCL USL (ours)")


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
    return dict(diff=float(np.mean(a) - np.mean(b)), p=float(p), n_splits=tot, hedges_g=hedges_g(a, b), mean_a=float(np.mean(a)), mean_b=float(np.mean(b)), sd_a=float(np.std(a, ddof=1)), sd_b=float(np.std(b, ddof=1)))


def three_way(t):
    return "BETTER" if (t["diff"] >= MDE and t["p"] <= PMIN) else ("WORSE" if (t["diff"] <= -MDE and t["p"] <= PMIN) else "NO DIFFERENCE DETECTED")


def attempts(d): return sorted(glob.glob(f"{d}/attempt_*.log") + glob.glob(f"{d}/stage_*/attempt_*.log"), key=lambda f: (os.path.dirname(f), int(re.findall(r"attempt_(\d+)", f)[0])))


def hours(files):
    dur = 0.0
    for f in files:
        L = [l[:19] for l in open(f, errors="replace") if re.match(r"\d{4}-\d\d-\d\dT", l)]
        if len(L) > 1: dur += (datetime.datetime.fromisoformat(L[-1]) - datetime.datetime.fromisoformat(L[0])).total_seconds() / 3600
    return dur


def records(files):
    by = {}
    for f in files:
        for l in open(f, errors="replace"):
            if "[record] " in l:
                try: r = json.loads(l.split("[record] ", 1)[1])
                except Exception: continue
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


def load_run(part, base, recipe, mode, s):
    d = J.run_dir(part, base, recipe, mode, s)
    if not (os.path.exists(f"{d}/run.done") and open(f"{d}/run.done").read().strip() == "FINISHED") or not os.path.exists(f"{d}/eval_external.json"): return None
    ee = json.load(open(f"{d}/eval_external.json")); ev = sorted(glob.glob(f"{d}/eval/evaluation_metrics_*.json")); mi = sorted(glob.glob(f"{d}/eval/micro_metrics_*.json"))
    files = attempts(d); rec = records(files); rr, cut = rounds(files); wl = f"{d}/wrapper.log"
    r = dict(part=part, base=base, recipe=recipe, mode=mode, seed=s, dir=d, macro=float(ee["macro_mAP"]), micro=100 * json.load(open(mi[-1]))["mAP"] if mi else None,
             mAP_list=[100 * x for x in json.load(open(ev[-1]))["mAP"]] if ev else None, ckpt_epoch=ee.get("ckpt_epoch"), attempts=len(files), tracebacks=sum(open(f, errors="replace").read().count("Traceback") for f in files),
             pairs=int(rec[-1]["consumed_total"]) if rec else None, cycles=[(c["epoch"], c["consumed_total"]) for c in rec], rounds=rr, merge_questions=sum(x["asked"] for x in rr), cut=(cut or {}).get("cut"), compute_hours=hours(files))
    if os.path.exists(wl):
        L = [l.split()[0] for l in open(wl) if re.match(r"\d{4}-\d\d-\d\dT", l)]
        if L: r["wall_hours"] = (datetime.datetime.fromisoformat(L[-1]) - datetime.datetime.fromisoformat(L[0])).total_seconds() / 3600
        W = open(wl).read(); r["cards"] = sorted(set(re.findall(r"\bcard (\d)\b", W))); r["wrapper_attempt_exits"] = re.findall(r"(attempt\d+:\w+) exit (\d+)", W)
        r["moves"] = len(re.findall(r"moves from card", W)); r["resumed"] = len(re.findall(r"\[ub-resume\] loaded", "".join(open(f, errors="replace").read() for f in files)))
    if r["compute_hours"] < 0.01 and r.get("wall_hours"): r["compute_hours"] = r["wall_hours"]; r["compute_hours_source"] = "wrapper wall clock (the attempt logs carry no timestamps)"
    if os.path.exists(f"{d}/vram.csv"): r["vram_peak_mib"] = max(int(float(l.split(",")[1])) for l in open(f"{d}/vram.csv") if "," in l)
    if os.path.exists(f"{d}/plan.json"): r["plan"] = json.load(open(f"{d}/plan.json"))
    # addendum 2: the DINOv2 guard log of every attempt: `[nod-guard] DINO_ACCESS=<n> final` (and one per question round); "pre-addendum" = a run (or attempt) that started before the guard existed
    txt = "".join(open(f, errors="replace").read() for f in files); fin = re.findall(r"\[nod-guard\] DINO_ACCESS=(\d+) final", txt); rnd = re.findall(r"\[nod-guard\] DINO_ACCESS=(\d+) epoch=", txt)
    cmdtxt = open(f"{d}/cmd.txt", errors="replace").read() if os.path.exists(f"{d}/cmd.txt") else ""
    code_path = mode in ("off", "aas", "gt") and "[dino-cache]" not in txt and "--merge-queries" not in cmdtxt and "dino" not in cmdtxt.lower()          # addendum 2a: code-path evidence for a pre-guard run in a mode that cannot reach DINOv2 code
    r["guard"] = dict(code_path_verified=bool(code_path), final_lines=len(fin), final_values=sorted(set(fin)), round_lines=len(rnd), round_values=sorted(set(rnd)), installed="[nod-guard] installed" in txt,
                      dino_access_zero=bool(fin) and set(fin) == {"0"} and set(rnd) <= {"0"}, pre_addendum=not fin)
    g = r["guard"]; g["status"] = "DINO_ACCESS=0 logged" if g["dino_access_zero"] else ("pre-guard, code-path verified" if (g["pre_addendum"] and code_path) else "NOT ADMISSIBLE (no guard log, no code-path evidence)")
    if mode == "nodq30" and not g["dino_access_zero"]: g["status"] = "EXCLUDED: nodq30 without DINO_ACCESS=0 logged (mandatory, addendum 2a)"
    kf = glob.glob(f"{d}/K_per_epoch.json")
    if kf: r["K_per_epoch"] = json.load(open(kf[0]))
    return r


def phase_r():
    R = json.load(open(PR))["runs"]; out = {}
    for arm, nm in (("C0SQ", "C0-SQ"), ("SKYSQ", "SKY-SQ")):          # Phase R's Q30-SQ (with DINOv2) is no longer a comparator (addendum 2)
        out[nm] = {int(s): dict(macro=x["macro"], micro=x["micro"], per_dataset=x["per_dataset"], pairs=x.get("pairs"), merge_questions=x.get("merge_questions")) for s, x in R[arm].items()}
    return out


def main():
    out_f = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else f"{UB}/ub_result.json"
    runs = {}; notes = []
    def put(part, base, recipe, mode, s):
        r = load_run(part, base, recipe, mode, s); key = f"{part}/{base}/{recipe}/{mode}"
        if r is None: notes.append(f"{key}/s{s}: not finished"); return
        if r["guard"]["status"].startswith(("EXCLUDED", "NOT ADMISSIBLE")): notes.append(f"{key}/s{s}: {r['guard']['status']}"); return
        runs.setdefault(key, {})[s] = r
    for b in ["spcl"] + BASES:
        for rc in J.RECIPES:
            if b == "spcl" and rc != "sq224": continue
            for s in SEEDS: put("part1", b, rc, "off", s)
    for s in SEEDS: put("part1k", "threec", "sq224", "off", s)
    sel = json.load(open(f"{UB}/part1_selection.json")) if os.path.exists(f"{UB}/part1_selection.json") else None
    P2 = sel["selected"] if sel else []; OTH = sel.get("others", []) if sel else []          # owner addendum 1: B-AAS and B-SKY on every other runnable base too
    for b in P2:
        for m in ("aas", "nodq30", "gt"):
            for s in SEEDS: put("part2", b, "sq224", m, s)
    for s in SEEDS: put("part2", "spcl", "sq224", "nodq30", s)          # NOD-Q30-SQ (addendum 2): the DINOv2-free SpCL comparator
    for b in OTH:
        for m in ("aas", "gt"):
            for s in SEEDS: put("part2", b, "sq224", m, s)
    cmp_ = phase_r(); ds_names = sorted(next(iter(cmp_["C0-SQ"].values()))["per_dataset"]); M = lambda key: [runs[key][s]["macro"] for s in sorted(runs.get(key, {}))]; full = lambda key: sorted(runs.get(key, {})) == list(SEEDS)
    for key in runs:
        for s, r in runs[key].items():
            if r.get("mAP_list"): r["per_dataset"] = dict(zip(ds_names, r["mAP_list"]))
    res = dict(notes=notes, selection=sel, runs={k: {s: v for s, v in d.items()} for k, d in runs.items()}, phaseR=cmp_)
    # hashes
    rd = f"{REPO}/reports"; res["prereg_sha256"] = {n: open(f"{rd}/{n}").read().split()[0] for n in sorted(os.listdir(rd)) if n.startswith("phaseUB_prereg") and n.endswith("sha256.txt")}
    # Part 1 table
    t1 = {}
    for b in ["spcl"] + BASES:
        for rc in J.RECIPES:
            key = f"part1/{b}/{rc}/off"
            if key in runs and runs[key]:
                m = M(key); t1[f"{b}/{rc}"] = dict(n=len(m), mean=float(np.mean(m)), sd=float(np.std(m, ddof=1)) if len(m) > 1 else None, micro_mean=float(np.mean([runs[key][s]["micro"] for s in runs[key]])), per_seed={s: runs[key][s]["macro"] for s in sorted(runs[key])},
                                                    complete=full(key), table1=TABLE1.get(b), vs_table1=(float(np.mean(m)) - TABLE1[b]) if TABLE1.get(b) and rc == "256x128" else None,
                                                    flag_5pp=bool(TABLE1.get(b) and rc == "256x128" and abs(np.mean(m) - TABLE1[b]) > 5.0),
                                                    compute_hours_mean=float(np.mean([runs[key][s]["compute_hours"] for s in runs[key]])), vram_peak_mib=max(runs[key][s].get("vram_peak_mib", 0) for s in runs[key]))
    res["part1"] = t1
    # BASE-VS-SPCL
    bv = {}
    sp = "part1/spcl/sq224/off"
    for b in BASES:
        key = f"part1/{b}/sq224/off"
        if full(key) and full(sp): t = compare(M(key), M(sp)); t["verdict"] = three_way(t); bv[b] = t
    res["BASE-VS-SPCL"] = bv
    # readings of Part 2
    rd_ = {}
    if full(sp) and "C0-SQ" in cmp_:
        C0 = [cmp_["C0-SQ"][s]["macro"] for s in SEEDS]; t = compare(C0, M(sp)); t["verdict"] = "HELPS" if (t["diff"] >= MDE and t["p"] <= PMIN) else "NO HELP DETECTED"; rd_["AAS-HELPS-SPCL"] = t
        if full("part2/spcl/sq224/nodq30"):
            t2 = compare(M("part2/spcl/sq224/nodq30"), C0); t2["verdict"] = "YES" if (t2["diff"] >= MDE and t2["p"] <= PMIN) else "NO"; rd_["NODQ30-ON-SPCL"] = t2
    for b in P2 + OTH:
        k0, ka, kq, kg = (f"part1/{b}/sq224/off", f"part2/{b}/sq224/aas", f"part2/{b}/sq224/nodq30", f"part2/{b}/sq224/gt"); x = {}; kn = "part2/spcl/sq224/nodq30"
        if full(k0) and full(ka):
            t = compare(M(ka), M(k0)); t["verdict"] = "HELPS" if (t["diff"] >= MDE and t["p"] <= PMIN) else "NO HELP DETECTED"; x["AAS-HELPS-B"] = t
            t = compare(M(ka), [cmp_["C0-SQ"][s]["macro"] for s in SEEDS]); t["verdict"] = three_way(t); x["BASE-UNDER-AL"] = t
        if full(kq) and full(kn):
            t = compare(M(kq), M(kn)); t["verdict"] = three_way(t); x["BASE-UNDER-NODQ30"] = t
        if full(kq) and full(ka):
            Ns = {s: runs[ka][s]["pairs"] for s in SEEDS}; ok = all(runs[kq][s]["pairs"] is not None and runs[kq][s]["pairs"] <= Ns[s] for s in SEEDS)
            t = compare(M(kq), M(ka)); t["pairs_le_N_every_seed"] = ok; t["verdict"] = "YES" if (t["diff"] >= MDE and t["p"] <= PMIN and ok) else "NO"; x["NODQ30-ON-B"] = t
        if full(k0) and full(kg):
            b0, sky = np.mean(M(k0)), np.mean(M(kg)); x["gap_closed"] = {}
            if sky > b0:
                for nm, kk in (("AAS", ka), ("NODQ30", kq)):
                    if full(kk): x["gap_closed"][nm] = float((np.mean(M(kk)) - b0) / (sky - b0))
            if full(sp) and all(len(cmp_[n]) == 4 for n in ("C0-SQ", "SKY-SQ")):
                s0, sk = np.mean(M(sp)), np.mean([cmp_["SKY-SQ"][s]["macro"] for s in SEEDS]); x["gap_closed_spcl"] = {"AAS": float((np.mean([cmp_["C0-SQ"][s]["macro"] for s in SEEDS]) - s0) / (sk - s0))}
                if full(kn): x["gap_closed_spcl"]["NODQ30"] = float((np.mean(M(kn)) - s0) / (sk - s0))
        if full(k0) and full(kg):
            u, g_ = np.array(M(k0)), np.array(M(kg)); x["ceiling"] = dict(sky_mean=float(g_.mean()), sky_sd=float(g_.std(ddof=1)), usl_mean=float(u.mean()), room=float(g_.mean() - u.mean()), sky_sq=float(np.mean([cmp_["SKY-SQ"][s]["macro"] for s in SEEDS])))
            if full(ka): a_ = np.array(M(ka)); x["aas_gap_closed"] = dict(ratio_of_means=float((a_.mean() - u.mean()) / (g_.mean() - u.mean())) if g_.mean() > u.mean() else None, mean_over_seeds=float(np.mean((a_ - u) / (g_ - u))) if (g_ > u).all() else None, gain=float(a_.mean() - u.mean()))
        if full(ka): x["pairs_asked_AAS"] = dict(base=float(np.mean([runs[ka][s]["pairs"] for s in SEEDS])), spcl_C0SQ=float(np.mean([cmp_["C0-SQ"][s]["pairs"] for s in SEEDS])))
        if full(kq): x["NODQ30_questions_per_seed"] = {s: runs[kq][s]["merge_questions"] for s in SEEDS}
        rd_[b] = x
    res["readings"] = rd_
    # owner addendum 1: across bases (descriptive, 7 points: the bases with B-AAS and B-SKY + SpCL), Spearman rho only
    def ranks(v):
        v = np.asarray(v, float); o = np.argsort(v); r = np.empty(len(v)); r[o] = np.arange(len(v)); 
        for u_ in np.unique(v): r[v == u_] = r[v == u_].mean()
        return r
    def rho(a, b): return float(np.corrcoef(ranks(a), ranks(b))[0, 1]) if len(a) >= 3 else None
    pts = {}
    for b in P2 + OTH:
        x = rd_.get(b, {})
        if "aas_gap_closed" in x: pts[b] = dict(usl=x["ceiling"]["usl_mean"], gain=x["aas_gap_closed"]["gain"], room=x["ceiling"]["room"])
    if full(sp) and all(len(cmp_[n]) == 4 for n in ("C0-SQ", "SKY-SQ")):
        s0 = float(np.mean(M(sp))); pts["spcl"] = dict(usl=s0, gain=float(np.mean([cmp_["C0-SQ"][s]["macro"] for s in SEEDS]) - s0), room=float(np.mean([cmp_["SKY-SQ"][s]["macro"] for s in SEEDS]) - s0))
    ab = dict(points=pts, n=len(pts), note="descriptive; Spearman rho only, no test; needed merges (Phase UB-D) not available here")
    if len(pts) >= 3: ab["rho_gain_vs_usl"] = rho([p["gain"] for p in pts.values()], [p["usl"] for p in pts.values()]); ab["rho_gain_vs_room"] = rho([p["gain"] for p in pts.values()], [p["room"] for p in pts.values()])
    res["across_bases"] = ab
    # 3C oracle K (descriptive)
    ok_ = "part1k/threec/sq224/off"
    if runs.get(ok_) and full("part1/threec/sq224/off"): res["oracleK"] = dict(oracle=M(ok_), labelfree=M("part1/threec/sq224/off"), diff=float(np.mean(M(ok_)) - np.mean(M("part1/threec/sq224/off"))), note="descriptive, outside every reading (the oracle K reads the ground truth)")
    # per dataset (mean) and turtles vs other nine
    oth = [k for k in ds_names if k not in TURT]; PD = {}
    for key, d in runs.items():
        if d and all("per_dataset" in r for r in d.values()): PD[key] = {k: float(np.mean([d[s]["per_dataset"][k] for s in d])) for k in ds_names}
    for nm, d in cmp_.items(): PD[f"phaseR/{nm}"] = {k: float(np.mean([d[s]["per_dataset"][k] for s in d])) for k in ds_names}
    res["per_dataset_mean"] = PD; res["turtles_vs_other9"] = {k: dict(turtles=float(np.mean([v[t] for t in TURT])), other9=float(np.mean([v[o] for o in oth]))) for k, v in PD.items()}
    res["labelq"] = os.path.exists(f"{UB}/labelq.json"); res["compute_hours_total"] = float(sum(r["compute_hours"] for d in runs.values() for r in d.values()))
    json.dump(res, open(out_f, "w"), indent=1, default=float); print("->", out_f, "| runs:", {k: sorted(v) for k, v in runs.items()})
    for k, v in t1.items(): print(f"{k:28s} n={v['n']} mean {v['mean']:.2f} sd {v['sd']}")


main()
