#!/usr/bin/env python3
"""Phase UB: the Part 2 hand-off (prereg addendum 1, item 8).  Idempotent; called by sched.py every 5 minutes.
When EVERY sq224 Part 1 run (spcl and the six bases, seeds 0-3, mode off) has ended, it
  - writes <UB>/part1_selection.json (mean sq224 macro mAP per base over seeds 0-3, the two highest bases, per-run flags);
  - if a selected base is NOT RUNNABLE (a run GAVE_UP / EXIT0_NO_CKPT / POST_FAILED, or fewer than four finished seeds) or had a crash that was not resumed cleanly (an attempt that died after writing a resume file
    and whose successor did not load it), writes <UB>/sched/NEEDS_DECISION.txt and queues nothing;
  - otherwise appends the Part 2 jobs to <UB>/sched/jobs.json: per selected base B-AAS (mode aas), B-NODQ30 (nodq30, DINOv2-free; addendum 2 replaced Q30; depends on the B-AAS run of the same seed and on gates/NOD_OK) and B-SKY (mode gt), recipe sq224, seeds 0-3.
Part 2 jobs carry prio 1 (same as the sq224 Part 1 runs, ahead of the 256x128 runs).
Owner addendum 1 (23 Nov 2026, reports/phaseUB_addendum1.md): for EVERY OTHER base B that is runnable (four sq224 USL runs finished, no unresumed crash, USL mean not more than 5 pp below SpCL-USL-SQ) the arms B-AAS (mode aas) and B-SKY
(mode gt), seeds 0-3, are queued too (no B-NODQ30): prio 1.5 + 0.01 x rank (rank 0 = highest USL mean), i.e. after the two selected bases' arms (prio 1) and before the 256x128 Part 1 runs (prio 2); a skipped base is listed with its reason in
part1_selection.json ("skipped")."""
import os, sys, json, glob, re
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import jobs as J
SD = f"{J.UB}/sched"; BASES = list(J.BASES); SEEDS = (0, 1, 2, 3)
PEAK_FALLBACK = dict(clustercontrast=25000, ice=12000, pplr=14000, purification=25000, rtmem=25000, threec=25000)


def verdict(d, base=None):
    p = f"{d}/run.done"
    if os.path.exists(p): return open(p).read().strip()
    # the base's gate FAILED for real = a failure of its own smoke / hook-off / K check (a False in the flag file).  A flag written because of a transient GLOBAL condition (a gate file missing for a minute, e.g. while a
    # gate directory was moved: 25 Nov 02:40 IST wrote a bogus selection from such flags) does not make its runs "ended".
    fl = f"{J.UB}/gates/FAIL_{base}" if base else None
    if fl and os.path.exists(fl):
        try: d_ = json.loads(open(fl).read().splitlines()[0])
        except Exception: d_ = {}
        if any(d_.get(k) is False for k in ("smoke", "hookoff", "k")): return "NOT_LAUNCHED_GATE_FAILED"
    return None


def macro(d):
    p = f"{d}/eval_external.json"
    return json.load(open(p))["macro_mAP"] if os.path.exists(p) else None


def unresumed_crash(d):
    """an attempt that exited non-zero after it had written a resume file and that NO later attempt of the same stage resumed from (an immediate crash of the next attempt, e.g. an out-of-memory error at start-up, before it
    could load anything, does not count: the next attempt that got that far loaded the file)"""
    bad = []
    for wl in glob.glob(f"{d}/wrapper.log"):
        lines = open(wl, errors="replace").read().splitlines()
        for i, l in enumerate(lines):
            m = re.search(r"(attempt\d+):(\w+) exit (\d+)$", l)
            if not m or m.group(3) == "0": continue
            att, stage = m.group(1), m.group(2); n = int(att[7:])
            cands = glob.glob(f"{d}/attempt_{n}.log") + glob.glob(f"{d}/stage_{stage}/attempt_{n}.log")
            wrote = any("[ub-resume] wrote" in open(f, errors="replace").read() for f in cands) if cands else False
            later = [f for k in range(n + 1, n + 60) for f in glob.glob(f"{d}/attempt_{k}.log") + glob.glob(f"{d}/stage_{stage}/attempt_{k}.log")]
            if wrote and later and not any("[ub-resume] loaded" in open(f, errors="replace").read() for f in later): bad.append(f"{att}:{stage}")
    return bad


def main():
    if os.path.exists(f"{SD}/NEEDS_DECISION.txt") or os.path.exists(f"{J.UB}/part1_selection.json"): return
    runs = {b: [J.run_dir("part1", b, "sq224", "off", s) for s in SEEDS] for b in ["spcl"] + BASES}
    if any(verdict(d, b) is None for b, ds in runs.items() for d in ds): return              # a run has not ended yet
    sel = dict(per_base={}, selected=[])
    for b, ds in runs.items():
        vs = [verdict(d, b) for d in ds]; ms = [macro(d) for d in ds]; fin = [v is not None and v.startswith("FINISHED") and m is not None for v, m in zip(vs, ms)]
        sel["per_base"][b] = dict(verdicts=vs, macros=ms, mean_macro=(sum(ms) / len(ms) if all(fin) else None), n_finished=int(sum(fin)), unresumed_crashes={os.path.basename(d): unresumed_crash(d) for d in ds if unresumed_crash(d)})
    cand = sorted((b for b in BASES if sel["per_base"][b]["mean_macro"] is not None), key=lambda b: -sel["per_base"][b]["mean_macro"])
    sel["selected"] = cand[:2]; sel["note"] = "top two bases by mean sq224 macro (seeds 0-3, hook off); SpCL USL is the comparison, not a candidate"
    json.dump(sel, open(f"{J.UB}/part1_selection.json", "w"), indent=1)
    reasons = []
    if len(cand) < 2: reasons.append(f"only {len(cand)} base(s) have four finished sq224 seeds")
    for b in sel["selected"]:
        pb = sel["per_base"][b]
        if pb["n_finished"] < 4: reasons.append(f"{b}: NOT RUNNABLE ({pb['n_finished']} finished seeds)")
        if pb["unresumed_crashes"]: reasons.append(f"{b}: crash not resumed cleanly {pb['unresumed_crashes']}")
    # a stronger reading of the prereg: also stop when a base that would have been selected is missing seeds (its mean cannot be compared)
    if reasons: open(f"{SD}/NEEDS_DECISION.txt", "w").write("Part 2 NOT queued:\n" + "\n".join(reasons) + "\n"); return
    peaks = json.load(open(f"{J.UB}/gates/peaks.json")) if os.path.exists(f"{J.UB}/gates/peaks.json") else {}
    jobs = json.load(open(f"{SD}/jobs.json")); have = {j["name"] for j in jobs}; new = []
    # owner addendum 1: the other bases (mechanical skip rule), highest USL mean first
    sp_mean = sel["per_base"]["spcl"]["mean_macro"]; sel["others"] = []; sel["skipped"] = {}
    for b in BASES:
        if b in sel["selected"]: continue
        pb = sel["per_base"][b]; why = []
        if pb["n_finished"] < 4: why.append(f"fewer than four cleanly finished sq224 USL runs ({pb['n_finished']})")
        if pb["unresumed_crashes"]: why.append(f"crash not resumed cleanly {pb['unresumed_crashes']}")
        if pb["mean_macro"] is not None and sp_mean is not None and pb["mean_macro"] < sp_mean - 5.0: why.append(f"USL mean {pb['mean_macro']:.2f} is more than 5 pp below SpCL-USL-SQ ({sp_mean:.2f}): likely a broken port")
        if why: sel["skipped"][b] = "; ".join(why)
        else: sel["others"].append(b)
    sel["others"].sort(key=lambda b: -sel["per_base"][b]["mean_macro"]); json.dump(sel, open(f"{J.UB}/part1_selection.json", "w"), indent=1)
    for b in sel["selected"]:
        for s in SEEDS:
            for mode, tag in (("aas", "AAS"), ("nodq30", "NODQ30"), ("gt", "SKY")):
                name = f"P2_{b}_sq224_{tag}_s{s}"
                if name in have: continue
                j = dict(name=name, part="part2", base=b, recipe="sq224", mode=mode, seed=s, peak=peaks.get(b, PEAK_FALLBACK[b]), prio=1, out=J.run_dir("part2", b, "sq224", mode, s))
                if mode == "nodq30": j["deps"] = [f"P2_{b}_sq224_AAS_s{s}"]; j["requires"] = [f"{J.UB}/gates/NOD_OK"]
                new.append(j)
    for rank, b in enumerate(sel["others"]):
        for s in SEEDS:
            for mode, tag in (("aas", "AAS"), ("gt", "SKY")):
                name = f"P2_{b}_sq224_{tag}_s{s}"
                if name in have: continue
                new.append(dict(name=name, part="part2", base=b, recipe="sq224", mode=mode, seed=s, peak=peaks.get(b, PEAK_FALLBACK[b]), prio=round(1.5 + 0.01 * rank, 3), out=J.run_dir("part2", b, "sq224", mode, s)))
    tmp = f"{SD}/jobs.json.tmp"; json.dump(jobs + new, open(tmp, "w"), indent=1); os.replace(tmp, f"{SD}/jobs.json")
    open(f"{SD}/part2_queued.txt", "w").write(f"{len(new)} Part 2 jobs queued: selected {sel['selected']} (AAS, NODQ30, SKY), others {sel['others']} (AAS, SKY); skipped {sel['skipped']}\n")


main()
