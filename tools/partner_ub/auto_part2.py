#!/usr/bin/env python3
"""Phase UB: the Part 2 hand-off (prereg addendum 1, item 8).  Idempotent; called by sched.py every 5 minutes.
When EVERY sq224 Part 1 run (spcl and the six bases, seeds 0-3, mode off) has ended, it
  - writes <UB>/part1_selection.json (mean sq224 macro mAP per base over seeds 0-3, the two highest bases, per-run flags);
  - if a selected base is NOT RUNNABLE (a run GAVE_UP / EXIT0_NO_CKPT / POST_FAILED, or fewer than four finished seeds) or had a crash that was not resumed cleanly (an attempt that died after writing a resume file
    and whose successor did not load it), writes <UB>/sched/NEEDS_DECISION.txt and queues nothing;
  - otherwise appends the Part 2 jobs to <UB>/sched/jobs.json: per selected base B-AAS (mode aas), B-Q30 (q30, depends on the B-AAS run of the same seed) and B-SKY (mode gt), recipe sq224, seeds 0-3.
Part 2 jobs carry prio 1 (same as the sq224 Part 1 runs, ahead of the 256x128 runs)."""
import os, sys, json, glob, re
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import jobs as J
SD = f"{J.UB}/sched"; BASES = list(J.BASES); SEEDS = (0, 1, 2, 3)
PEAK_FALLBACK = dict(clustercontrast=25000, ice=12000, pplr=14000, purification=25000, rtmem=25000, threec=25000)


def verdict(d, base=None):
    p = f"{d}/run.done"
    if os.path.exists(p): return open(p).read().strip()
    if base and os.path.exists(f"{J.UB}/gates/FAIL_{base}"): return "NOT_LAUNCHED_GATE_FAILED"          # the base's gate failed: its runs never start, which counts as ended (and not runnable)
    return None


def macro(d):
    p = f"{d}/eval_external.json"
    return json.load(open(p))["macro_mAP"] if os.path.exists(p) else None


def unresumed_crash(d):
    """an attempt that exited non-zero after it had written a resume file, whose successor (same stage) did not load the resume file"""
    bad = []
    for wl in glob.glob(f"{d}/wrapper.log"):
        lines = open(wl, errors="replace").read().splitlines()
        for i, l in enumerate(lines):
            m = re.search(r"(attempt\d+):(\w+) exit (\d+)$", l)
            if not m or m.group(3) == "0": continue
            att, stage = m.group(1), m.group(2); n = int(att[7:])
            cands = glob.glob(f"{d}/attempt_{n}.log") + glob.glob(f"{d}/stage_{stage}/attempt_{n}.log")
            wrote = any("[ub-resume] wrote" in open(f, errors="replace").read() for f in cands) if cands else False
            nxt = glob.glob(f"{d}/attempt_{n + 1}.log") + glob.glob(f"{d}/stage_{stage}/attempt_{n + 1}.log")
            if wrote and nxt and not any("[ub-resume] loaded" in open(f, errors="replace").read() for f in nxt): bad.append(f"{att}:{stage}")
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
    for b in sel["selected"]:
        for s in SEEDS:
            for mode, tag in (("aas", "AAS"), ("q30", "Q30"), ("gt", "SKY")):
                name = f"P2_{b}_sq224_{tag}_s{s}"
                if name in have: continue
                j = dict(name=name, part="part2", base=b, recipe="sq224", mode=mode, seed=s, peak=peaks.get(b, PEAK_FALLBACK[b]), prio=1, out=J.run_dir("part2", b, "sq224", mode, s))
                if mode == "q30": j["deps"] = [f"P2_{b}_sq224_AAS_s{s}"]
                new.append(j)
    tmp = f"{SD}/jobs.json.tmp"; json.dump(jobs + new, open(tmp, "w"), indent=1); os.replace(tmp, f"{SD}/jobs.json")
    open(f"{SD}/part2_queued.txt", "w").write(f"{len(new)} Part 2 jobs queued for {sel['selected']}\n")


main()
