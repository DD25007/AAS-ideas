#!/usr/bin/env python3
"""Phase UB: job lists for the scheduler (<UB>/sched/jobs.json).  usage: make_jobs.py smoke|hookoff|part1|all [--write]   (all = smokes + hook-off gates + Part 1 + oracle-K + gt smokes -> sched/jobs_all.json; Part 2 is appended by auto_part2.py)
smoke   : G-smoke, per base and recipe: `off` 2 epochs, `aas` 2 epochs (AL cycles moved to epochs 0 and 1), and the resume test (3 epochs, simulated crash after epoch 1, wrapper restarts from the resume file, finishes epoch 2)
hookoff : G-hook-off, per base at 256x128: 1 epoch x 50 iterations, the first 50 losses recorded, three runs: the variant without the hook call site (A), with the hook in mode off, and A again (the spread of two identical runs)
part1   : the Part 1 runs (every base alone, hook off, seeds 0-3, both recipes; sq224 first) + SpCL USL sq224 (our repo)"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import jobs as J
BASES = list(J.BASES); SEEDS = (0, 1, 2, 3)
SMOKE_PEAK = dict(clustercontrast=25000, ice=12000, pplr=14000, purification=25000, rtmem=25000, threec=25000)   # guesses before any smoke; real peaks are measured in the smoke runs (vram.csv)


def smoke():
    L = []
    for b in BASES:
        for r in J.RECIPES:
            base = f"{J.UB}/gates/smoke/{b}/{r}"
            L.append(dict(name=f"S_{b}_{r}_off", part="gates", base=b, recipe=r, mode="off", seed=0, peak=SMOKE_PEAK[b], smoke="2:20", out=f"{base}/off", no_post=False))
            L.append(dict(name=f"S_{b}_{r}_aas", part="gates", base=b, recipe=r, mode="aas", seed=0, peak=SMOKE_PEAK[b], smoke="2:20", smoke_cycle="0,1", out=f"{base}/aas", no_post=True))
            L.append(dict(name=f"S_{b}_{r}_resume", part="gates", base=b, recipe=r, mode="off", seed=0, peak=SMOKE_PEAK[b], smoke="3:20", kill_after=1, out=f"{base}/resume", no_post=True))
    return L


def hookoff():
    """G-hook-off, addendum 2: the three runs of a base (without the hook call site A, hook `off`, A again B) run ONE AFTER THE OTHER ON THE SAME CARD (the first run picks the card; the others wait for it).
    Run 1 (hookoff/, three different cards) is kept for the record: it compared runs made on different cards, which differ in their own right (clustering at epoch 0: 806 vs 805 clusters)."""
    L = []
    for b in BASES:
        base = f"{J.UB}/gates/hookoff2/{b}"; prev = None
        for tag, var in (("nohook_a", "nohook"), ("off", "full"), ("nohook_b", "nohook"), ("nohook_c", "nohook")):      # nohook_c: addendum 4 (a third run without the hook, to estimate the base's own run-to-run spread)
            j = dict(name=f"H2_{b}_{tag}", part="gates", base=b, recipe="256x128", mode="off", seed=0, peak=SMOKE_PEAK[b], smoke="1:50", loss_trace=50, variant=var, out=f"{base}/{tag}", no_post=True)
            if prev: j["deps"] = [prev]; j["card_of"] = f"H2_{b}_nohook_a"
            L.append(j); prev = j["name"]
    return L


GATES = f"{J.UB}/gates"


def gt_smoke():
    """the answer-key arm (B-SKY, mode gt) has no other test before Part 2: one 2-epoch sq224 run per base, after everything else"""
    L = [dict(name=f"S_{b}_sq224_gt", part="gates", base=b, recipe="sq224", mode="gt", seed=0, peak=SMOKE_PEAK[b], smoke="2:20", prio=3, out=f"{J.UB}/gates/smoke/{b}/sq224/gt", no_post=True) for b in BASES]
    # the NOD-Q30 arm through each base (addendum 2; 2 epochs, cycles at 0 and 1: one merge round at epoch 1; the budget numbers come from that base's own smoke `aas` run)
    L += [dict(name=f"S_{b}_sq224_nodq30", part="gates", base=b, recipe="sq224", mode="nodq30", seed=0, peak=SMOKE_PEAK[b], smoke="2:20", smoke_cycle="0,1", prio=3, deps=[f"S_{b}_sq224_aas"], out=f"{J.UB}/gates/smoke/{b}/sq224/nodq30", no_post=True) for b in BASES]
    return L


def part1():
    """Part 1: every base alone, hook off, seeds 0-3, both recipes (sq224 first: prio 1, then 256x128: prio 2) + SpCL USL at sq224; a base's runs start only when gates/PASS_<base> exists.  Plus the 3C oracle-K arm."""
    L = []
    for r, pr in (("sq224", 1), ("256x128", 2)):
        for s in SEEDS:
            for b in ["spcl"] * (r == "sq224") + BASES:
                L.append(dict(name=f"P1_{b}_{r}_s{s}", part="part1", base=b, recipe=r, mode="off", seed=s, peak=(31016 if b == "spcl" else SMOKE_PEAK[b]), prio=pr,
                              requires=[f"{GATES}/PASS_{b}"] if b != "spcl" else [f"{GATES}/status/G-layout.pass"], out=J.run_dir("part1", b, r, "off", s)))
    for s in SEEDS:
        L.append(dict(name=f"P1K_threec_sq224_s{s}", part="part1k", base="threec", recipe="sq224", mode="off", seed=s, peak=SMOKE_PEAK["threec"], prio=2, ub_k="oracle", requires=[f"{GATES}/PASS_threec"],
                      out=J.run_dir("part1k", "threec", "sq224", "off", s)))
    return L


if __name__ == "__main__":
    which = sys.argv[1]; L = dict(smoke=smoke, hookoff=hookoff, part1=part1, all=lambda: smoke() + hookoff() + part1() + gt_smoke())[which]()
    print(len(L), "jobs")
    if "--write" in sys.argv:
        os.makedirs(f"{J.UB}/sched", exist_ok=True); json.dump(L, open(f"{J.UB}/sched/jobs_{which}.json", "w"), indent=1); print("written", f"{J.UB}/sched/jobs_{which}.json")
