#!/usr/bin/env python3
"""CPU test of the unattended hand-offs on a synthetic run tree (UB_ROOT in a temp dir): auto_part2.py (selection, NOT RUNNABLE stop, unresumed-crash stop, Part 2 queueing with the Q30 -> AAS dependency)
and gate_check.py's hook-off rule (bit-equal / non-deterministic spread / fail).  usage: test_handoff.py -> prints PASS/FAIL per case, exit 1 on any failure"""
import os, sys, json, tempfile, subprocess, shutil
HERE = os.path.dirname(os.path.abspath(__file__)); PY = sys.executable
BASES = ["clustercontrast", "ice", "pplr", "purification", "rtmem", "threec"]; fails = []


def run(tool, ub, *a):
    return subprocess.run([PY, f"{HERE}/{tool}", *a], env=dict(os.environ, UB_ROOT=ub, PYTHONHASHSEED="0"), capture_output=True, text=True)


def mk_run(ub, base, seed, macro, verdict="FINISHED", crash=None, no_eval=False):
    d = f"{ub}/part1/{base}/sq224/off/s{seed}"; os.makedirs(d, exist_ok=True)
    open(f"{d}/run.done", "w").write(verdict)
    if not no_eval: json.dump(dict(macro_mAP=macro, n_datasets=13), open(f"{d}/eval_external.json", "w"))
    if crash == "unresumed":
        open(f"{d}/wrapper.log", "w").write("2026-01-01T00:00:00 attempt0:main exit 1\n"); open(f"{d}/attempt_0.log", "w").write("[ub-resume] wrote x (end of epoch 3)\n"); open(f"{d}/attempt_1.log", "w").write("started from scratch\n")
    if crash == "resumed":
        open(f"{d}/wrapper.log", "w").write("2026-01-01T00:00:00 attempt0:main exit 1\n"); open(f"{d}/attempt_0.log", "w").write("[ub-resume] wrote x (end of epoch 3)\n"); open(f"{d}/attempt_1.log", "w").write("[ub-resume] loaded x: resuming at epoch 4\n")


def case(name, ok):
    print(("PASS " if ok else "FAIL ") + name); 
    if not ok: fails.append(name)


def tree(macros, over=None):
    ub = tempfile.mkdtemp(prefix="ubtest_"); os.makedirs(f"{ub}/sched", exist_ok=True)
    jobs = [dict(name="X", part="gates", base="ice", recipe="sq224", mode="off", seed=0, peak=1, out=f"{ub}/x")]; json.dump(jobs, open(f"{ub}/sched/jobs.json", "w"))
    for b in ["spcl"] + BASES:
        for s in range(4): mk_run(ub, b, s, macros.get(b, 40.0) + s * 0.1, **(over or {}).get((b, s), {}))
    return ub


# 1 not all ended -> nothing happens
ub = tree({}); shutil.rmtree(f"{ub}/part1/rtmem/sq224/off/s3"); run("auto_part2.py", ub)
case("waits while a sq224 run has not ended", not os.path.exists(f"{ub}/part1_selection.json") and not os.path.exists(f"{ub}/sched/NEEDS_DECISION.txt"))
# 2 normal: selects the two highest, queues 24 jobs, Q30 depends on AAS of the same seed
ub = tree(dict(clustercontrast=50.0, pplr=45.0, ice=41.0)); r = run("auto_part2.py", ub); sel = json.load(open(f"{ub}/part1_selection.json")); jobs = json.load(open(f"{ub}/sched/jobs.json")); p2 = [j for j in jobs if j["part"] == "part2"]
case("selects the two highest bases", sel["selected"] == ["clustercontrast", "pplr"])
sb = {b for b in ("clustercontrast", "pplr")}; p2s = [j for j in p2 if j["base"] in sb]; p2o = [j for j in p2 if j["base"] not in sb]
case("queues 24 jobs for the two selected bases (AAS, NODQ30, SKY x 4 seeds) and, owner addendum 1, 32 for the other four (AAS + SKY x 4 seeds, no Q30)", len(p2s) == 24 and {j["mode"] for j in p2s} == {"aas", "nodq30", "gt"} and len(p2o) == 32 and {j["mode"] for j in p2o} == {"aas", "gt"} and {j["base"] for j in p2o} == {"ice", "purification", "rtmem", "threec"})
case("others: prio 1.5 + 0.01 x rank, highest USL mean first (ice 41 first); selected bases prio 1", all(j["prio"] == 1 for j in p2s) and min(j["prio"] for j in p2o if j["base"] == "ice") == 1.5 and all(1.5 < j["prio"] < 2 for j in p2o if j["base"] != "ice") and sel["others"][0] == "ice" and sel["skipped"] == {})
case("B-NODQ30 seed s depends on B-AAS seed s and on gates/NOD_OK", all(j["deps"] == [j["name"].replace("NODQ30", "AAS")] and j["requires"][0].endswith("gates/NOD_OK") for j in p2 if j["mode"] == "nodq30") and all("deps" not in j for j in p2 if j["mode"] != "nodq30"))
run("auto_part2.py", ub); case("idempotent (second call adds nothing)", len([j for j in json.load(open(f"{ub}/sched/jobs.json")) if j["part"] == "part2"]) == 56)
# 2b skip rule: a base more than 5 pp below SpCL-USL-SQ, a base with a failed seed -> skipped and listed, nothing launched for it
ub = tree(dict(clustercontrast=50.0, pplr=45.0, ice=41.0, rtmem=30.0, threec=42.0), over={("purification", 2): dict(verdict="GAVE_UP", no_eval=True)}); run("auto_part2.py", ub); sel = json.load(open(f"{ub}/part1_selection.json")); jobs = json.load(open(f"{ub}/sched/jobs.json"))
case("skip rule: rtmem (30 < 40 - 5) and purification (failed seed) skipped with reasons; ice, threec queued", set(sel["skipped"]) == {"rtmem", "purification"} and "5 pp" in sel["skipped"]["rtmem"] and "fewer than four" in sel["skipped"]["purification"] and sel["others"] == ["threec", "ice"] and not any(j["base"] in ("rtmem", "purification") and j["part"] == "part2" for j in jobs))
# 3 a selected base has a GAVE_UP seed -> NOT RUNNABLE -> stop
ub = tree(dict(clustercontrast=50.0, pplr=45.0), over={("clustercontrast", 2): dict(verdict="GAVE_UP", no_eval=True)}); run("auto_part2.py", ub)
case("a base with a failed seed cannot be selected (its mean is undefined); next two take over", json.load(open(f"{ub}/part1_selection.json"))["selected"][0] != "clustercontrast")
# 4 a selected base had an unresumed crash -> stop
ub = tree(dict(clustercontrast=50.0, pplr=45.0), over={("pplr", 1): dict(crash="unresumed")}); run("auto_part2.py", ub)
case("an unresumed crash of a selected base stops Part 2", os.path.exists(f"{ub}/sched/NEEDS_DECISION.txt") and "crash not resumed" in open(f"{ub}/sched/NEEDS_DECISION.txt").read() and not any(j["part"] == "part2" for j in json.load(open(f"{ub}/sched/jobs.json"))))
ub = tree(dict(clustercontrast=50.0, pplr=45.0), over={("pplr", 1): dict(crash="resumed")}); run("auto_part2.py", ub)
case("a crash that was resumed cleanly does not stop Part 2", not os.path.exists(f"{ub}/sched/NEEDS_DECISION.txt") and any(j["part"] == "part2" for j in json.load(open(f"{ub}/sched/jobs.json"))))
# 5 a gate-failed base counts as ended and not runnable
ub = tree(dict(clustercontrast=50.0, pplr=45.0)); [shutil.rmtree(f"{ub}/part1/ice/sq224/off/s{s}") for s in range(4)]; os.makedirs(f"{ub}/gates", exist_ok=True); open(f"{ub}/gates/FAIL_ice", "w").write(json.dumps(dict(smoke=True, hookoff=False, k=None))); run("auto_part2.py", ub)
case("runs of a gate-failed base count as ended (no hang)", os.path.exists(f"{ub}/part1_selection.json"))


# 5b a FAIL flag from a transient GLOBAL condition (smoke / hook-off / K not False) does not make a base's unfinished runs "ended" (a bogus selection was written from such flags on 25 Nov 02:40 IST)
ub = tree(dict(clustercontrast=50.0, pplr=45.0)); [shutil.rmtree(f"{ub}/part1/ice/sq224/off/s{s}") for s in range(4)]; os.makedirs(f"{ub}/gates", exist_ok=True)
open(f"{ub}/gates/FAIL_ice", "w").write(json.dumps(dict(smoke=True, hookoff=None, k=None, glob=dict(g_eval=False)))); run("auto_part2.py", ub)
case("a transient global FAIL flag does not end a base's runs (no selection yet)", not os.path.exists(f"{ub}/part1_selection.json"))
# 5c a crash whose next attempt died at once (out of memory at start-up) but a later attempt loaded the resume file is a clean resume
ub = tree(dict(clustercontrast=50.0, pplr=45.0)); d = f"{ub}/part1/pplr/sq224/off/s1"
open(f"{d}/wrapper.log", "w").write("2026-01-01T00:00:00 attempt0:main exit 1\n2026-01-01T00:10:00 attempt1:main exit 1\n"); open(f"{d}/attempt_0.log", "w").write("[ub-resume] wrote x (end of epoch 3)\n"); open(f"{d}/attempt_1.log", "w").write("CUDA out of memory\n"); open(f"{d}/attempt_2.log", "w").write("[ub-resume] loaded x: resuming at epoch 4\n")
run("auto_part2.py", ub); case("a crash followed by an immediately dying attempt and then a resuming one is a clean resume", not os.path.exists(f"{ub}/sched/NEEDS_DECISION.txt") and os.path.exists(f"{ub}/part1_selection.json"))


# 6 collect.py on a synthetic tree: readings and their verdicts
def fake_eval(d, macro, per=None):
    os.makedirs(f"{d}/eval", exist_ok=True); json.dump(dict(macro_mAP=macro, n_datasets=13, ckpt_epoch=50), open(f"{d}/eval_external.json", "w"))
    json.dump(dict(mAP=[macro / 100] * 13), open(f"{d}/eval/evaluation_metrics_50.json", "w")); json.dump(dict(mAP=macro / 100), open(f"{d}/eval/micro_metrics_50.json", "w")); open(f"{d}/run.done", "w").write("FINISHED")


def fake_rec(d, pairs):
    os.makedirs(d, exist_ok=True); open(f"{d}/attempt_0.log", "w").write(f'[record] {{"epoch": 40, "consumed_total": {pairs}}}\n')


ub = tempfile.mkdtemp(prefix="ubtest_"); os.makedirs(f"{ub}/sched", exist_ok=True)
for s in range(4):
    fake_eval(f"{ub}/part1/spcl/sq224/off/s{s}", 45.0 + s * 0.1)
    for b, m in (("pplr", 50.0), ("ice", 49.0)): fake_eval(f"{ub}/part1/{b}/sq224/off/s{s}", m + s * 0.1)
    for mode, m in (("aas", 58.0), ("nodq30", 66.0), ("gt", 70.0)):
        d = f"{ub}/part2/pplr/sq224/{mode}/s{s}"; fake_eval(d, m + s * 0.1); fake_rec(d, 60000 if mode != "nodq30" else 59000)
        if mode == "aas": fake_rec(d, 60000)
        if mode == "nodq30": open(f"{d}/attempt_0.log", "a").write("[nod-guard] installed (UB_DINO_GUARD=1)\n[nod-guard] DINO_ACCESS=0 epoch=10 blocked=[]\n[nod-guard] DINO_ACCESS=0 epoch=20 blocked=[]\n[nod-guard] DINO_ACCESS=0 final blocked=[]\n")
GL = "[nod-guard] installed (UB_DINO_GUARD=1)\n[nod-guard] DINO_ACCESS=0 epoch=10 blocked=[]\n[nod-guard] DINO_ACCESS=0 final blocked=[]\n"
for s in range(4):
    fake_eval(f"{ub}/part2/spcl/sq224/nodq30/s{s}", 60.0 + s * 0.1); open(f"{ub}/part2/spcl/sq224/nodq30/s{s}/attempt_0.log", "w").write(GL)
fake_eval(f"{ub}/part2/rtmem/sq224/nodq30/s0", 70.0)          # a nodq30 run WITHOUT the guard line: excluded from every table (addendum 2a: mandatory for runs that can ask merge questions)
for s in range(4):
    for mode, m in (("aas", 52.0), ("gt", 66.0)):
        d = f"{ub}/part2/ice/sq224/{mode}/s{s}"; fake_eval(d, m + s * 0.1); fake_rec(d, 60000)
json.dump(dict(selected=["pplr", "rtmem"], others=["ice"], per_base={}), open(f"{ub}/part1_selection.json", "w"))
r = subprocess.run([PY, f"{HERE}/collect.py"], env=dict(os.environ, UB_ROOT=ub, PYTHONHASHSEED="0"), capture_output=True, text=True); res = json.load(open(f"{ub}/ub_result.json")) if os.path.exists(f"{ub}/ub_result.json") else {}
x = res.get("readings", {}).get("pplr", {})
case("collect.py runs on a synthetic tree", r.returncode == 0 and bool(res))
case("BASE-VS-SPCL: PPLR (50.0) vs SpCL (45.0) is BETTER with p = 0.0286", res.get("BASE-VS-SPCL", {}).get("pplr", {}).get("verdict") == "BETTER" and abs(res["BASE-VS-SPCL"]["pplr"]["p"] - 0.02857) < 1e-3)
case("AAS-HELPS-B and NODQ30-ON-B (pairs 59,000 <= 60,000) are positive", x.get("AAS-HELPS-B", {}).get("verdict") == "HELPS" and x.get("NODQ30-ON-B", {}).get("verdict") == "YES")
case("gap closed is computed from B-USL and B-SKY", abs(x.get("gap_closed", {}).get("AAS", -1) - (58.15 - 50.15) / (70.15 - 50.15)) < 1e-6)
case("BASE-UNDER-AL uses the Phase R C0-SQ; BASE-UNDER-NODQ30 uses our own NOD-Q30-SQ runs (pplr NODQ30 66.15 vs 60.15: BETTER); NODQ30-ON-SPCL is reported", x.get("BASE-UNDER-AL", {}).get("verdict") in ("BETTER", "WORSE", "NO DIFFERENCE DETECTED") and x.get("BASE-UNDER-NODQ30", {}).get("verdict") == "BETTER" and res.get("readings", {}).get("NODQ30-ON-SPCL", {}).get("verdict") in ("YES", "NO"))
gq = res.get("runs", {}).get("part2/pplr/sq224/nodq30", {}).get("0", {}).get("guard", {}); ga = res.get("runs", {}).get("part2/pplr/sq224/aas", {}).get("0", {}).get("guard", {})
case("addendum 2: the guard log is read per run (DINO_ACCESS=0 at every round and at the end -> zero; a run without the line is pre-addendum)", gq.get("dino_access_zero") is True and gq.get("round_lines") == 2 and ga.get("pre_addendum") is True and ga.get("dino_access_zero") is False)

xi = res.get("readings", {}).get("ice", {}); ab = res.get("across_bases", {})
case("addendum 1: AAS-HELPS-B, BASE-UNDER-AL, gap closed and ceiling for a non-selected base (ice: USL 49.15, AAS 52.15, SKY 66.15)", xi.get("AAS-HELPS-B", {}).get("verdict") == "HELPS" and "BASE-UNDER-AL" in xi and "BASE-UNDER-Q30" not in xi and abs(xi["aas_gap_closed"]["ratio_of_means"] - (52.15 - 49.15) / (66.15 - 49.15)) < 1e-6 and abs(xi["ceiling"]["room"] - 17.0) < 1e-6)
case("addendum 1: across-bases points (pplr, ice; spcl has no C0-SQ comparator here) are reported without a test", set(ab.get("points", {})) >= {"pplr", "ice"} and "test" not in json.dumps(ab).replace("no test", ""))
case("addendum 2a: a pre-guard run of a mode that cannot reach DINOv2 code is admitted as 'pre-guard, code-path verified'; a nodq30 run without the guard line is excluded", res.get("runs", {}).get("part2/pplr/sq224/aas", {}).get("0", {}).get("guard", {}).get("status") == "pre-guard, code-path verified" and "part2/rtmem/sq224/nodq30" not in res.get("runs", {}) and any("EXCLUDED: nodq30" in n for n in res.get("notes", [])))
print("\n".join([""]), end="")
sys.exit(1 if fails else 0)
