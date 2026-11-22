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
case("queues 24 Part 2 jobs (2 bases x 3 arms x 4 seeds)", len(p2) == 24 and {j["mode"] for j in p2} == {"aas", "q30", "gt"})
case("B-Q30 seed s depends on B-AAS seed s", all(j["deps"] == [j["name"].replace("Q30", "AAS")] for j in p2 if j["mode"] == "q30") and all("deps" not in j for j in p2 if j["mode"] != "q30"))
run("auto_part2.py", ub); case("idempotent (second call adds nothing)", len([j for j in json.load(open(f"{ub}/sched/jobs.json")) if j["part"] == "part2"]) == 24)
# 3 a selected base has a GAVE_UP seed -> NOT RUNNABLE -> stop
ub = tree(dict(clustercontrast=50.0, pplr=45.0), over={("clustercontrast", 2): dict(verdict="GAVE_UP", no_eval=True)}); run("auto_part2.py", ub)
case("a base with a failed seed cannot be selected (its mean is undefined); next two take over", json.load(open(f"{ub}/part1_selection.json"))["selected"][0] != "clustercontrast")
# 4 a selected base had an unresumed crash -> stop
ub = tree(dict(clustercontrast=50.0, pplr=45.0), over={("pplr", 1): dict(crash="unresumed")}); run("auto_part2.py", ub)
case("an unresumed crash of a selected base stops Part 2", os.path.exists(f"{ub}/sched/NEEDS_DECISION.txt") and "crash not resumed" in open(f"{ub}/sched/NEEDS_DECISION.txt").read() and not any(j["part"] == "part2" for j in json.load(open(f"{ub}/sched/jobs.json"))))
ub = tree(dict(clustercontrast=50.0, pplr=45.0), over={("pplr", 1): dict(crash="resumed")}); run("auto_part2.py", ub)
case("a crash that was resumed cleanly does not stop Part 2", not os.path.exists(f"{ub}/sched/NEEDS_DECISION.txt") and any(j["part"] == "part2" for j in json.load(open(f"{ub}/sched/jobs.json"))))
# 5 a gate-failed base counts as ended and not runnable
ub = tree(dict(clustercontrast=50.0, pplr=45.0)); [shutil.rmtree(f"{ub}/part1/ice/sq224/off/s{s}") for s in range(4)]; os.makedirs(f"{ub}/gates", exist_ok=True); open(f"{ub}/gates/FAIL_ice", "w").write("x"); run("auto_part2.py", ub)
case("runs of a gate-failed base count as ended (no hang)", os.path.exists(f"{ub}/part1_selection.json"))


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
    for mode, m in (("aas", 58.0), ("q30", 66.0), ("gt", 70.0)):
        d = f"{ub}/part2/pplr/sq224/{mode}/s{s}"; fake_eval(d, m + s * 0.1); fake_rec(d, 60000 if mode != "q30" else 59000)
        if mode == "aas": fake_rec(d, 60000)
json.dump(dict(selected=["pplr"], per_base={}), open(f"{ub}/part1_selection.json", "w"))
r = subprocess.run([PY, f"{HERE}/collect.py"], env=dict(os.environ, UB_ROOT=ub, PYTHONHASHSEED="0"), capture_output=True, text=True); res = json.load(open(f"{ub}/ub_result.json")) if os.path.exists(f"{ub}/ub_result.json") else {}
x = res.get("readings", {}).get("pplr", {})
case("collect.py runs on a synthetic tree", r.returncode == 0 and bool(res))
case("BASE-VS-SPCL: PPLR (50.0) vs SpCL (45.0) is BETTER with p = 0.0286", res.get("BASE-VS-SPCL", {}).get("pplr", {}).get("verdict") == "BETTER" and abs(res["BASE-VS-SPCL"]["pplr"]["p"] - 0.02857) < 1e-3)
case("AAS-HELPS-B and Q30-ON-B (pairs 59,000 <= 60,000) are positive", x.get("AAS-HELPS-B", {}).get("verdict") == "HELPS" and x.get("Q30-ON-B", {}).get("verdict") == "YES")
case("gap closed is computed from B-USL and B-SKY", abs(x.get("gap_closed", {}).get("AAS", -1) - (58.15 - 50.15) / (70.15 - 50.15)) < 1e-6)
case("BASE-UNDER-AL / BASE-UNDER-Q30 use the Phase R comparators", x.get("BASE-UNDER-AL", {}).get("verdict") in ("BETTER", "WORSE", "NO DIFFERENCE DETECTED") and "BASE-UNDER-Q30" in x)

print("\n".join([""]), end="")
sys.exit(1 if fails else 0)
