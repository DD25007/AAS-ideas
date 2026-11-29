#!/usr/bin/env python3
"""Phase UB, Purification gate addendum (reports/phaseUB_addendum_purif_gate.md): the detached driver.  Runs, through tools/partner_ub/run_job.py (which keeps the owner's GPU rule: < 3 family jobs per card, free - peak >= 2 GiB
read from nvidia-smi before every attempt, waits otherwise, OOM cooldown, retries), in two threads:
  Test 1 : one wrapper, 6 epoch-0 probes of the no-hook teacher build (gates/purif_addendum/t1_nohook_probe)
  Test 2 : no-hook teacher run with the label tap, then (while no matched pair exists) hook-off teacher attempts / further no-hook runs alternately (purif_gate_eval.py status decides), up to 6 + 6
then writes gates/purif_addendum/result.json + verdict.json (purif_gate_eval.py final) and gates/purif_addendum/DONE.  gate_check.py (run by the scheduler every 5 min) turns verdict.json into gates/PASS_purification / FAIL_purification.
It stops nothing and touches no other run.  Restart-safe (a finished run dir is skipped; a live wrapper on a run dir is waited for, never doubled).  Log: gates/purif_addendum/driver.log"""
import os, sys, json, time, subprocess, threading
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import gpu_rule as G, purif_gate_eval as E
UB = E.UB; OUT = E.OUT; TREE = "/storage/dd25007/AAS-ideas-ub-run"; PY = "/storage/dd25007/conda_envs/hitl/bin/python"; PEAK = 25000


def log(*a):
    os.makedirs(OUT, exist_ok=True); open(f"{OUT}/driver.log", "a").write(time.strftime("%Y-%m-%dT%H:%M:%S") + " " + " ".join(str(x) for x in a) + "\n")


def wrapper_alive(out):
    ps = subprocess.run(["ps", "-u", str(os.getuid()), "-o", "args="], capture_output=True, text=True).stdout
    return any("run_job.py" in l and f"--out {out}" in l and "forkserver import" not in l for l in ps.splitlines())


def verdict(out):
    try: return open(f"{out}/run.done").read().strip()
    except Exception: return None


def run(out, extra):
    """one wrapper to completion (or wait for a live one); returns the run.done text"""
    while wrapper_alive(out): time.sleep(60)
    v = verdict(out)
    if v and (v.startswith("FINISHED") or v == "GAVE_UP"): return v
    try: el = G.eligible(PEAK)[0]; card = el[0] if el else 0
    except Exception: card = 0
    cmd = [PY, f"{TREE}/tools/partner_ub/run_job.py", "--part", "gates", "--base", "purification", "--recipe", "256x128", "--mode", "off", "--seed", "0", "--card", str(card), "--peak", str(PEAK), "--tree", TREE, "--out", out,
           "--smoke", "1:50", "--loss-trace", "50", "--no-post", *extra]
    os.makedirs(out, exist_ok=True); log("launch wrapper", " ".join(cmd[2:]))
    env = dict(os.environ, PYTHONHASHSEED="0", HITL_GALLERY_CACHE="/storage/dd25007/AAS-ideas/.cache/gallery")
    subprocess.run(cmd, cwd=TREE, env=env, stdout=open(f"{out}/wrapper.stdout", "ab"), stderr=subprocess.STDOUT)
    v = verdict(out); log("wrapper ended", out, v); return v


def test1():
    return run(f"{OUT}/t1_nohook_probe", ["--variant", "nohook", "--probe-reps", str(E.PROBES)])


def test2():
    while True:
        s = E.status(); log("status", json.dumps(dict(next=s["next"], done=s["done"], pairs=len(s["pairs"]), nh=s["nh_done"], ho=s["ho_done"])))
        if s["done"]: return "done"
        kind, i = s["next"]
        out = f"{OUT}/t2_{'nohook' if kind == 'nh' else 'off'}_{i}"
        v = run(out, ["--teacher-only", "--save-labels", "--variant", "nohook" if kind == "nh" else "full"])
        if not (v and v.startswith("FINISHED")): log("run did not finish:", out, v); return f"stopped: {out} {v}"


if __name__ == "__main__":
    log("driver start pid", os.getpid()); res = {}
    t = threading.Thread(target=lambda: res.__setitem__("t1", test1())); t.start()
    res["t2"] = test2(); t.join()
    log("both parts ended", json.dumps(res)); r = E.final(); log("final", json.dumps(dict(test1=r["test1"]["verdict"], test2=r["test2"]["verdict"], why=r["test2"]["why"])))
    open(f"{OUT}/DONE", "w").write(json.dumps(res) + "\n")
