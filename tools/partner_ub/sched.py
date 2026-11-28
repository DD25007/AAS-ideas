#!/usr/bin/env python3
"""Phase UB scheduler (detached daemon; nobody polls it).  Reads <UB>/sched/jobs.json (a list of job specs, see make_jobs.py), launches each job whose dependencies are FINISHED on a card that satisfies the owner's
GPU rule at that moment (tools/partner_ub/gpu_rule.py: < 3 family jobs on the card, free - job peak >= 2 GiB, 1,500 s since the last launch on that card), best fit first, heavy jobs (largest peak) tried before light ones, none blocks another, by starting
tools/partner_ub/run_job.py (which keeps the claim for the run's lifetime, retries crashed attempts, runs eval_external and the backup).  Restart-safe: a job whose run.done says FINISHED is done, one whose
wrapper pid (state) is alive is adopted.  It kills nothing.  A job that ends GAVE_UP / EXIT0_NO_CKPT / POST_FAILED is recorded and its dependents are not launched.
usage: sched.py [--jobs FILE] [--dry]   state: <UB>/sched/state.json   log: <UB>/sched/sched.log   stop flag: <UB>/sched/STOP (checked each loop; running jobs continue)"""
import os, sys, json, time, subprocess, datetime, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import gpu_rule as G, jobs as J
SD = f"{J.UB}/sched"; STATE = f"{SD}/state.json"; LOG = f"{SD}/sched.log"; TREE = "/storage/dd25007/AAS-ideas-ub-run"; PY = "/storage/dd25007/conda_envs/hitl/bin/python"


def now(): return datetime.datetime.now().isoformat(timespec="seconds")
def log(*a):
    os.makedirs(SD, exist_ok=True); open(LOG, "a").write(now() + " " + " ".join(str(x) for x in a) + "\n")


def effective_peak(j):
    """a real run's peak is the base's measured smoke peak (gates/peaks.json, written by gate_check.py); smokes and gates use the spec's own number"""
    if j["part"] != "gates" and j["base"] != "spcl":
        try: return int(json.load(open(f"{J.UB}/gates/peaks.json"))[j["base"]])
        except Exception: pass
    return int(j["peak"])


def trainer_alive(out):
    """True when a process of this user still runs a trainer on this run dir (--ub-run-dir / --save-state): launching a second wrapper would put two trainers on one run (found 23 Nov, ICE 256x128 s0)"""
    try: ps = subprocess.run(["ps", "-u", str(os.getuid()), "-o", "args="], capture_output=True, text=True).stdout
    except Exception: return False
    return any((f"--ub-run-dir {out} " in l + " " or f"--ub-run-dir {out}/stage_" in l or f"--save-state {out}/state_save" in l or f"--logs-dir {out}/logs" in l) and "forkserver import" not in l and "run_job.py" not in l for l in ps.splitlines())


def side_jobs(last):
    """CPU-only hand-offs run from the loop: the gate checker every 5 min, the Part 2 selection every 5 min (both idempotent)"""
    if time.time() - last < 300: return last
    env = dict(os.environ, PYTHONHASHSEED="0", HITL_GALLERY_CACHE="/storage/dd25007/AAS-ideas/.cache/gallery")
    for tool in ("gate_check.py", "auto_part2.py"):
        try:
            r = subprocess.run([PY, f"{TREE}/tools/partner_ub/{tool}"], cwd=TREE, env=env, capture_output=True, text=True, timeout=1500)
            if r.returncode: log(tool, "exit", r.returncode, (r.stdout + r.stderr)[-300:].replace("\n", " | "))
        except Exception as e: log(tool, "failed", repr(e))
    return time.time()


def verdict(j):
    p = f"{j['out']}/run.done"; return open(p).read().strip() if os.path.exists(p) else None


def alive(pid):
    return G.alive(pid)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", default=f"{SD}/jobs.json"); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    st = json.load(open(STATE)) if os.path.exists(STATE) else {"launched": {}}; last_side = 0
    while True:
        last_side = side_jobs(last_side)
        if os.path.exists(f"{SD}/STOP"): log("STOP flag: exiting (running jobs continue)"); break
        jobs = json.load(open(a.jobs)); by = {j["name"]: j for j in jobs}; pending = 0; cache = {}
        for j in sorted(jobs, key=lambda x: (x.get("prio", 0), -effective_peak(x))):        # heavy jobs first (stable: list order among equal peaks); a job that does not fit is skipped, so a light job never waits behind a heavy one
            v = verdict(j); L = st["launched"].get(j["name"])
            if v and v.startswith("FINISHED"): continue
            if v in ("GAVE_UP", "EXIT0_NO_CKPT") and not (L and alive(L["pid"])): continue
            if L and alive(L["pid"]): continue                          # running
            if trainer_alive(j["out"]): continue                         # a trainer of this run dir is alive (an orphan whose wrapper died): never start a second one on the same run
            if any(not (verdict(by[d]) or "").startswith("FINISHED") for d in j.get("deps", [])): pending += 1; continue
            pending += 1
            if any(not os.path.exists(p) for p in j.get("requires", [])): continue                  # a gate flag file (gates/PASS_<base>) that does not exist yet
            pk = effective_peak(j)
            if pk not in cache: cache[pk] = G.eligible(pk)            # one nvidia-smi / /proc pass per distinct peak and loop; dropped after a launch
            el, info = cache[pk]
            if not el: continue
            card = el[0]
            if j.get("card_of"):                                   # G-hook-off (addendum 2): the three runs of a base share ONE card, so the card of the base's first run is the only candidate
                ref = st["launched"].get(j["card_of"], {}).get("card")
                if ref is None or ref not in el: continue
                card = ref
            cmd = [PY, f"{TREE}/tools/partner_ub/run_job.py", "--part", j["part"], "--base", j["base"], "--recipe", j["recipe"], "--mode", j["mode"], "--seed", str(j["seed"]), "--card", str(card), "--peak", str(pk), "--tree", TREE, "--out", j["out"]]
            if j.get("smoke"): cmd += ["--smoke", j["smoke"]]
            if j.get("smoke_cycle"): cmd += ["--smoke-cycle", j["smoke_cycle"]]
            for k, fl in (("variant", "--variant"), ("loss_trace", "--loss-trace"), ("kill_after", "--kill-after")):
                if j.get(k) is not None: cmd += [fl, str(j[k])]
            if j.get("no_post"): cmd += ["--no-post"]
            if j.get("guard_hooktest"): cmd += ["--guard-hooktest"]
            if j.get("ub_k"): cmd += ["--ub-k", j["ub_k"]]
            if j.get("card_of"): cmd += ["--pin-card"]
            log("launch", j["name"], "card", card, "free", info["free"].get(card), "peak", pk, " ".join(cmd[2:]))
            if a.dry: continue
            os.makedirs(j["out"], exist_ok=True)
            p = subprocess.Popen(cmd, cwd=TREE, start_new_session=True, stdout=open(f"{j['out']}/wrapper.stdout", "ab"), stderr=subprocess.STDOUT)
            st["launched"][j["name"]] = dict(pid=p.pid, card=card, t=now()); G.mark_launch(card, p.pid, pk); json.dump(st, open(STATE, "w"), indent=1)
            cache.clear()
        if not pending:
            if os.path.exists(f"{SD}/part2_queued.txt") or os.path.exists(f"{SD}/NEEDS_DECISION.txt") or a.dry: log("all jobs finished"); break
            if not st.get("idle_logged"): log("every job of the list is launched or finished; Part 2 is not queued yet: staying alive for auto_part2.py (28 Nov 2026: the loop ended here on 27 Nov 21:02 and its side jobs stopped)"); st["idle_logged"] = True
        else: st.pop("idle_logged", None)
        if a.dry: break
        time.sleep(15)                       # owner 22 Nov: shorter gap before a freed card is noticed (was 60 s)


main()
