"""Phase W scheduler (detached daemon; nobody polls it).  Pattern of the V2a scheduler.  Jobs: GOFF0 (gate G-off, seed 0, the M_FU launch to the end of epoch 10) and the 12 arm runs
(E, Q15, Q30 x seeds 0-3, full runs).  Rules (prereg section 5):
  - no shared lock directory; a job starts on a card only if the card's free memory >= 33,058 MiB (CR-E's measured peak 31,010 + 2 GiB),
  - at most ONE job of this repo per card: a card is skipped if a claims file (CLAIMS/<card> = "<wrapper pid> <job>") names a live process, or if any process whose cwd is under /storage/dd25007/AAS-ideas* runs on it,
  - best fit (the eligible card with the least free memory that still fits), 120 s after every launch before the next pick,
  - the arms start only after (a) G-off passed (goff_check.py run here as a CPU task when GOFF0 is done) and (b) the file SMOKE_PASS exists (the smoke test of the new flags; written by me) and
    ARM_TREE names the frozen tree the arms run in (written by me),
  - a job is never stopped for an overrun; a crashed attempt is restarted by the job wrapper itself; if G-off FAILS this scheduler launches no arm and stops nothing.
State: STATE (json); log: LOG.  Restart-safe: a running job whose wrapper pid is alive is adopted.   usage: sched.py [--dry]"""
import os, sys, json, time, subprocess, datetime

PW = "/bhallukah/dd25007/phaseW"; CLAIMS = f"{PW}/claims"; STATE = f"{PW}/sched/state.json"; LOG = f"{PW}/sched/sched.log"
TREE_G = "/storage/dd25007/AAS-ideas-w-g"          # frozen at the commit of the G-off launch
ARM_TREE_FILE = f"{PW}/sched/ARM_TREE"; SMOKE_PASS = f"{PW}/gates/smoke/SMOKE_PASS"
NEED_TRAIN = 33058
PY = "/storage/dd25007/conda_envs/hitl/bin/python"
ARMS = ("E", "Q15", "Q30")
TREE_DEV = "/storage/dd25007/AAS-ideas-w"            # the development tree: the smoke test runs here
RUN = lambda a, s: f"{PW}/gates/smoke" if a == "smoke" else f"{PW}/runs/{'GOFF' if a == 'goff' else a}/s{s}"


def now(): return datetime.datetime.now().isoformat(timespec="seconds")
def log(*a):
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "a") as f: f.write(now() + " " + " ".join(str(x) for x in a) + "\n")
def sh(cmd): return subprocess.run(cmd, capture_output=True, text=True).stdout
def arm_tree(): return open(ARM_TREE_FILE).read().strip() if os.path.exists(ARM_TREE_FILE) else None


def jobs():
    J = {"GOFF0": dict(arm="goff", seed=0, tree=lambda: TREE_G, deps=[]), "SMOKE0": dict(arm="smoke", seed=0, tree=lambda: TREE_DEV, deps=[])}
    for s in range(4):
        for a in ARMS: J[f"{a}_s{s}"] = dict(arm=a, seed=s, tree=arm_tree, deps=["GATE", "SMOKE"])
    return J


ORDER = ["GOFF0", "SMOKE0"] + [f"{a}_s{s}" for s in range(4) for a in ARMS]


def status_done(n, j): p = RUN(j["arm"], j["seed"]) + "/run.done"; return os.path.exists(p) and open(p).read().strip() == "FINISHED"
def status_failed(n, j): p = RUN(j["arm"], j["seed"]) + "/run.done"; return os.path.exists(p) and open(p).read().strip() in ("GAVE_UP", "EXIT0_NO_RESUME", "EXIT0_NO_CKPT50", "FAILED")


def repo_cards():
    idx = {}
    for l in sh(["nvidia-smi", "--query-gpu=index,gpu_bus_id", "--format=csv,noheader"]).splitlines():
        a, b = [x.strip() for x in l.split(",")]; idx[b] = int(a)
    out = set()
    for l in sh(["nvidia-smi", "--query-compute-apps=gpu_bus_id,pid", "--format=csv,noheader"]).splitlines():
        try:
            b, p = [x.strip() for x in l.split(",")]; cwd = os.readlink(f"/proc/{p}/cwd")
        except Exception: continue
        if cwd.startswith("/storage/dd25007/AAS-ideas"): out.add(idx[b])
    return out


def free_mib():
    return {int(l.split(",")[0]): int(l.split(",")[1]) for l in sh(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"]).splitlines() if l.strip()}


def alive(pid):
    try:
        if os.waitpid(pid, os.WNOHANG) != (0, 0): return False        # our own child that has exited (reaped here; a zombie would still answer kill 0)
    except ChildProcessError: pass                                    # not our child (adopted after a scheduler restart)
    try: os.kill(pid, 0); return True
    except OSError: return False


def claim_live(card):
    try: pid = int(open(f"{CLAIMS}/{card}").read().split()[0])
    except Exception: return False
    return alive(pid)


def pick(need):
    mine = repo_cards(); fr = free_mib(); best = None
    for g, f in sorted(fr.items()):
        if g in mine or claim_live(g) or f < need: continue
        if best is None or f < fr[best]: best = g
    return best


def load():
    return json.load(open(STATE)) if os.path.exists(STATE) else {"jobs": {}, "goff": None}
def save(st):
    os.makedirs(os.path.dirname(STATE), exist_ok=True); json.dump(st, open(STATE + ".tmp", "w"), indent=1); os.replace(STATE + ".tmp", STATE)


def run_cpu(name, cmd, tree, outlog):
    log("cpu task", name, " ".join(cmd))
    env = dict(os.environ, PYTHONHASHSEED="0", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with open(outlog, "a") as f: r = subprocess.run(cmd, cwd=tree, stdout=f, stderr=subprocess.STDOUT, env=env)
    return r.returncode


def main():
    dry = "--dry" in sys.argv; J = jobs(); st = load(); os.makedirs(CLAIMS, exist_ok=True); last_launch = 0.0
    for n in J: st["jobs"].setdefault(n, {"status": "pending"})
    st.setdefault("goff", None)
    log("scheduler start; jobs", len(J), "dry" if dry else "")
    while True:
        # 1. reap / adopt
        for n, j in J.items():
            s = st["jobs"][n]
            if s["status"] == "running" and not alive(s["pid"]):
                s["status"] = "done" if status_done(n, j) else ("failed" if status_failed(n, j) else "pending"); s["ended"] = now()
                if s["status"] == "pending":                                                       # the wrapper exited without a verdict: relaunch (it resumes from the newest resume file), at most 5 times
                    s["restarts"] = s.get("restarts", 0) + 1
                    if s["restarts"] > 5: s["status"] = "failed"; log(n, "wrapper exited without verdict 6 times: failed")
                if os.path.exists(f"{CLAIMS}/{s['card']}") and open(f"{CLAIMS}/{s['card']}").read().split()[1:2] == [n]: os.remove(f"{CLAIMS}/{s['card']}")
                log(n, "ended ->", s["status"]); save(st)
            elif s["status"] == "pending" and status_done(n, j): s["status"] = "done"; save(st)
        # 2. CPU task: the G-off comparison
        g = f"{RUN('goff', 0)}/goff_check.json"
        if st["jobs"]["GOFF0"]["status"] == "done" and st["goff"] is None:
            st["goff"] = "running"; save(st)
            if not os.path.exists(g): run_cpu("goff_check", [PY, "tools/partner_w/goff_check.py", "0"], TREE_G, f"{RUN('goff', 0)}/goff_check.log")
            ok = os.path.exists(g) and json.load(open(g)).get("G_off_pass") is True
            st["goff"] = "pass" if ok else "FAIL"; log("G-off:", st["goff"], "(on FAIL no arm is launched and nothing is stopped)"); save(st)
        if st["jobs"]["SMOKE0"]["status"] == "done" and not st.get("smoke"):
            st["smoke"] = "running"; save(st)
            run_cpu("smoke_check", [PY, "tools/partner_w/smoke_check.py"], TREE_DEV, f"{PW}/gates/smoke/smoke_check.log")
            ok = os.path.exists(SMOKE_PASS); st["smoke"] = "pass" if ok else "FAIL"; log("smoke test:", st["smoke"]); save(st)
        if st["jobs"]["GOFF0"]["status"] == "failed" and st["goff"] is None: st["goff"] = "FAIL"; log("G-off run failed"); save(st)
        # 3. launch
        if not dry and time.time() - last_launch > 120:
            for n in ORDER:
                j, s = J[n], st["jobs"][n]
                if s["status"] != "pending": continue
                ok = True
                for d in j["deps"]:
                    if d == "GATE": ok &= st["goff"] == "pass"
                    elif d == "SMOKE": ok &= os.path.exists(SMOKE_PASS) and arm_tree() is not None
                if not ok: continue
                card = pick(NEED_TRAIN)
                if card is None: continue
                tree = j["tree"]()
                jl = f"{PW}/sched/job_{n}.log"
                cmd = ["bash", f"{tree}/tools/partner_w/smoke.sh", str(card)] if j["arm"] == "smoke" else ["bash", f"{tree}/tools/partner_w/run_job.sh", j["arm"], str(j["seed"]), str(card)]
                p = subprocess.Popen(cmd, cwd=tree, stdout=open(jl, "a"), stderr=subprocess.STDOUT, start_new_session=True)
                open(f"{CLAIMS}/{card}", "w").write(f"{p.pid} {n}\n")
                s.update(status="running", pid=p.pid, card=card, started=now(), tree=tree); last_launch = time.time(); log(n, "launched on card", card, "pid", p.pid, "free", free_mib()[card], "MiB, need", NEED_TRAIN, "tree", tree); save(st)
                break
        if all(st["jobs"][n]["status"] in ("done", "failed") for n in J):
            log("all jobs finished:", {n: st["jobs"][n]["status"] for n in J}); break
        if st["goff"] == "FAIL" and st["jobs"]["SMOKE0"]["status"] != "running" and not any(st["jobs"][n]["status"] == "running" for n in J):
            log("G-off failed and nothing is running: scheduler exits (Part 1 stopped)"); break
        time.sleep(60)


if __name__ == "__main__":
    main()
