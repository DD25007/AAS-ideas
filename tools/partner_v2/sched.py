"""Phase V2a scheduler (detached daemon; nobody polls it).  Runs the job table below on the shared cards under the prereg's GPU rule:
  - no shared lock directory; a job starts on a card only if the card's free memory >= the job's need (training: CR-E's measured peak 31,010 MiB + 2 GiB = 33,058; matcher shard: 0.9 GiB + 2 GiB = 3,072),
  - at most ONE job of this repo per card: a card is skipped if a claims file (CLAIMS/<card> = "<wrapper pid> <job>") names a live wrapper, or if any process whose cwd is under /storage/dd25007/AAS-ideas* runs on it
    (this scheduler's own jobs are such processes; the other phases' jobs of this repo count too),
  - best fit: the eligible card with the least free memory that still fits, so the large-memory cards stay free for the large jobs,
  - 120 s after every launch before the next pick (a new job shows in nvidia-smi only after its start-up),
  - a job is never stopped for an overrun; a crashed attempt is restarted by the job wrapper itself; the only thing this scheduler ever stops is the arms of a failed G-pre, by the wrapper's own process group.
State: STATE (json); log: LOG.  Restart-safe: a running job whose wrapper pid is alive is adopted.   usage: sched.py [--dry]"""
import os, sys, json, time, subprocess, signal, datetime

PV2 = "/bhallukah/dd25007/phaseV2"; CLAIMS = f"{PV2}/claims"; STATE = f"{PV2}/sched/state.json"; LOG = f"{PV2}/sched/sched.log"
TREE_R = "/storage/dd25007/AAS-ideas-v2a-r"      # frozen at the launch commit: pre / gpre / S / Bv / D
TREE_B = "/storage/dd25007/AAS-ideas-v2a-b"      # frozen at d0b191c (the commit of the V1 G-on segment): B
NEED_TRAIN, NEED_MATCH = 33058, 3072
PY = "/storage/dd25007/conda_envs/hitl/bin/python"
RUN = lambda k, s: {"pre": f"{PV2}/runs/PRE/s{s}", "gpre": f"{PV2}/runs/GPRE/s{s}", "S": f"{PV2}/runs/M_S/s{s}", "Bv": f"{PV2}/runs/M_B/s{s}", "B": f"{PV2}/runs/M_LF/s{s}"}[k]


def now(): return datetime.datetime.now().isoformat(timespec="seconds")
def log(*a):
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "a") as f: f.write(now() + " " + " ".join(str(x) for x in a) + "\n")
def sh(cmd): return subprocess.run(cmd, capture_output=True, text=True).stdout


def jobs():
    J = {}
    for i in range(3): J[f"D{i}"] = dict(kind="Dm", seed=i, need=NEED_MATCH, tree=TREE_R, cmd=["bash", f"{TREE_R}/tools/partner_v2/run_dmatch.sh", str(i)], done=f"{PV2}/D/jobs/shard{i}/run.done", deps=[])
    for s in range(4): J[f"PRE{s}"] = dict(kind="pre", seed=s, need=NEED_TRAIN, tree=TREE_R, cmd=["bash", f"{TREE_R}/tools/partner_v2/run_job.sh", "pre", str(s)], done=RUN("pre", s) + "/run.done", deps=[])
    for s in range(4): J[f"B{s}"] = dict(kind="B", seed=s, need=NEED_TRAIN, tree=TREE_B, cmd=["bash", f"{TREE_R}/tools/partner_v2/run_job.sh", "B", str(s)], done=RUN("B", s) + "/run.done", deps=[])
    for s in range(4): J[f"GPRE{s}"] = dict(kind="gpre", seed=s, need=NEED_TRAIN, tree=TREE_R, cmd=["bash", f"{TREE_R}/tools/partner_v2/run_job.sh", "gpre", str(s)], done=RUN("gpre", s) + "/run.done", deps=[f"PRE{s}"])
    for s in range(4):
        for k in ("S", "Bv"): J[f"{k}{s}"] = dict(kind=k, seed=s, need=NEED_TRAIN, tree=TREE_R, cmd=["bash", f"{TREE_R}/tools/partner_v2/run_job.sh", k, str(s)], done=RUN(k, s) + "/run.done", deps=[f"GPRE{s}", f"GATE{s}"])
    return J


ORDER = ["D0", "D1", "D2", "PRE0", "PRE1", "PRE2", "PRE3", "B0", "B1", "B2", "B3", "GPRE0", "GPRE1", "GPRE2", "GPRE3"] + [f"{k}{s}" for s in range(4) for k in ("S", "Bv")]


def status_done(j): return os.path.exists(j["done"]) and open(j["done"]).read().strip() == "FINISHED"
def status_failed(j): return os.path.exists(j["done"]) and open(j["done"]).read().strip() == "GAVE_UP"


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
    return json.load(open(STATE)) if os.path.exists(STATE) else {"jobs": {}, "gpre_failed": False, "cpu": {}}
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
    log("scheduler start; jobs", len(J), "dry" if dry else "")
    while True:
        # 1. reap / adopt
        for n, j in J.items():
            s = st["jobs"][n]
            if s["status"] == "running" and not alive(s["pid"]):
                s["status"] = "done" if status_done(j) else ("failed" if status_failed(j) else "pending"); s["ended"] = now()
                if s["status"] == "pending":                                                       # the wrapper exited without a verdict: relaunch (it resumes from the newest resume file), at most 5 times
                    s["restarts"] = s.get("restarts", 0) + 1
                    if s["restarts"] > 5: s["status"] = "failed"; log(n, "wrapper exited without verdict 6 times: failed")
                if os.path.exists(f"{CLAIMS}/{s['card']}") and open(f"{CLAIMS}/{s['card']}").read().split()[1:2] == [n]: os.remove(f"{CLAIMS}/{s['card']}")
                log(n, "ended ->", s["status"]); save(st)
            elif s["status"] == "pending" and status_done(j): s["status"] = "done"; save(st)
        # 2. CPU tasks: G-pre check per seed; the post-hoc gate of the B runs at their epoch 20
        for sd in range(4):
            g = f"{PV2}/runs/GPRE/s{sd}/gpre_check.json"
            if st["jobs"][f"GPRE{sd}"]["status"] == "done" and not os.path.exists(g) and not st["cpu"].get(f"gpre{sd}"):
                st["cpu"][f"gpre{sd}"] = "running"; save(st)
                run_cpu(f"gpre_check{sd}", [PY, "tools/partner_v2/gpre_check.py", str(sd)], TREE_R, f"{PV2}/runs/GPRE/s{sd}/gpre_check.log")
                ok = os.path.exists(g) and json.load(open(g)).get("G_pre_pass") is True
                st["cpu"][f"gpre{sd}"] = "pass" if ok else "FAIL"; log(f"G-pre seed {sd}:", st["cpu"][f"gpre{sd}"])
                if not ok: st["gpre_failed"] = True
                save(st)
            if sd >= 1 and st["jobs"][f"B{sd}"]["status"] in ("running", "done") and not st["cpu"].get(f"posthoc{sd}"):
                dmp = f"{RUN('B', sd)}/dump/merge_state_s{sd}_epoch20.npz"; wrote = False
                for l in sh(["bash", "-c", f"grep -l 'dump-merge-state\\] wrote .*merge_state_s{sd}_epoch20.npz' {RUN('B', sd)}/attempt_*.log 2>/dev/null"]).split(): wrote = True
                if wrote and os.path.exists(dmp):
                    st["cpu"][f"posthoc{sd}"] = "running"; save(st)
                    rc = run_cpu(f"posthoc{sd}", ["bash", "tools/partner_v2/posthoc_gate.sh", str(sd)], TREE_R, f"{RUN('B', sd)}/posthoc_run.log")
                    pj = f"{RUN('B', sd)}/posthoc_g_on.json"; ok = os.path.exists(pj) and json.load(open(pj)).get("G_on_pass") is True
                    st["cpu"][f"posthoc{sd}"] = "pass" if ok else "FAIL"; log(f"post-hoc gate B seed {sd}:", st["cpu"][f"posthoc{sd}"], "(the run is NOT stopped on failure)"); save(st)
        # 3. G-pre failure: stop launching arms; stop the running arms by their wrapper's own process group
        if st["gpre_failed"]:
            for n, j in J.items():
                s = st["jobs"][n]
                if j["kind"] in ("S", "Bv") and s["status"] in ("pending", "running"):
                    if s["status"] == "running":
                        try: os.killpg(os.getpgid(s["pid"]), signal.SIGTERM)
                        except Exception as e: log("kill", n, e)
                    s["status"] = "blocked"; log(n, "blocked: G-pre failed"); save(st)
        # 4. launch
        if not dry and time.time() - last_launch > 120:
            for n in ORDER:
                j, s = J[n], st["jobs"][n]
                if s["status"] != "pending": continue
                ok = True
                for d in j["deps"]:
                    if d.startswith("GATE"): ok &= st["cpu"].get(f"gpre{d[4:]}") == "pass"
                    else: ok &= st["jobs"][d]["status"] == "done"
                if not ok: continue
                card = pick(j["need"])
                if card is None: continue
                jl = f"{PV2}/sched/job_{n}.log"
                p = subprocess.Popen(j["cmd"] + [str(card)], cwd=j["tree"], stdout=open(jl, "a"), stderr=subprocess.STDOUT, start_new_session=True)
                open(f"{CLAIMS}/{card}", "w").write(f"{p.pid} {n}\n")
                s.update(status="running", pid=p.pid, card=card, started=now(), tree=j["tree"]); last_launch = time.time(); log(n, "launched on card", card, "pid", p.pid, "free", free_mib()[card], "MiB, need", j["need"], "tree", j["tree"]); save(st)
                break
        if all(st["jobs"][n]["status"] in ("done", "failed", "blocked") for n in J):
            log("all jobs finished:", {n: st["jobs"][n]["status"] for n in J}); break
        time.sleep(60)


if __name__ == "__main__":
    main()
