"""Phase Q scheduler (detached daemon; nobody polls it).  Pattern of tools/partner_w/sched.py with the owner's GPU rule of 16 Nov (prereg "GPU rule"):
  - at most 3 jobs per card from the whole AAS-ideas family: my live claims on the card + every other live family training job on it (a python train_al.py / train_forkserver.py process whose cwd is under
    /storage/dd25007/AAS-ideas* and whose CUDA_VISIBLE_DEVICES is the card, that is not one of my wrappers' children) + live claims of other phases (/bhallukah/dd25007/phase*/claims*, read only); a claim
    whose pid is an ancestor of a counted process is the same job (counted once);
  - one claim per job, in ONE claims file (CLAIMS: lines "<wrapper pid> <job> card=<c> start=<iso>"), no lock dir;
  - launch only if, read from nvidia-smi immediately before the launch, free memory - PEAK >= 2 GiB; PEAK = 31,016 MiB = the largest full-run peak in Phase W's vram.csv (arms E, Q15, Q30; the M_FU path
    is Phase W's arm E, C0 has no E1/W peak record so it takes the M_FU value) -> NEED = 33,064 MiB;
  - after a launch on a card, that card is not considered again for SETTLE seconds (the prompt says 120 s; a trainer takes ~10 min after launch before its CUDA context and the 14 GiB ballast appear, so 120 s
    would let three launches pass the same free-memory reading; SETTLE = 1500 s is the stricter reading of the same rule);
  - best fit (eligible card with the least free memory that still fits);
  - ordering / dependencies: GATE first (G-tree); then C0_s4, SMOKE, C0_s5..7; M_FU_s and Q30_s need C0_s finished (N_s) and SMOKE_PASS; nothing is launched if the gate failed;
  - a job is never stopped for an overrun; this scheduler kills nothing; a crashed attempt is restarted by the job wrapper (newest resume file); a wrapper that exits without a verdict is relaunched (<= 5 times).
State: STATE (json).  Log: LOG.  Restart-safe (a running job whose wrapper pid is alive is adopted).   usage: sched.py [--dry]"""
import os, sys, json, time, glob, subprocess, datetime

PQ = "/bhallukah/dd25007/phaseQ"; PQR = "/storage/dd25007/phaseQ_runs"
CLAIMS = f"{PQR}/claims.txt"; STATE = f"{PQR}/sched/state.json"; LOG = f"{PQR}/sched/sched.log"
TREE = "/storage/dd25007/AAS-ideas-q-run"
PEAK = 31016; NEED = PEAK + 2048; MAXJOBS = 3; SETTLE = 1500
PY = "/storage/dd25007/conda_envs/hitl/bin/python"
SEEDS = (4, 5, 6, 7)


def now(): return datetime.datetime.now().isoformat(timespec="seconds")
def log(*a):
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "a") as f: f.write(now() + " " + " ".join(str(x) for x in a) + "\n")
def sh(cmd): return subprocess.run(cmd, capture_output=True, text=True).stdout


def rundir(n):
    if n == "GATE": return f"{PQR}/gates/gtree"
    if n == "SMOKE": return f"{PQR}/gates/smoke"
    a, s = n.rsplit("_s", 1); return f"{PQR}/{a}/s{s}"


def jobs():
    J = {"GATE": dict(arm="gate", deps=[]), "SMOKE": dict(arm="smoke", deps=["GATE"])}
    for s in SEEDS:
        J[f"C0_s{s}"] = dict(arm="C0", seed=s, deps=["GATE"])
        for a in ("M_FU", "Q30"): J[f"{a}_s{s}"] = dict(arm=a, seed=s, deps=["GATE", "SMOKE", f"C0_s{s}"])
    return J


ORDER = ["GATE", "C0_s4", "SMOKE", "C0_s5", "C0_s6", "C0_s7"] + [f"{a}_s{s}" for s in SEEDS for a in ("M_FU", "Q30")]


def verdict(n): p = rundir(n) + "/run.done"; return open(p).read().strip() if os.path.exists(p) else None


# ---- process / card accounting -------------------------------------------------------------------------------------------------------------------------------------------------
def procs():
    T = {}
    for p in os.listdir("/proc"):
        if not p.isdigit(): continue
        try:
            st = open(f"/proc/{p}/stat").read(); ppid = int(st[st.rindex(")") + 2:].split()[1]); state = st[st.rindex(")") + 2:].split()[0]
            cmd = open(f"/proc/{p}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace")
        except Exception: continue
        T[int(p)] = (ppid, state, cmd)
    return T


def ancestors(p, T):
    out = []
    while p in T and T[p][0] > 1 and len(out) < 50: p = T[p][0]; out.append(p)
    return out


def alive(pid):
    try:
        if os.waitpid(pid, os.WNOHANG) != (0, 0): return False
    except ChildProcessError: pass
    try:
        os.kill(pid, 0)
        st = open(f"/proc/{pid}/stat").read(); return st[st.rindex(")") + 2:].split()[0] != "Z"
    except Exception: return False


def my_claims():
    out = []
    if os.path.exists(CLAIMS):
        for l in open(CLAIMS):
            t = l.split()
            if len(t) >= 3 and t[0].isdigit() and alive(int(t[0])): out.append(dict(pid=int(t[0]), job=t[1], card=int(t[2].split("=")[1])))
    return out


def write_claims(cl):
    with open(CLAIMS + ".tmp", "w") as f:
        for c in cl: f.write(f"{c['pid']} {c['job']} card={c['card']} start={c.get('start', '')}\n")
    os.replace(CLAIMS + ".tmp", CLAIMS)


def family_counts(mine):
    """card -> number of live AAS-ideas family jobs (mine included).  Other phases' jobs: training processes and claims, deduplicated by ancestry."""
    T = procs(); cnt = {}; mine_pids = {c["pid"] for c in mine}
    for c in mine: cnt[c["card"]] = cnt.get(c["card"], 0) + 1
    others = []                                         # (card, pid of the job's root)
    for p, (pp, st, cmd) in T.items():
        if st == "Z" or ("train_forkserver.py" not in cmd and "train_al.py" not in cmd) or "python" not in cmd.split(" ")[0]: continue
        if T.get(pp, (0, "", ""))[2].find("train_forkserver.py") >= 0 or T.get(pp, (0, "", ""))[2].find("train_al.py") >= 0: continue     # a worker / child of a job's main process
        if mine_pids & set(ancestors(p, T)): continue
        try:
            if not os.readlink(f"/proc/{p}/cwd").startswith("/storage/dd25007/AAS-ideas"): continue
            env = dict(x.split("=", 1) for x in open(f"/proc/{p}/environ", "rb").read().decode(errors="replace").split("\0") if "=" in x)
        except Exception: continue
        cv = env.get("CUDA_VISIBLE_DEVICES", "").split(",")[0]
        others.append((int(cv) if cv.isdigit() else None, p))
    seen = {p for _, p in others}
    for f in glob.glob("/bhallukah/dd25007/phase*/claims*") + glob.glob("/bhallukah/dd25007/phase*/*/claims*"):
        if "/phaseQ" in f: continue
        files = glob.glob(f + "/*") if os.path.isdir(f) else [f]
        for g in files:
            try: lines = open(g, errors="replace").read().splitlines()
            except Exception: continue
            for l in lines:
                t = l.split()
                if not t or not t[0].isdigit(): continue
                pid = int(t[0])
                if not alive(pid) or pid in mine_pids: continue
                card = int(os.path.basename(g)) if os.path.basename(g).isdigit() else next((int(x.split("=")[1]) for x in t if x.startswith("card=") and x.split("=")[1].isdigit()), None)
                if any(pid in ancestors(q, T) or pid == q for q in seen): continue          # same job as a process already counted
                others.append((card, pid)); seen.add(pid)
    unk = 0
    for card, p in others:
        if card is None: unk += 1
        else: cnt[card] = cnt.get(card, 0) + 1
    if unk:
        for c in range(8): cnt[c] = cnt.get(c, 0) + unk                      # unknown card: counted everywhere (conservative)
    return cnt


def free_mib():
    return {int(l.split(",")[0]): int(l.split(",")[1]) for l in sh(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"]).splitlines() if l.strip()}


def pick(st, mine):
    cnt = family_counts(mine); fr = free_mib(); best = None
    for g, f in sorted(fr.items()):
        if cnt.get(g, 0) >= MAXJOBS or f - PEAK < 2048: continue
        if time.time() - st["last_card_launch"].get(str(g), 0) < SETTLE: continue
        if best is None or f < fr[best]: best = g
    return best


def load():
    return json.load(open(STATE)) if os.path.exists(STATE) else {"jobs": {}, "gate": None, "smoke": None, "last_card_launch": {}}
def save(st):
    os.makedirs(os.path.dirname(STATE), exist_ok=True); json.dump(st, open(STATE + ".tmp", "w"), indent=1); os.replace(STATE + ".tmp", STATE)


def run_cpu(name, cmd, outlog):
    log("cpu task", name, " ".join(cmd))
    env = dict(os.environ, PYTHONHASHSEED="0", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with open(outlog, "a") as f: return subprocess.run(cmd, cwd=TREE, stdout=f, stderr=subprocess.STDOUT, env=env).returncode


def main():
    dry = "--dry" in sys.argv; J = jobs(); st = load(); last_launch = 0.0
    for n in J: st["jobs"].setdefault(n, {"status": "pending"})
    st.setdefault("last_card_launch", {}); st.setdefault("gate", None); st.setdefault("smoke", None)
    log("scheduler start; jobs", len(J), "tree", TREE, "NEED", NEED, "dry" if dry else "")
    while True:
        cl = my_claims()
        for n, j in J.items():                                                       # 1. reap / adopt
            s = st["jobs"][n]
            if s["status"] == "running" and not alive(s["pid"]):
                v = verdict(n); s["status"] = "done" if v == "FINISHED" else ("failed" if v in ("GAVE_UP", "EXIT0_NO_CKPT50", "FAILED") else "pending"); s["ended"] = now()
                if s["status"] == "pending":
                    s["restarts"] = s.get("restarts", 0) + 1
                    if s["restarts"] > 5: s["status"] = "failed"; log(n, "wrapper exited without verdict 6 times: failed")
                write_claims([c for c in cl if c["job"] != n]); log(n, "ended ->", s["status"], "verdict", v); save(st)
            elif s["status"] == "pending" and verdict(n) == "FINISHED": s["status"] = "done"; save(st)
        if st["jobs"]["GATE"]["status"] == "done" and st["gate"] is None:           # 2. CPU checks
            st["gate"] = "running"; save(st); run_cpu("gate_check", [PY, "tools/partner_q/gate_check.py"], f"{PQR}/gates/gtree/gate_check.log")
            ok = os.path.exists(f"{PQR}/gates/gtree/gate_tree.json") and json.load(open(f"{PQR}/gates/gtree/gate_tree.json")).get("PASS") is True
            st["gate"] = "pass" if ok else "FAIL"; log("G-tree:", st["gate"], "(on FAIL nothing more is launched, nothing is stopped)"); save(st)
        if st["jobs"]["GATE"]["status"] == "failed" and st["gate"] is None: st["gate"] = "FAIL"; log("gate run failed"); save(st)
        if st["jobs"]["SMOKE"]["status"] == "done" and st["smoke"] is None:
            st["smoke"] = "running"; save(st); run_cpu("smoke_check", [PY, "tools/partner_q/smoke_check.py"], f"{PQR}/gates/smoke/smoke_check.log")
            ok = os.path.exists(f"{PQR}/gates/smoke/SMOKE_PASS"); st["smoke"] = "pass" if ok else "FAIL"; log("smoke test:", st["smoke"]); save(st)
        if not dry and time.time() - last_launch > 60 and st["gate"] != "FAIL":      # 3. launch (one per tick)
            for n in ORDER:
                j, s = J[n], st["jobs"][n]
                if s["status"] != "pending": continue
                ok = True
                for d in j["deps"]:
                    if d == "GATE": ok &= (st["gate"] == "pass") or n == "GATE"
                    elif d == "SMOKE": ok &= st["smoke"] == "pass"
                    else: ok &= st["jobs"][d]["status"] == "done"
                if n == "GATE": ok = True
                if not ok: continue
                card = pick(st, cl)
                if card is None: continue
                fr = free_mib().get(card, 0)                                          # read again immediately before the launch
                if fr - PEAK < 2048: continue
                jl = f"{PQR}/sched/job_{n}.log"; os.makedirs(os.path.dirname(jl), exist_ok=True)
                cmd = ["bash", f"{TREE}/tools/partner_q/gate.sh", str(card)] if n == "GATE" else ["bash", f"{TREE}/tools/partner_q/smoke.sh", str(card)] if n == "SMOKE" else ["bash", f"{TREE}/tools/partner_q/run_job.sh", j["arm"], str(j["seed"]), str(card)]
                p = subprocess.Popen(cmd, cwd=TREE, stdout=open(jl, "a"), stderr=subprocess.STDOUT, start_new_session=True)
                cl.append(dict(pid=p.pid, job=n, card=card, start=now())); write_claims(cl)
                s.update(status="running", pid=p.pid, card=card, started=now(), tree=TREE); st["last_card_launch"][str(card)] = time.time(); last_launch = time.time()
                log(n, "launched on card", card, "pid", p.pid, "free", fr, "MiB, peak", PEAK, "need", NEED, "family jobs on the card before:", family_counts([c for c in cl if c["pid"] != p.pid]).get(card, 0)); save(st)
                break
        if all(st["jobs"][n]["status"] in ("done", "failed") for n in J): log("all jobs finished:", {n: st["jobs"][n]["status"] for n in J}); break
        if st["gate"] == "FAIL" and not any(st["jobs"][n]["status"] == "running" for n in J): log("gate failed and nothing is running: scheduler exits"); break
        open(f"{PQR}/sched/heartbeat", "w").write(now()); time.sleep(60)


if __name__ == "__main__":
    main()
