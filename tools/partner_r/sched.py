"""Phase R scheduler (detached daemon; nobody polls it).  Pattern of tools/partner_q/sched.py with the owner's GPU rule of 16 Nov (prereg "GPU rule"):
  - at most 3 jobs per card from the whole AAS-ideas family: my live claims on the card + every other live family training job on it (a python train_al.py / train_forkserver.py process whose cwd is under
    /storage/dd25007/AAS-ideas* and whose CUDA_VISIBLE_DEVICES is the card, that is not one of my wrappers' children) + live claims of other phases (/bhallukah/dd25007/phase*/claims*, read only); a claim
    whose pid is an ancestor of a counted process is the same job (counted once);
  - one claim per job, in ONE claims file (CLAIMS: lines "<wrapper pid> <job> card=<c> start=<iso>"), no lock dir;
  - launch only if, read from nvidia-smi immediately before the launch, free memory - PEAK >= 2 GiB; PEAK = 16,680 MiB (Phase Q's measured peak) for 256x128 arms; for sq224 arms max(16,680, the arm's own
    smoke peak from gates/peaks.json); sq224 gate runs use 18,000 MiB before any smoke peak exists;
  - after a launch on a card, that card is not considered again for SETTLE = 1500 s (as Phase Q);  best fit (eligible card with the least free memory that still fits);
  - gates first (gate jobs + CPU checks); every run waits for gates/RELEASE_MAIN (G-off, G-share, G-sq all PASS), SKY arms also for gates/RELEASE_SKY (full-supervision smokes PASS); Q30SQ_s needs C0SQ_s FINISHED;
    G-sup = the full-length GSUP run (SKY256 at train-seed 0), checked when it finishes; on a FAIL of any gate nothing more is launched and nothing is stopped;
  - a job is never stopped for an overrun; this scheduler kills nothing; a crashed attempt is restarted by the job wrapper (newest resume file); a wrapper that exits without a verdict is relaunched (<= 5 times).
State: STATE (json).  Log: LOG.  Restart-safe (a running job whose wrapper pid is alive is adopted).   usage: sched.py [--dry]"""
import os, sys, json, time, glob, subprocess, datetime

PR = "/bhallukah/dd25007/phaseR"; G = f"{PR}/gates"
CLAIMS = f"{PR}/claims.txt"; STATE = f"{PR}/sched/state.json"; LOG = f"{PR}/sched/sched.log"
TREE = "/storage/dd25007/AAS-ideas-r-run"
PEAK256 = 16680; SQ_GATE_PEAK = 18000; MAXJOBS = 3; SETTLE = 1500
PY = "/storage/dd25007/conda_envs/hitl/bin/python"
GATE_JOBS = ["GOFF_C0", "GOFF_Q30", "GSHARE", "GSQ_C0", "GSMK_SKYSQ", "GSQ_Q30", "GSQ_FRONT", "GSMK_SKY"]
GATE_NAME = {j: j.lower() for j in GATE_JOBS}
SQ_GATES = {"GSQ_C0", "GSQ_Q30", "GSMK_SKYSQ"}
ARM_SEEDS = {"C0CUT": (0, 1, 2, 3), "SKY256": (1, 2, 3), "SKYSQ": (0, 1, 2, 3), "C0SQ": (0, 1, 2, 3), "Q30SQ": (0, 1, 2, 3), "Q45": (0, 1, 2, 3), "FRONT30": (0, 1, 2, 3), "GSUP": (0,)}
SQ_ARMS = {"C0SQ": ["gsq_c0"], "Q30SQ": ["gsq_c0", "gsq_q30"], "SKYSQ": ["gsmk_skysq"]}                      # arm -> the smoke runs whose VRAM peak counts


def now(): return datetime.datetime.now().isoformat(timespec="seconds")
def log(*a):
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "a") as f: f.write(now() + " " + " ".join(str(x) for x in a) + "\n")
def sh(cmd): return subprocess.run(cmd, capture_output=True, text=True).stdout


def rundir(n):
    if n in GATE_JOBS: return f"{G}/{GATE_NAME[n]}"
    if n.startswith("EMBQ30_s"): return f"{PR}/feats_old/Q30_s{n.rsplit('_s', 1)[1]}"
    a, s = n.rsplit("_s", 1); return f"{PR}/runs/{a}/s{s}"


def jobs():
    J = {g: dict(arm="gate", deps=[]) for g in GATE_JOBS}
    for s in range(4): J[f"EMBQ30_s{s}"] = dict(arm="EMBQ30", seed=s, deps=[])      # Phase W's Q30 seeds 0-3: final-model features for the R1-removed comparator (minutes each)
    for a, seeds in ARM_SEEDS.items():
        for s in seeds:
            d = ["RELEASE_MAIN"] + (["RELEASE_SKY"] if a.startswith("SKY") or a == "GSUP" else []) + ([f"C0SQ_s{s}"] if a == "Q30SQ" else [])
            J[f"{a}_s{s}"] = dict(arm=a, seed=s, deps=d)
    return J


ORDER = (GATE_JOBS + ["C0SQ_s0", "C0CUT_s0", "SKYSQ_s0", "Q45_s0", "FRONT30_s0", "GSUP_s0", "C0SQ_s1", "C0SQ_s2", "C0SQ_s3"] + [f"EMBQ30_s{s}" for s in range(4)] + [f"Q30SQ_s{s}" for s in range(4)]
         + [f"{a}_s{s}" for s in (1, 2, 3) for a in ("SKYSQ", "Q45", "FRONT30", "C0CUT", "SKY256")])


def verdict(n): p = rundir(n) + "/run.done"; return open(p).read().strip() if os.path.exists(p) else None


def peak_for(n, J):
    if n in GATE_JOBS: return SQ_GATE_PEAK if n in SQ_GATES else PEAK256
    a = J[n]["arm"]
    if a in SQ_ARMS:
        P = json.load(open(f"{G}/peaks.json")) if os.path.exists(f"{G}/peaks.json") else {}
        v = [P.get(k) for k in SQ_ARMS[a]]
        if any(x is None for x in v): return None                                      # no smoke peak yet: an sq224 arm waits
        return max(PEAK256, max(v))
    return PEAK256


# ---- process / card accounting (as Phase Q) ------------------------------------------------------------------------------------------------------------------------------------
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
    others = []
    for p, (pp, st, cmd) in T.items():
        if st == "Z" or ("train_forkserver.py" not in cmd and "train_al.py" not in cmd) or "python" not in cmd.split(" ")[0]: continue
        if T.get(pp, (0, "", ""))[2].find("train_forkserver.py") >= 0 or T.get(pp, (0, "", ""))[2].find("train_al.py") >= 0: continue
        if mine_pids & set(ancestors(p, T)): continue
        try:
            if not os.readlink(f"/proc/{p}/cwd").startswith("/storage/dd25007/AAS-ideas"): continue
            env = dict(x.split("=", 1) for x in open(f"/proc/{p}/environ", "rb").read().decode(errors="replace").split("\0") if "=" in x)
        except Exception: continue
        cv = env.get("CUDA_VISIBLE_DEVICES", "").split(",")[0]
        others.append((int(cv) if cv.isdigit() else None, p))
    seen = {p for _, p in others}
    for f in glob.glob("/bhallukah/dd25007/phase*/claims*") + glob.glob("/bhallukah/dd25007/phase*/*/claims*"):
        if "/phaseR" in f: continue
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
                if any(pid in ancestors(q, T) or pid == q for q in seen): continue
                others.append((card, pid)); seen.add(pid)
    unk = 0
    for card, p in others:
        if card is None: unk += 1
        else: cnt[card] = cnt.get(card, 0) + 1
    if unk:
        for c in range(8): cnt[c] = cnt.get(c, 0) + unk
    return cnt


def free_mib():
    return {int(l.split(",")[0]): int(l.split(",")[1]) for l in sh(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"]).splitlines() if l.strip()}


def pick(st, mine, peak):
    cnt = family_counts(mine); fr = free_mib(); best = None
    for g, f in sorted(fr.items()):
        if cnt.get(g, 0) >= MAXJOBS or f - peak < 2048: continue
        if time.time() - st["last_card_launch"].get(str(g), 0) < SETTLE: continue
        if best is None or f < fr[best]: best = g
    return best


def load():
    return json.load(open(STATE)) if os.path.exists(STATE) else {"jobs": {}, "checks": {}, "last_card_launch": {}}
def save(st):
    os.makedirs(os.path.dirname(STATE), exist_ok=True); json.dump(st, open(STATE + ".tmp", "w"), indent=1); os.replace(STATE + ".tmp", STATE)


def run_cpu(name, args):
    log("cpu task", name, args)
    env = dict(os.environ, PYTHONHASHSEED="0", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
    with open(f"{G}/{name}.log", "a") as f: return subprocess.run([PY, "tools/partner_r/gate_check.py", args], cwd=TREE, stdout=f, stderr=subprocess.STDOUT, env=env).returncode


CHECKS = {"g_off_c0": ["GOFF_C0"], "g_off_q30": ["GOFF_Q30"], "g_share": ["GOFF_Q30", "GSHARE"], "g_sq": ["GSQ_C0", "GSQ_Q30", "GSQ_FRONT"], "g_sky_smoke": ["GSMK_SKY", "GSMK_SKYSQ"], "g_sup": ["GSUP_s0"]}


def main():
    dry = "--dry" in sys.argv; J = jobs(); st = load(); last_launch = 0.0
    for n in J: st["jobs"].setdefault(n, {"status": "pending"})
    st.setdefault("last_card_launch", {}); st.setdefault("checks", {})
    log("scheduler start; jobs", len(J), "tree", TREE, "dry" if dry else "")
    while True:
        cl = my_claims()
        for n, j in J.items():                                                       # 1. reap / adopt
            s = st["jobs"][n]
            if s["status"] == "running" and not alive(s["pid"]):
                v = verdict(n); s["status"] = "done" if v == "FINISHED" else ("failed" if v in ("GAVE_UP", "EXIT0_NO_CKPT50", "FAILED") else "pending"); s["ended"] = now()
                if s["status"] == "failed" and n in GATE_JOBS and s.get("tries", 1) < 3:       # a gate run that failed (OOM, node trouble): one more go, up to 3 tries
                    s["status"] = "pending"; s["tries"] = s.get("tries", 1) + 1; log(n, "gate run failed; retry", s["tries"]); os.remove(rundir(n) + "/run.done")
                elif s["status"] == "pending":
                    s["restarts"] = s.get("restarts", 0) + 1
                    if s["restarts"] > 5: s["status"] = "failed"; log(n, "wrapper exited without verdict 6 times: failed")
                write_claims([c for c in cl if c["job"] != n]); log(n, "ended ->", s["status"], "verdict", v); save(st)
            elif s["status"] == "pending" and verdict(n) == "FINISHED": s["status"] = "done"; save(st)
        for c, needed in CHECKS.items():                                              # 2. CPU checks
            if c not in st["checks"] and all(st["jobs"][x]["status"] == "done" for x in needed):
                st["checks"][c] = "running"; save(st); rc = run_cpu(c, c); st["checks"][c] = "PASS" if rc == 0 else "FAIL"; log("check", c, st["checks"][c]); save(st)
                if all(st["jobs"][g]["status"] == "done" for g in GATE_JOBS) and "peaks" not in st["checks"]: run_cpu("peaks", "peaks"); st["checks"]["peaks"] = "done"; save(st)
        if all(st["checks"].get(c) == "PASS" for c in ("g_off_c0", "g_off_q30", "g_share", "g_sq")) and not os.path.exists(f"{G}/RELEASE_MAIN"): open(f"{G}/RELEASE_MAIN", "w").write(now() + "\n"); log("RELEASE_MAIN written")
        if st["checks"].get("g_sky_smoke") == "PASS" and not os.path.exists(f"{G}/RELEASE_SKY"): open(f"{G}/RELEASE_SKY", "w").write(now() + "\n"); log("RELEASE_SKY written")
        fail = [c for c, v in st["checks"].items() if v == "FAIL"]
        if not dry and fail and not st.get("stop_logged"): st["stop_logged"] = True; log("GATE FAIL:", fail, "-> nothing more is launched, nothing is stopped"); save(st)
        if not dry and time.time() - last_launch > 60 and not fail:                   # 3. launch (one per tick)
            for n in ORDER:
                j, s = J[n], st["jobs"][n]
                if s["status"] != "pending": continue
                ok = True
                for d in j["deps"]:
                    if d in ("RELEASE_MAIN", "RELEASE_SKY"): ok &= os.path.exists(f"{G}/{d}")
                    else: ok &= st["jobs"][d]["status"] == "done"
                if not ok: continue
                peak = peak_for(n, J)
                if peak is None: continue
                card = pick(st, cl, peak)
                if card is None: continue
                fr = free_mib().get(card, 0)                                          # read again immediately before the launch
                if fr - peak < 2048: continue
                jl = f"{PR}/sched/job_{n}.log"; os.makedirs(os.path.dirname(jl), exist_ok=True); env = dict(os.environ, NEED_MIB=str(peak + 2048))
                cmd = ["bash", f"{TREE}/tools/partner_r/gates.sh", GATE_NAME[n], str(card)] if n in GATE_JOBS else ["bash", f"{TREE}/tools/partner_r/embq30.sh", str(j["seed"]), str(card)] if j["arm"] == "EMBQ30" else ["bash", f"{TREE}/tools/partner_r/run_job.sh", j["arm"], str(j["seed"]), str(card)]
                p = subprocess.Popen(cmd, cwd=TREE, stdout=open(jl, "a"), stderr=subprocess.STDOUT, start_new_session=True, env=env)
                cl.append(dict(pid=p.pid, job=n, card=card, start=now())); write_claims(cl)
                s.update(status="running", pid=p.pid, card=card, started=now(), tree=TREE, peak_mib=peak); st["last_card_launch"][str(card)] = time.time(); last_launch = time.time()
                log(n, "launched on card", card, "pid", p.pid, "free", fr, "MiB, peak", peak, "family jobs on the card before:", family_counts([c for c in cl if c["pid"] != p.pid]).get(card, 0)); save(st)
                break
        if all(st["jobs"][n]["status"] in ("done", "failed") for n in J):
            log("all jobs finished:", {n: st["jobs"][n]["status"] for n in J}); open(f"{PR}/sched/ENDED", "w").write(now() + "\n"); break
        if fail and not any(st["jobs"][n]["status"] == "running" for n in J): log("gate failed and nothing is running: scheduler exits"); open(f"{PR}/sched/ENDED", "w").write(now() + "\n"); break
        open(f"{PR}/sched/heartbeat", "w").write(now()); time.sleep(60)


if __name__ == "__main__":
    main()
