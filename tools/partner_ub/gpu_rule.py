"""Phase UB: the owner's GPU rule as code (pattern of Phase MS0's ours/nod/launch/sched.py, read-only copy of its accounting ideas):
  - at most MAXJOBS = 3 jobs per card across the whole AAS-ideas family: my live claims + every other live family training job on the card (python train_al.py / train_forkserver.py whose cwd is under
    /storage/dd25007/AAS-ideas* and whose CUDA_VISIBLE_DEVICES is the card, not a child of a counted job) + live claims of other phases (read only) + every distinct GPU compute process of this user (independent count);
  - launch only if, read from nvidia-smi immediately before the launch, free memory - peak >= 2 GiB;
  - (owner, 22 Nov 2026, replaces the 1,500 s wait after a launch) a launched job RESERVES its peak on its card until it has been running RESERVE_WINDOW seconds: reserved = max(0, peak - what its process tree uses now),
    subtracted from the card's free memory, so a card can take its 2nd and 3rd job at once when free - reserved - new peak >= 2 GiB;
  - claims: ONE claims file (CLAIMS), '<pid> <job> card=<c> start=<iso>'; no lock directory; nothing here ever kills a process.
usage (CLI): gpu_rule.py eligible <peak_mib>        -> prints the eligible cards (free - peak >= 2048, < 3 jobs, settled), best fit first"""
import os, sys, glob, json, time, subprocess, datetime
UB = "/bhallukah/dd25007/phaseUB"; CLAIMS = f"{UB}/claims.txt"; SETTLE_FILE = f"{UB}/last_launch.json"; RESERVE_FILE = f"{UB}/reservations.json"
MAXJOBS = 3; RESERVE_WINDOW = 1500; MARGIN = 2048      # the prompt's limit: at most 3 jobs per card (a 2-job limit was applied 21 Nov 2026 by mistake and reverted the same day: owner: 'i thought the maxjobs was at 1... revert it back to 3')
COOLDOWN_FILE = f"{UB}/card_cooldown.json"; OOM_COOLDOWN = 300       # owner, 22 Nov 2026: after an OOM on a card, no launch (retry or new job) on that card for this many seconds (first 30 min, then changed to 5 min: the free-VRAM check already keeps jobs off a card someone filled)


def note_oom(card, secs=OOM_COOLDOWN):
    d = json.load(open(COOLDOWN_FILE)) if os.path.exists(COOLDOWN_FILE) else {}
    d[str(card)] = max(float(d.get(str(card), 0)), time.time() + secs); tmp = COOLDOWN_FILE + f".{os.getpid()}.tmp"; json.dump(d, open(tmp, "w")); os.replace(tmp, COOLDOWN_FILE)


def cooling(card):
    try: return min(float(json.load(open(COOLDOWN_FILE)).get(str(card), 0)) - time.time(), OOM_COOLDOWN)       # capped: a wrapper started under an older, longer setting cannot hold a card longer than the current rule
    except Exception: return 0.0


OUR_REPO_PEAK = 31016      # runs of our repo (Phase R deviation 10)


def sh(cmd): return subprocess.run(cmd, capture_output=True, text=True).stdout


def procs():
    T = {}
    for p in os.listdir("/proc"):
        if not p.isdigit(): continue
        try:
            st = open(f"/proc/{p}/stat").read(); r = st[st.rindex(")") + 2:].split(); cmd = open(f"/proc/{p}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace")
        except Exception: continue
        T[int(p)] = (int(r[1]), r[0], cmd)
    return T


def ancestors(p, T):
    out = []
    while p in T and T[p][0] > 1 and len(out) < 50: p = T[p][0]; out.append(p)
    return out


def alive(pid):
    try:
        os.kill(pid, 0); st = open(f"/proc/{pid}/stat").read(); return st[st.rindex(")") + 2:].split()[0] != "Z"
    except Exception: return False


def my_claims():
    out = []
    if os.path.exists(CLAIMS):
        for l in open(CLAIMS):
            import re
            t = l.split(); m = re.search(r" card=(\d+)", l); s = re.search(r" start=(\S*)", l)
            if t and t[0].isdigit() and m and alive(int(t[0])): out.append(dict(pid=int(t[0]), job=t[1], card=int(m.group(1)), start=(s.group(1) if s else "")))
    return out


def write_claims(cl):
    """atomic rewrite of the claims file; the tmp file is unique per process (a shared '.tmp' made concurrent wrappers raise FileNotFoundError at os.replace: 23 Nov, it killed the wrapper of P1_ice_256x128_s0 after it had started its trainer)"""
    os.makedirs(UB, exist_ok=True); tmp = f"{CLAIMS}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        for c in cl: f.write(f"{c['pid']} {c['job'].replace(' ', '_')} card={c['card']} start={c.get('start', '')}\n")
    os.replace(tmp, CLAIMS)


def add_claim(pid, job, card):
    import fcntl
    with open(CLAIMS + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        cl = [c for c in my_claims() if c["pid"] != pid]; cl.append(dict(pid=pid, job=job, card=card, start=datetime.datetime.now().isoformat(timespec="seconds"))); write_claims(cl)


def mark_launch(card, pid, peak, hold=None):
    """record (atomically) that process `pid` (a wrapper) starts using `card` now and may grow to `peak` MiB: reserved until it has run RESERVE_WINDOW seconds"""
    import fcntl
    with open(RESERVE_FILE + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try: d = json.load(open(RESERVE_FILE))
        except Exception: d = {}
        d = {k: v for k, v in d.items() if alive(int(k))}; d[str(pid)] = dict(card=int(card), peak=int(peak), t=time.time() - (RESERVE_WINDOW - hold if hold is not None else 0))      # hold: a TENTATIVE reservation (a waiting wrapper that moved cards) lasts only `hold` s
        tmp = RESERVE_FILE + f".{os.getpid()}.tmp"; json.dump(d, open(tmp, "w")); os.replace(tmp, RESERVE_FILE)


def gpu_used_by(T):
    """{(card, pid): MiB} of every GPU compute process (nvidia-smi), for the reservation arithmetic"""
    uu = {}
    for l in sh(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"]).splitlines():
        if "," in l: i, u = l.split(","); uu[u.strip()] = int(i)
    out = {}
    for l in sh(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"]).splitlines():
        t = [x.strip() for x in l.split(",")]
        if len(t) == 3 and t[1].isdigit() and t[2].isdigit() and t[0] in uu: out[(uu[t[0]], int(t[1]))] = int(t[2])
    return out


def reserved(exclude_pid=None):
    """{card: MiB} still to be taken by my launched jobs that are inside their RESERVE_WINDOW: peak minus what the job's process tree already uses (never negative)"""
    try: d = json.load(open(RESERVE_FILE))
    except Exception: return {}
    T = procs(); used = gpu_used_by(T); out = {}
    for k, v in d.items():
        pid = int(k)
        if pid == exclude_pid or not alive(pid) or time.time() - v["t"] > RESERVE_WINDOW: continue
        mine = sum(m for (c, p), m in used.items() if c == v["card"] and (p == pid or pid in ancestors(p, T)))
        out[v["card"]] = out.get(v["card"], 0) + max(0, v["peak"] - mine)
    return out


def family_counts(mine):
    T = procs(); cnt = {}; mine_pids = {c["pid"] for c in mine}
    for c in mine: cnt[c["card"]] = cnt.get(c["card"], 0) + 1
    others = []
    for p, (pp, st, cmd) in T.items():
        if st == "Z" or ("train_forkserver.py" not in cmd and "train_al.py" not in cmd) or "python" not in cmd.split(" ")[0]: continue
        if "train_forkserver.py" in T.get(pp, (0, "", ""))[2] or "train_al.py" in T.get(pp, (0, "", ""))[2]: continue
        if p in mine_pids or (mine_pids & set(ancestors(p, T))): continue          # the claimed process itself (train_forkserver.py of our own repo's runs) is already counted by its claim: it was counted twice before 22 Nov 2026 11:30
        try:
            if not os.readlink(f"/proc/{p}/cwd").startswith("/storage/dd25007/AAS-ideas"): continue
            env = dict(x.split("=", 1) for x in open(f"/proc/{p}/environ", "rb").read().decode(errors="replace").split("\0") if "=" in x)
        except Exception: continue
        cv = env.get("CUDA_VISIBLE_DEVICES", "").split(",")[0]; others.append((int(cv) if cv.isdigit() else None, p))
    seen = {p for _, p in others}
    for f in glob.glob("/bhallukah/dd25007/phase*/claims*") + glob.glob("/bhallukah/dd25007/phase*/*/claims*") + glob.glob("/storage/dd25007/phase*_runs/claims*"):
        if "/phaseUB" in f: continue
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


def user_gpu_jobs():
    me = os.getuid(); T = procs(); uu = {}
    for l in sh(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"]).splitlines():
        if "," in l: i, u = l.split(","); uu[u.strip()] = int(i)
    pc = []
    for l in sh(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"]).splitlines():
        if "," not in l: continue
        u, p = [x.strip() for x in l.split(",")]
        try:
            if os.stat(f"/proc/{p}").st_uid == me: pc.append((uu.get(u), int(p)))
        except Exception: continue
    pids = {p for _, p in pc}; cnt = {}
    for card, p in pc:
        if pids & set(ancestors(p, T)): continue
        cnt[card] = cnt.get(card, 0) + 1
    return cnt


def free_mib():
    return {int(l.split(",")[0]): int(l.split(",")[1]) for l in sh(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"]).splitlines() if l.strip()}


def eligible(peak, ignore_settle=False):          # ignore_settle kept for old callers (no effect)
    """cards that satisfy the rule right now, best fit (least free memory that still fits) first"""
    mine = my_claims(); cnt = family_counts(mine)
    for c, n in user_gpu_jobs().items(): cnt[c] = max(cnt.get(c, 0), n)
    fr = free_mib(); rs = reserved(); out = []
    for g, f in fr.items():
        f -= rs.get(g, 0)
        if cnt.get(g, 0) >= MAXJOBS or f - peak < MARGIN: continue
        if cooling(g) > 0: continue                            # an OOM happened on this card less than OOM_COOLDOWN seconds ago
        out.append((f, g))
    return [g for f, g in sorted(out)], dict(free=fr, reserved=rs, jobs=cnt)


def card_ok(card, peak):
    """re-read immediately before a launch on `card` (the wrapper calls this before every GPU process it starts)"""
    f = free_mib()[card] - reserved(exclude_pid=os.getpid()).get(card, 0); cnt = family_counts(my_claims()); n = max(cnt.get(card, 0), user_gpu_jobs().get(card, 0))
    return (f - peak >= MARGIN and n < MAXJOBS and cooling(card) <= 0), f, n


if __name__ == "__main__":
    if sys.argv[1] == "eligible":
        e, info = eligible(int(sys.argv[2])); print(json.dumps(dict(eligible=e, **info)))
