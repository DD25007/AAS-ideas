#!/usr/bin/env python3
"""qwatch.py: nvitop-style screen of the DGX B200 queue: every GPU / MIG slot with its job, VRAM and GPU util,
   pending jobs (all users), and live training progress of my Phase UB runs under their slot.
   python3 -I ~/dgx_setup/ub_dgx/qwatch.py              one snapshot
   python3 -I ~/dgx_setup/ub_dgx/qwatch.py --top 3      redraw in place every 3 s, q / Ctrl-C quits   (alias dgxtop)
   python3 -I ~/dgx_setup/ub_dgx/qwatch.py --loop 30    append each refresh (scrollable, e.g. inside tmux)
   --no-color / NO_COLOR=1 disables colours (use `watch -c` if you run it under watch).

   Slots are counted by the job's GRES ("resource" column of dgx-status), NOT its partition: a job can sit in
   small-b200 while holding a 3g.90gb MIG, and counting by partition then shows a phantom free medium slot.

MAINTAINER NOTES (read before editing)
 * Source of truth = /usr/local/bin/dgx-status. Keep classify() identical to its rule: regex on squeue %b
   (tres-per-node, e.g. "gres/gpu:nvidia_b200_3g.90gb:1") in order full -> medium -> small, partition only if no
   GRES matched. "nvidia_b200:" cannot match the MIG names (they continue with "_"), so the order is safe.
   Bug that motivated this (2026-11-29): job 10215 in small-b200 held a medium MIG -> old qwatch said "medium 1 free".
 * Used slots = sum of GRES counts (dgx-status adds 1 per job; identical while every job asks for 1 slot).
 * VRAM / GPU util come from /var/run/dgx/gpu-status.json ({jobid: {vram GiB, gpu_util %}}), written by the
   cluster, not by us. Array jobs are keyed by the base id, hence the split("_")[0] fallbacks. Some jobs are
   simply missing from it -> rendered as "····" (not an error).
 * UB progress: matches dgx_status.json (written by ub_dgx_job.py) by "job" == slurm id, searching depth 1..6 under
   UB (part1/<base>/<recipe>/<mode>/s<seed>/ and slotprobe/<slice>/ both exist). Parses the newest attempt_*.log:
   "Epoch: [e][i/n]", "Extract Features: [i/n]", "[ub-labels] epoch e: mode m: K clusters", "Prec x%".
   Epoch total: --epochs in cmd.txt, else ICE default 40 (unknown for other bases -> no bar).
   Whichever marker appears LAST in the log tail decides the phase. Log age > 10 min is shown red (stall hint).
 * The submitter's last log line was removed on request; only its tmux up/down flag is kept in the header.
 * Layout: every row is plain text padded with fit() BEFORE colouring (vlen() ignores ANSI for the header).
   Column widths scale with terminal width (min 80); vw/uw = VRAM/util bar widths, namew = what is left.
 * --top uses the alternate screen + cursor-home redraw (no curses dependency, works with python3 -I).
   bashrc alias: dgxtop='python3 -I ~/dgx_setup/ub_dgx/qwatch.py --top 3'"""
import os, sys, glob, json, time, subprocess, re, shutil, select

ME = os.environ.get("USER", "dd25007"); UB = os.environ.get("UB_ROOT", "/home/dd25007/research/phaseUB_dgx")          # live run root (29 Nov: on /home)
GPU_JSON = "/var/run/dgx/gpu-status.json"
SUBLOG_TMUX = "ub_sub"
# pool: (label, gres regex, partition fallback, total slots, VRAM GiB per slot, cpus, RAM)  -- same order/rules as dgx-status
POOLS = [("full", "FULL GPU", r"gpu:nvidia_b200:(\d+)", "full-b200", 4, 180, "24c 192G"),
         ("medium", "MEDIUM MIG 3g.90gb", r"gpu:nvidia_b200_3g\.90gb:(\d+)", "medium-b200", 4, 90, "12c 96G"),
         ("small", "SMALL MIG 1g.45gb", r"gpu:nvidia_b200_1g\.45gb:(\d+)", "small-b200", 8, 45, "6c 48G")]
COLOR = not (os.environ.get("NO_COLOR") or "--no-color" in sys.argv)
ANSI = re.compile(r"\033\[[0-9;]*m")


# ---------------------------------------------------------------- terminal helpers
def c(s, *codes):
    return f"\033[{';'.join(map(str, codes))}m{s}\033[0m" if COLOR and codes else str(s)


def vlen(s): return len(ANSI.sub("", s))


def fit(s, n):
    """pad / truncate plain text to n columns"""
    s = str(s); return s[:n - 1] + "…" if len(s) > n else s + " " * (n - len(s))


def lvl(frac):  # green < 50 % < yellow < 80 % < red
    return 32 if frac < .5 else 33 if frac < .8 else 31


def bar(frac, w, color=None):
    frac = max(0.0, min(1.0, frac)); full = frac * w; n = int(full)
    part = " ▏▎▍▌▋▊▉"[int((full - n) * 8)] if n < w else ""
    body = "█" * n + (part if part.strip() else "")
    return c(body, color or lvl(frac)) + c("░" * (w - len(body)), 90)


def user_color(u):
    if u == ME: return (1, 35)
    return (sum(map(ord, u)) % 6 + 31,) if u else ()


# ---------------------------------------------------------------- slurm / gpu data
def secs(t):
    """slurm [D-]HH:MM:SS | MM:SS -> seconds (None if UNLIMITED / unparsable)"""
    m = re.fullmatch(r"(?:(\d+)-)?(?:(\d+):)?(\d+):(\d+)", t or "")
    if not m: return None
    d, h, mi, s = (int(x or 0) for x in m.groups()); return ((d * 24 + h) * 60 + mi) * 60 + s


def short(sec):
    if sec is None: return "∞"
    d, r = divmod(int(sec), 86400); h, r = divmod(r, 3600); m, s = divmod(r, 60)
    return f"{d}d{h:02d}h" if d else f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


def squeue():
    fmt = "%i|%u|%P|%T|%M|%l|%b|%r|%V|%j"
    out = subprocess.run(["squeue", "-h", "-S", "i", "-o", fmt], capture_output=True, text=True).stdout
    keys = ("id", "user", "part", "state", "used", "limit", "tres", "reason", "submit", "name")
    jobs = [dict(zip(keys, l.split("|", len(keys) - 1))) for l in out.splitlines() if l.count("|") >= len(keys) - 1]
    for j in jobs:
        j["pool"], j["count"] = classify(j["tres"], j["part"])
    return jobs


def classify(tres, part):
    """dgx-status rule: GRES string first, partition only as a fallback"""
    for key, _, rx, p, *_ in POOLS:
        m = re.search(rx, tres)
        if m: return key, int(m.group(1))
    for key, _, rx, p, *_ in POOLS:
        if part == p: return key, 1
    return "cpu", 1


def gpu_status():
    try: return json.load(open(GPU_JSON))
    except Exception: return {}


# ---------------------------------------------------------------- my UB runs
def tail(f, n=8000):
    try:
        with open(f, "rb") as fh:
            fh.seek(0, 2); fh.seek(max(0, fh.tell() - n)); return fh.read().decode(errors="replace")
    except Exception: return ""


def ub_status_files():
    fs = []
    for depth in range(1, 7): fs += glob.glob(UB + "/*" * depth + "/dgx_status.json")
    return fs


def ub_runs(jobids):
    """{jobid: status dict + run dir} for the dgx_status.json files that belong to the given jobs"""
    found = {}
    for st in ub_status_files():
        try: s = json.load(open(st))
        except Exception: continue
        if str(s.get("job")) in jobids: s["_dir"] = os.path.dirname(st); found[str(s["job"])] = s
    return found


def total_epochs(d, base):
    m = re.search(r"--epochs[ =](\d+)", tail(f"{d}/cmd.txt", 20000))
    return int(m.group(1)) if m else {"clustercontrast": 50, "ice": 40, "pplr": 50, "purification": 50, "rtmem": 50, "threec": 60}.get(base)          # jobs.py epochs


def ub_progress(s, width):
    d = s["_dir"]; logs = sorted(glob.glob(f"{d}/attempt_*.log"), key=os.path.getmtime)
    stage = s.get("stage", "?")
    if not logs: return [c(f"└ starting   [{stage}]", 90)]
    lg = logs[-1]; t = tail(lg, 12000)
    ep = re.findall(r"Epoch: \[(\d+)\]\[(\d+)/(\d+)\]", t)
    ex = re.findall(r"Extract Features: \[(\d+)/(\d+)\]", t)
    prec = re.findall(r"Prec ([\d.]+)%", t)
    try: cl = re.findall(r"\[ub-labels\] epoch (\d+): mode \w+: (\d+) clusters", open(lg, errors="replace").read())
    except Exception: cl = []
    vr = [int(l.split(",")[1]) for l in tail(f"{d}/vram.csv", 4000).splitlines()[1:] if "," in l and l.split(",")[1].strip().isdigit()]
    ev = {"train": t.rfind("Epoch: ["), "extract": t.rfind("Extract Features"),
          "cluster": max(t.rfind("Computing jaccard"), t.rfind("Clustering")), "labels": t.rfind("[ub-labels]")}
    k = max(ev, key=ev.get)
    tot = total_epochs(d, (s.get("spec") or {}).get("base"))
    cur_ep = int(ep[-1][0]) if ep else int(cl[-1][0]) if cl else 0
    bw = max(6, min(16, (width - 70) // 2))
    ep_txt = f"ep {cur_ep}/{tot}" if tot else f"ep {cur_ep}"
    ep_bar = bar((cur_ep + 1) / tot, bw, 36) if tot else ""
    if ev[k] < 0: phase, sub = "starting", ""
    elif k == "train":
        i, n = int(ep[-1][1]), int(ep[-1][2]); phase, sub = "train", f"it {i:>3d}/{n} {bar(i / n, bw, 36)}"
    elif k == "extract":
        i, n = int(ex[-1][0]), int(ex[-1][1]); phase, sub = "extract", f"feats {i}/{n} {bar(i / n, bw, 36)}"
    elif k == "cluster": phase, sub = "cluster", "jaccard / DBSCAN"
    else: phase, sub = "train", "it <100"
    age = time.time() - os.path.getmtime(lg)
    age_s = c(f"log {short(age)} ago", 31 if age > 600 else 33 if age > 180 else 90)
    l1 = f"└ {c(f'{phase:8s}', 1, 36)} {ep_txt:9s} {ep_bar}  {sub}"
    l2 = ("  " + "  ".join(x for x in (
        f"clusters {c(cl[-1][1], 1)} (ep {cl[-1][0]})" if cl else "clusters -",
        f"prec {prec[-1]}%" if prec else "",
        f"peak {max(vr) / 1024:.1f}G" if vr else "",
        age_s, c(f"[{stage}]", 90)) if x))
    return [l1, l2]


# ---------------------------------------------------------------- screen
def render():
    W = max(80, shutil.get_terminal_size((120, 40)).columns)
    jobs = squeue(); gs = gpu_status()
    run = [j for j in jobs if j["state"] == "RUNNING"]; pend = [j for j in jobs if j["state"] == "PENDING"]
    my_run = {j["id"].split("_")[0] for j in run if j["user"] == ME}
    runs = ub_runs(my_run) if my_run else {}
    sub_up = subprocess.run(["tmux", "has-session", "-t", SUBLOG_TMUX], capture_output=True).returncode == 0
    L = []

    # ---- header
    left = c(" DGX B200 ", 1, 30, 46) + c(f"  {time.strftime('%a %Y-%m-%d %H:%M:%S')}", 1)
    right = (f"running {c(len(run), 1)}  pending {c(len(pend), 1, 33 if pend else 32)}   submitter "
             + (c("● up", 32) if sub_up else c("● down", 31)) + " ")
    L.append(left + " " * max(1, W - vlen(left) - vlen(right)) + right)
    summ = []
    for key, label, _, _, tot, _, _ in POOLS:
        used = sum(j["count"] for j in run if j["pool"] == key); free = max(0, tot - used)
        summ.append(f"{key.upper():6s} {bar(used / tot, tot * 2)} {used}/{tot} "
                    + (c(f"{free} free", 1, 32) if free else c("full", 31)))
    L.append(" " + "    ".join(summ))

    # ---- slot table (nvitop-like)
    vw = max(8, min(24, (W - 80) // 2 + 8)); uw = max(6, min(16, (W - 80) // 3 + 6))
    head = (f" {'#':>2} {'JOBID':>6} {'USER':9s} {'VRAM':{vw + 12}s} {'GPU-UTIL':{uw + 5}s} {'TIME / LIMIT':16s} NAME")
    sep = "─" * W
    L.append(c(sep, 90)); L.append(c(head, 1, 7) + c(" " * max(0, W - len(head)), 7))
    for key, label, _, part, tot, cap, spec in POOLS:
        mine = [j for j in run if j["pool"] == key]; used = sum(j["count"] for j in mine)
        pq = [j for j in pend if j["pool"] == key]
        title = f" {label}  ·  {cap}G {spec}  ·  {used}/{tot} used"
        extra = (f"  ·  {len(pq)} pending" if pq else "")
        L.append(c(sep, 90)); L.append(c(title, 1, 34) + c(extra, 33))
        slot = 0
        for j in mine:
            g = gs.get(j["id"]) or gs.get(j["id"].split("_")[0]) or {}
            capj = cap * j["count"]
            vr, ut = g.get("vram"), g.get("gpu_util")
            capt = fit(f"/{capj}G", 6)                                      # fixed 6 cols so the util column lines up
            vcell = (bar(vr / capj, vw) + f" {vr:5.1f}{capt}") if isinstance(vr, (int, float)) else c("·" * vw, 90) + f" {'-':>5s}{capt}"
            ucell = (bar(ut / 100, uw) + f" {ut:3d}%") if isinstance(ut, (int, float)) else c("·" * uw, 90) + "    -"
            us, ls = secs(j["used"]), secs(j["limit"])
            tfrac = us / ls if us is not None and ls else 0
            tcell = c(fit(f"{short(us)}/{short(ls)}", 13), lvl(tfrac) if tfrac > .5 else 0) + f" {int(tfrac * 100):2d}%"[-3:]
            note = ""
            if j["part"] != part: note = c(f" ({j['part']})", 90)            # e.g. medium MIG requested in small-b200
            if j["count"] > 1: note += c(f" ×{j['count']}", 1)
            mark = c("▶", 1, 35) if j["user"] == ME else " "
            namew = max(8, W - 2 - 1 - 6 - 1 - 9 - 1 - (vw + 12) - 1 - (uw + 5) - 1 - 17 - 2)
            L.append(f"{mark}{slot:>2} {j['id']:>6} {c(fit(j['user'], 9), *user_color(j['user']))} {vcell} {ucell} {tcell}  "
                     f"{fit(j['name'], namew).rstrip()}{note}")
            if j["user"] == ME and j["id"].split("_")[0] in runs:
                for ln in ub_progress(runs[j["id"].split("_")[0]], W): L.append(" " * 11 + ln)
            slot += j["count"]
        for s in range(slot, tot):
            L.append(c(f" {s:>2} {'':6s} {'— free —':9s}", 32))
        if used > tot: L.append(c(f"    !! {used - tot} more slot(s) in use than the pool has", 31))

    # ---- pending
    L.append(c(sep, 90))
    if pend:
        ph = f" {'JOBID':>6} {'USER':9s} {'RESOURCE':10s} {'#':>2} {'WAIT':>7s} {'LIMIT':>7s} {'REASON':22s} NAME"
        L.append(c(f" PENDING ({len(pend)})", 1, 33)); L.append(c(ph, 1, 7) + c(" " * max(0, W - len(ph)), 7))
        now = time.time()
        for j in pend[:15]:
            try: wait = now - time.mktime(time.strptime(j["submit"], "%Y-%m-%dT%H:%M:%S"))
            except Exception: wait = None
            mark = c("▶", 1, 35) if j["user"] == ME else " "
            L.append(f"{mark}{j['id']:>6} {c(fit(j['user'], 9), *user_color(j['user']))} {fit(j['pool'], 10)} {j['count']:>2} "
                     f"{short(wait):>7s} {short(secs(j['limit'])):>7s} {c(fit(j['reason'], 22), 33)} {fit(j['name'], max(8, W - 72)).rstrip()}")
        if len(pend) > 15: L.append(c(f"   … {len(pend) - 15} more", 90))
    else:
        L.append(c(" no pending jobs", 32))
    return "\n".join(L)


def top(interval):
    out = sys.stdout; out.write("\033[?1049h\033[?25l")
    tty = sys.stdin.isatty(); old = None
    if tty:
        import termios, tty as ttym
        old = termios.tcgetattr(sys.stdin); ttym.setcbreak(sys.stdin.fileno())
    try:
        while True:
            try: scr = render()
            except Exception as e: scr = f"render error: {e!r}"
            H = shutil.get_terminal_size((120, 40)).lines
            lines = scr.split("\n")[:H]
            out.write("\033[H" + "\033[K\n".join(lines) + "\033[K\033[J"); out.flush()
            end = time.time() + interval
            while time.time() < end:
                if tty and select.select([sys.stdin], [], [], max(0, end - time.time()))[0]:
                    ch = sys.stdin.read(1)
                    if ch in "qQ": return
                    if ch == " " or ch == "r": break      # refresh now
                elif not tty: time.sleep(max(0, end - time.time()))
    except KeyboardInterrupt: pass
    finally:
        if old is not None:
            import termios; termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old)
        out.write("\033[?25h\033[?1049l"); out.flush()


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if x != "--no-color"]
    if len(a) > 1 and a[0] == "--top": top(float(a[1]))
    elif len(a) > 1 and a[0] == "--loop":
        while True: print(render() + "\n"); sys.stdout.flush(); time.sleep(float(a[1]))
    else: print(render())
