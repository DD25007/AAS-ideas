"""Phase R monitor (read-only): gates, one line per job (scheduler state, card, attempts, last finished epoch, run.done), claims, free memory.  usage: monitor.py"""
import glob, json, os, re, subprocess
PR = "/bhallukah/dd25007/phaseR"
st = json.load(open(f"{PR}/sched/state.json")) if os.path.exists(f"{PR}/sched/state.json") else {"jobs": {}, "checks": {}}
print("checks:", st.get("checks"), "| RELEASE_MAIN:", os.path.exists(f"{PR}/gates/RELEASE_MAIN"), "RELEASE_SKY:", os.path.exists(f"{PR}/gates/RELEASE_SKY"), "| heartbeat:", open(f"{PR}/sched/heartbeat").read() if os.path.exists(f"{PR}/sched/heartbeat") else "-")
def RUN(n): return f"{PR}/gates/{n.lower()}" if not re.search(r"_s\d$", n) else f"{PR}/runs/{n.rsplit('_s', 1)[0]}/s{n.rsplit('_s', 1)[1]}"
for n, s in st["jobs"].items():
    d = RUN(n); atts = sorted(glob.glob(f"{d}/attempt_*.log"), key=lambda f: re.findall(r"attempt_(\w+)", f)[0]); ep, last = "-", ""
    if atts:
        txt = open(atts[-1], errors="replace").read(); m = re.findall(r"Finished epoch\s+(\d+)", txt) or re.findall(r"Epoch: \[(\d+)\]\[", txt); ep = m[-1] if m else "-"; last = txt.strip().splitlines()[-1][:90] if txt.strip() else ""
    done = open(f"{d}/run.done").read().strip() if os.path.exists(f"{d}/run.done") else ""
    print(f"{n:12s} {s['status']:8s} card={s.get('card','-')} pid={s.get('pid','-')} attempts={len(atts)} last_epoch={ep} run.done={done}  {last if s['status']=='running' else ''}")
print("claims:", open(f"{PR}/claims.txt").read().strip().splitlines() if os.path.exists(f"{PR}/claims.txt") else [])
print(subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader"], capture_output=True, text=True).stdout.replace("\n", " | "))
