"""Phase Q monitor (read-only): gates, one line per job (scheduler state, card, attempts, last finished epoch, run.done), claims, free memory.  usage: monitor.py"""
import glob, json, os, re, subprocess
PQR = "/storage/dd25007/phaseQ_runs"
st = json.load(open(f"{PQR}/sched/state.json")) if os.path.exists(f"{PQR}/sched/state.json") else {"jobs": {}}
print("gates: G-tree =", st.get("gate"), "| smoke =", st.get("smoke"), "| heartbeat:", open(f"{PQR}/sched/heartbeat").read() if os.path.exists(f"{PQR}/sched/heartbeat") else "-")
def RUN(n): return f"{PQR}/gates/gtree" if n == "GATE" else f"{PQR}/gates/smoke" if n == "SMOKE" else f"{PQR}/{n.rsplit('_s', 1)[0]}/s{n.rsplit('_s', 1)[1]}"
for n, s in st["jobs"].items():
    d = RUN(n); atts = sorted(glob.glob(f"{d}/attempt_*.log"), key=lambda f: int(re.findall(r"attempt_(\w+)", f)[0]) if re.findall(r"attempt_(\d+)", f) else 0); ep, last = "-", ""
    if atts:
        txt = open(atts[-1], errors="replace").read(); m = re.findall(r"Finished epoch\s+(\d+)", txt); ep = m[-1] if m else "-"; last = txt.strip().splitlines()[-1][:90] if txt.strip() else ""
    done = open(f"{d}/run.done").read().strip() if os.path.exists(f"{d}/run.done") else ""
    print(f"{n:9s} {s['status']:8s} card={s.get('card','-')} pid={s.get('pid','-')} attempts={len(atts)} last_finished_epoch={ep} run.done={done}  {last if s['status']=='running' else ''}")
print("claims:", open(f"{PQR}/claims.txt").read().strip().splitlines() if os.path.exists(f"{PQR}/claims.txt") else [])
print(subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader"], capture_output=True, text=True).stdout.replace("\n", " | "))
