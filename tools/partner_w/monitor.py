"""Phase W monitor (read-only): one line per job (scheduler state, card, attempts, last finished epoch, run.done), the gates, the claims and the budget used so far.  usage: monitor.py"""
import glob, json, os, re, subprocess
PW = "/bhallukah/dd25007/phaseW"
st = json.load(open(f"{PW}/sched/state.json")) if os.path.exists(f"{PW}/sched/state.json") else {"jobs": {}}
print("gates: G-off =", st.get("goff"), "| smoke =", st.get("smoke"), "| param test:", [json.load(open(f))["PASS"] for f in glob.glob(f"{PW}/gates/param_test_*.json")])
RUN = lambda n: f"{PW}/gates/smoke" if n.startswith("SMOKE") else (f"{PW}/runs/GOFF/s0" if n.startswith("GOFF") else f"{PW}/runs/{n.rsplit('_s', 1)[0]}/s{n[-1]}")
for n, s in st["jobs"].items():
    d = RUN(n); atts = sorted(glob.glob(f"{d}/attempt_*.log")); ep, last = "-", ""
    if atts:
        txt = open(atts[-1], errors="replace").read(); m = re.findall(r"Finished epoch\s+(\d+)", txt); ep = m[-1] if m else "-"; last = txt.strip().splitlines()[-1][:90] if txt.strip() else ""
    done = open(f"{d}/run.done").read().strip() if os.path.exists(f"{d}/run.done") else ""
    print(f"{n:9s} {s['status']:8s} card={s.get('card','-')} pid={s.get('pid','-')} attempts={len(atts)} last_finished_epoch={ep} run.done={done}  {last if s['status']=='running' else ''}")
print("claims:", {os.path.basename(f): open(f).read().strip() for f in glob.glob(f"{PW}/claims/*")})
print(subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader"], capture_output=True, text=True).stdout.replace("\n", " | "))
