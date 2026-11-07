"""Phase V2a monitor (read-only): one line per job -- scheduler status, card, wrapper pid alive?, attempts, newest epoch seen in the attempt log, last log line -- plus G-pre, post-hoc gates and the claims.
usage: monitor.py        (nothing here starts, stops or changes a job)"""
import os, re, json, glob, subprocess
PV2 = "/bhallukah/dd25007/phaseV2"; st = json.load(open(f"{PV2}/sched/state.json"))
RUN = {"pre": "PRE", "gpre": "GPRE", "S": "M_S", "Bv": "M_B", "B": "M_LF"}
def alive(pid):
    try: os.kill(pid, 0); return True
    except OSError: return False
print(f"{'job':7s} {'status':9s} {'card':4s} {'pid alive':9s} {'attempts':8s} {'epoch':6s} last line")
for n, s in st["jobs"].items():
    d = None
    if n.startswith("D"): d = f"{PV2}/D/jobs/shard{n[1:]}"
    else:
        k = re.match(r"([A-Za-z]+)(\d)", n); kind = {"PRE": "pre", "GPRE": "gpre", "S": "S", "Bv": "Bv", "B": "B"}[k.group(1)]; d = f"{PV2}/runs/{RUN[kind]}/s{k.group(2)}"
    logs = sorted(glob.glob(f"{d}/attempt_*.log"), key=lambda f: int(re.findall(r"attempt_(\d+)", f)[0])); ep = ""; last = ""
    if logs:
        tail = subprocess.run(["tail", "-c", "20000", logs[-1]], capture_output=True, text=True, errors="replace").stdout.splitlines()
        for l in reversed(tail):
            m = re.search(r"Epoch: \[(\d+)\]\[(\d+)/(\d+)\]", l)
            if m: ep = f"{m.group(1)}"; break
        last = (tail[-1] if tail else "")[:110]
    print(f"{n:7s} {s['status']:9s} {str(s.get('card', '')):4s} {str(alive(s['pid']) if 'pid' in s else ''):9s} {len(logs):<8d} {ep:6s} {last}")
print("\ncpu tasks:", st.get("cpu"), "| G-pre failed:", st.get("gpre_failed"))
print("claims:", {os.path.basename(f): open(f).read().strip() for f in glob.glob(f"{PV2}/claims/*")})
for n in ("0", "1", "2", "3"):
    for f, nm in ((f"{PV2}/runs/GPRE/s{n}/gpre_check.json", "G-pre"), (f"{PV2}/runs/M_LF/s{n}/posthoc_g_on.json", "post-hoc G-on")):
        if os.path.exists(f):
            j = json.load(open(f)); print(f"{nm} seed {n}:", j.get("G_pre_pass", j.get("G_on_pass")))
