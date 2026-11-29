#!/usr/bin/env python3
"""DGX B200 Phase UB submitter: keeps at most ONE job per partition (cluster rule: 1 running+submitted job per partition QOS per user) filled from an ordered queue.
  submitter.py --queue queue.json [--dry-run] [--once] [--interval 300]
queue.json: {"name": ..., "runs": [{"id": "pplr_sq224_off_s0", "base": "pplr", "recipe": "sq224", "mode": "off", "seed": 0, "part": "part1",
                                    "slices": ["medium", "small"], "time": {"medium": "1-12:00:00", "small": "2-00:00:00"}, "env": {...optional, exported to the job...}}, ...]}
Every --interval s:
  1. state refresh: each run with a job id -> squeue (still queued/running?) else sacct State; success = sacct COMPLETED and <run dir>/run.done == FINISHED.
     Anything else (FAILED / TIMEOUT / CANCELLED / NODE_FAIL / OOM / COMPLETED without FINISHED) -> re-submit (the job resumes from resume/resume_latest.pth) up to 3 times, then 'failed'.
  2. for each partition with NO job of this user in `squeue -h -u $USER -p <partition>`: submit the next pending run whose allowed slices include it (a run that already
     started keeps its first slice type: no mixing MIG slice types inside one run).  Never more than one job per partition, never --dependency, never arrays.
State: <queue>.state.json; log: ~/dgx_setup/ub_dgx/submitter.log.  --dry-run: read-only, prints what it would submit now (and changes no state)."""
import os, sys, json, time, argparse, subprocess

H = os.path.dirname(os.path.abspath(__file__)); LOG = f"{H}/submitter.log"
PART = {"small": "small-b200", "medium": "medium-b200", "full": "full-b200"}
UB_ROOT = os.environ.get("UB_ROOT", "/bhallukah/dd25007/phaseUB_dgx")
MAX_RESUBMIT = 3
ACTIVE = {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "REQUEUED", "RESIZING", "SUSPENDED"}


def log(msg, dry=False):
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {'[dry-run] ' if dry else ''}{msg}"
    print(line, flush=True)
    if not dry: open(LOG, "a").write(line + "\n")


def sh(cmd): return subprocess.run(cmd, capture_output=True, text=True)


def run_dir(r): return r.get("out") or f"{UB_ROOT}/{r.get('part', 'part1')}/{r['base']}/{r['recipe']}/{r.get('mode', 'off')}/s{r['seed']}"


def job_state(jid):
    q = sh(["squeue", "-h", "-j", str(jid), "-o", "%T"]).stdout.strip()
    if q: return q.split()[0]
    a = sh(["sacct", "-n", "-X", "-P", "-j", str(jid), "-o", "State"]).stdout.strip().splitlines()
    return a[0].split()[0] if a else "UNKNOWN"


def stall_tag(r, jid):
    """' STALL ...' when the launcher's watchdog ended the job (exit 76 / dgx_status.json state STALLED)"""
    ec = sh(["sacct", "-n", "-X", "-P", "-j", str(jid), "-o", "ExitCode"]).stdout.strip().split(":")[0]
    try: st = json.load(open(f"{run_dir(r)}/dgx_status.json"))
    except Exception: st = {}
    if ec == "76" or st.get("state") == "STALLED":
        rec = st.get("stall", {}); return f" STALL (exit 76; no progress {rec.get('no_progress_min')} min in {rec.get('phase')}, last epoch {rec.get('last_epoch_labels')})"
    return ""


def part_busy(part):
    return bool(sh(["squeue", "-h", "-u", os.environ.get("USER", "dd25007"), "-p", part]).stdout.strip())


def load(qf):
    q = json.load(open(qf)); sf = qf + ".state.json"
    st = json.load(open(sf)) if os.path.exists(sf) else {}
    for r in q["runs"]:
        st.setdefault(r["id"], dict(status="pending", jobs=[], resubmits=0, slice=None))
    return q, st, sf


def save(st, sf):
    tmp = sf + ".tmp"; json.dump(st, open(tmp, "w"), indent=1); os.replace(tmp, sf)


def refresh(q, st, dry):
    for r in q["runs"]:
        s = st[r["id"]]
        if s["status"] != "running": continue
        jid = s["jobs"][-1]; js = job_state(jid)
        if js in ACTIVE: continue
        done_f = f"{run_dir(r)}/run.done"; done = open(done_f).read().strip() if os.path.exists(done_f) else None
        if js == "COMPLETED" and done == "FINISHED":
            s["status"] = "done"; log(f"{r['id']}: job {jid} COMPLETED, run.done FINISHED -> done", dry)
        elif done in ("GAVE_UP", "EXIT0_NO_CKPT", "FINISHED_POST_FAILED") and js == "COMPLETED":
            s["status"] = "failed"; log(f"{r['id']}: job {jid} ended with run.done={done} (the wrapper gave up) -> failed, no re-submit", dry)
        elif s["resubmits"] < MAX_RESUBMIT:
            why = stall_tag(r, jid)
            s["status"] = "pending"; s["resubmits"] += 1; log(f"{r['id']}: job {jid} ended {js}{why} (run.done={done}) -> re-submit {s['resubmits']}/{MAX_RESUBMIT} (resumes from resume_latest.pth)", dry)
        else:
            s["status"] = "failed"; log(f"{r['id']}: job {jid} ended {js} after {MAX_RESUBMIT} re-submits -> failed", dry)


def submit_round(q, st, dry, assume_free=False, slices=("small", "medium", "full")):
    planned = []
    for sl in slices:
        part = PART[sl]
        if (not assume_free and part_busy(part)) or any(p[1] == sl for p in planned): continue
        for r in q["runs"]:
            s = st[r["id"]]
            if s["status"] != "pending": continue
            allowed = [s["slice"]] if s["slice"] else r["slices"]
            if sl not in allowed: continue
            spec = dict(name=r.get("name") or f"UB_{r['base']}_{r['recipe']}_{r.get('mode', 'off')}_s{r['seed']}", part=r.get("part", "part1"), base=r["base"], recipe=r["recipe"], mode=r.get("mode", "off"),
                        seed=r["seed"], slice=sl, time=r["time"][sl], out=run_dir(r), **{k: r[k] for k in ("peak", "smoke", "no_post", "variant", "teacher_only", "stall_min", "test_cmd") if k in r})
            sp = f"{H}/specs/{r['id']}__{sl}.json"
            env = dict(os.environ, **{k: str(v) for k, v in r.get("env", {}).items()})
            if dry:
                log(f"would submit {r['id']} -> {sl} ({part}) --time={spec['time']} out={spec['out']} env={r.get('env', {})}", dry)
                planned.append((r["id"], sl)); s_copy = dict(s, status="planned"); st[r["id"]] = s_copy
            else:
                os.makedirs(f"{H}/specs", exist_ok=True); json.dump(spec, open(sp, "w"), indent=1)
                p = subprocess.run(["bash", f"{H}/run_slurm.sh", sp], capture_output=True, text=True, env=env)
                jid = p.stdout.strip().split(";")[0]
                if p.returncode != 0 or not jid.isdigit():
                    log(f"{r['id']}: sbatch on {sl} FAILED rc={p.returncode}: {(p.stdout + p.stderr).strip()[-300:]}"); break
                s.update(status="running", slice=s["slice"] or sl); s["jobs"].append(int(jid)); planned.append((r["id"], sl))
                log(f"{r['id']}: submitted job {jid} on {sl} ({part}) --time={spec['time']} -> {spec['out']}")
            break
    return planned


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--queue", required=True); ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--once", action="store_true"); ap.add_argument("--interval", type=int, default=300)
    ap.add_argument("--assume-free", action="store_true", help="dry-run only: treat every partition as free and simulate rounds (each planned job ends before the next round) until the queue is used up")
    ap.add_argument("--slices", default="small,medium,full", help="partitions the submitter may use, in fill order")
    a = ap.parse_args()
    log(f"submitter start queue={a.queue} interval={a.interval}s", a.dry_run)
    while True:
        q, st, sf = load(a.queue)
        refresh(q, st, a.dry_run)
        if a.dry_run and a.assume_free:
            n = 0
            while any(v["status"] == "pending" for v in st.values()):
                n += 1; log(f"--- simulated round {n} (all partitions free)", True); pl = submit_round(q, st, True, True, tuple(a.slices.split(",")))
                if not pl: log("nothing can be placed (no allowed slice among --slices)", True); break
        else:
            submit_round(q, st, a.dry_run, False, tuple(a.slices.split(",")))
        if not a.dry_run: save(st, sf)
        summary = {k: sum(1 for v in st.values() if v["status"] == k) for k in ("pending", "planned", "running", "done", "failed")}
        log(f"state {summary}", a.dry_run)
        if a.dry_run or a.once: return
        if all(v["status"] in ("done", "failed") for v in st.values()): log("queue finished"); return
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
