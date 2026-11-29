#!/usr/bin/env python3
"""DGX B200 Phase UB submitter: keeps at most ONE job per partition (cluster rule: 1 running+submitted job per partition QOS per user) filled from an ordered queue.
  submitter.py --queue queue.json [--dry-run] [--once] [--interval 300] [--slices medium,small,full] [--log FILE]
queue.json: {"name": ..., "full_extra": true,
             "runs": [{"id": "pplr_256x128_off_s0", "base": "pplr", "recipe": "256x128", "mode": "off", "seed": 0, "part": "part1",
                       "slices": ["medium"], "time": {"medium": "1-12:00:00", "small": "2-00:00:00", "full": "..."}, "proj_h": {"medium": 7.1, ...}, "env": {...exported to the job...}}, ...]}
Every --interval s:
  1. state refresh.  <run dir>.transferred -> done.  A run whose job left the queue: run.done == FINISHED -> trained (then 'transfer_pending' until the marker exists; smoke /
     no_transfer runs are 'done'); a wrapper that gave up -> 'failed'; anything else (FAILED / TIMEOUT / CANCELLED / NODE_FAIL / OOM) -> re-submit (the job resumes from
     resume/resume_latest.pth) up to 3 times ("max_resubmit"), then 'failed'.  If squeue/sacct cannot answer, nothing is changed.
  2. every 'transfer_pending' run: transfer.transfer(<run dir>) (rsync + checksum dry-run + markers + delete of the live copy) until it succeeds.
  3. for each partition with NO job of this user in `squeue -h -u $USER -p <partition>`: submit the next pending run whose allowed slices include it (a run that already
     started keeps its first slice type: no mixing MIG slice types inside one run).  Never more than one job per partition, never --dependency, never arrays.
  full_extra (queue flag): the seeds of a base are pinned to ONE slice type.  When a whole B200 is free (and nobody is waiting for one) and no base is pinned to full with work
     left, one base NONE of whose seeds has started is moved to full (all its seeds), chosen so the projected makespan does not grow.  If that first job then only pends
     (somebody took the card first), it is cancelled and the base gets its old pin back; once a seed has run on full, the base stays there.
  No self-blocking (29 Nov): all slice types share one node, and a pending job holds back later-submitted jobs whose time limit reaches past its planned start.  A partition
     whose slice type is free is filled first; and whenever a job of ours could start now (new, or pending with a free slice), any OLDER pending job of ours whose slice type is
     not free is cancelled (not counted as a re-submit) and submitted again behind it.
State: <queue>.state.json; log: ~/dgx_setup/ub_dgx/submitter.log.  --dry-run: read-only, prints what it would submit now (and changes no state)."""
import os, re, sys, json, time, argparse, subprocess

H = os.path.dirname(os.path.abspath(__file__)); LOG = f"{H}/submitter.log"
sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import transfer as X

PART = {"small": "small-b200", "medium": "medium-b200", "full": "full-b200"}
UB_ROOT = os.environ.get("UB_ROOT", "/home/dd25007/research/phaseUB_dgx")
USER = os.environ.get("USER", "dd25007")
MAX_RESUBMIT = 3
FULL_PEND_LIMIT_S = 1200
XFER_WAIT_S = 900          # longest a pass waits for one transfer; the copy goes on in its own process
ACTIVE = {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "REQUEUED", "RESIZING", "SUSPENDED"}
GAVE_UP = ("GAVE_UP", "EXIT0_NO_CKPT", "FINISHED_POST_FAILED")
SPEC_KEYS = ("peak", "smoke", "no_post", "variant", "teacher_only", "stall_min", "test_cmd", "stop_after_epoch", "sample_s", "no_backup", "no_transfer", "one_attempt", "signal_s")
RUN_ENV_KEYS = ("UB_MP_START", "UB_DETERMINISTIC", "UB_BALLAST_GB")          # never inherited from the submitter's shell: only a queue entry sets them
GRES = {"small": "nvidia_b200_1g.45gb", "medium": "nvidia_b200_3g.90gb", "full": "nvidia_b200"}


def log(msg, dry=False):
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {'[dry-run] ' if dry else ''}{msg}"
    print(line, flush=True)
    if not dry: open(LOG, "a").write(line + "\n")


def sh(cmd):
    try: return subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired: return subprocess.CompletedProcess(cmd, 124, "", "timeout")


def run_dir(r): return r.get("out") or f"{UB_ROOT}/{r.get('part', 'part1')}/{r['base']}/{r['recipe']}/{r.get('mode', 'off')}/s{r['seed']}"


def job_name(r): return r.get("name") or f"UB_{r['base']}_{r['recipe']}_{r.get('mode', 'off')}_s{r['seed']}"


def wants_transfer(r): return not r.get("no_transfer") and X.rel_of(run_dir(r)) is not None


def job_state(jid):
    """Slurm state, or 'UNKNOWN' when neither squeue nor sacct can say (never treated as ended)"""
    q = sh(["squeue", "-h", "-j", str(jid), "-o", "%T"])
    if q.returncode == 0 and q.stdout.strip(): return q.stdout.split()[0]
    a = sh(["sacct", "-n", "-X", "-P", "-j", str(jid), "-o", "State"])
    lines = a.stdout.strip().splitlines()
    return lines[0].split()[0] if a.returncode == 0 and lines else "UNKNOWN"


def stall_tag(r, jid):
    """' STALL ...' when the launcher's watchdog ended the job (exit 76 / dgx_status.json state STALLED)"""
    ec = sh(["sacct", "-n", "-X", "-P", "-j", str(jid), "-o", "ExitCode"]).stdout.strip().split(":")[0]
    try: st = json.load(open(f"{run_dir(r)}/dgx_status.json"))
    except Exception: st = {}
    if ec == "76" or st.get("state") == "STALLED":
        rec = st.get("stall", {}); return f" STALL (exit 76; no progress {rec.get('no_progress_min')} min in {rec.get('phase')}, last epoch {rec.get('last_epoch_labels')})"
    return ""


def part_busy(part):
    p = sh(["squeue", "-h", "-u", USER, "-p", part])
    return p.returncode != 0 or bool(p.stdout.strip())


def name_live(name):
    p = sh(["squeue", "-h", "-u", USER, "-o", "%j"])
    return p.returncode != 0 or name in p.stdout.split()


def slice_free(sl):
    """True when a GPU of this slice type is unallocated right now"""
    n = sh(["scontrol", "show", "node", "dgx-b200", "-d"])
    if n.returncode != 0: return False
    total = re.search(r"^\s*Gres=.*$", n.stdout, re.M); used = re.search(r"^\s*GresUsed=.*$", n.stdout, re.M)
    if not total or not used: return False
    count = lambda line: sum(int(m) for m in re.findall(rf"gpu:{re.escape(GRES[sl])}:(\d+)", line))
    return count(used.group(0)) < count(total.group(0))


def full_free():
    """True when a whole B200 is unallocated and no other user's pending job asks for one"""
    p = sh(["squeue", "-h", "-t", "PENDING", "-o", "%u|%b"])
    if p.returncode != 0 or not slice_free("full"): return False
    return not any(l.split("|")[0] != USER and re.search(r"gpu:nvidia_b200:\d", l) for l in p.stdout.splitlines() if "|" in l)


def sbatch(spec_path, env): return subprocess.run(["bash", f"{H}/run_slurm.sh", spec_path], capture_output=True, text=True, env=env)


def candidate(q, st, sl):
    return any(st[r["id"]]["status"] == "pending" and sl in ([st[r["id"]]["slice"]] if st[r["id"]]["slice"] else r["slices"]) for r in q["runs"])


def base_started(q, st, r, jid):
    """True once the slice type of r's base is fixed: a seed of it has a job other than the place-holding job `jid`, or has already started (dgx_status.json, e.g. a job
    Slurm re-queued after a node failure) or is transferred"""
    for x in q["runs"]:
        if x["base"] != r["base"]: continue
        d = run_dir(x)
        if any(j != jid for j in st[x["id"]]["jobs"]) or os.path.exists(f"{d}/dgx_status.json") or X.is_transferred(d): return True
    return False


def release_blockers(q, st, slices, dry):
    """cancel our pending jobs that only hold a place (no free GPU of their type) and are older than a job of ours that could start now -> partitions that could start now"""
    mine = [(r, st[r["id"]]) for r in q["runs"] if st[r["id"]]["status"] == "running" and job_state(st[r["id"]]["jobs"][-1]) == "PENDING"]
    new = [sl for sl in slices if not part_busy(PART[sl]) and (full_free() if sl == "full" else slice_free(sl)) and (candidate(q, st, sl) or (sl == "full" and q.get("full_extra") and pick_full_base(q, st)))]
    ready_ids = [s["jobs"][-1] for r, s in mine if slice_free(s["slice"])] + ([float("inf")] if new else [])
    for r, s in mine:
        jid = s["jobs"][-1]
        if dry or slice_free(s["slice"]) or not any(i > jid for i in ready_ids): continue
        sh(["scancel", "--state=PENDING", str(jid)]); time.sleep(3)
        if not job_state(jid).startswith("CANCELLED"): continue          # it started in between, or the cancel did not take: leave it tracked
        s["jobs"].pop(); s["status"] = "pending"; s.setdefault("cancelled_pending", []).append(jid)
        if not s["jobs"] and not base_started(q, st, r, jid):          # nothing of the base ran: it may go back to its pin
            if s.pop("adopted_full", None):
                for x in q["runs"]:
                    if x["base"] == r["base"]: st[x["id"]]["slice"] = None; st[x["id"]].pop("adopted_full", None)
            else: s["slice"] = None
        log(f"{r['id']}: job {jid} was only holding a place on a full slice type and is older than a job of ours that can start now -> cancelled, queued again behind it", dry)
    return new


def load(qf):
    q = json.load(open(qf)); sf = qf + ".state.json"
    st = json.load(open(sf)) if os.path.exists(sf) else {}
    for r in q["runs"]:
        st.setdefault(r["id"], dict(status="pending", jobs=[], resubmits=0, slice=None))
    return q, st, sf


def save(st, sf):
    tmp = sf + ".tmp"; json.dump(st, open(tmp, "w"), indent=1); os.replace(tmp, sf)


def unadopt_if_pending(q, st, r, jid, dry):
    """a base moved to full whose very first job never started (card taken by someone else): cancel it and give the base its old pin back"""
    s = st[r["id"]]; mates = [x for x in q["runs"] if x["base"] == r["base"]]
    if not s.get("adopted_full") or len(s["jobs"]) != 1 or base_started(q, st, r, jid): return False
    waited = time.time() - s.get("submitted_at", time.time())
    if waited < 90 or (full_free() and waited < FULL_PEND_LIMIT_S): return False
    if dry: return False
    sh(["scancel", "--state=PENDING", str(jid)]); time.sleep(5)
    if not job_state(jid).startswith("CANCELLED"): return False          # it started in between (keep it on full), or the cancel did not take
    for x in mates:
        sx = st[x["id"]]; sx["slice"] = None; sx.pop("adopted_full", None)
    s["status"] = "pending"; s.setdefault("cancelled_pending", []).append(s["jobs"].pop())
    log(f"{r['id']}: job {jid} still pending on full after {waited / 60:.0f} min and no free card for it -> cancelled; base {r['base']} back to its pin {r['slices']}", dry)
    return True


def refresh(q, st, dry):
    for r in q["runs"]:
        s = st[r["id"]]; d = run_dir(r)
        if X.is_transferred(d):
            if s["status"] != "done": s["status"] = "done"; log(f"{r['id']}: transferred marker present -> done", dry)
            if os.path.exists(d) and not dry and not (s["jobs"] and job_state(s["jobs"][-1]) in ACTIVE): X.run(d, XFER_WAIT_S)          # finishes a partial deletion of the live copy
            continue
        if s["status"] != "running": continue
        jid = s["jobs"][-1]; js = job_state(jid)
        if js == "UNKNOWN": log(f"{r['id']}: job {jid} state unknown (squeue/sacct gave nothing) -> left as running", dry); continue
        if js == "PENDING" and s["slice"] == "full": unadopt_if_pending(q, st, r, jid, dry); continue
        if js in ACTIVE: continue
        done = X.run_done(d)
        if done == "FINISHED":
            if wants_transfer(r): s["status"] = "transfer_pending"; log(f"{r['id']}: job {jid} ended {js}, run.done FINISHED, not yet transferred -> transfer_pending", dry)
            else: s["status"] = "done"; log(f"{r['id']}: job {jid} {js}, run.done FINISHED -> done", dry)
        elif done in GAVE_UP and js in ("COMPLETED", "FAILED"):
            s["status"] = "failed"; log(f"{r['id']}: job {jid} ended with run.done={done} (the wrapper gave up) -> failed, no re-submit", dry)
        elif s["resubmits"] < r.get("max_resubmit", MAX_RESUBMIT):
            why = stall_tag(r, jid)
            s["status"] = "pending"; s["resubmits"] += 1; log(f"{r['id']}: job {jid} ended {js}{why} (run.done={done}) -> re-submit {s['resubmits']}/{r.get('max_resubmit', MAX_RESUBMIT)} (resumes from resume_latest.pth)", dry)
        else:
            s["status"] = "failed"; log(f"{r['id']}: job {jid} ended {js} (run.done={done}) after {s['resubmits']} re-submits -> failed", dry)
    for r in q["runs"]:
        s = st[r["id"]]
        if s["status"] != "transfer_pending": continue
        if dry: log(f"{r['id']}: would retry the transfer of {run_dir(r)}", dry); continue
        if X.run(run_dir(r), XFER_WAIT_S): s["status"] = "done"; log(f"{r['id']}: transferred -> done")
        else:
            try: why = open(X.pending(run_dir(r))).read().strip()[-300:]
            except OSError: why = "see transfer.log"
            log(f"{r['id']}: transfer still pending: {why}")


def pick_full_base(q, st):
    """the not-yet-started base to move to full: smallest projected makespan afterwards, never larger than now.  None when full already has work or no move qualifies."""
    left = [r for r in q["runs"] if st[r["id"]]["status"] in ("pending", "planned", "running")]
    if any(st[r["id"]]["slice"] == "full" for r in left): return None
    if not all("proj_h" in r for r in left): return None
    pin = lambda r: st[r["id"]]["slice"] or r["slices"][0]
    load_h = {}
    for r in left: load_h[pin(r)] = load_h.get(pin(r), 0.0) + r["proj_h"][pin(r)]
    now = max(load_h.values(), default=0.0); best = None
    for base in dict.fromkeys(r["base"] for r in left):
        mates = [r for r in q["runs"] if r["base"] == base]
        if any(st[r["id"]]["jobs"] or st[r["id"]]["status"] != "pending" or "full" not in r["time"] for r in mates): continue
        p = pin(mates[0]); after = dict(load_h); after[p] -= sum(r["proj_h"][p] for r in mates); after["full"] = after.get("full", 0.0) + sum(r["proj_h"]["full"] for r in mates)
        score = (max(after.values()), -sum(r["proj_h"]["full"] for r in mates))
        if score[0] <= now + 1e-9 and (best is None or score < best[0]): best = (score, base, now)
    return best


def submit_round(q, st, dry, assume_free=False, slices=("small", "medium", "full")):
    planned = []
    if not assume_free:
        first = release_blockers(q, st, slices, dry); slices = tuple(first) + tuple(s for s in slices if s not in first)          # what can start now is submitted first
    for sl in slices:
        part = PART[sl]
        if (not assume_free and part_busy(part)) or any(p[1] == sl for p in planned): continue
        if sl == "full" and q.get("full_extra") and not any(st[r["id"]]["status"] == "pending" and st[r["id"]]["slice"] == "full" for r in q["runs"]):
            if assume_free: continue                                   # a simulation does not invent a free whole card
            if not full_free(): continue
            best = pick_full_base(q, st)
            if best:
                (after_h, _), base, now_h = best
                for r in q["runs"]:
                    if r["base"] == base: st[r["id"]].update(slice="full", adopted_full=True)
                log(f"a whole B200 is free: base {base} (no seed started) moves to full; projected makespan {now_h:.1f} h -> {after_h:.1f} h", dry)
        for r in q["runs"]:
            s = st[r["id"]]
            if s["status"] != "pending": continue
            allowed = [s["slice"]] if s["slice"] else r["slices"]
            if sl not in allowed: continue
            d = run_dir(r)
            if X.is_transferred(d): s["status"] = "done"; log(f"{r['id']}: transferred marker present -> done", dry); continue
            if not dry and name_live(job_name(r)): log(f"{r['id']}: a job named {job_name(r)} is already in the queue (or squeue failed): not submitting"); break
            spec = dict(name=job_name(r), part=r.get("part", "part1"), base=r["base"], recipe=r["recipe"], mode=r.get("mode", "off"),
                        seed=r["seed"], slice=sl, time=r["time"][sl], out=d, **{k: r[k] for k in SPEC_KEYS if k in r})
            sp = f"{H}/specs/{r['id']}__{sl}.json"
            env = {k: v for k, v in os.environ.items() if k not in RUN_ENV_KEYS}; env.update({k: str(v) for k, v in r.get("env", {}).items()})
            if dry:
                log(f"would submit {r['id']} -> {sl} ({part}) --time={spec['time']} stall_min={r.get('stall_min', 60)} out={d} env={r.get('env', {})}", dry)
                planned.append((r["id"], sl)); st[r["id"]] = dict(s, status="planned", slice=s["slice"] or sl)
            else:
                os.makedirs(f"{H}/specs", exist_ok=True); json.dump(spec, open(sp, "w"), indent=1)
                p = sbatch(sp, env)
                jid = p.stdout.strip().split(";")[0]
                if p.returncode != 0 or not jid.isdigit():
                    log(f"{r['id']}: sbatch on {sl} FAILED rc={p.returncode}: {(p.stdout + p.stderr).strip()[-300:]}"); break
                s.update(status="running", slice=s["slice"] or sl, submitted_at=time.time()); s["jobs"].append(int(jid)); planned.append((r["id"], sl))
                log(f"{r['id']}: submitted job {jid} on {sl} ({part}) --time={spec['time']} -> {d}")
            break
    return planned


def main():
    global LOG
    ap = argparse.ArgumentParser(); ap.add_argument("--queue", required=True); ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--once", action="store_true"); ap.add_argument("--interval", type=int, default=300)
    ap.add_argument("--assume-free", action="store_true", help="dry-run only: treat every partition as free and simulate rounds (each planned job ends before the next round) until the queue is used up")
    ap.add_argument("--slices", default="small,medium,full", help="partitions the submitter may use, in fill order")
    ap.add_argument("--log", default=None, help="log file (default: submitter.log next to this script)")
    a = ap.parse_args()
    if a.log: LOG = os.path.abspath(a.log)
    log(f"submitter start queue={a.queue} interval={a.interval}s slices={a.slices} UB_ROOT={UB_ROOT}", a.dry_run)
    while True:
        try:
            q, st, sf = load(a.queue)
            refresh(q, st, a.dry_run)
            if not a.dry_run: save(st, sf)
            if a.dry_run and a.assume_free:
                n = 0
                while any(v["status"] == "pending" for v in st.values()):
                    n += 1; log(f"--- simulated round {n} (all partitions free)", True); pl = submit_round(q, st, True, True, tuple(a.slices.split(",")))
                    if not pl: log("nothing can be placed (no allowed slice among --slices)", True); break
            else:
                submit_round(q, st, a.dry_run, False, tuple(a.slices.split(",")))
            if not a.dry_run: save(st, sf)
            summary = {k: sum(1 for v in st.values() if v["status"] == k) for k in ("pending", "planned", "running", "transfer_pending", "done", "failed")}
            log(f"state {summary}", a.dry_run)
            if a.dry_run or a.once: return
            if all(v["status"] in ("done", "failed") for v in st.values()): log("queue finished"); return
        except Exception as e:
            if a.dry_run or a.once: raise
            log(f"pass failed ({e!r}); next pass in {a.interval} s")
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
