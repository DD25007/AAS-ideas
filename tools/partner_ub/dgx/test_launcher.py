#!/usr/bin/env python3
"""Tests of the DGX launcher's transfer step and submitter state machine (29 Nov 2026).  Slurm is stubbed; files are real.
  test_launcher.py <scratch dir on the live filesystem> <scratch dir on the transfer filesystem>          (both are emptied and removed)
Never touches the real UB roots: UB_ROOT / UB_XFER_ROOT / UB_BACKUP_ROOT are pointed into the two scratch dirs before the modules are imported."""
import os, sys, json, time, shutil

live_s, xfer_s = (os.path.abspath(p) for p in sys.argv[1:3])
for p in (live_s, xfer_s): assert "test" in os.path.basename(p), "scratch dirs must be named *test*"; shutil.rmtree(p, ignore_errors=True); os.makedirs(p)
os.environ.update(UB_ROOT=f"{live_s}/root", UB_XFER_ROOT=f"{xfer_s}/root", UB_BACKUP_ROOT=f"{live_s}/bk")
sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import transfer as X, submitter as S

N = [0, 0]


def check(name, ok):
    N[0] += 1; N[1] += bool(ok); print(("PASS " if ok else "FAIL ") + name, flush=True)


def mk(s, done="FINISHED", backup=True, rel=None):
    rel = rel or f"part1/ice/256x128/off/s{s}"; d = f"{live_s}/root/{rel}"
    for f, n in (("logs/checkpoint_final.pth.tar", 3_000_000), ("resume/resume_latest.pth", 5_000_000), ("labels/epoch0_labels_post.npy", 1000), ("slurm_1.log", 100), ("eval_external.json", 50)):
        os.makedirs(os.path.dirname(f"{d}/{f}"), exist_ok=True); open(f"{d}/{f}", "wb").write(os.urandom(n))
    if done: open(f"{d}/run.done", "w").write(done)
    if backup:
        b = f"{live_s}/bk/{rel}/logs"; os.makedirs(b, exist_ok=True); shutil.copyfile(f"{d}/logs/checkpoint_final.pth.tar", f"{b}/checkpoint_final.pth.tar")
    return d, rel


def tree(d): return {os.path.relpath(os.path.join(a, f), d): open(os.path.join(a, f), "rb").read() for a, _, fs in os.walk(d) for f in fs if f != "transferred"}


# ---------------- transfer
d, rel = mk(0); before = tree(d); ok = X.transfer(d); dst = f"{xfer_s}/root/{rel}"
check("success: returns True", ok)
check("success: destination bytes equal the source", tree(dst) == before)
check("success: markers on destination, backup and next to the live dir", all(os.path.exists(f) for f in (f"{dst}/transferred", f"{live_s}/bk/{rel}/transferred", X.marker(d))))
check("success: live dir deleted, backup stays", not os.path.exists(d) and os.path.exists(f"{live_s}/bk/{rel}/logs/checkpoint_final.pth.tar"))
check("success: marker records 0 checksum lines", json.load(open(f"{dst}/transferred"))["checksum_dry_run_lines"] == 0)
os.makedirs(d); open(f"{d}/slurm_2.log", "w").write("late")
check("marker present: True, leftover live dir removed, destination untouched", X.transfer(d) and not os.path.exists(d) and tree(dst) == before)
d, rel = mk(1, done=None); check("not finished: False, kept, no pending mark", not X.transfer(d) and os.path.exists(d) and not os.path.exists(X.pending(d)))
d, rel = mk(2, backup=False); check("no backup: pending, live kept", not X.transfer(d) and os.path.exists(f"{d}/logs/checkpoint_final.pth.tar") and os.path.exists(X.pending(d)))
d, rel = mk(3); os.makedirs(f"{xfer_s}/root/part1/ice/256x128/off", exist_ok=True); open(f"{xfer_s}/root/{rel}", "w").write("a file where the dir should be")
check("copy fails: pending, live kept, no marker", not X.transfer(d) and os.path.exists(f"{d}/run.done") and os.path.exists(X.pending(d)) and not X.is_transferred(d))
os.remove(f"{xfer_s}/root/{rel}")
check("retry after the cause is gone: transferred, pending mark removed", X.transfer(d) and not os.path.exists(X.pending(d)) and not os.path.exists(d))
d, rel = mk(4); real = X._rsync


class P:          # a dry-run that reports a difference
    returncode = 0; stdout = ">fc........ logs/checkpoint_final.pth.tar\n"; stderr = ""


X._rsync = lambda flags, a, b: P() if "--dry-run" in flags else real(flags, a, b)
check("checksum dry-run lists a line: pending, live kept, no marker anywhere", not X.transfer(d) and os.path.exists(f"{d}/run.done") and os.path.exists(X.pending(d)) and not os.path.exists(f"{xfer_s}/root/{rel}/transferred"))
X._rsync = real
open(f"{xfer_s}/root/{rel}/eval_external.json", "r+b").write(b"corrupt"); st = os.stat(f"{d}/eval_external.json"); os.utime(f"{xfer_s}/root/{rel}/eval_external.json", (st.st_atime, st.st_mtime))
before = tree(d); check("destination with right size and time but wrong bytes is repaired on retry", X.transfer(d) and tree(f"{xfer_s}/root/{rel}") == before)
d, rel = mk(6); rr = X.reachable; X.reachable = lambda p: False
check("transfer filesystem does not answer: pending, live kept, nothing copied", not X.transfer(d) and os.path.exists(f"{d}/run.done") and os.path.exists(X.pending(d)) and not os.path.exists(f"{xfer_s}/root/{rel}")); X.reachable = rr
check("child-process transfer: returns True and moves the run", X.run(d, 300) and not os.path.exists(d) and os.path.exists(X.marker(d)))
d, rel = mk(5, rel="smoke/ice"); check("smoke dir: never moved or deleted", not X.transfer(d) and os.path.exists(f"{d}/run.done") and not os.path.exists(f"{xfer_s}/root/{rel}"))
check("run-dir pattern", X.rel_of(f"{live_s}/root/part1/ice/256x128/off/s0") and not X.rel_of(f"{live_s}/root") and not X.rel_of(f"{live_s}/root/part1/ice") and not X.rel_of("/bhallukah/dd25007/phaseUB/part1/ice/256x128/off/s0"))

# ---------------- submitter state machine (Slurm stubbed)
S.LOG = f"{live_s}/sub.log"; S.UB_ROOT = f"{live_s}/root"
STATE = {}; S.job_state = lambda j: STATE.get(j, "UNKNOWN"); S.stall_tag = lambda r, j: ""


def R(i, base="ice", **k):
    return dict(id=i, part="part1", base=base, recipe="256x128", mode="off", seed=int(i[-1]), slices=["medium"], time=dict(medium="1:00:00", small="2:00:00", full="1:00:00"), **k)


def one(r, jid, state, done, **mkw):
    shutil.rmtree(f"{live_s}/root", ignore_errors=True); shutil.rmtree(f"{xfer_s}/root", ignore_errors=True); shutil.rmtree(f"{live_s}/bk", ignore_errors=True)
    d, rel = mk(r["seed"], done=done, **mkw); st = {r["id"]: dict(status="running", jobs=[jid], resubmits=0, slice="medium")}; STATE[jid] = state
    S.refresh(dict(runs=[r]), st, False); return st[r["id"]], d


s, d = one(R("a0"), 1, "COMPLETED", "FINISHED"); check("finished + not yet transferred -> transferred by the pass -> done", s["status"] == "done" and not os.path.exists(d))
s, d = one(R("a0"), 2, "TIMEOUT", "FINISHED"); check("time limit during the copy: no re-train, transfer retried -> done", s["status"] == "done" and s["resubmits"] == 0)
s, d = one(R("a0"), 3, "COMPLETED", "FINISHED", backup=False); check("copy impossible -> transfer_pending, live kept", s["status"] == "transfer_pending" and os.path.exists(d))
os.makedirs(f"{live_s}/bk/part1/ice/256x128/off/s0/logs"); shutil.copyfile(f"{d}/logs/checkpoint_final.pth.tar", f"{live_s}/bk/part1/ice/256x128/off/s0/logs/checkpoint_final.pth.tar")
st = {"a0": s}; S.refresh(dict(runs=[R("a0")]), st, False); check("next pass retries the pending transfer -> done", st["a0"]["status"] == "done" and not os.path.exists(d))
st = {"a0": dict(status="pending", jobs=[], resubmits=0, slice=None)}; S.refresh(dict(runs=[R("a0")]), st, False); check("transferred marker -> done even with a fresh state file", st["a0"]["status"] == "done")
s, d = one(R("a0"), 4, "FAILED", None); check("crashed job -> re-submit", s["status"] == "pending" and s["resubmits"] == 1 and s["slice"] == "medium")
s, d = one(R("a0"), 5, "FAILED", "GAVE_UP"); check("wrapper gave up (job exit 1) -> failed, no re-submit", s["status"] == "failed")
s, d = one(R("a0", max_resubmit=0), 6, "FAILED", "SMOKE_FAILED"); check("smoke failure with max_resubmit 0 -> failed", s["status"] == "failed")
s, d = one(R("a0"), 7, "UNKNOWN", None); check("Slurm cannot answer -> stays running", s["status"] == "running")

# full-slot adoption
S.run_dir = lambda r: f"{live_s}/none/{r['id']}"
S.slice_free = lambda sl: False; real_release = S.release_blockers


def Q():
    runs = [R(f"p{k}", base="purification", proj_h=dict(medium=30, small=40, full=29)) for k in range(4)] + [R(f"c{k}", base="threec", proj_h=dict(medium=7, small=9, full=7)) for k in range(4)] + [R(f"i{k}", base="ice", proj_h=dict(medium=5, small=7, full=5)) for k in range(4)]
    for r in runs[8:]: r["slices"] = ["small"]
    return dict(full_extra=True, runs=runs), {r["id"]: dict(status="pending", jobs=[], resubmits=0, slice=None) for r in runs}


q, st = Q(); st["p0"].update(status="running", jobs=[10], slice="medium")
b = S.pick_full_base(q, st); check("adoption takes an unstarted base off the bottleneck slot", b and b[1] == "threec" and b[0][0] < b[2])
S.full_free = lambda: True; S.part_busy = lambda p: False; planned = S.submit_round(q, st, True, False, ("full",))
check("full free -> the adopted base's first seed goes to full, all its seeds are pinned there", planned == [("c0", "full")] and all(st[f"c{k}"]["slice"] == "full" for k in range(4)))
check("a second base is not adopted while full has work", S.pick_full_base(q, st) is None)
q, st = Q(); S.full_free = lambda: False; check("full not free -> nothing is moved", S.submit_round(q, st, True, False, ("full",)) == [] and all(v["slice"] is None for v in st.values()))
q, st = Q()
for k in range(4): st[f"c{k}"].update(slice="full", adopted_full=True)
st["c0"].update(status="running", jobs=[11], submitted_at=time.time() - 600); STATE[11] = "PENDING"; S.sh = lambda c: S.subprocess.CompletedProcess(c, 0, "", ""); real_state = S.job_state
seq = iter(["PENDING", "CANCELLED"]); S.job_state = lambda j: next(seq, "CANCELLED"); sl = S.time.sleep; S.time.sleep = lambda x: None
S.refresh(q, st, False); S.time.sleep = sl; S.job_state = real_state
check("first full job only pends and the card is gone -> cancelled, base back to its pin", st["c0"]["status"] == "pending" and st["c0"]["jobs"] == [] and all(st[f"c{k}"]["slice"] is None for k in range(4)))
q, st = Q()
for k in range(4): st[f"c{k}"].update(slice="full", adopted_full=True)
st["c0"].update(status="done", jobs=[12]); st["c1"].update(status="running", jobs=[13], submitted_at=time.time() - 9000); STATE[13] = "PENDING"
S.refresh(q, st, False); check("after a seed has run on full the base stays there", st["c1"]["status"] == "running" and st["c2"]["slice"] == "full")



# a base's slice type is fixed once anything of it has run (29 Nov audit)
def adopted(c0=None, started=None):
    """base threec adopted to full; c0 = state of seed 0, started = run id that already has a dgx_status.json"""
    shutil.rmtree(f"{live_s}/none", ignore_errors=True); q, st = Q()
    for k in range(4): st[f"c{k}"].update(slice="full", adopted_full=True)
    if c0: st["c0"].update(c0)
    if started: os.makedirs(f"{live_s}/none/{started}"); open(f"{live_s}/none/{started}/dgx_status.json", "w").write("{}")
    return q, st


def release(q, st):
    cancelled = []; S.slice_free = lambda sl: sl == "small"; S.full_free = lambda: False; S.part_busy = lambda p: False
    S.job_state = lambda j: "CANCELLED" if j in cancelled else "PENDING"

    def sh(c):
        if c[0] == "scancel": cancelled.append(int(c[-1]))
        return S.subprocess.CompletedProcess(c, 0, "", "")
    S.sh = sh; sl0 = S.time.sleep; S.time.sleep = lambda x: None; S.release_blockers(q, st, ("full", "small"), False); S.time.sleep = sl0
    return cancelled


q, st = adopted(c0=dict(status="done", jobs=[12])); st["c1"].update(status="running", jobs=[13]); c = release(q, st)
check("later full seed re-queued after seed 0 ran on full: the base stays on full", c == [13] and st["c1"]["status"] == "pending" and all(st[f"c{k}"]["slice"] == "full" for k in range(4)))
q, st = adopted(started="c0"); st["c0"].update(status="running", jobs=[14]); c = release(q, st)
check("Slurm re-queued first seed that had started on full: it resumes there", c == [14] and all(st[f"c{k}"]["slice"] == "full" for k in range(4)))
q, st = adopted(); st["c0"].update(status="running", jobs=[15]); c = release(q, st)
check("nothing of the adopted base ran: re-queueing gives it its pin back", c == [15] and all(st[f"c{k}"]["slice"] is None for k in range(4)))
q, st = adopted(started="c0"); st["c0"].update(status="running", jobs=[16], submitted_at=time.time() - 9000); gone = []; S.full_free = lambda: False
S.job_state = lambda j: "CANCELLED" if j in gone else "PENDING"; S.sh = lambda c: (gone.append(int(c[-1])) if c[0] == "scancel" else None, S.subprocess.CompletedProcess(c, 0, "", ""))[1]
sl0 = S.time.sleep; S.time.sleep = lambda x: None; S.refresh(q, st, False); S.time.sleep = sl0
check("Slurm re-queued first seed pending for long: not cancelled, not un-adopted", gone == [] and st["c0"]["status"] == "running" and st["c0"]["jobs"] == [16] and st["c0"]["slice"] == "full")
shutil.rmtree(f"{live_s}/none", ignore_errors=True)

# no self-blocking: a place-holding pending job never stays ahead of a job of ours that can start now
def blocking(jobs, free, busy):
    """jobs: {run id: (job id, slice)} pending in Slurm; free: slice types with a free GPU; busy: partitions with a job of ours -> (state, submissions, cancelled ids)"""
    q, st = Q(); q["full_extra"] = False; cancelled = []; sent = []; S.H = live_s
    for i, (jid, sl) in jobs.items(): st[i].update(status="running", jobs=[jid], slice=sl)
    S.job_state = lambda j: "CANCELLED" if j in cancelled else "PENDING"; S.slice_free = lambda sl: sl in free; S.full_free = lambda: "full" in free
    S.part_busy = lambda p: any(S.PART[sl] == p and j not in cancelled for j, sl in jobs.values()) or p in busy

    def sh(c):
        if c[0] == "scancel": cancelled.append(int(c[-1]))
        return S.subprocess.CompletedProcess(c, 0, "", "")
    S.sh = sh; S.sbatch = lambda sp, env: (sent.append(sp.rsplit("/", 1)[1]), S.subprocess.CompletedProcess([], 0, str(100 + len(sent)), ""))[1]
    S.name_live = lambda n: False; sl0 = S.time.sleep; S.time.sleep = lambda x: None; S.submit_round(q, st, False, False, ("medium", "small")); S.time.sleep = sl0
    return st, sent, cancelled


st, sent, c = blocking({"p0": (10, "medium")}, {"small"}, set())
check("place-holder on medium + small free: cancelled, small submitted first, medium queued again behind", c == [10] and [x.split("__")[1] for x in sent] == ["small.json", "medium.json"] and st["p0"]["resubmits"] == 0)
st, sent, c = blocking({"p0": (10, "medium"), "i0": (11, "small")}, {"small"}, set())
check("pending small with a free GPU behind our medium place-holder: the place-holder is re-queued", c == [10] and sent == ["p0__medium.json"] and st["i0"]["jobs"] == [11])
st, sent, c = blocking({"p0": (12, "medium"), "i0": (11, "small")}, {"small"}, set())
check("the startable job is already ahead: nothing is cancelled", c == [] and sent == [])
st, sent, c = blocking({"p0": (10, "medium")}, set(), {"small-b200"})
check("nothing of ours can start: the place-holder stays", c == [] and sent == [])
print(f"{N[1]}/{N[0]} PASS", flush=True)
for p in (live_s, xfer_s): shutil.rmtree(p, ignore_errors=True)
sys.exit(0 if N[0] == N[1] else 1)
