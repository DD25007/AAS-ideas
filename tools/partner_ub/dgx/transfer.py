#!/usr/bin/env python3
"""Post step of a finished DGX run (owner, 29 Nov 2026): live run dir on /home -> final copy on /bhallukah, verified, then the live copy is deleted (the backup stays).
  transfer.py <live run dir>          (also imported by ub_dgx_job.py and submitter.py; env UB_ROOT, UB_XFER_ROOT, UB_BACKUP_ROOT)
Order, so that a crash at any point is safe to repeat:
  1. only a run with run.done == FINISHED, laid out as <UB_ROOT>/part*/<base>/<recipe>/<mode>/s<seed>/, whose backup holds every final checkpoint;
  2. ionice rsync -> <UB_XFER_ROOT>/<same relative path>/;
  3. checksum dry-run of the same pair: it must succeed and list 0 lines;
  4. markers `transferred`: <dest>/transferred, <backup>/transferred and, next to the live dir (it survives the deletion), <live>.transferred;
  5. delete the live dir.
Any failure keeps the live dir and writes <live>.TRANSFER_PENDING (reason); the submitter calls this again on every pass.  <live>.transferred present = the run is done: never re-train it, only finish the deletion.
A transfer filesystem that does not answer within 20 s counts as a failure; the job and the submitter run this as a child and stop waiting after a limit (run()), so a hung mount blocks neither."""
import os, re, sys, json, time, glob, shutil, fcntl, socket, subprocess

RUN_RE = re.compile(r"^part[0-9]+[a-z]?/[a-z0-9]+/(256x128|sq224)/[a-z0-9_]+/s[0-9]+$")
RSYNC_TIMEOUT = 3600
PROBE = ["timeout", "-k", "5", "20"]


def roots():
    return (os.environ.get("UB_ROOT", "/home/dd25007/research/phaseUB_dgx"), os.environ.get("UB_XFER_ROOT", "/bhallukah/dd25007/phaseUB_dgx"),
            os.environ.get("UB_BACKUP_ROOT", "/home/dd25007/research/phaseUB_dgx_ckpt"))


def rel_of(live):
    """relative run path if <live> is a run dir the transfer step may handle, else None (smoke and test dirs are never moved or deleted)"""
    ub = os.path.abspath(roots()[0]); live = os.path.abspath(live)
    if not live.startswith(ub + os.sep): return None
    rel = os.path.relpath(live, ub); return rel if RUN_RE.match(rel) else None


def marker(live): return os.path.abspath(live) + ".transferred"
def pending(live): return os.path.abspath(live) + ".TRANSFER_PENDING"
def is_transferred(live): return os.path.exists(marker(live))


def run_done(live):
    try: return open(f"{live}/run.done").read().strip()
    except OSError: return None


def _log(msg):
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} [{socket.gethostname()} job {os.environ.get('SLURM_JOB_ID', '-')}] {msg}"
    print("[transfer] " + msg, flush=True)
    try: open(f"{roots()[0]}/transfer.log", "a").write(line + "\n")
    except OSError: pass


def _write(path, text):
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f: f.write(text); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def reachable(path):
    """the transfer root can be created / stat-ed within 20 s"""
    return subprocess.run(PROBE + ["sh", "-c", 'mkdir -p "$0" && stat "$0" >/dev/null', path], capture_output=True).returncode == 0


def run(live, wait):
    """transfer(live) in a child process, waited for at most <wait> s -> True when it reported success; a child still busy is left running (its lock keeps a second one out)"""
    p = subprocess.Popen([sys.executable, os.path.realpath(__file__), live])
    try: return p.wait(timeout=wait) == 0
    except subprocess.TimeoutExpired: _log(f"{live}: transfer still running after {wait} s: not waited for any longer"); return False


def _rsync(flags, src, dst):
    cmd = ["ionice", "-c2", "-n7", "rsync", *flags, "--exclude=/transferred", f"{src}/", f"{dst}/"]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=RSYNC_TIMEOUT)


def _delete_live(live):
    shutil.rmtree(live, ignore_errors=True)          # NFS: a file still held open elsewhere can leave .nfs* behind; the next pass removes the rest
    if os.path.exists(live): _log(f"{live}: transferred, but the live copy is not fully removed yet (retried on the next pass)")
    else: _log(f"{live}: live copy deleted")


def transfer(live):
    """True = the run is transferred (marker present); False = not transferred, live copy kept (TRANSFER_PENDING written unless the run is simply not eligible)"""
    live = os.path.abspath(live); rel = rel_of(live)
    if rel is None: _log(f"{live}: not a Phase UB run dir under {roots()[0]}/part*: left alone"); return False
    _, xroot, broot = roots(); dst = f"{xroot}/{rel}"; bk = f"{broot}/{rel}"
    os.makedirs(os.path.dirname(live), exist_ok=True)
    with open(live + ".xfer.lock", "w") as lk:
        try: fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError: _log(f"{live}: another transfer holds the lock"); return False
        try:
            if is_transferred(live):
                if os.path.exists(live): _delete_live(live)
                return True
            if run_done(live) != "FINISHED": return False
            finals = [os.path.relpath(f, live) for f in glob.glob(f"{live}/**/checkpoint_final.pth.tar", recursive=True)]
            if not finals: raise RuntimeError("no checkpoint_final.pth.tar in the run dir")
            missing = [f for f in finals if not (os.path.exists(f"{bk}/{f}") and os.path.getsize(f"{bk}/{f}") == os.path.getsize(f"{live}/{f}"))]
            if missing: raise RuntimeError(f"backup incomplete under {bk}: {missing}")
            if not reachable(xroot): raise RuntimeError(f"{xroot} does not answer within 20 s")
            if os.path.exists(f"{dst}/transferred"): raise RuntimeError(f"{dst} already carries a transferred marker of another copy: not overwriting")
            t0 = time.time(); os.makedirs(dst, exist_ok=True); _log(f"{live} -> {dst}: rsync starts")
            r = _rsync(["-rltc"], live, dst)          # -c: a re-try also repairs a destination file with the right size and time but wrong bytes
            if r.returncode != 0: raise RuntimeError(f"rsync exit {r.returncode}: {r.stderr.strip()[-400:]}")
            v = _rsync(["-rlc", "--dry-run", "--itemize-changes"], live, dst)
            lines = [l for l in v.stdout.splitlines() if l.strip()]
            if v.returncode != 0 or lines: raise RuntimeError(f"checksum dry-run exit {v.returncode}, {len(lines)} line(s): {lines[:5]} {v.stderr.strip()[-300:]}")
            files = [os.path.join(d, f) for d, _, fs in os.walk(live) for f in fs]
            info = json.dumps(dict(time=time.strftime("%Y-%m-%dT%H:%M:%S"), source=live, dest=dst, backup=bk, files=len(files), bytes=sum(os.path.getsize(f) for f in files if not os.path.islink(f)),
                                   checksum_dry_run_lines=0, seconds=round(time.time() - t0), host=socket.gethostname(), job=os.environ.get("SLURM_JOB_ID")), indent=1) + "\n"
            _write(f"{dst}/transferred", info)
            if open(f"{dst}/transferred").read() != info: raise RuntimeError("marker on the destination does not read back")
            _write(f"{bk}/transferred", info)
            _write(marker(live), info)
            if os.path.exists(pending(live)): os.remove(pending(live))
            _log(f"{live} -> {dst}: verified (0 lines) in {time.time() - t0:.0f} s, markers written")
            _delete_live(live); return True
        except Exception as e:
            _log(f"{live}: TRANSFER_PENDING: {e!r}"[:900])
            try: _write(pending(live), f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {e!r}\n")
            except OSError: pass
            return False


if __name__ == "__main__":
    sys.exit(0 if transfer(sys.argv[1]) else 1)
