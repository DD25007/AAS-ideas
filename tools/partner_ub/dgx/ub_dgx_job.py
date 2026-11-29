#!/usr/bin/env python3
"""DGX B200 Slurm job body for ONE Phase UB run:  ub_dgx_job.py <spec.json>      (started by run_slurm.sh inside the allocation)

Reuses tools/partner_ub/run_job.Run (branch dgx-b200) unchanged for everything that decides WHAT runs: command line per base/stage, environment, attempts + resume from
resume/resume_latest.pth, eval_external post step, backup, run.done.  Overridden here (Slurm slot instead of a shared airawat card):
  - no GPU free-memory gate / card moves / claims / reservations / OOM cool-down files (airawat bookkeeping, shared /bhallukah files);
  - CUDA_VISIBLE_DEVICES = the value Slurm set (MIG UUID or 0), never the --card number;
  - UB_BALLAST_GB removed from the env (the reference ICE/PPLR runs had no ballast; "0" would still enter run_base.py's ballast branch and disable empty_cache);
  - SIGUSR1 (sbatch --signal=B:USR1@600) and SIGTERM: SIGTERM to the trainer's process group (as run_job does for SIGTERM), reap, exit 75 / 143;
  - VRAM of the trainer's process tree sampled every 10 s (nvidia-smi lists other tenants on a MIG GPU -> filtered by our tree) into vram.csv, tree RSS into dgx_rss.csv;
  - <run dir>/dgx_status.json: state, job id, node, partition, slice, MIG UUID, start / end;
  - hang watchdog: no new trainer-log bytes / labels file / resume_latest.pth for stall_min minutes (eval/post: 120) -> stall record in dgx_status.json,
    SIGTERM to the trainer group, exit 76 (the submitter re-submits; the run resumes from resume_latest.pth).
spec keys: part base recipe mode seed slice time [out] [smoke "E:I"] [no_post] [peak] [variant] [teacher_only] [stall_min, default 60] [test_cmd: launcher tests only]"""
import os, sys, json, time, signal, shutil, argparse, subprocess, threading, socket

TREE = os.environ["UB_TREE"]; sys.path.insert(0, f"{TREE}/tools/partner_ub")
import run_job as R, jobs as J

SLURM_CVD = os.environ.get("CUDA_VISIBLE_DEVICES", "")


def now(): return time.strftime("%Y-%m-%dT%H:%M:%S")


def procs():
    T = {}
    for p in os.listdir("/proc"):
        if not p.isdigit(): continue
        try:
            st = open(f"/proc/{p}/stat").read(); rp = st.rfind(")"); f = st[rp + 2:].split()
            rss = 0
            for l in open(f"/proc/{p}/status"):
                if l.startswith("VmRSS:"): rss = int(l.split()[1]); break
            T[int(p)] = (int(f[1]), rss)
        except Exception: pass
    return T


class SlurmRun(R.Run):
    def __init__(self, a, spec):
        super().__init__(a); self.spec = spec; self.status_f = f"{self.out}/dgx_status.json"; self.child = None
        self.st = dict(state="RUNNING", job=os.environ.get("SLURM_JOB_ID"), restart=os.environ.get("SLURM_RESTART_COUNT", "0"), node=socket.gethostname(),
                       partition=os.environ.get("SLURM_JOB_PARTITION"), slice=spec["slice"], cuda_visible_devices=SLURM_CVD,
                       mig_uuid=SLURM_CVD if SLURM_CVD.startswith("MIG-") else None, cpus=len(os.sched_getaffinity(0)),
                       mem_mb=os.environ.get("SLURM_MEM_PER_NODE"), start=now(), end=None, spec=spec, tree_head=subprocess.run(["git", "-C", TREE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
        self.put()

    def put(self, **kw):
        self.st.update(kw); tmp = self.status_f + ".tmp"; json.dump(self.st, open(tmp, "w"), indent=1); os.replace(tmp, self.status_f)

    def env(self):
        e = super().env()
        e["CUDA_VISIBLE_DEVICES"] = SLURM_CVD          # never the --card number
        e.pop("UB_BALLAST_GB", None)
        if os.environ.get("UB_DGX_DEBUG_SITE"): e["PYTHONPATH"] = os.environ["UB_DGX_DEBUG_SITE"] + ":" + e["PYTHONPATH"]      # debug only
        return e

    def wait_gate(self, what): return -1                # exclusive Slurm slot: no gate, no card move

    def cmd(self, stage):
        if self.spec.get("test_cmd"): return list(self.spec["test_cmd"]), self.out          # launcher test only (watchdog test): a dummy trainer
        return super().cmd(stage)

    # ---------------------------------------------------------------- hang watchdog (owner, 28 Nov 2026: approved together with UB_MP_START=fork)
    def progress_mark(self, logpath):
        """newest progress evidence: (trainer log size, newest mtime of any labels/* file, newest mtime of any resume/resume_latest.pth) under the run dir"""
        import glob
        size = os.path.getsize(logpath) if os.path.exists(logpath) else 0
        lab = max((os.path.getmtime(f) for f in glob.glob(f"{self.out}/**/labels/*", recursive=True)), default=0)
        res = max((os.path.getmtime(f) for f in glob.glob(f"{self.out}/**/resume/resume_latest.pth", recursive=True)), default=0)
        return (size, lab, res)

    def stall_record(self, pid, logpath, minutes, phase):
        import glob, re
        T = procs(); tree = {pid}; ch = True
        while ch:
            ch = False
            for p, (pp, _) in T.items():
                if pp in tree and p not in tree: tree.add(p); ch = True
        def rd(f):
            try: return open(f).read().strip()[:2000]
            except Exception as e: return f"unreadable ({type(e).__name__})"
        info = []
        for p in sorted(tree):
            nthr = subprocess.run(["ps", "-L", "-o", "tid=", "-p", str(p)], capture_output=True, text=True).stdout.split()
            info.append(dict(pid=p, cmd=rd(f"/proc/{p}/cmdline").replace("\x00", " ")[:160], threads=len(nthr), wchan=rd(f"/proc/{p}/wchan"), stack=rd(f"/proc/{p}/stack")))
        try:
            tail = [l for l in open(logpath, errors="replace").read()[-20000:].splitlines() if l.strip() and "resource_tracker" not in l and "warnings.warn" not in l]
        except Exception: tail = []
        eps = [int(m.group(1)) for f in glob.glob(f"{self.out}/**/labels/epoch*_labels_post.npy", recursive=True) for m in [re.search(r"epoch(\d+)_", os.path.basename(f))] if m]
        return dict(time=now(), phase=phase, no_progress_min=minutes, last_epoch_labels=max(eps) if eps else None, last_log_line=tail[-1][:300] if tail else None, processes=info)

    def watchdog(self, p, logpath, label, stop):
        post = label.startswith("eval_external")
        limit = 120 if post else float(self.spec.get("stall_min", 60))
        def loop():
            last, t_last = self.progress_mark(logpath), time.time()
            while not stop.wait(30):
                try: cur = self.progress_mark(logpath)
                except Exception: continue
                if cur != last: last, t_last = cur, time.time(); continue
                idle = (time.time() - t_last) / 60
                if idle >= limit:
                    rec = self.stall_record(p.pid, logpath, round(idle, 1), "post" if post else "train")
                    self.w(f"STALL: no progress for {idle:.1f} min ({'post' if post else 'train'} limit {limit} min) in {label}: SIGTERM to the trainer group {p.pid}, exit 76")
                    self.put(state="STALLED", stall=rec, end=now())
                    try: os.killpg(p.pid, signal.SIGTERM)
                    except ProcessLookupError: pass
                    try: p.wait(timeout=60)
                    except subprocess.TimeoutExpired: pass
                    try: os.killpg(p.pid, signal.SIGKILL)
                    except ProcessLookupError: pass
                    stop.set(); shutil.rmtree(os.environ.get("UB_TMPDIR", "/nonexistent"), ignore_errors=True)
                    os._exit(76)
        th = threading.Thread(target=loop, daemon=True); th.start(); return th

    def sampler(self, pid, stop):
        def loop():
            while not stop.is_set():
                try:
                    v = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=60).stdout
                    T = procs(); tree = {pid}; ch = True
                    while ch:
                        ch = False
                        for p, (pp, _) in T.items():
                            if pp in tree and p not in tree: tree.add(p); ch = True
                    s = 0
                    for l in v.splitlines():
                        t = [x.strip() for x in l.split(",")]
                        if len(t) == 2 and t[0].isdigit() and int(t[0]) in tree and t[1].isdigit(): s += int(t[1])
                    rss = sum(T[p][1] for p in tree if p in T) // 1024; main = T.get(pid, (0, 0))[1] // 1024
                    ts = int(time.time())
                    open(f"{self.out}/vram.csv", "a").write(f"{ts},{s}\n"); open(f"{self.out}/dgx_rss.csv", "a").write(f"{ts},{main},{rss}\n")
                except Exception as e:
                    open(f"{self.out}/dgx_rss.csv", "a").write(f"# sampler error {e!r}\n")
                stop.wait(10)
        th = threading.Thread(target=loop, daemon=True); th.start(); return th

    def shmwatch(self, stop):
        """debug (UB_DGX_SHMWATCH=1): every 0.5 s, my sem.* / loky files in /dev/shm; log appearances and disappearances with the process list"""
        import glob
        me = os.getuid(); lf = open(f"{self.out}/shmwatch.log", "a"); prev = set()
        def mine():
            s = set()
            for f in glob.glob("/dev/shm/*"):
                try:
                    if os.stat(f).st_uid == me: s.add(os.path.basename(f))
                except FileNotFoundError: pass
            return s
        def plist():
            out = []
            for p in os.listdir("/proc"):
                if p.isdigit():
                    try:
                        if os.stat(f"/proc/{p}").st_uid == me:
                            c = open(f"/proc/{p}/cmdline", "rb").read().replace(bytes(1), b" ")[:110].decode(errors="replace")
                            out.append(f"{p}:{c}")
                    except Exception: pass
            return out
        while not stop.is_set():
            cur = mine(); new, gone = cur - prev, prev - cur
            if new: lf.write(f"{time.strftime('%T')} +{sorted(new)}\n")
            if gone: lf.write(f"{time.strftime('%T')} -{sorted(gone)}\n   procs: {plist()}\n")
            lf.flush(); prev = cur; stop.wait(0.5)

    def run_group(self, cmd, cwd, logpath, label):
        env = self.env()
        if os.environ.get("UB_DGX_STRACE") == "1":            # debug only: who unlinks the /dev/shm semaphores
            cmd = ["strace", "-f", "--seccomp-bpf", "-tt", "-qq", "-e", "trace=unlink,unlinkat", "-o", f"{self.out}/strace.txt"] + list(cmd)
        with open(logpath, "ab") as lf:
            p = subprocess.Popen(cmd, cwd=cwd, env=env, start_new_session=True, stdout=lf, stderr=subprocess.STDOUT)
        self.child = p
        self.w(f"launch {label} pid {p.pid} (own process group) slurm job {os.environ.get('SLURM_JOB_ID')} CUDA_VISIBLE_DEVICES={SLURM_CVD}")
        self.put(trainer_pid=p.pid, stage=label)
        stop = threading.Event()
        if os.environ.get("UB_DGX_NO_SAMPLER") != "1": self.sampler(p.pid, stop)
        if os.environ.get("UB_DGX_SHMWATCH") == "1": threading.Thread(target=self.shmwatch, args=(stop,), daemon=True).start()
        self.watchdog(p, logpath, label, stop)

        def term(sig, fr):
            name = "USR1 (time limit in 600 s)" if sig == signal.SIGUSR1 else signal.Signals(sig).name
            self.w(f"signal {name}: SIGTERM to the trainer group {p.pid}")
            try: os.killpg(p.pid, signal.SIGTERM)
            except ProcessLookupError: pass
            try: p.wait(timeout=120)
            except subprocess.TimeoutExpired: pass
            try: os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError: pass
            stop.set(); self.put(state="TIMEOUT" if sig == signal.SIGUSR1 else "TERMINATED", end=now(), signal=name)
            shutil.rmtree(os.environ.get("UB_TMPDIR", "/nonexistent"), ignore_errors=True)
            os._exit(75 if sig == signal.SIGUSR1 else 128 + sig)
        signal.signal(signal.SIGTERM, term); signal.signal(signal.SIGUSR1, term)
        rc = p.wait(); stop.set(); time.sleep(2)
        try: os.killpg(p.pid, signal.SIGKILL)             # reap this attempt's leftover workers (as run_job)
        except ProcessLookupError: pass
        self.w(f"{label} exit {rc}"); return rc


def args_from(spec):
    a = argparse.Namespace(guard_hooktest=False, part=spec.get("part", "part1"), base=spec["base"], recipe=spec["recipe"], mode=spec.get("mode", "off"), seed=int(spec["seed"]), card=0,
                           tree=TREE, peak=int(spec.get("peak", 20000)), smoke=spec.get("smoke"), smoke_cycle=None, out=spec.get("out"), kill_after=None, variant=spec.get("variant", "full"),
                           loss_trace=0, no_post=bool(spec.get("no_post", False)), pin_card=True, ub_k=spec.get("ub_k", "labelfree"), probe_reps=0, teacher_only=bool(spec.get("teacher_only", False)), save_labels=False)
    assert a.recipe in J.RECIPES and a.mode in J.MODES and a.base in list(J.BASES) + ["spcl"]
    return a


if __name__ == "__main__":
    spec = json.load(open(sys.argv[1])); a = args_from(spec)
    os.makedirs(os.environ["UB_TMPDIR"], exist_ok=True)
    r = SlurmRun(a, spec); rc = 1
    try:
        rc = r.go()
        done = open(f"{r.out}/run.done").read().strip() if os.path.exists(f"{r.out}/run.done") else None
        r.put(state=("FINISHED" if rc == 0 else "FAILED"), rc=rc, run_done=done, end=now())
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else 1; r.put(state="FAILED", rc=rc, end=now())
    except Exception as e:
        r.put(state="ERROR", error=repr(e)[:500], end=now()); raise
    finally:
        shutil.rmtree(os.environ["UB_TMPDIR"], ignore_errors=True)
    sys.exit(rc)
