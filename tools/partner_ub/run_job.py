#!/usr/bin/env python3
"""Phase UB job wrapper: ONE run of ONE base (all its stages, attempts and post steps) on ONE card slot.  Replaces Phase R's run_job.sh (same behaviour, Python so that every attempt runs in its OWN process
group and a crashed attempt's DataLoader / forkserver workers are reaped with it: Phase R deviation 12).

  run_job.py --part P --base B --recipe {256x128,sq224} --mode {off,aas,nodq30,gt} --seed S --card N [--tree TREE] [--peak MIB] [--smoke EPOCHS:ITERS] [--out DIR]

 - code: TREE (default: the tree this file lives in) /baselines/B/build (apply_patches.sh output) run through tools/partner_ub/run_base.py (forkserver workers); base `spcl` = our own train_forkserver.py / train_al.py
 - every attempt: the owner's GPU rule is re-read from nvidia-smi immediately before the launch (free - peak >= 2 GiB, < 3 jobs on the card; wait while it does not hold), the card is claimed in the claims file for the
   attempt's lifetime, the process tree's VRAM is sampled every 5 s (smoke) / 30 s into vram.csv;
 - a crashed attempt is restarted from <out>/resume/resume_latest.pth (the base's own resume patch; `spcl` uses --resume <newest resume_epoch*.pth>), after the group is reaped; 6 quick (< 5 min) failures in a row give up
 - after a clean training exit: eval_external.py (GPU rule re-read first) -> eval_external.json + feats/feats.npz, then the backup copy (df first, skipped below 50 GB free)
 - run.done = FINISHED | GAVE_UP | EXIT0_NO_CKPT
Nothing here ever kills a process that is not this attempt's own process group."""
import os, re, sys, json, time, glob, shutil, signal, argparse, subprocess, threading
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import gpu_rule as G, jobs as J

PY = os.environ.get("UB_PY", "/storage/dd25007/conda_envs/hitl/bin/python")          # dgx-b200: path overrides via UB_* env (unset = the airawat values)


def now(): return time.strftime("%Y-%m-%dT%H:%M:%S")


class Run:
    def __init__(self, a):
        self.a = a; self.tree = os.path.abspath(a.tree); self.out = a.out or J.run_dir(a.part, a.base, a.recipe, a.mode, a.seed); os.makedirs(self.out, exist_ok=True)
        self.name = f"{a.base}/{a.recipe}/{a.mode}/s{a.seed}"; self.log = open(f"{self.out}/wrapper.log", "a")
        self.smoke = tuple(int(x) for x in a.smoke.split(":")) if a.smoke else None; self.probe_dir = None

    def w(self, *x):
        self.log.write(f"{now()} " + " ".join(str(i) for i in x) + "\n"); self.log.flush()

    # ---------------------------------------------------------------- command lines
    def env(self):
        e = dict(os.environ); e.update(PYTHONHASHSEED="0", CUBLAS_WORKSPACE_CONFIG=":4096:8", CUDA_VISIBLE_DEVICES=str(self.a.card), HITL_GALLERY_CACHE=os.environ.get("UB_GALLERY_CACHE", "/storage/dd25007/AAS-ideas/.cache/gallery"),
                                       TMPDIR=os.environ.get("UB_TMPDIR", "/storage/dd25007/phaseUB_tmp"), TORCH_HOME=os.environ.get("UB_TORCH_HOME", "/bhallukah/dd25007/phaseV/cache/torch"), HF_HUB_OFFLINE="1",
                                       PYTHONPATH=f"{self.tree}:{self.tree}/tools/partner_ub:" + e.get("PYTHONPATH", ""), RUN_MEMLOG=f"{self.out}/memlog.json")
        if self.a.base == "spcl": e.update(OOM_GUARD="1", OOM_GUARD_BALLAST_GB="14")
        if self.a.base == "threec": e.update(UB_NO_SCRIPT_DIR="1")
        if getattr(self.a, "guard_hooktest", False): e.update(UB_GUARD_HOOKTEST="1")
        e.update(UB_DINO_GUARD="1")                                  # addendum 2: the DINOv2 guard in every run of this phase
        if self.probe_dir: e.update(UB_PROBE_LABELS=self.probe_dir, UB_PROBE_EXIT="1")                    # Purification gate addendum, Test 1: epoch-0 probe (label tap + exit after the first DBSCAN call)
        elif getattr(self.a, "save_labels", False): e.update(UB_PROBE_LABELS=f"{self.out}/stage_teacher/probe")    # Test 2: the same tap in a full teacher run (no exit)
        if self.a.base != "spcl": e.update(UB_BALLAST_GB=f"{max(4.0, (self.a.peak - 3072) / 1024):.1f}")       # owner 25 Nov: hold the measured peak (minus 3 GiB for the context and faiss) from the start of every attempt: see run_base.py
        os.makedirs(e["TMPDIR"], exist_ok=True); return e

    def hook_flags(self):
        if self.a.mode != "nodq30": return ""
        import plan                  # a smoke run takes its budget numbers from the smoke `aas` run of the same base and recipe (2 epochs, cycles at 0 and 1)
        return plan.nod_flags(self.a.base, self.a.recipe, self.a.seed, self.out, f"{J.UB}/gates/smoke/{self.a.base}/{self.a.recipe}/aas" if self.smoke else None, bool(self.smoke))

    def build_dir(self):
        """the patched copy of the base (apply_patches.sh output) in the run tree; variant `nohook` = patches 01-03 only (no hook call site: G-hook-off's "run without the hook")"""
        a = self.a; nm = "build" if a.variant == "full" else "build_nohook"; d = f"{self.tree}/baselines/{a.base}/{nm}"
        if not os.path.exists(d):
            r = subprocess.run(["bash", f"{self.tree}/baselines/{a.base}/apply_patches.sh", d] + (["3"] if a.variant == "nohook" else []), capture_output=True, text=True)
            self.w("build", d, "exit", r.returncode, (r.stdout + r.stderr)[-300:].replace("\n", " | "))
            assert r.returncode == 0, f"apply_patches failed for {a.base}"
        return d

    def cmd(self, stage):
        a, B = self.a, J.BASES.get(self.a.base)
        if a.base == "spcl":
            sq = ["--train-input", "sq224"] if a.recipe == "sq224" else []
            nod = []
            if a.mode == "nodq30":          # NOD-Q30-SQ (addendum 2): MS0 Part A's NOD-Q30 command line with --train-input sq224 = Phase R's Q30-SQ flags (tools/partner_r/plan.py, from the C0-SQ run records) + --merge-no-dino
                assert a.recipe == "sq224" and not self.smoke, "NOD-Q30-SQ is a full sq224 run"
                fl = subprocess.run([PY, f"{self.tree}/tools/partner_r/plan.py", "flags", "Q30SQ", str(a.seed), self.out], capture_output=True, text=True, check=True).stdout.split()
                nod = ["-s", "ConSam", "--merge-queries", "fuse_u", "--merge-no-dino", "--merge-state-dir", f"{self.out}/state", *fl]; sq = []          # the Q30SQ flags carry --train-input sq224
                os.makedirs(f"{self.out}/state", exist_ok=True)
            c = [PY, "-u", f"{self.tree}/scripts/train_forkserver.py", "-d", "wildlife", "--subset", "combined", "--seed", "1", "--split-seed", "0", "--canonical-pairs", "--data-dir", os.environ.get("UB_DATA_ROOT", "/storage/dd25007/AAS-ideas/dataroot"),
                 "-j", "6", "--deterministic", "--train-seed", str(a.seed), "--fast-rerank", *sq, *nod, "--resume-save-epochs", "10,20,30,40", "--save-state", f"{self.out}/state_save", "--save-rerank-epochs", "99",
                 "--logs-dir", f"{self.out}/logs"]
            if self.smoke: c += ["--epochs", str(self.smoke[0]), "--iters", str(self.smoke[1])]
            nw = sorted(glob.glob(f"{self.out}/logs/resume_epoch*.pth"), key=lambda p: int(p.rsplit("epoch", 1)[1].split(".")[0]))
            if nw: c += ["--resume", nw[-1]]
            return c, f"{self.tree}"
        build = self.build_dir()
        script = B["script_student"] if stage == "student" else B["script"]
        sd = f"{self.out}/stage_{stage}" if len(B["stages"]) > 1 else self.out
        os.makedirs(sd, exist_ok=True); logs = f"{sd}/logs"; os.makedirs(logs, exist_ok=True)
        size = ["--train-input", "sq224"] if a.recipe == "sq224" else ["--height", "256", "--width", "128"]
        flags = B["flags"].split() + (B.get("flags_student", "").split() if stage == "student" else [])
        epf = B.get("epochs_flag", "--epochs")
        if self.smoke: flags += [epf, str(self.smoke[0]), "--iters", str(self.smoke[1])] if a.base != "threec" else [epf, str(self.smoke[0]), "--iters", str(self.smoke[1])]
        if self.smoke and a.base == "threec" and self.smoke[0] >= 2: flags += ["--warmup-iters", "1"]       # 3C smokes of >= 2 epochs: epoch 0 = DBSCAN warm-up, epoch 1 = HDC (the 10 warm-up epochs of the recipe would leave the HDC call site and the K estimate unexercised: found 22 Nov, G-K)
        mode = a.mode
        if stage == "student" and a.mode in ("aas", "nodq30"): mode = "aas_frozen"          # PurificationReID: questions only in the teacher stage, the student applies the teacher's constraints
        hook = ["--ub-hook", mode, "--ub-eps", str(B["eps"]), "--ub-run-dir", sd, "--ub-resume", "latest"]
        if mode == "aas_frozen": hook += ["--ub-constraints", f"{self.out}/stage_teacher/constraints.json"]
        hf = self.hook_flags() if stage != "student" else ""
        if hf: hook += ["--ub-hook-flags", hf]
        if self.smoke and self.a.smoke_cycle: hook += ["--ub-cycle-epochs", self.a.smoke_cycle]
        if a.loss_trace: hook += ["--ub-loss-trace", str(a.loss_trace)]
        if getattr(a, "ub_k", "labelfree") != "labelfree" and a.base == "threec": hook += ["--ub-k", a.ub_k]
        if a.kill_after is not None: hook += ["--ub-exit-after-epoch", str(a.kill_after)]
        seedf = ["--seed", str(a.seed)]
        logf = ["--log-dir", logs, "--ckpt-dir", logs] if a.base == "threec" else ["--logs-dir", logs]
        if a.base == "purification" and stage == "student": flags += ["--teacher-path", f"{self.out}/stage_teacher/logs/checkpoint_final.pth.tar"]
        return [PY, "-u", f"{self.tree}/tools/partner_ub/run_base.py", f"{build}/{script}", *flags, *size, *seedf, *logf, *hook], build

    # ---------------------------------------------------------------- one attempt
    def vram_sampler(self, pid, stop, dt):
        def loop():
            while not stop.is_set():
                v = G.sh(["nvidia-smi", f"--id={self.a.card}", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"])
                T = G.procs(); tree = {pid}; ch = True
                while ch:
                    ch = False
                    for p, (pp, st, c) in T.items():
                        if pp in tree and p not in tree: tree.add(p); ch = True
                s = 0
                for l in v.splitlines():
                    t = [x.strip() for x in l.split(",")]
                    if len(t) == 2 and t[0].isdigit() and int(t[0]) in tree and t[1].isdigit(): s += int(t[1])
                open(f"{self.out}/vram.csv", "a").write(f"{int(time.time())},{s}\n"); stop.wait(dt)
        th = threading.Thread(target=loop, daemon=True); th.start(); return th

    def wait_gate(self, what):
        while True:
            ok, free, n = G.card_ok(self.a.card, self.a.peak)
            if ok: return free
            self.w(f"gate: {what} waits, card {self.a.card} free {free} MiB, jobs {n}, peak rule {self.a.peak}")
            el = [] if getattr(self.a, "pin_card", False) else G.eligible(self.a.peak)[0]                       # another card that satisfies the whole rule right now (incl. the 1,500 s wait): move there instead of waiting for other users to leave this one
            if el:
                self.w(f"gate: {what} moves from card {self.a.card} to card {el[0]} (the same rule holds there now)"); self.a.card = el[0]; G.mark_launch(el[0], os.getpid(), self.a.peak, hold=60); continue
            time.sleep(30)

    def run_group(self, cmd, cwd, logpath, label):
        free = self.wait_gate(label)
        env = self.env()
        with open(logpath, "ab") as lf:
            p = subprocess.Popen(cmd, cwd=cwd, env=env, start_new_session=True, stdout=lf, stderr=subprocess.STDOUT)
        try: G.add_claim(p.pid, f"UB:{self.name}:{label}", self.a.card); G.mark_launch(self.a.card, os.getpid(), self.a.peak)
        except Exception as e: self.w("bookkeeping error (claims / reservation) ignored:", repr(e))        # a bookkeeping failure must never kill the wrapper while its trainer runs       # the reservation (peak minus what the tree uses) restarts with every GPU process
        self.w(f"launch {label} pid {p.pid} (own process group) card {self.a.card} free_before {free} MiB peak_rule {self.a.peak}")
        stop = threading.Event(); self.vram_sampler(p.pid, stop, 5 if self.smoke else 30)
        def term(sig, fr):
            try: os.killpg(p.pid, signal.SIGTERM)          # the 24 h kill hits the wrapper: forward to OUR child group only, then exit like the kill
            except ProcessLookupError: pass
            sys.exit(128 + sig)
        signal.signal(signal.SIGTERM, term)
        rc = p.wait(); stop.set(); time.sleep(2)
        try: os.killpg(p.pid, signal.SIGKILL)               # reap the leftover workers of THIS attempt's group (Phase R deviation 12)
        except ProcessLookupError: pass
        if rc not in (0, 3):                                  # an attempt that died of CUDA out-of-memory puts its card on cooldown (gpu_rule.OOM_COOLDOWN) for every job of the family's scheduler and wrappers
            try:
                tail = open(logpath, errors="replace").read()[-6000:]
                if re.search(r"out of memory|OutOfMemoryError|CUDA error: out of memory|CUBLAS_STATUS_ALLOC_FAILED|cudaErrorMemoryAllocation", tail, re.I):
                    G.note_oom(self.a.card); self.w(f"{label} died of CUDA OOM: card {self.a.card} cools down for {G.OOM_COOLDOWN} s (no launch of any job there)")
            except Exception as e: self.w("oom check failed", repr(e))
        self.w(f"{label} exit {rc}"); return rc

    def stage_done(self, stage):
        B = J.BASES.get(self.a.base)
        if self.a.base == "spcl": return os.path.exists(f"{self.out}/logs/checkpoint_{self.smoke[0] if self.smoke else 50}.pth.tar")
        sd = f"{self.out}/stage_{stage}" if len(B["stages"]) > 1 else self.out
        return os.path.exists(f"{sd}/logs/{B['ckpt']}")

    def train(self):
        stages = ("main",) if self.a.base == "spcl" else (("teacher",) if getattr(self.a, "teacher_only", False) else J.BASES[self.a.base]["stages"])      # --teacher-only: Purification gate addendum (the gate compares the teacher stage only)
        att = len(glob.glob(f"{self.out}/attempt_*.log")); quick = 0; sigs = []
        for st in stages:
            while not self.stage_done(st):
                cmd, cwd = self.cmd(st)
                open(f"{self.out}/cmd.txt", "a").write(f"{now()} attempt {att} stage {st} cwd={cwd}: {' '.join(cmd)}\n")
                t0 = time.time(); rc = self.run_group(cmd, cwd, f"{self.out}/attempt_{att}.log", f"attempt{att}:{st}"); att += 1
                if rc == 0 and self.stage_done(st): break
                if rc == 0 and getattr(self.a, "guard_hooktest", False): self.w("guard hook test: exit 0 by design"); open(f"{self.out}/run.done", "w").write("FINISHED (guard hook test)"); return False
                if rc == 0: self.w("exit 0 but no final checkpoint"); open(f"{self.out}/run.done", "w").write("EXIT0_NO_CKPT"); return False
                quick = quick + 1 if time.time() - t0 < 300 else 0
                sigs.append(self.fail_sig(att - 1)); same = len(sigs) >= 4 and len(set(sigs[-4:])) == 1 and sigs[-1] and not re.search(r"out of memory|CUDA|cuda|alloc|Killed|Terminated", sigs[-1])
                if same: self.w(f"the same error in {4} attempts in a row ({sigs[-1]}): a deterministic failure")
                if quick >= 6 or att >= 40 or same: self.w("giving up"); open(f"{self.out}/run.done", "w").write("GAVE_UP"); return False
                time.sleep(60 if not self.smoke else 5)
        return True

    def fail_sig(self, n):
        """the last error line of attempt n's log (retrying a deterministic failure 39 times cost hours: 25 Nov, ICE guard hook test)"""
        try:
            t = open(f"{self.out}/attempt_{n}.log", errors="replace").read()[-6000:]
            L = [l.strip() for l in t.splitlines() if re.match(r"^\s*(\w+\.)*\w*(Error|Exception)\b", l) or "Error:" in l]
            return L[-1][:200] if L else ""
        except Exception: return ""

    def final_ckpt(self):
        B = J.BASES.get(self.a.base)
        if self.a.base == "spcl": return f"{self.out}/logs/checkpoint_{self.smoke[0] if self.smoke else 50}.pth.tar"
        last = B["stages"][-1]; sd = f"{self.out}/stage_{last}" if len(B["stages"]) > 1 else self.out
        return f"{sd}/logs/{B['ckpt']}"

    def post(self):
        a = self.a; os.makedirs(f"{self.out}/feats", exist_ok=True)
        cmd = [PY, "-u", f"{self.tree}/tools/partner_ub/eval_external.py", "--base", a.base, "--ckpt", self.final_ckpt(), "--run", self.out, "--out", f"{self.out}/feats/feats.npz", "--need-mib", str(a.peak),
               "--epoch-index", str((self.smoke[0] if self.smoke else (J.BASES[a.base]["epochs"] if a.base != "spcl" else 50)) - 1)]
        for i in range(3):
            rc = self.run_group(cmd, self.tree, f"{self.out}/post.log", f"eval_external(try {i + 1})")
            if rc == 0: break
            time.sleep(60)
        else: open(f"{self.out}/post.status", "w").write("POST_FAILED"); return False
        return True

    def backup(self):
        dst = J.backup_dir(self.a.part, self.a.base, self.a.recipe, self.a.mode, self.a.seed); free = shutil.disk_usage(os.environ.get("UB_BACKUP_FS", "/storage/dd25007")).free
        if free < 50 * 2**30: self.w(f"backup skipped: {free / 2**30:.0f} GB free on /storage < 50 GB"); return
        os.makedirs(dst, exist_ok=True); n = 0
        for pat in ("**/checkpoint_final.pth.tar", "logs/checkpoint_50.pth.tar", "labels/*", "logs_hook/merge_fuse/questions_epoch*.jsonl", "logs_hook/run_record.json", "feats/*", "eval_external.json", "stage_*/logs/checkpoint_final.pth.tar", "stage_*/labels/*"):
            for f in glob.glob(f"{self.out}/{pat}", recursive=True):
                rel = os.path.relpath(f, self.out); os.makedirs(os.path.dirname(f"{dst}/{rel}"), exist_ok=True); shutil.copyfile(f, f"{dst}/{rel}"); n += os.path.getsize(f)
        self.w(f"backup {n} bytes -> {dst}")

    def probe(self):
        """Purification gate addendum, Test 1: N epoch-0 probes (label tap + exit after the first DBSCAN call) of the same command line, one after the other, each through the GPU rule; labels in <out>/rep<i>/dbscan_call0.npy"""
        a = self.a; att = len(glob.glob(f"{self.out}/attempt_*.log")); fails = 0
        for i in range(a.probe_reps):
            f = f"{self.out}/rep{i}/dbscan_call0.npy"
            while not os.path.exists(f):
                self.probe_dir = f"{self.out}/rep{i}"; os.makedirs(self.probe_dir, exist_ok=True)
                cmd, cwd = self.cmd("teacher")
                open(f"{self.out}/cmd.txt", "a").write(f"{now()} probe {i} attempt {att} cwd={cwd}: {' '.join(cmd)}\n")
                self.run_group(cmd, cwd, f"{self.out}/attempt_{att}.log", f"probe{i}:teacher"); att += 1
                if os.path.exists(f): open(f"{self.out}/rep{i}/card.txt", "w").write(str(self.a.card)); self.w(f"probe {i} done on card {self.a.card}"); break
                fails += 1
                if fails >= 30: self.w("giving up (30 failed probe attempts)"); open(f"{self.out}/run.done", "w").write("GAVE_UP"); return 1
                time.sleep(60)
        self.probe_dir = None; open(f"{self.out}/run.done", "w").write("FINISHED (probe)"); return 0

    def go(self):
        self.w(f"wrapper start {self.name} card {self.a.card} tree {self.tree} smoke {self.smoke}")
        if os.path.exists(f"{self.out}/run.done") and open(f"{self.out}/run.done").read().strip() in ("FINISHED", "FINISHED (probe)"): return 0
        if getattr(self.a, "probe_reps", 0): return self.probe()
        if not self.train(): return 1
        open(f"{self.out}/train.done", "w").write("TRAINED")
        if self.a.no_post: open(f"{self.out}/run.done", "w").write("FINISHED"); return 0
        ok = self.post(); self.backup()
        open(f"{self.out}/run.done", "w").write("FINISHED" if ok else "FINISHED_POST_FAILED"); return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--guard-hooktest", action="store_true"); ap.add_argument("--part", default="part1"); ap.add_argument("--base", required=True); ap.add_argument("--recipe", required=True, choices=J.RECIPES); ap.add_argument("--mode", default="off", choices=J.MODES)
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--card", type=int, required=True); ap.add_argument("--tree", default=ROOT); ap.add_argument("--peak", type=int, default=20000)
    ap.add_argument("--smoke", default=None, help="EPOCHS:ITERS, a smoke run"); ap.add_argument("--smoke-cycle", default=None, help="smoke: hook cycle epochs, e.g. 0,1"); ap.add_argument("--out", default=None)
    ap.add_argument("--kill-after", type=int, default=None, help="smoke: simulated crash after this epoch (resume test)"); ap.add_argument("--variant", default="full", choices=["full", "nohook"]); ap.add_argument("--loss-trace", type=int, default=0); ap.add_argument("--no-post", action="store_true", help="smoke / gate runs that need no evaluation")
    ap.add_argument("--pin-card", action="store_true", help="G-hook-off: never move to another card while waiting (the three runs of a base must share one card)")
    ap.add_argument("--ub-k", default="labelfree", choices=["labelfree", "oracle"], help="3C only: the oracle-K arm")
    ap.add_argument("--probe-reps", type=int, default=0, help="Purification gate addendum, Test 1: N epoch-0 label probes in a row (no training)")
    ap.add_argument("--teacher-only", action="store_true", help="Purification gate addendum: the teacher stage only (the gate compares the teacher's 50 losses)")
    ap.add_argument("--save-labels", action="store_true", help="Purification gate addendum, Test 2: the DBSCAN label tap in a full teacher run (<out>/stage_teacher/probe/dbscan_call0.npy)")
    a = ap.parse_args(); sys.exit(Run(a).go())
