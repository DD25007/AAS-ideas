#!/usr/bin/env python3
"""Run one patched base script with DataLoader workers started via 'forkserver' (the node's fork deadlock, see scripts/train_forkserver.py), as __main__:
    python -u tools/partner_ub/run_base.py <script.py> <script args...>
cwd = the patched base build directory; PYTHONPATH carries the tree root and tools/partner_ub (ub_common, al_hook).  RUN_MEMLOG=<file> as in scripts/train_forkserver.py."""
import multiprocessing as mp, os, runpy, sys, importlib.util

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
if __name__ == "__main__":
    mp.set_start_method("forkserver", force=True)
    if os.environ.get("UB_DINO_GUARD") == "1": sys.path.insert(0, HERE); import ub_guard_boot; ub_guard_boot.startup()          # Phase UB addendum 2: the DINOv2 guard of every run
    spec = importlib.util.spec_from_file_location("tfs", os.path.join(ROOT, "scripts", "train_forkserver.py")); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    if os.environ.get("RUN_MEMLOG"): m._start_memlog(os.environ["RUN_MEMLOG"])
    # Phase UB (owner, 25 Nov 2026): hold the base's VRAM from the start.  UB_BALLAST_GB = the base's measured peak minus a margin for the CUDA context and faiss' own temporary buffers (which sit outside
    # torch's cache): one tensor of that size is allocated and freed WITHOUT emptying the cache, so the block stays reserved by this process and serves every later torch allocation; torch.cuda.empty_cache is a no-op
    # (PPLR calls it inside its re-ranking).  Pure memory placement: no number changes.  If the card cannot give the block within 10 min the attempt exits (the wrapper records an out-of-memory, cools the card for 5 min and retries elsewhere).
    if os.environ.get("UB_BALLAST_GB"):
        import time, torch
        gb = float(os.environ["UB_BALLAST_GB"]); t0 = time.time()
        while True:
            try:
                x = torch.empty(int(gb * 2**30), dtype=torch.uint8, device="cuda"); del x; break
            except (torch.OutOfMemoryError, RuntimeError) as e:
                if "out of memory" not in str(e).lower(): raise
                if time.time() - t0 > 600: print(f"[ub-ballast] CUDA out of memory: the card could not give {gb:g} GiB within 600 s", flush=True); sys.exit(75)
                time.sleep(15)
        torch.cuda.empty_cache = lambda *a, **k: None
        print(f"[ub-ballast] {gb:g} GiB reserved after {time.time() - t0:.0f} s; reserved now {torch.cuda.memory_reserved() / 2**30:.1f} GiB; empty_cache disabled", flush=True)
    script = os.path.abspath(sys.argv[1])
    if os.environ.get("UB_NO_SCRIPT_DIR") != "1": sys.path.insert(0, os.path.dirname(script))      # 3C: its modules are package-qualified (patch 01); the script dir holds a `utils` package that would shadow our utils.py
    sys.path.insert(0, os.getcwd())
    sys.argv = [script] + sys.argv[2:]
    runpy.run_path(script, run_name="__main__")
