#!/usr/bin/env python3
"""Run one patched base script with DataLoader workers started via 'forkserver' (the node's fork deadlock, see scripts/train_forkserver.py), as __main__:
    python -u tools/partner_ub/run_base.py <script.py> <script args...>
cwd = the patched base build directory; PYTHONPATH carries the tree root and tools/partner_ub (ub_common, al_hook).  RUN_MEMLOG=<file> as in scripts/train_forkserver.py."""
import multiprocessing as mp, os, runpy, sys, importlib.util

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
if __name__ == "__main__":
    mp.set_start_method(os.environ.get("UB_MP_START", "forkserver"), force=True)      # dgx-b200: UB_MP_START=fork on the DGX (forkserver workers die there: /dev/shm semaphores vanish, see ub_dgx_setup_report.md); unset = forkserver as before
    if os.environ.get("UB_DETERMINISTIC") == "1":
        # dgx-b200 determinism test (owner, 29 Nov 2026), default off = no-op. Threads and MKL_CBWR are set before torch/numpy load MKL; cudnn.benchmark is pinned to False and
        # cudnn.deterministic to True for the whole run (the base's own `cudnn.benchmark = True` becomes ineffective and is logged); torch.use_deterministic_algorithms(True, warn_only=True)
        # with every distinct non-deterministic-op warning printed once as [ub-det]; the effective flags are printed at every clustering call (= the start of every epoch).
        _n = str(len(os.sched_getaffinity(0)))
        for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[_k] = _n
        os.environ["MKL_CBWR"] = "COMPATIBLE"; os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import warnings, torch
        from torch.backends import ContextProp as _CP
        _CM = type(torch.backends.cudnn)
        def _pin(name, want, getter, setter):
            def _set(v):
                if bool(v) != want: print(f"[ub-det] cudnn.{name} = {v} requested by the base: ignored (pinned {want})", flush=True)
                setter(want)
            setattr(_CM, name, _CP(getter, _set)); setter(want)
        _pin("benchmark", False, torch._C._get_cudnn_benchmark, torch._C._set_cudnn_benchmark)
        _pin("deterministic", True, torch._C._get_cudnn_deterministic, torch._C._set_cudnn_deterministic)
        torch.use_deterministic_algorithms(True, warn_only=True); torch.set_num_threads(int(_n))
        warnings.filterwarnings("always", message=".*determinis.*")
        _seen, _show0 = set(), warnings.showwarning
        def _show(msg, cat, fn, ln, file=None, line=None):
            s = str(msg)
            if "determinis" in s:
                if s not in _seen: _seen.add(s); print(f"[ub-det] non-deterministic op warning ({fn}:{ln}): {s[:400]}", flush=True)
                return
            _show0(msg, cat, fn, ln, file, line)
        warnings.showwarning = _show
        def _flags(tag):
            print(f"[ub-det] {tag}: cudnn.benchmark={torch.backends.cudnn.benchmark} cudnn.deterministic={torch.backends.cudnn.deterministic} deterministic_algorithms={torch.are_deterministic_algorithms_enabled()}"
                  f" (warn_only={torch.is_deterministic_algorithms_warn_only_enabled()}) torch_threads={torch.get_num_threads()} OMP/MKL={_n} MKL_CBWR={os.environ['MKL_CBWR']} CUBLAS_WORKSPACE_CONFIG={os.environ['CUBLAS_WORKSPACE_CONFIG']}", flush=True)
        _flags("start")
        from sklearn.cluster import DBSCAN as _DBd
        _fp0, _ep = _DBd.fit_predict, [0]
        def _fp_det(self, X, *a, **k): _flags(f"clustering call {_ep[0]} (epoch start)"); _ep[0] += 1; return _fp0(self, X, *a, **k)
        _DBd.fit_predict = _fp_det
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
    if os.environ.get("UB_PROBE_LABELS"):
        # Purification gate addendum (27 Nov 2026), default off = no-op: a read-only tap on DBSCAN.fit_predict.  It calls the original, saves the returned labels (int32) to <UB_PROBE_LABELS>/dbscan_call<n>.npy, prints the cluster
        # count and returns the array unchanged (no number changes).  UB_PROBE_EXIT=1: exit 0 right after the first call (the epoch-0 probe of Test 1: no training iteration runs).
        import numpy as _np
        from sklearn.cluster import DBSCAN as _DB
        _orig, _calls = _DB.fit_predict, [0]
        def _fit_predict(self, X, *a, **k):
            lab = _orig(self, X, *a, **k); d = os.environ["UB_PROBE_LABELS"]; os.makedirs(d, exist_ok=True)
            _np.save(f"{d}/dbscan_call{_calls[0]}.npy", _np.asarray(lab).astype(_np.int32))
            print(f"[probe] DBSCAN call {_calls[0]}: {len(set(_np.asarray(lab).tolist()) - {-1})} clusters, {int((_np.asarray(lab) == -1).sum())} un-clustered, labels saved to {d}", flush=True); _calls[0] += 1
            if os.environ.get("UB_PROBE_EXIT") == "1": print("[probe] exit after the epoch-0 labels (no training)", flush=True); sys.exit(0)
            return lab
        _DB.fit_predict = _fit_predict
    script = os.path.abspath(sys.argv[1])
    if os.environ.get("UB_NO_SCRIPT_DIR") != "1": sys.path.insert(0, os.path.dirname(script))      # 3C: its modules are package-qualified (patch 01); the script dir holds a `utils` package that would shadow our utils.py
    sys.path.insert(0, os.getcwd())
    sys.argv = [script] + sys.argv[2:]
    runpy.run_path(script, run_name="__main__")
