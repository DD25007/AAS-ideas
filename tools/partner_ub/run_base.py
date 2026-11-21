#!/usr/bin/env python3
"""Run one patched base script with DataLoader workers started via 'forkserver' (the node's fork deadlock, see scripts/train_forkserver.py), as __main__:
    python -u tools/partner_ub/run_base.py <script.py> <script args...>
cwd = the patched base build directory; PYTHONPATH carries the tree root and tools/partner_ub (ub_common, al_hook).  RUN_MEMLOG=<file> as in scripts/train_forkserver.py."""
import multiprocessing as mp, os, runpy, sys, importlib.util

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
if __name__ == "__main__":
    mp.set_start_method("forkserver", force=True)
    spec = importlib.util.spec_from_file_location("tfs", os.path.join(ROOT, "scripts", "train_forkserver.py")); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    if os.environ.get("RUN_MEMLOG"): m._start_memlog(os.environ["RUN_MEMLOG"])
    script = os.path.abspath(sys.argv[1])
    if os.environ.get("UB_NO_SCRIPT_DIR") != "1": sys.path.insert(0, os.path.dirname(script))      # 3C: its modules are package-qualified (patch 01); the script dir holds a `utils` package that would shadow our utils.py
    sys.path.insert(0, os.getcwd())
    sys.argv = [script] + sys.argv[2:]
    runpy.run_path(script, run_name="__main__")
