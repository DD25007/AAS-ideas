#!/usr/bin/env python3
"""G-guard (addendum 2): the guard must raise when the DINOv2 cache is opened (and when a dinov2 model is constructed), (1) inside a base run through tools/partner_ub/run_base.py (the launcher of every base run:
UB_GUARD_SELFTEST=1 makes the process, right after the guard is installed exactly as in a run, try to open /bhallukah/dd25007/phaseD3/dino_pool.npy, a *dinov2*.pth path and torch.hub.load('facebookresearch/dinov2'),
expect DinoAccessError each time, log the result and exit) and (2) inside our repo's launcher scripts/train_forkserver.py (same self-test, before train_al.py would run).  It also checks that the guard has no false
positive: `train_al.py --help` under the guard (imports spcl / wildlife_tools / transformers) ends with DINO_ACCESS=0.  CPU only.  Writes <out>/g_guard.json and the two logs."""
import os, sys, json, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); PY = "/storage/dd25007/conda_envs/hitl/bin/python"
out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else "/bhallukah/dd25007/phaseUB/gates/guard"; os.makedirs(out, exist_ok=True)
env = dict(os.environ, UB_DINO_GUARD="1", UB_GUARD_SELFTEST="1", CUDA_VISIBLE_DEVICES="", PYTHONHASHSEED="0", PYTHONPATH=f"{ROOT}:{ROOT}/tools/partner_ub:" + os.environ.get("PYTHONPATH", ""))
open(f"{out}/probe.py", "w").write("print('the guard self-test must have exited before this line')\n"); res = dict(gate="G-guard"); ok = True
for name, cmd in (("hooked_base_launcher_run_base", [PY, f"{ROOT}/tools/partner_ub/run_base.py", f"{out}/probe.py"]), ("our_repo_launcher_train_forkserver", [PY, f"{ROOT}/scripts/train_forkserver.py", "train_al.py"])):
    r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True); txt = r.stdout + r.stderr; open(f"{out}/{name}.log", "w").write(txt)
    good = r.returncode == 0 and "[guard-selftest] PASS" in txt and "must have exited" not in txt and txt.count("raised DinoAccessError") >= 3
    res[name] = dict(returncode=r.returncode, raised_lines=txt.count("raised DinoAccessError"), passed=good); ok &= good
env2 = dict(env); env2.pop("UB_GUARD_SELFTEST")
r = subprocess.run([PY, f"{ROOT}/scripts/train_forkserver.py", "train_al.py", "--help"], cwd=ROOT, env=env2, capture_output=True, text=True); txt = r.stdout + r.stderr; open(f"{out}/no_false_positive.log", "w").write(txt)
fp = r.returncode == 0 and "DINO_ACCESS=0 final" in txt and "merge-no-dino" in txt; res["no_false_positive_train_al_help"] = dict(returncode=r.returncode, dino_access_zero=fp); ok &= fp
res["pass"] = bool(ok); json.dump(res, open(f"{out}/g_guard.json", "w"), indent=1); print(json.dumps(res, indent=1)); sys.exit(0 if ok else 2)
