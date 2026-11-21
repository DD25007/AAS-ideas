#!/usr/bin/env python3
"""G-hook-port (q30 part), step 1: a FRESH run of our repo's Q30-SQ seed 0 (Phase R's flags) to the end of epoch 10 with --dump-merge-state, i.e. to the merge round of cycle 1; its dump is the pre-round-1 state
(float32 bank, rerank matrix, labels before / after NP3, ML / CL before the merge answers) and its own question list the reference.  Our repo's code, the Phase R plan flags; runs through gpu_once.py
(owner's GPU rule, peak 31,016 MiB for runs of our repo).  usage: gate_gport_q30_run.py --card N"""
import os, sys, subprocess, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
PY = "/storage/dd25007/conda_envs/hitl/bin/python"; OUT = "/bhallukah/dd25007/phaseUB/gates/gport_q30"
ap = argparse.ArgumentParser(); ap.add_argument("--card", type=int, required=True); a = ap.parse_args()
sys.path.insert(0, os.path.join(ROOT, "tools", "partner_r"))
import plan as RP          # Phase R's plan.py: the Q30-SQ arithmetic of seed 0 from the C0-SQ run records
RP.PR = "/bhallukah/dd25007/phaseR"
p = RP.arm_plan("Q30SQ", 0); flags = p["flags"].split()
os.makedirs(f"{OUT}/logs", exist_ok=True); os.makedirs(f"{OUT}/state", exist_ok=True); os.makedirs(f"{OUT}/state_save", exist_ok=True)
import json; json.dump(p, open(f"{OUT}/plan.json", "w"), indent=1)
cmd = [PY, "-u", f"{ROOT.replace('AAS-ideas-ub', 'AAS-ideas-ub-run')}/scripts/train_forkserver.py", "-d", "wildlife", "--subset", "combined", "-s", "ConSam", "--seed", "1", "--split-seed", "0", "--canonical-pairs",
       "--data-dir", "/storage/dd25007/AAS-ideas/dataroot", "-j", "6", "--deterministic", "--train-seed", "0", "--fast-rerank", "--merge-queries", "fuse_u", "--merge-state-dir", f"{OUT}/state", *flags,
       "--save-state", f"{OUT}/state_save", "--save-rerank-epochs", "99", "--dump-merge-state", f"{OUT}/dump", "--exit-after-epoch", "10", "--logs-dir", f"{OUT}/logs"]
env = dict(os.environ, PYTHONHASHSEED="0", CUBLAS_WORKSPACE_CONFIG=":4096:8", OOM_GUARD="1", OOM_GUARD_BALLAST_GB="14", HITL_GALLERY_CACHE="/storage/dd25007/AAS-ideas/.cache/gallery", TMPDIR="/storage/dd25007/phaseUB_tmp",
           TORCH_HOME="/bhallukah/dd25007/phaseV/cache/torch", HF_HUB_OFFLINE="1")
open(f"{OUT}/cmd.txt", "a").write(" ".join(cmd) + "\n")
tree = ROOT.replace("AAS-ideas-ub", "AAS-ideas-ub-run")
g = [PY, f"{tree}/tools/partner_ub/gpu_once.py", "--card", str(a.card), "--job", "G_PORT_Q30_RUN", "--peak", "31016", "--out", f"{OUT}/launch", "--wait", "--"] + cmd
os.makedirs(f"{OUT}/launch", exist_ok=True)
subprocess.Popen(g, cwd=tree, env=env, start_new_session=True, stdout=open(f"{OUT}/launcher.log", "ab"), stderr=subprocess.STDOUT)
print("started", OUT)
