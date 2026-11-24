#!/usr/bin/env python3
"""G-nod-port (addendum 2), step 1: MS0 Part A's NOD-Q30 seed 0 command (256x128; Phase Q's plan.py flags Q30 0: Q = 20,207 cut, rounds 5052,5052,5052,5051, warm-up 5052, refit 1010, cap 67,358) run in OUR repo
(ub-bases, with the ported ours/nod) to the end of epoch 10, i.e. through the merge round of cycle 1, with --msi-dump-rounds (the K-R state dump before the round) and the DINOv2 guard (UB_DINO_GUARD=1).  Its
logs/merge_fuse/questions_epoch10.jsonl is compared with MS0's states/s0_ep10/questions_epoch10.jsonl by g_nod_port.py; its dump is the pre-round-1 state used by G-hook-nod.
Runs through gpu_once.py (owner's GPU rule, peak 31,016 MiB for runs of our repo).  usage: gate_nod_port_run.py [--card N]"""
import os, sys, subprocess, argparse, json
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, HERE)
import gpu_rule as G
PY = "/storage/dd25007/conda_envs/hitl/bin/python"; OUT = "/bhallukah/dd25007/phaseUB/gates/nod_port"
ap = argparse.ArgumentParser(); ap.add_argument("--card", type=int, default=None); ap.add_argument("--child", action="store_true"); a = ap.parse_args()
os.makedirs(f"{OUT}/logs", exist_ok=True); os.makedirs(f"{OUT}/state", exist_ok=True); os.makedirs(f"{OUT}/state_save", exist_ok=True); os.makedirs(f"{OUT}/launch", exist_ok=True)
flags = subprocess.run([PY, f"{ROOT}/tools/partner_q/plan.py", "flags", "Q30", "0", OUT], capture_output=True, text=True, check=True).stdout.split()          # also writes OUT/plan.json
cmd = [PY, "-u", f"{ROOT}/scripts/train_forkserver.py", "-d", "wildlife", "--subset", "combined", "-s", "ConSam", "--seed", "1", "--split-seed", "0", "--canonical-pairs", "--data-dir", "/storage/dd25007/AAS-ideas/dataroot",
       "-j", "6", "--deterministic", "--fast-rerank", "--train-seed", "0", "--merge-queries", "fuse_u", "--merge-no-dino", "--merge-state-dir", f"{OUT}/state", *flags, "--msi-dump-rounds", f"{OUT}/dump",
       "--save-state", f"{OUT}/state_save", "--save-rerank-epochs", "99", "--exit-after-epoch", "10", "--logs-dir", f"{OUT}/logs"]
env = dict(os.environ, PYTHONHASHSEED="0", CUBLAS_WORKSPACE_CONFIG=":4096:8", OOM_GUARD="1", OOM_GUARD_BALLAST_GB="14", UB_DINO_GUARD="1", HITL_GALLERY_CACHE="/storage/dd25007/AAS-ideas/.cache/gallery",
           TMPDIR="/storage/dd25007/phaseUB_tmp", TORCH_HOME="/bhallukah/dd25007/phaseV/cache/torch", HF_HUB_OFFLINE="1", PYTHONPATH=f"{ROOT}:{ROOT}/tools/partner_ub:" + os.environ.get("PYTHONPATH", ""))
open(f"{OUT}/cmd.txt", "a").write(" ".join(cmd) + "\n")
if "--child" not in sys.argv:          # detach: the child waits for ANY card that satisfies the owner's rule (free - reserved - 31,016 >= 2 GiB, < 3 jobs, no OOM in the last 5 min), then runs gpu_once on it
    subprocess.Popen([PY, os.path.abspath(__file__), "--child"] + sys.argv[1:], cwd=ROOT, env=env, start_new_session=True, stdout=open(f"{OUT}/chooser.log", "ab"), stderr=subprocess.STDOUT); print("started the chooser (detached)", OUT); sys.exit(0)
import time
while True:                         # a launch can fail the rule at the last moment (another user's job took the memory): then look for a card again
    while True:
        el, info = G.eligible(31016)
        if a.card is not None and a.card in el: card = a.card; break
        if a.card is None and el: card = el[0]; break
        time.sleep(30)
    g = [PY, f"{ROOT}/tools/partner_ub/gpu_once.py", "--card", str(card), "--job", "G_NOD_PORT_RUN", "--peak", "31016", "--out", f"{OUT}/launch", "--"] + cmd
    G.mark_launch(card, os.getpid(), 31016); print(time.strftime("%Y-%m-%dT%H:%M:%S"), "launching on card", card, flush=True)
    rc = subprocess.run(g, cwd=ROOT, env=env).returncode
    if os.path.exists(f"{OUT}/launch/launch.txt"): sys.exit(rc)
    print(time.strftime("%Y-%m-%dT%H:%M:%S"), "not launched (rule not satisfied at the last moment); retrying", flush=True); time.sleep(30)
