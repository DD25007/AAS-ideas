#!/usr/bin/env python3
"""G-nod-port (addendum 2), step 2 (CPU): compare the round-1 merge-question list of this phase's G-nod-port run (gate_nod_port_run.py: MS0 Part A's NOD-Q30 seed 0 command, 256x128, run in OUR repo with the ported ours/nod)
with MS0's own (/bhallukah/dd25007/phaseMS0/states/s0_ep10): questions_epoch10.jsonl line by line (order, units, images, scorer, p_same, answers) and the dump arrays q_img_a / q_img_b / q_answer / q_p, bit for bit.
Writes gates/nod_port/g_nod_port.json.   usage: g_nod_port.py"""
import os, sys, json, hashlib, glob
import numpy as np
RUN = "/bhallukah/dd25007/phaseUB/gates/nod_port"; REF = "/bhallukah/dd25007/phaseMS0/states/s0_ep10"
res = dict(gate="G-nod-port", run=RUN, reference=REF)
mine = glob.glob(f"{RUN}/dump/s0_ep10")
if not mine or not os.path.exists(f"{mine[0]}/questions_epoch10.jsonl"): res["pass"] = None; res["why"] = "the run has not reached the end of epoch 10 yet"; print(json.dumps(res)); sys.exit(1)
d = mine[0]; sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
a = [json.loads(l) for l in open(f"{d}/questions_epoch10.jsonl")]; b = [json.loads(l) for l in open(f"{REF}/questions_epoch10.jsonl")]
res["n_questions_run"], res["n_questions_ms0"] = len(a), len(b); res["jsonl_lines_equal"] = a == b; res["jsonl_sha256_run"], res["jsonl_sha256_ms0"] = sha(f"{d}/questions_epoch10.jsonl"), sha(f"{REF}/questions_epoch10.jsonl")
res["jsonl_bytes_equal"] = res["jsonl_sha256_run"] == res["jsonl_sha256_ms0"]
za, zb = np.load(f"{d}/merge_state_s0_epoch10.npz", allow_pickle=True), np.load(f"{REF}/merge_state_s0_epoch10.npz", allow_pickle=True)
res["arrays_equal"] = {k: bool(np.array_equal(za[k], zb[k], equal_nan=True)) for k in ("q_img_a", "q_img_b", "q_answer", "q_p", "q_unit_a", "q_unit_b", "ml_before", "cl_before", "pre_np3", "post_np3_before", "post_np3_after", "bank_f32")}
res["pass"] = bool(res["jsonl_lines_equal"] and all(res["arrays_equal"][k] for k in ("q_img_a", "q_img_b", "q_answer")))
json.dump(res, open(f"{RUN}/g_nod_port.json", "w"), indent=1); print(json.dumps(res, indent=1)); sys.exit(0 if res["pass"] else 2)
