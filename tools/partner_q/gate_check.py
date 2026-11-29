"""Phase Q gate G-tree (check part).  usage: gate_check.py   (cwd = the run tree; writes gates/gtree/gate_tree.json and prints it)
 1. the code diff `git diff 2b1d65c HEAD -- train_al.py infra spcl scripts sampling` is empty (2b1d65c = the tree Phase W's Q30 arms ran in); the same against Phase W's last tree (7274cb1);
 2. the gate run (C0 train-seed 0, epoch 0, 400 iterations) vs E1's C0 seed 0 logs (the original C0 seed-0 text log and Phase P2b's bit-identical reproduction):
    - the first [record] line, all fields (cycle-0 ml/cl sha256 and totals = the cycle-0 question list, 42,282 pairs),
    - the epoch-0 cluster statistics line and the logged epoch-0 loss lines (Loss <last> (<running mean>) at iteration 200 and 400),
 3. what the E1 logs cannot give (they hold no per-iteration losses and no pair list): the first 50 per-iteration losses (--loss-trace) and the ordered cycle-0 pair list (--save-state, 42,282 rows)
    vs Phase G1's G-off run of the pre-change tree (cc3d361, C0 seed 0, --iters 50), which Phase G1 showed bit-equal to its post-change tree; reported as a substitute reference, not as E1's logs."""
import json, os, re, subprocess, sys
import numpy as np
D = "/storage/dd25007/phaseQ_runs/gates/gtree"; OUT = {}
REFS = {"C0_s0_original": "/bhallukah/dd25007/phaseA/tar_idea1/idea1_archive_20261004/idea-1/runs/C0_consam_det/attempt_0.log", "P2b_full_gate": "/storage/dd25007/AAS-ideas/outputs/P2b_full_gate/attempt_0.log"}
G1 = "/bhallukah/dd25007/phaseG1/gates/goff_pre_c0"


def git(*a): return subprocess.run(["git", *a], capture_output=True, text=True).stdout
def first_record(p):
    for l in open(p, errors="replace"):
        m = re.search(r"\[record\] (\{.*\})\s*$", l)
        if m: return json.loads(m.group(1))
def stats(p):
    for l in open(p, errors="replace"):
        if "==> Statistics for epoch 0:" in l: return l[l.index("==>"):].strip()
def losses(p):
    return [m for l in open(p, errors="replace") for m in re.findall(r"Epoch: \[0\]\[(?:200|400)/400\].*?(Loss [\d.]+ \([\d.]+\))", l)]


for name, base in (("2b1d65c", "2b1d65c"), ("7274cb1", "7274cb1")):
    d = git("diff", base, "HEAD", "--", "train_al.py", "infra", "spcl", "scripts", "sampling")
    OUT[f"diff_vs_{name}"] = dict(empty=(d.strip() == ""), bytes=len(d), command=f"git diff {base} HEAD -- train_al.py infra spcl scripts sampling", head=git("rev-parse", "HEAD").strip())
new = f"{D}/attempt_0.log"; rn = first_record(new)
OUT["gate_exit_ok"] = open(f"{D}/run.done").read().strip() == "FINISHED"
OUT["stats_new"] = stats(new); OUT["loss_lines_new"] = losses(new)
for k, p in REFS.items():
    rr = first_record(p); keys = list(rr) + [x for x in rn if x not in rr]
    diff = [x for x in keys if rr.get(x, "<missing>") != rn.get(x, "<missing>")]
    OUT[f"record_vs_{k}"] = dict(fields=len(keys), differing=diff, equal=(not diff), ml_total=rn["ml_total"], cl_total=rn["cl_total"], consumed=rn["consumed_total"])
    OUT[f"stats_vs_{k}"] = (stats(p) == stats(new)); OUT[f"loss_lines_vs_{k}"] = dict(ref=losses(p), equal=(losses(p) == losses(new) and len(losses(p)) == 2))
lt = np.load(f"{D}/logs/loss_trace_epoch0.npy"); g1 = np.load(f"{G1}/logs/loss_trace_epoch0.npy")
OUT["loss_trace"] = dict(n_new=int(len(lt)), n_g1=int(len(g1)), first50_bitwise_equal_to_G1_pre_tree=bool(np.array_equal(lt[:50].view(np.uint64) if lt.dtype == np.float64 else lt[:50].view(np.uint32), g1[:50].view(np.uint64) if g1.dtype == np.float64 else g1[:50].view(np.uint32))), dtype=str(lt.dtype))
pn = np.load(f"{D}/state_save/cycle1_pairs.npy"); pg = np.load(f"{G1}/state/cycle1_pairs.npy")
OUT["cycle0_pairs"] = dict(n_new=int(len(pn)), n_g1=int(len(pg)), equal_ordered=bool(pn.shape == pg.shape and np.array_equal(pn, pg)), is_42282=bool(len(pn) == 42282))
for f in ("epoch0_labels_pre", "epoch0_labels_post", "epoch0_dbscan_raw"):
    OUT[f"{f}_equal_G1"] = bool(np.array_equal(np.load(f"{D}/state_save/{f}.npy"), np.load(f"{G1}/state/{f}.npy")))
OUT["PASS"] = bool(OUT["diff_vs_2b1d65c"]["empty"] and OUT["gate_exit_ok"] and all(OUT[f"record_vs_{k}"]["equal"] and OUT[f"stats_vs_{k}"] and OUT[f"loss_lines_vs_{k}"]["equal"] for k in REFS)
                   and OUT["loss_trace"]["first50_bitwise_equal_to_G1_pre_tree"] and OUT["cycle0_pairs"]["equal_ordered"] and OUT["cycle0_pairs"]["is_42282"] and OUT["loss_trace"]["n_new"] == 400)
json.dump(OUT, open(f"{D}/gate_tree.json", "w"), indent=1, default=str); print(json.dumps(OUT, indent=1, default=str))
