"""Phase Q smoke checks (tools/partner_q/smoke.sh): writes gates/smoke/SMOKE_PASS iff every check holds.  usage: smoke_check.py"""
import json, re, os, glob
import numpy as np
R = "/storage/dd25007/phaseQ_runs/gates/smoke"; res = {}
benign = lambda t: len(re.findall(r"OSError: \[Errno (?:16|39)\] [^\n]*(?:\.nfs|pymp-)", t))
for K, q in (("Q", [100, 90]), ("M", [100, 100])):
    D = f"{R}/{K}"; A = open(f"{D}/attempt_A.log", errors="replace").read(); B = open(f"{D}/attempt_B.log", errors="replace").read(); st = open(f"{D}/status.txt").read(); c = {}
    c["exit_codes"] = "A exit 0" in st and "B exit 0" in st
    c["no_traceback"] = A.count("Traceback") == benign(A) and B.count("Traceback") == benign(B)
    mq = [json.loads(m) for m in re.findall(r"\[merge-queries\] (\{.*\})", A + B)]
    c["merge_epochs"] = [m["epoch"] for m in mq] == [3, 6]; c["asked"] = [m["asked"] for m in mq] == q
    c["no_invalid"] = all(m["checks"]["self_pair"] == 0 and m["checks"]["repeated"] == 0 for m in mq)
    c["labels_post_epochs_0_to_6"] = all(os.path.exists(f"{D}/state_save/epoch{e}_labels_post.npy") for e in range(7))
    c["labels_pre_and_dbscan_raw"] = all(os.path.exists(f"{D}/state_save/epoch{e}_{x}.npy") for e in range(7) for x in ("labels_pre", "dbscan_raw"))
    c["cycle_files"] = all(os.path.exists(f"{D}/state_save/cycle{i}_{x}") for i in (1, 2, 3) for x in ("pairs.npy", "meta.json"))
    c["labels_shape_20565"] = all(np.load(f"{D}/state_save/epoch{e}_labels_post.npy").shape == (20565,) for e in range(7))
    c["resume_loaded"] = "[resume] loaded" in B
    c["resume_files"] = os.path.exists(f"{D}/logs/resume_epoch3.pth") and os.path.exists(f"{D}/logs/resume_epoch6.pth")
    res[K] = c
ok = all(all(c.values()) for c in res.values()); json.dump(dict(checks=res, pass_=ok), open(f"{R}/smoke_check.json", "w"), indent=1); print(json.dumps(dict(checks=res, pass_=ok), indent=1))
if ok: open(f"{R}/SMOKE_PASS", "w").write("pass\n")
