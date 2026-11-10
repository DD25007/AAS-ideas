"""Checks of the Phase W smoke test (tools/partner_w/smoke.sh): writes gates/smoke/SMOKE_PASS iff every check holds."""
import json, re, os
D = "/bhallukah/dd25007/phaseW/gates/smoke"; chk = {}
A = open(f"{D}/attempt_A.log", errors="replace").read(); B = open(f"{D}/attempt_B.log", errors="replace").read()
st = open(f"{D}/status.txt").read()
chk["exit_codes"] = "A exit 0" in st and "B exit 0" in st
benign = lambda t: len(re.findall(r"OSError: \[Errno (?:16|39)\] [^\n]*(?:\.nfs|pymp-)", t))      # the known harmless NFS temp-dir cleanup tracebacks of multiprocessing at start / exit (V2a report)
chk["no_traceback"] = A.count("Traceback") == benign(A) and B.count("Traceback") == benign(B)
chk["benign_tracebacks_ignored"] = [A.count("Traceback"), B.count("Traceback")]
mq = [json.loads(m) for m in re.findall(r"\[merge-queries\] (\{.*\})", A + B)]
chk["merge_rounds_epochs"] = [m["epoch"] for m in mq] == [0, 1, 2, 3, 4]
chk["asked_equals_q_list"] = [m["asked"] for m in mq] == [100, 100, 90, 90, 80]
chk["no_invalid_questions"] = all(m["checks"]["self_pair"] == 0 and m["checks"]["repeated"] == 0 and m["checks"]["cross_dataset"] == 0 for m in mq)
chk["cut_400"] = bool(re.search(r'\[consam-cycle0-cut\] \{"cut": 400', A))
chk["reserve_epoch0_460"] = bool(re.search(r'\[human-pair-cap\] \{"epoch": 0, .*"reserved_merge_questions": 460', A))
chk["reserve_epoch3_170"] = bool(re.search(r'\[human-pair-cap\] \{"epoch": 3, .*"reserved_merge_questions": 170', B))
chk["off_cycle_records"] = [int(x) for x in re.findall(r"\[record-off-cycle\] \{\"epoch\": (\d+)", A + B)] == [1, 2, 4]
chk["resume_loaded"] = "[resume] loaded" in B and "resuming at epoch 2" in B
rr = json.load(open(f"{D}/logs/run_record.json"))
# RunRecord is rebuilt on every resume (CLAUDE.md), so attempt B's record holds only what B ran: cycle 3, off-cycle rounds 2 and 4 (attempt A's cycle 0 / round 1 are checked in its log above).
# (The first version of this check expected [0, 3] / [1, 2, 4]; it was corrected after the first run showed [3] / [2, 4], which is the documented resume behaviour, not a code fault.)
chk["run_record"] = [c["epoch"] for c in rr["cycles"]] == [3] and [c["epoch"] for c in rr.get("merge_rounds_off_cycle", [])] == [2, 4]
def ql(e): return [json.loads(l) for l in open(f"{D}/logs/merge_fuse/questions_epoch{e}.jsonl")]
q0, q1 = ql(0), ql(1)
chk["warmup_100_epoch0_all_R_DINO"] = all(x["scorer"] == "R_DINO" for x in q0) and len(q0) == 100
chk["scorer_used_from_epoch1"] = all(x["scorer"] != "R_DINO" for x in q1) and len(q1) == 100
chk["refit_every_20_batches"] = max(x["batch"] for x in q0) == 4 and max(x["batch"] for x in ql(3)) == 4
chk["cycle_index_is_rank"] = [x["cycle"] for x in q0[:1] + q1[:1] + ql(2)[:1] + ql(3)[:1] + ql(4)[:1]] == [1, 2, 3, 4, 5]
chk["hist_files"] = all(os.path.exists(f"{D}/logs/merge_fuse/hist_epoch{e}.npz") for e in range(5))
chk["pairs_le_cap"] = all(c["consumed_total"] <= 67358 for c in rr["cycles"])
chk["record_off_cycle_round1_in_log_A"] = "[record-off-cycle] {\"epoch\": 1," in A
res = dict(checks=chk, pass_=all(chk.values()))
json.dump(res, open(f"{D}/smoke_check.json", "w"), indent=1); print(json.dumps(res, indent=1))
if res["pass_"]: open(f"{D}/SMOKE_PASS", "w").write("pass\n")
