"""Phase R gate checks (CPU).  usage: gate_check.py <g_off_c0|g_off_q30|g_share|g_sq|g_sky_smoke|peaks>   (cwd = the run tree); each writes gates/<name>.json (key PASS) and prints it.
 g_off_c0   gate run goff_c0 (C0 train-seed 0, new flags absent, to the end of epoch 0) vs PHASE Q's G-tree run (/storage/dd25007/phaseQ_runs/gates/gtree) and vs the original C0 seed-0 log and Phase P2b: the first [record]
            (all fields), statistics line, logged loss lines, all 400 per-iteration losses (bitwise), the ordered 42,282-row cycle-0 pair list, epoch-0 labels (DBSCAN raw, pre- and post-NP3).
 g_off_q30  gate run goff_q30 (Q30 train-seed 0 = Phase W's flags, new flags absent, to the end of epoch 10) vs Phase W's logged Q30 seed-0 round 1: merge_fuse/questions_epoch10.jsonl (order and answers, field by field),
            the [merge-queries] epoch-10 line (order_sha256, asked, same, units_before, candidate_pairs) and the [record] lines of epochs 0 and 10 (all fields).
 g_share    gate run gshare (--merge-round-shares 0.25,0.25,0.25,0.25) vs goff_q30: round-1 list (bytes), [merge-queries] line, [record] lines epochs 0-10, every logged per-iteration loss of epochs 0-10 (bitwise; this contains
            the first 50 losses after round 1 = the first 50 of epoch 10), the derived q-list.
 g_sq       shape check (sq224: 3x224x224 in training and evaluation; flag-off 3x256x128 in training; Resize interpolation of both) + the three smokes' log checks (gsq_c0, gsq_q30, gsq_front).
 g_sky_smoke gsmk_sky / gsmk_skysq: exit codes, the resume path, labels saved without a sampler.   peaks: VRAM peaks of all gate runs -> gates/peaks.json."""
import json, os, re, subprocess, sys, glob
import numpy as np
PR = "/bhallukah/dd25007/phaseR"; G = f"{PR}/gates"; PQG = "/storage/dd25007/phaseQ_runs/gates/gtree"; PWQ = "/bhallukah/dd25007/phaseW/runs/Q30/s0"
REFS = {"C0_s0_original": "/bhallukah/dd25007/phaseA/tar_idea1/idea1_archive_20261004/idea-1/runs/C0_consam_det/attempt_0.log", "P2b_full_gate": "/storage/dd25007/AAS-ideas/outputs/P2b_full_gate/attempt_0.log"}
RECRE = re.compile(r"\[record\] (\{.*\})\s*$", re.M); MQ = re.compile(r"\[merge-queries\] (\{.*\})\s*$", re.M)


def txt(d): return "".join(open(f, errors="replace").read() for f in sorted(glob.glob(f"{d}/attempt_*.log")))
def records(t): return {r["epoch"]: r for r in (json.loads(m) for m in RECRE.findall(t.replace("\r", "")) if m.startswith("{"))}
def strip_wall(x, path="", found=None):
    """drop wall-clock keys (name ends in _seconds) recursively; paths of dropped keys go into `found` (addendum 2)"""
    if isinstance(x, dict):
        o = {}
        for k, v in x.items():
            if k.endswith("_seconds"):
                if found is not None: found.add(f"{path}/{k}")
                continue
            o[k] = strip_wall(v, f"{path}/{k}", found)
        return o
    if isinstance(x, list): return [strip_wall(v, path, found) for v in x]
    return x
def first_record(p):
    for l in open(p, errors="replace"):
        m = RECRE.search(l)
        if m: return json.loads(m.group(1))
def stats(p):
    for l in open(p, errors="replace"):
        if "==> Statistics for epoch 0:" in l: return l[l.index("==>"):].strip()
def losses(p): return [m for l in open(p, errors="replace") for m in re.findall(r"Epoch: \[0\]\[(?:200|400)/400\].*?(Loss [\d.]+ \([\d.]+\))", l)]
def bits(a): a = np.asarray(a); return a.view(np.uint64 if a.dtype == np.float64 else np.uint32)
def same(a, b): return bool(a.shape == b.shape and np.array_equal(bits(a), bits(b))) if a.dtype.kind == "f" else bool(a.shape == b.shape and np.array_equal(a, b))
def out(name, d): json.dump(d, open(f"{G}/{name}.json", "w"), indent=1, default=str); print(json.dumps(d, indent=1, default=str)); sys.exit(0 if d.get("PASS") else 1)
def mq_line(t, epoch):
    for m in MQ.findall(t):
        j = json.loads(m)
        if j.get("epoch") == epoch or epoch is None: return j
    return None
def mq_lines(t): return [json.loads(m) for m in MQ.findall(t)]
KEYS_MQ = ("mode", "order_sha256", "units_before", "candidate_pairs", "candidate_pairs_mem20", "asked", "same", "different", "history_before", "stop_reason", "q_max")


def g_off_c0():
    D = f"{G}/goff_c0"; new = f"{D}/attempt_A.log"; R = {}; rn = first_record(new)
    R["exit_ok"] = open(f"{D}/run.done").read().strip() == "FINISHED"; R["stats_new"] = stats(new); R["loss_lines_new"] = losses(new)
    for k, p in {**REFS, "PhaseQ_Gtree": f"{PQG}/attempt_0.log"}.items():
        rr = first_record(p); keys = list(rr) + [x for x in rn if x not in rr]; diff = [x for x in keys if rr.get(x, "<missing>") != rn.get(x, "<missing>")]
        R[f"record_vs_{k}"] = dict(fields=len(keys), differing=diff, equal=not diff, ml_total=rn["ml_total"], cl_total=rn["cl_total"], consumed=rn["consumed_total"])
        R[f"stats_vs_{k}"] = stats(p) == stats(new); R[f"loss_lines_vs_{k}"] = dict(ref=losses(p), equal=(losses(p) == losses(new) and len(losses(p)) == 2))
    a = np.load(f"{D}/logs/loss_trace_epoch0.npy"); b = np.load(f"{PQG}/logs/loss_trace_epoch0.npy")
    R["loss_trace"] = dict(n_new=len(a), n_q=len(b), first50_bitwise_equal=same(a[:50], b[:50]), all400_bitwise_equal=same(a, b))
    pn = np.load(f"{D}/state_save/cycle1_pairs.npy"); pq = np.load(f"{PQG}/state_save/cycle1_pairs.npy")
    R["cycle0_pairs"] = dict(n_new=len(pn), n_q=len(pq), equal_ordered=same(pn, pq), is_42282=len(pn) == 42282)
    for f in ("epoch0_labels_pre", "epoch0_labels_post", "epoch0_dbscan_raw"): R[f"{f}_equal_PhaseQ"] = same(np.load(f"{D}/state_save/{f}.npy"), np.load(f"{PQG}/state_save/{f}.npy"))
    R["PASS"] = bool(R["exit_ok"] and all(R[f"record_vs_{k}"]["equal"] and R[f"stats_vs_{k}"] and R[f"loss_lines_vs_{k}"]["equal"] for k in list(REFS) + ["PhaseQ_Gtree"])
                     and R["loss_trace"]["all400_bitwise_equal"] and R["cycle0_pairs"]["equal_ordered"] and R["cycle0_pairs"]["is_42282"] and all(R[f"{f}_equal_PhaseQ"] for f in ("epoch0_labels_pre", "epoch0_labels_post", "epoch0_dbscan_raw")))
    R["diff_stat_vs_6a6381f"] = subprocess.run(["git", "diff", "--stat", "6a6381f", "HEAD", "--", "train_al.py", "infra", "spcl", "scripts", "sampling"], capture_output=True, text=True).stdout
    out("g_off_c0", R)


def jl(p): return [json.loads(l) for l in open(p)]
def g_off_q30():
    D = f"{G}/goff_q30"; t = txt(D); w = txt(PWQ.replace("/logs", "")) if False else "".join(open(f, errors="replace").read() for f in sorted(glob.glob(f"{PWQ}/attempt_*.log")))
    R = {"exit_ok": open(f"{D}/run.done").read().strip() == "FINISHED"}
    qa, qb = jl(f"{D}/logs/merge_fuse/questions_epoch10.jsonl"), jl(f"{PWQ}/logs/merge_fuse/questions_epoch10.jsonl")
    R["round1_list"] = dict(n_new=len(qa), n_phaseW=len(qb), equal_all_fields_in_order=(qa == qb), answers_equal=([x["answer"] for x in qa] == [x["answer"] for x in qb]), order_equal=([(x["img_a"], x["img_b"]) for x in qa] == [(x["img_a"], x["img_b"]) for x in qb]))
    ma, mb = mq_line(t, 10), mq_line(w, 10)
    R["merge_queries_line"] = {k: [ma.get(k), mb.get(k)] for k in KEYS_MQ}; R["merge_queries_line_equal"] = all(ma.get(k) == mb.get(k) for k in KEYS_MQ)
    ra, rb = records(t), records(w); ign = set(); ra = {e: strip_wall(v, "", ign) for e, v in ra.items()}; rb = {e: strip_wall(v, "", ign) for e, v in rb.items()}
    R["records"] = {e: dict(equal=(ra[e] == rb[e]), differing=[k for k in rb[e] if ra[e].get(k) != rb[e].get(k)]) for e in (0, 10)}; R["ignored_wallclock_paths"] = sorted(ign); R["comparator"] = "addendum 2: keys ending _seconds ignored"; R["strict_result"] = "FAIL (merge.merge_step_seconds only), see g_off_q30_strict_FAIL.json"
    R["PASS"] = bool(R["exit_ok"] and R["round1_list"]["equal_all_fields_in_order"] and R["merge_queries_line_equal"] and all(v["equal"] for v in R["records"].values()))
    out("g_off_q30", R)


def g_share():
    A, B = f"{G}/goff_q30", f"{G}/gshare"; ta, tb = txt(A), txt(B); R = {"exit_ok": open(f"{B}/run.done").read().strip() == "FINISHED"}
    ba, bb = open(f"{A}/logs/merge_fuse/questions_epoch10.jsonl", "rb").read(), open(f"{B}/logs/merge_fuse/questions_epoch10.jsonl", "rb").read(); R["round1_list_bytes_equal"] = (ba == bb); R["n_questions"] = len(ba.splitlines())
    ma, mb = mq_line(ta, 10), mq_line(tb, 10); R["merge_queries_line_equal"] = all(ma.get(k) == mb.get(k) for k in KEYS_MQ)
    ign = set(); ra, rb = records(ta), records(tb); R["record_epochs"] = sorted(ra); R["records_epochs_0_10_equal"] = sorted(ra) == sorted(rb) and sorted(ra) == [0, 10] and all(strip_wall(ra[e], "", ign) == strip_wall(rb[e], "", ign) for e in sorted(ra)); R["ignored_wallclock_paths"] = sorted(ign); R["comparator"] = "addendum 2: keys ending _seconds ignored"
    tr = {}
    for e in range(11):
        a, b = np.load(f"{A}/logs/loss_trace_epoch{e}.npy"), np.load(f"{B}/logs/loss_trace_epoch{e}.npy"); tr[e] = dict(n=len(a), equal=same(a, b), first50_equal=same(a[:50], b[:50]))
    R["loss_traces"] = tr; R["first50_after_round1_equal"] = tr[10]["first50_equal"]; R["all_losses_epochs_0_10_equal"] = all(v["equal"] for v in tr.values())
    line = re.findall(r"\[merge-round-shares\] (\{.*\})", tb); R["derived_q_list"] = json.loads(line[0]) if line else None; R["derived_equals_Q30_list"] = bool(line and json.loads(line[0])["merge_q_list"] == "5052,5052,5052,5051")
    R["PASS"] = bool(R["exit_ok"] and R["round1_list_bytes_equal"] and R["merge_queries_line_equal"] and R["records_epochs_0_10_equal"] and R["all_losses_epochs_0_10_equal"] and R["derived_equals_Q30_list"])
    out("g_share", R)


def g_sq():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    R = {}
    r = subprocess.run([sys.executable, "-I", f"{os.path.dirname(os.path.abspath(__file__))}/gsq_shapes.py"], capture_output=True, text=True, cwd=os.getcwd(), env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=os.getcwd()))
    try: R["shapes"] = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception: R["shapes"] = {"error": r.stdout[-2000:] + r.stderr[-2000:]}
    sh = R["shapes"]; R["shapes_pass"] = bool(sh.get("train_sq224") == [3, 224, 224] and sh.get("eval_query") == [3, 224, 224] and sh.get("eval_gallery") == [3, 224, 224] and sh.get("train_default") == [3, 256, 128] and sh.get("resize_equals_eval_transform") is True)
    D = f"{G}/gsq_c0"; t = txt(D); R["gsq_c0"] = dict(exit_ok=open(f"{D}/run.done").read().strip() == "FINISHED", train_input_line=("[train-input] sq224" in t), no_traceback=("Traceback" not in t),
        evaluation_written=bool(glob.glob(f"{D}/logs/wildlife/combined/evaluation/evaluation_metrics_*.json")), stats_epoch0=re.findall(r"Statistics for epoch 0: [^\n]*", t)[:1], cycle0=records(t).get(0, {}).get("consumed_total"))
    D = f"{G}/gsq_q30"; t = txt(D); mq = mq_lines(t); rec = records(t); cut = [json.loads(m) for m in re.findall(r"\[consam-cycle0-cut\] (\{.*\})", t)]
    R["gsq_q30"] = dict(exit_ok=open(f"{D}/run.done").read().strip() == "FINISHED", train_input_line=("[train-input] sq224" in t), no_traceback=("Traceback" not in t), asked=[m["asked"] for m in mq], asked_as_planned=([m["asked"] for m in mq] == [100]),
        cut=[c["cut"] for c in cut], cut_as_planned=(len(cut) == 1 and cut[0]["cut"] == 400), consumed_total=[r["consumed_total"] for _, r in sorted(rec.items())], cap_holds=all(r["consumed_total"] <= 67358 for r in rec.values()), resume_loaded=("[resume] loaded" in t), checks_ok=all(m["checks"]["self_pair"] == 0 and m["checks"]["repeated"] == 0 for m in mq))
    D = f"{G}/gsq_front"; t = txt(D); mq = mq_lines(t); rec = records(t); cut = [json.loads(m) for m in re.findall(r"\[consam-cycle0-cut\] (\{.*\})", t)]
    R["gsq_front"] = dict(exit_ok=open(f"{D}/run.done").read().strip() == "FINISHED", no_traceback=("Traceback" not in t), asked=[m["asked"] for m in mq], asked_as_planned=([m["asked"] for m in mq] == [160, 160, 60, 20]),
        cut=[c["cut"] for c in cut], cut_as_planned=(len(cut) == 1 and cut[0]["cut"] == 400), consumed_total=[r["consumed_total"] for _, r in sorted(rec.items())], cap_holds=all(r["consumed_total"] <= 67358 for r in rec.values()), checks_ok=all(m["checks"]["self_pair"] == 0 and m["checks"]["repeated"] == 0 for m in mq))
    ok = R["shapes_pass"] and all(all(v for k, v in R[g].items() if isinstance(v, bool)) for g in ("gsq_c0", "gsq_q30", "gsq_front"))
    R["PASS"] = bool(ok); out("g_sq", R)


def g_sky_smoke():
    R = {}
    for n in ("gsmk_sky", "gsmk_skysq"):
        D = f"{G}/{n}"; t = txt(D); st = open(f"{D}/status.txt").read(); sd = f"{D}/state_save"
        c = dict(exit_codes=("attempt A exit 0" in st and "attempt B exit 0" in st), no_traceback=("Traceback" not in t), resume_loaded=("[resume] loaded" in open(f"{D}/attempt_B.log", errors="replace").read()),
                 resume_files=os.path.exists(f"{D}/logs/resume_epoch2.pth") and os.path.exists(f"{D}/logs/resume_epoch3.pth"), evaluation_written=bool(glob.glob(f"{D}/logs/wildlife/combined/evaluation/evaluation_metrics_*.json")),
                 labels_post_saved=all(os.path.exists(f"{sd}/epoch{e}_labels_post.npy") for e in range(4)), train_input_line=(("[train-input] sq224" in t) == (n == "gsmk_skysq")))
        R[n] = c
    R["state_saver_works_without_sampler"] = all(R[n]["labels_post_saved"] for n in ("gsmk_sky", "gsmk_skysq"))
    if not R["state_saver_works_without_sampler"]: open(f"{G}/NO_SAVE_STATE_SUPERVISED", "w").write("--save-state is not usable on the full-supervision path: SKY runs go without it (labels are the ground truth)\n")
    R["PASS"] = bool(all(v for n in ("gsmk_sky", "gsmk_skysq") for k, v in R[n].items() if k != "labels_post_saved")); out("g_sky_smoke", R)


def g_sup():
    """G-sup: the full-length full-supervision run at train-seed 0 (gates arm GSUP = runs/GSUP/s0, the 63.06 run's command line + --deterministic --train-seed 0 as in headroom/h0/commands.sh) vs the saved per-dataset metrics of that run (tools/fragment_sim/ref_metrics/skyline_evaluation_metrics_50.json)"""
    new = json.load(open(f"{PR}/runs/GSUP/s0/logs/wildlife/combined/evaluation/evaluation_metrics_50.json")); ref = json.load(open("tools/fragment_sim/ref_metrics/skyline_evaluation_metrics_50.json"))
    d = [100 * abs(a - b) for a, b in zip(new["mAP"], ref["mAP"])]      # the JSONs hold mAP as fractions; the bar is in percentage points
    R = dict(per_dataset_mAP_new=new["mAP"], per_dataset_mAP_ref=ref["mAP"], abs_diff=d, max_abs_diff=max(d), macro_new=float(100 * np.mean(new["mAP"])), macro_ref=float(100 * np.mean(ref["mAP"])), bar_pp=0.05, PASS=bool(max(d) <= 0.05))
    out("g_sup", R)


def peaks():
    P = {}
    for d in sorted(glob.glob(f"{G}/*/vram.csv")):
        v = [int(l.split(",")[1]) for l in open(d) if "," in l]; P[os.path.basename(os.path.dirname(d))] = max(v) if v else None
    json.dump(P, open(f"{G}/peaks.json", "w"), indent=1); print(P)


if __name__ == "__main__":
    {"g_off_c0": g_off_c0, "g_off_q30": g_off_q30, "g_share": g_share, "g_sq": g_sq, "g_sky_smoke": g_sky_smoke, "g_sup": g_sup, "peaks": peaks}[sys.argv[1]]()
