"""Phase V2a cost table (step 0): projected GPU-hours per job and seed from the E1 M_FU logs (epoch timings, shared cards) and the matcher throughput measured in V1.
  PRE   = M_FU epochs 0-9 rerun (writes resume_epoch9.pth = pre_r1)      : E1 log, process start .. end of epoch 9
  GPRE  = G-pre continuation, view = DINOv2-L, end of epoch 9 -> end of epoch 10 (R1 + one epoch)
  ARM   = M_S / M_B from pre_r1 to epoch 50                              : E1 log, end of epoch 9 .. checkpoint_50 written
  B     = M_LF from resume_epoch10 (seed 0 from the G-on resume_epoch20) : E1 hours epoch 10 -> checkpoint 50 (seed 0: minus the 10 epochs already done) + in-run matching
  D     = matching only (CPU for the rest)
Matching hours = pairs not in the starting cache / 7.46 pairs/s per card (V1 measured mean of three shards).   -> /bhallukah/dd25007/phaseV2/cost_table.json"""
import os, re, sys, json, datetime
import numpy as np
V = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")); sys.path.insert(0, V)
from infra.lf_feature import keys_of, LFCache
E1 = "/bhallukah/dd25007/phaseE1/runs/M_FU"; K = "/bhallukah/dd25007/phaseK/dump/replay"; RATE = 7.46
T = lambda s: datetime.datetime.fromisoformat(s)


def stamp(path, pat, first=True):
    hits = []
    for l in open(path, errors="replace"):
        if re.search(pat, l): hits.append(T(l[:19]))
    return hits[0] if first else hits[-1]


def hrs(a, b): return (b - a).total_seconds() / 3600


out = dict(rate_pairs_per_s=RATE, seeds={})
cache0 = LFCache("/bhallukah/dd25007/phaseV/lf_cache").key
tot = dict(PRE=0, GPRE=0, S=0, Bv=0, B=0, B_match=0)
for s in range(4):
    f = f"{E1}/s{s}/attempt_0.log"
    t_init = stamp(f, r"Initialize instance features"); t_f9 = stamp(f, r"Finished epoch +9 "); t_r10 = stamp(f, r"resume\] wrote .*resume_epoch10")
    t_r20 = stamp(f, r"resume\] wrote .*resume_epoch20"); t_50 = stamp(f, r"Finished epoch +49 ")
    pre = hrs(t_init, t_f9) + 0.1; gpre = hrs(t_f9, t_r10) + 0.2; arm = hrs(t_f9, t_50) + 0.1
    # B matching: unique medoid image pairs of R1..R4 (K-R states, R3/R4 proxies) not in the starting cache
    seen = []
    q1 = [json.loads(l) for l in open(f"{E1}/s{s}/logs/merge_fuse/questions_epoch10.jsonl")]
    seen.append(keys_of(np.array([[x["img_a"], x["img_b"]] for x in q1])))
    for e in (20, 30, 40):
        z = np.load(f"{K}/s{s}_ep{e}/dump/merge_state_s{s}_epoch{e}.npz"); pr, med = z["cand_pairs"], z["medoid"]
        seen.append(keys_of(np.stack([med[pr[:, 0]], med[pr[:, 1]]], 1))); seen.append(keys_of(np.stack([z["q_img_a"], z["q_img_b"]], 1)))
    seen = np.unique(np.concatenate(seen)); miss = int(len(np.setdiff1d(seen, cache0)))
    b_train = hrs(t_r10, t_50) + 0.1 - (hrs(t_r10, t_r20) if s == 0 else 0.0); b_match = miss / RATE / 3600
    out["seeds"][s] = dict(PRE_h=round(pre, 2), GPRE_h=round(gpre, 2), ARM_h=round(arm, 2), B_train_h=round(b_train, 2), B_pairs_unique=int(len(seen)), B_pairs_to_match=miss, B_match_h=round(b_match, 2),
                           B_total_h=round(b_train + b_match, 2))
    tot["PRE"] += pre; tot["GPRE"] += gpre; tot["S"] += arm; tot["Bv"] += arm; tot["B"] += b_train; tot["B_match"] += b_match
d = json.load(open("/bhallukah/dd25007/phaseV2/D/prep.json")) if os.path.exists("/bhallukah/dd25007/phaseV2/D/prep.json") else None
out["totals"] = {k: round(v, 2) for k, v in tot.items()}
out["totals"]["B_total"] = round(tot["B"] + tot["B_match"], 2)
out["totals"]["ALL_excl_D"] = round(tot["PRE"] + tot["GPRE"] + tot["S"] + tot["Bv"] + tot["B"] + tot["B_match"], 2)
json.dump(out, open("/bhallukah/dd25007/phaseV2/cost_table.json", "w"), indent=1); print(json.dumps(out, indent=1))
