"""B-prep projection input: the medoid image pairs the LF feature needs, per seed and round, from the K-R dumps (M_FU's states; an M_LF run's R3/R4 states differ, so R3/R4 are proxies).
needed(round) = unique canonical medoid image pairs of the round's candidate unit pairs (+ the round's answered pairs that are outside the candidate pool); R1 = the 1,250 answered pairs (E1 log).
Reports new pairs per round after de-duplication against earlier rounds of the same seed, and against LF0's stored pairs (210,982) and across seeds.   -> /bhallukah/dd25007/phaseV/pairs_per_round.json"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
V = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, V)
from infra.lf_feature import keys_of
E1 = "/bhallukah/dd25007/phaseE1"; K = "/bhallukah/dd25007/phaseK/dump/replay"
lf0 = np.unique(keys_of(np.load("/bhallukah/dd25007/phaseLF0/lf_scores.npz")["img_pairs"]))
out = dict(lf0_pairs=int(len(lf0)), seeds={}); all_new = []
for s in range(4):
    seen = np.zeros(0, np.int64); rows = {}
    q1 = [json.loads(l) for l in open(f"{E1}/runs/M_FU/s{s}/logs/merge_fuse/questions_epoch10.jsonl")]
    k1 = np.unique(keys_of(np.array([[x["img_a"], x["img_b"]] for x in q1]))); rows["R1"] = dict(candidate_unit_pairs=None, needed=int(len(k1)), new=int(len(k1)), in_lf0=int(np.isin(k1, lf0).sum())); seen = k1
    for e in (20, 30, 40):
        z = np.load(f"{K}/s{s}_ep{e}/dump/merge_state_s{s}_epoch{e}.npz"); pr = z["cand_pairs"]; med = z["medoid"]
        k = np.unique(keys_of(np.stack([med[pr[:, 0]], med[pr[:, 1]]], 1)))
        qa = keys_of(np.stack([z["q_img_a"], z["q_img_b"]], 1)); k = np.unique(np.concatenate([k, qa]))
        new = np.setdiff1d(k, seen); rows[f"R{e // 10}"] = dict(candidate_unit_pairs=int(len(pr)), needed=int(len(k)), new=int(len(new)), in_lf0=int(np.isin(k, lf0).sum()), new_not_in_lf0=int(len(np.setdiff1d(new, lf0))),
                                                                   answered_outside_candidate_pool=int(len(np.setdiff1d(qa, keys_of(np.stack([med[pr[:, 0]], med[pr[:, 1]]], 1))))))
        seen = np.union1d(seen, k)
    rows["total_unique"] = int(len(seen)); rows["total_new_not_in_lf0"] = int(len(np.setdiff1d(seen, lf0))); out["seeds"][str(s)] = rows; all_new.append(seen)
u = np.unique(np.concatenate(all_new)); out["all_seeds_unique"] = int(len(u)); out["all_seeds_unique_not_in_lf0"] = int(len(np.setdiff1d(u, lf0))); out["sum_over_seeds"] = int(sum(len(a) for a in all_new))
json.dump(out, open("/bhallukah/dd25007/phaseV/pairs_per_round.json", "w"), indent=1); print(json.dumps(out, indent=1))
