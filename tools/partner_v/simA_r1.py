"""Part A, R1 (epoch-10 state, float16 bank, static warm-up order, no scorer).  usage: simA_r1.py <seed> [views] -> /bhallukah/dd25007/phaseV/simA/r1_s<S>.json
The 'dino' arm is compared with the logged R1 questions (the run used the float32 bank; the saved one is float16)."""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vlib as W
from vlib import KL, np
s = int(sys.argv[1]); VS = sys.argv[2].split(",") if len(sys.argv) > 2 else list(W.VIEWS)
out = f"{W.PV}/simA" + ("_test" if len(sys.argv) > 2 else ""); os.makedirs(out, exist_ok=True)
S = W.R1State(s); base = S.metrics(np.arange(S.U)); res = dict(seed=s, epoch=10, arms={}, checks={})
for v in VS:
    vf = W.load_view(v); r = W.run_r1(S, v, vf); d = W.slim(KL.arm_summary(S, r, base=base)); res["arms"][v] = d
    if v == "dino":
        lg = [(x["unit_a"], x["unit_b"]) for x in S.q]; sm = [(x["unit_a"], x["unit_b"]) for x in r["qlog"]]
        res["checks"]["dino_vs_logged_R1"] = dict(n_logged=len(lg), n_sim=len(sm), identical_sequence=bool(lg == sm), same_position=int(sum(a == b for a, b in zip(lg, sm))), same_set=len(set(lg) & set(sm)),
                                                   n_same_logged=int(sum(x["answer"] for x in S.q)), n_same_sim=int(sum(x["answer"] for x in r["qlog"])))
        from scipy.stats import spearmanr
        com = [p for p in lg if p in set(sm)]; pl = {p: i for i, p in enumerate(lg)}; ps = {p: i for i, p in enumerate(sm)}
        res["checks"]["dino_vs_logged_R1"]["spearman_positions_common_pairs"] = float(spearmanr([pl[p] for p in com], [ps[p] for p in com])[0])
    print(s, v, "merges", d["merges_recovered"], "macro_pair_rec", round(d["macro_pair_recovery"], 4), flush=True)
json.dump(res, open(f"{out}/r1_s{s}.json", "w"), indent=1); print(json.dumps(res["checks"]))
