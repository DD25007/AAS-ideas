"""Part A: one K-R state (seed, epoch) with every view arm.  usage: simA_state.py <seed> <epoch> -> /bhallukah/dd25007/phaseV/simA/s<S>_ep<E>.json
Check inside: the 'dino' arm reproduces the K control (S.run_arm('control')) question for question and its candidate list / features equal the dump's."""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vlib as W
from vlib import KL, np
s, e = int(sys.argv[1]), int(sys.argv[2]); out = f"{W.PV}/simA"; os.makedirs(out, exist_ok=True)
t0 = time.time(); S = KL.KState(s, e, with_rerank=True); res = dict(seed=s, epoch=e, arms={}, checks={}); base = S.metrics(np.arange(S.U)); ml_cache = {}
VS = sys.argv[3].split(",") if len(sys.argv) > 3 else list(W.VIEWS); out = out if len(sys.argv) <= 3 else out + "_test"; os.makedirs(out, exist_ok=True)
views = {v: W.load_view(v) for v in VS}
for v in VS:
    inp = W.arm_inputs(S, v, views[v], ml_cache); t1 = time.time()
    if v == "dino":
        res["checks"]["cand_pairs_equal_dump"] = bool(np.array_equal(inp["pairs"], S.pairs)); res["checks"]["cand_X_equal_dump"] = bool(inp["X"].tobytes() == S.X.tobytes())
        res["checks"]["hist_equal_dump"] = bool(inp["hist"].X.tobytes() == S.hist.X.tobytes())
    r = W.run_control(S, inp)
    if v == "dino":
        k = S.run_arm("control"); ql, kq = r["qlog"], k["qlog"]
        res["checks"]["dino_equals_K_control_pairs"] = bool(len(ql) == len(kq) and all((a["unit_a"], a["unit_b"], a["img_a"], a["img_b"]) == (b["unit_a"], b["unit_b"], b["img_a"], b["img_b"]) for a, b in zip(ql, kq)))
        res["checks"]["dino_equals_K_control_answers"] = bool(all(a["answer"] == b["answer"] for a, b in zip(ql, kq)))
        res["checks"]["dino_max_abs_dP_vs_K_control"] = float(max(abs(a["p"] - b["p"]) for a, b in zip(ql, kq)))
        lg = [(int(a), int(b)) for a, b in zip(S.q["q_unit_a"], S.q["q_unit_b"])]
        res["checks"]["dino_equals_logged_questions"] = bool(lg == [(x["unit_a"], x["unit_b"]) for x in ql])
    summ = KL.arm_summary(S, r, base=base); d = W.slim(summ); d["n_candidates"] = int(len(inp["pairs"])); d["n_features"] = int(inp["X"].shape[1]); d["sec"] = round(time.time() - t1, 1)
    res["arms"][v] = d
    print(s, e, v, "merges", d["merges_recovered"], "macro_pair_rec", round(d["macro_pair_recovery"], 4), "cands", d["n_candidates"], "sec", d["sec"], flush=True)
res["checks"]["hist_swap_dino_recomputation_equals_logged"] = None
cos, lr = W.past_cols(S, views["dino"]); res["checks"]["hist_swap_dino_recomputation_equals_logged"] = bool(np.array_equal(cos, S.hist.X[:, 1]) and np.array_equal(lr, S.hist.X[:, 3]))
res["total_sec"] = round(time.time() - t0, 1)
json.dump(res, open(f"{out}/s{s}_ep{e}.json", "w"), indent=1); print(json.dumps(res["checks"]), flush=True)
