"""Gate G1 (addendum 1): the harness with M_FU's own ordering, run on the dumped inputs, reproduces the dumped/logged questions of every state: same pairs, same order, same answers,
P within 1e-12 of the dumped run-time P (fallback: identical order and P within 1e-6).  Two harnesses are checked: (a) infra.merge_fuse.ask_fuse itself called on the dumped inputs
(including the candidate list and its 7 features, bitwise), (b) the K loop (klib.KState.run_arm('control')), which is what the K arms are built from.
usage: g1.py <seed> <epoch>  -> /bhallukah/dd25007/phaseK/g1_s<seed>_ep<epoch>.json"""
import sys, json, time, numpy as np
sys.path.insert(0, "/storage/dd25007/AAS-ideas-k/tools/partner_k")
import klib as KL
from klib import MF
s, ep = int(sys.argv[1]), int(sys.argv[2]); t0 = time.time()
S = KL.KState(s, ep); P = S.P; q = S.q; res = dict(seed=s, epoch=ep, cycle=S.cycle, n_logged=len(q["q_unit_a"]))

def cmp(unit_a, unit_b, img_a, img_b, ans, p):
    n = len(q["q_unit_a"]); r = dict(n=len(unit_a))
    r["pairs_identical"] = bool(len(unit_a) == n and (np.array(unit_a) == q["q_unit_a"]).all() and (np.array(unit_b) == q["q_unit_b"]).all() and (np.array(img_a) == q["q_img_a"]).all() and (np.array(img_b) == q["q_img_b"]).all())
    r["answers_identical"] = bool(len(ans) == n and (np.array(ans, bool) == q["q_answer"]).all())
    m = min(n, len(p)); dp = np.abs(np.array(p[:m], float) - q["q_p"][:m]); r["p_max_abs_diff"] = float(np.nanmax(dp)) if m else None; r["p_n_over_1e12"] = int((dp > 1e-12).sum())
    r["pass_strict"] = bool(r["pairs_identical"] and r["answers_identical"] and r["p_max_abs_diff"] <= 1e-12)
    r["pass_fallback_1e-6"] = bool(r["pairs_identical"] and r["answers_identical"] and r["p_max_abs_diff"] <= 1e-6)
    first = next((i for i in range(min(n, len(unit_a))) if (unit_a[i], unit_b[i]) != (q["q_unit_a"][i], q["q_unit_b"][i])), None); r["first_divergence"] = first
    return r

# (a) infra code on the dumped inputs
d = {}
out = MF.ask_fuse(S.labels, S.bank, S.ml_b, S.cl_b, P["gt"], P["ds"], P["ds_names"], P["species_img"], S.rerank, P["dino"], S.hist, 1250, selection="full", route=None, k_nn=20, cycle=S.cycle, dump=d)
ql = out["qlog"]
res["infra"] = cmp([x["unit_a"] for x in ql], [x["unit_b"] for x in ql], [x["img_a"] for x in ql], [x["img_b"] for x in ql], [x["answer"] for x in ql], [np.nan if x["p_same"] is None else x["p_same"] for x in ql])
res["infra"]["candidates_bitwise"] = bool(d["cand_pairs"].shape == S.pairs.shape and (d["cand_pairs"] == S.pairs).all() and d["cand_X"].tobytes() == S.X.tobytes())
res["infra"]["order_sha256_equal_dump"] = bool(out["stats"]["order_sha256"] == S.stats["order_sha256"])
# (b) the K loop
r = S.run_arm("control"); qk = r["qlog"]
res["kloop"] = cmp([x["unit_a"] for x in qk], [x["unit_b"] for x in qk], [x["img_a"] for x in qk], [x["img_b"] for x in qk], [x["answer"] for x in qk], [x["p"] for x in qk])
res["kloop"]["fits_equal_logged_coef"] = None
res["G1_pass_strict"] = bool(res["infra"]["pass_strict"] and res["infra"]["candidates_bitwise"] and res["kloop"]["pass_strict"])
res["G1_pass_fallback"] = bool(res["infra"]["pass_fallback_1e-6"] and res["infra"]["candidates_bitwise"] and res["kloop"]["pass_fallback_1e-6"])
res["seconds"] = round(time.time() - t0, 1)
json.dump(res, open(f"/bhallukah/dd25007/phaseK/g1_s{s}_ep{ep}.json", "w"), indent=1); print(json.dumps(res))
