"""Gate G0 (prereg): on one state the K harness's control arm reproduces the dumped candidate list (bitwise) and the 1,250 logged questions.  This is K-R's G1 (tools/partner_k/g1.py)
re-run with this worktree's `infra` and the output under phaseCR.   usage: g0.py <seed> <epoch> -> /bhallukah/dd25007/phaseCR/g0_s<seed>_ep<epoch>.json"""
import sys
sys.path.insert(0, "/storage/dd25007/AAS-ideas-cr/tools/partner_cr")
import crlib as C
from crlib import KL, MF, np, json, time
s, ep = int(sys.argv[1]), int(sys.argv[2]); t0 = time.time(); c0 = C.cpu_seconds()
S = KL.KState(s, ep); P = S.P; q = S.q; res = dict(seed=s, epoch=ep, cycle=S.cycle, n_logged=len(q["q_unit_a"]))

def cmp(unit_a, unit_b, img_a, img_b, ans, p):
    n = len(q["q_unit_a"]); r = dict(n=len(unit_a))
    r["pairs_identical"] = bool(len(unit_a) == n and (np.array(unit_a) == q["q_unit_a"]).all() and (np.array(unit_b) == q["q_unit_b"]).all() and (np.array(img_a) == q["q_img_a"]).all() and (np.array(img_b) == q["q_img_b"]).all())
    r["answers_identical"] = bool(len(ans) == n and (np.array(ans, bool) == q["q_answer"]).all())
    m = min(n, len(p)); dp = np.abs(np.array(p[:m], float) - q["q_p"][:m]); r["p_max_abs_diff"] = float(np.nanmax(dp)) if m else None; r["p_n_over_1e12"] = int((dp > 1e-12).sum())
    r["pass_strict"] = bool(r["pairs_identical"] and r["answers_identical"] and r["p_max_abs_diff"] <= 1e-12)
    return r

d = {}
out = MF.ask_fuse(S.labels, S.bank, S.ml_b, S.cl_b, P["gt"], P["ds"], P["ds_names"], P["species_img"], S.rerank, P["dino"], S.hist, 1250, selection="full", route=None, k_nn=20, cycle=S.cycle, dump=d)
ql = out["qlog"]
res["infra"] = cmp([x["unit_a"] for x in ql], [x["unit_b"] for x in ql], [x["img_a"] for x in ql], [x["img_b"] for x in ql], [x["answer"] for x in ql], [np.nan if x["p_same"] is None else x["p_same"] for x in ql])
res["candidates_bitwise"] = bool(d["cand_pairs"].shape == S.pairs.shape and (d["cand_pairs"] == S.pairs).all() and d["cand_X"].tobytes() == S.X.tobytes())
res["n_candidates"] = int(len(S.pairs))
r = S.run_arm("control"); qk = r["qlog"]
res["kloop"] = cmp([x["unit_a"] for x in qk], [x["unit_b"] for x in qk], [x["img_a"] for x in qk], [x["img_b"] for x in qk], [x["answer"] for x in qk], [x["p"] for x in qk])
res["G0_pass"] = bool(res["infra"]["pass_strict"] and res["candidates_bitwise"] and res["kloop"]["pass_strict"])
res["seconds"] = round(time.time() - t0, 1); res["cpu_seconds"] = round(C.cpu_seconds() - c0, 1)
json.dump(res, open(f"{C.OUT}/g0_s{s}_ep{ep}.json", "w"), indent=1); print(json.dumps(res))
