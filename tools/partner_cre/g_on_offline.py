"""G-on, offline half (CPU): the in-run code path (infra/merge_fuse.ask_fuse with merge_order='macro_norm', this worktree) fed one saved K-R merge state must ask exactly the questions of the
offline CR2 simulation (tools/partner_cr/sim.py arm 'cr2'), and with merge_order='p' exactly the logged M_FU questions (the code path of G-off).
usage: g_on_offline.py <seed> <epoch>  ->  /bhallukah/dd25007/phaseCRE/g_on_offline_s<seed>_ep<epoch>.json
pass = same unit pairs, same order, same image pairs and answers at all 1,250 positions, |P_inrun - P_sim| <= 1e-12; and the stored cr23 question list [unit_a, unit_b, answer] equal as well."""
import os, sys, json, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
CRE = "/storage/dd25007/AAS-ideas-cre"
sys.path.insert(0, CRE)
import infra.merge_fuse, infra.merge_oracle                       # this worktree's infra before anything else
assert infra.merge_fuse.__file__.startswith(CRE), infra.merge_fuse.__file__
sys.path.insert(0, "/storage/dd25007/AAS-ideas-cr/tools/partner_cr")
import crlib as C, sim
from crlib import KL, MF, np
assert MF.__file__.startswith(CRE), MF.__file__
OUT = "/bhallukah/dd25007/phaseCRE"; os.makedirs(OUT, exist_ok=True)
s, ep = int(sys.argv[1]), int(sys.argv[2]); t0 = time.time()
S = KL.KState(s, ep); P = S.P; res = dict(seed=s, epoch=ep, cycle=S.cycle)


def inrun(order):
    d = {}
    out = MF.ask_fuse(S.labels, S.bank, S.ml_b, S.cl_b, P["gt"], P["ds"], P["ds_names"], P["species_img"], S.rerank, P["dino"], S.hist, 1250, selection="full", route=None, k_nn=20,
                      cycle=S.cycle, dump=d, merge_order=order)
    return out, d


def cmp(ql, ref_ua, ref_ub, ref_ia, ref_ib, ref_ans, ref_p):
    n = len(ref_ua); r = dict(n_inrun=len(ql), n_ref=n)
    r["pairs_identical"] = bool(len(ql) == n and all(q["unit_a"] == int(ref_ua[i]) and q["unit_b"] == int(ref_ub[i]) and q["img_a"] == int(ref_ia[i]) and q["img_b"] == int(ref_ib[i]) for i, q in enumerate(ql)))
    r["answers_identical"] = bool(len(ql) == n and all(q["answer"] == bool(ref_ans[i]) for i, q in enumerate(ql)))
    pi = np.array([np.nan if q["p_same"] is None else q["p_same"] for q in ql], float); m = min(n, len(pi)); dp = np.abs(pi[:m] - np.asarray(ref_p[:m], float))
    r["p_nan_mismatch"] = int((np.isnan(pi[:m]) != np.isnan(np.asarray(ref_p[:m], float))).sum()); r["p_max_abs_diff"] = float(np.nanmax(dp)) if m else None; r["p_n_over_1e12"] = int((dp > 1e-12).sum())
    r["pass"] = bool(r["pairs_identical"] and r["answers_identical"] and r["p_nan_mismatch"] == 0 and r["p_max_abs_diff"] <= 1e-12)
    return r


# flag off against the logged M_FU questions of the dump
out_p, _ = inrun("p"); q = S.q
res["flag_off_vs_logged"] = cmp(out_p["qlog"], q["q_unit_a"], q["q_unit_b"], q["q_img_a"], q["q_img_b"], q["q_answer"], q["q_p"])
res["flag_off_no_extra_fields"] = bool(all(set(x) == set(out_p["qlog"][0]) and "eff" not in x and "merge_order" not in x for x in out_p["qlog"]))
# flag on against the CR2 simulation
out_m, _ = inrun("macro_norm"); r = sim.run(S, "cr2"); sq = r["qlog"]
res["flag_on_vs_sim_cr2"] = cmp(out_m["qlog"], [x["unit_a"] for x in sq], [x["unit_b"] for x in sq], [x["img_a"] for x in sq], [x["img_b"] for x in sq], [x["answer"] for x in sq], [x["p"] for x in sq])
cj = f"/bhallukah/dd25007/phaseCR/cr23_s{s}_ep{ep}.json"
if os.path.exists(cj):
    st = json.load(open(cj))["arms"]["cr2"]["questions"]
    res["flag_on_vs_stored_cr23_list"] = bool(len(st) == len(out_m["qlog"]) and all([x["unit_a"], x["unit_b"], int(x["answer"])] == st[i] for i, x in enumerate(out_m["qlog"])))
res["flag_on_differs_from_flag_off_at"] = int(sum(1 for a, b in zip(out_p["qlog"], out_m["qlog"]) if (a["unit_a"], a["unit_b"]) != (b["unit_a"], b["unit_b"])))
res["flag_on_scorer_all_fuse"] = sorted(set(x["scorer"] for x in out_m["qlog"]))
res["stats_flag_on"] = {k: out_m["stats"][k] for k in ("merge_order", "macro_norm_dead_pairs", "asked", "same", "asked_outside_pool")}
res["stop"] = out_m["stop"]
res["pass"] = bool(res["flag_off_vs_logged"]["pass"] and res["flag_off_no_extra_fields"] and res["flag_on_vs_sim_cr2"]["pass"] and res.get("flag_on_vs_stored_cr23_list", True))
res["seconds"] = round(time.time() - t0, 1)
json.dump(res, open(f"{OUT}/g_on_offline_s{s}_ep{ep}.json", "w"), indent=1); print(json.dumps(res))
