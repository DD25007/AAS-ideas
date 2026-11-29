"""Gate G-on (Phase CR-E prereg): the epoch-20 segment replayed from the M_FU run's resume_epoch10.pth with --merge-order macro_norm asks the 1,250 questions of CR's offline cr2 list for s0 ep20
exactly: same unit pairs in the same order (and the same medoid image pairs and answers), P within 1e-12.  The offline list is regenerated here with tools/partner_cr/sim.py (arm 'cr2') on the K-R dump
of the same state and also compared with the list stored in phaseCR/cr23_s<S>_ep<E>.json.  Also checked: the state the merge step received (labels, float16 bank, post-NP3 labels in the new dump) equals the original M_FU run's / the K-R dump's.
usage: g_on_check.py <seed> <epoch>   -> /bhallukah/dd25007/phaseCRE/gates/g_on_s<seed>_ep<epoch>/g_on.json"""
import os, sys, json
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
CRE = "/storage/dd25007/AAS-ideas-cre"
sys.path.insert(0, CRE)
import infra.merge_fuse, infra.merge_oracle
sys.path.insert(0, "/storage/dd25007/AAS-ideas-cr/tools/partner_cr")
import crlib as C, sim
from crlib import KL, np
s, ep = int(sys.argv[1]), int(sys.argv[2])
R = f"/bhallukah/dd25007/phaseCRE/gates/g_on_s{s}_ep{ep}"; OS = f"/bhallukah/dd25007/phaseE1/state/M_FU_s{s}/epoch{ep}"
ql = [json.loads(l) for l in open(f"{R}/logs/merge_fuse/questions_epoch{ep}.jsonl")]
S = KL.KState(s, ep, with_rerank=False); r = sim.run(S, "cr2"); sq = r["qlog"]
res = dict(seed=s, epoch=ep, n_inrun=len(ql), n_sim=len(sq))
res["pairs_identical"] = bool(len(ql) == len(sq) and all((q["unit_a"], q["unit_b"], q["img_a"], q["img_b"]) == (x["unit_a"], x["unit_b"], x["img_a"], x["img_b"]) for q, x in zip(ql, sq)))
res["answers_identical"] = bool(len(ql) == len(sq) and all(q["answer"] == x["answer"] for q, x in zip(ql, sq)))
pi = np.array([np.nan if q["p_same"] is None else q["p_same"] for q in ql], float); ps = np.array([x["p"] for x in sq], float); m = min(len(pi), len(ps))
res["p_nan_mismatch"] = int((np.isnan(pi[:m]) != np.isnan(ps[:m])).sum()); dp = np.abs(pi[:m] - ps[:m]); res["p_max_abs_diff"] = float(np.nanmax(dp)); res["p_n_over_1e12"] = int((dp > 1e-12).sum())
st = json.load(open(f"/bhallukah/dd25007/phaseCR/cr23_s{s}_ep{ep}.json"))["arms"]["cr2"]["questions"]
res["equals_stored_cr23_list"] = bool(len(st) == len(ql) and all([q["unit_a"], q["unit_b"], int(q["answer"])] == st[i] for i, q in enumerate(ql)))
res["all_questions_flagged_macro_norm"] = bool(all(q.get("merge_order") == "macro_norm" for q in ql))
res["n_differs_from_logged_M_FU_at_position"] = None
q0 = [json.loads(l) for l in open(f"/bhallukah/dd25007/phaseE1/runs/M_FU/s{s}/logs/merge_fuse/questions_epoch{ep}.jsonl")]
res["n_differs_from_logged_M_FU_at_position"] = int(sum(1 for a, b in zip(q0, ql) if (a["unit_a"], a["unit_b"]) != (b["unit_a"], b["unit_b"])))
res["labels_pre_merge_identical_to_M_FU"] = bool(np.array_equal(np.load(f"{OS}/labels_pre_merge.npy"), np.load(f"{R}/state/epoch{ep}/labels_pre_merge.npy")))
res["bank_f16_identical_to_M_FU"] = bool(np.array_equal(np.load(f"{OS}/memory_bank_f16.npy"), np.load(f"{R}/state/epoch{ep}/memory_bank_f16.npy")))
z = np.load(f"{R}/dump/merge_state_s{s}_epoch{ep}.npz")
res["dump_post_np3_before_equals_KR_dump"] = bool(np.array_equal(z["post_np3_before"], S.labels)); res["dump_bank_f32_equals_KR_dump"] = bool(np.array_equal(z["bank_f32"], S.bank))
res["dump_cand_pairs_X_equal_KR_dump"] = bool(np.array_equal(z["cand_pairs"], S.pairs) and z["cand_X"].tobytes() == S.X.tobytes())
res["G_on_pass"] = bool(res["pairs_identical"] and res["answers_identical"] and res["p_nan_mismatch"] == 0 and res["p_max_abs_diff"] <= 1e-12 and res["equals_stored_cr23_list"] and res["all_questions_flagged_macro_norm"]
                        and res["labels_pre_merge_identical_to_M_FU"] and res["bank_f16_identical_to_M_FU"] and res["dump_post_np3_before_equals_KR_dump"] and res["dump_bank_f32_equals_KR_dump"] and res["dump_cand_pairs_X_equal_KR_dump"])
json.dump(res, open(f"{R}/g_on.json", "w"), indent=1); print(json.dumps(res, indent=1))
