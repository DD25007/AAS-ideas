"""Gate G-on (Phase V1): the epoch-20 segment of M_FU with --merge-lf asks the same 1,250 questions as the independent offline replay of the LF feature on the K-R s0 ep20 dump
(tools/partner_v/g_on_offline.py with the real cache; its replay list is read from <cache>/replay_qlog_s0_ep20.json): same unit pairs / medoid images in the same order, same answers, P within 1e-12.
Also: the state the merge step received equals M_FU's (labels, float16 bank), nothing was matched in the run (all pairs came from the cache), the 8-column candidate matrix equals the dump's 7 columns + the LF column.
usage (V2a post-hoc gate): g_on_check_v2.py <seed> <epoch> <run_dir> <replay_cache_dir>  -> <run_dir>/posthoc_g_on.json.  Unlike V1, matches computed in the run are allowed (the run matches lazily)."""
import sys, json
import numpy as np
s, ep = int(sys.argv[1]), int(sys.argv[2]); PV = "/bhallukah/dd25007/phaseV"
R = sys.argv[3]; OS = f"/bhallukah/dd25007/phaseE1/state/M_FU_s{s}/epoch{ep}"
ql = [json.loads(l) for l in open(f"{R}/logs/merge_fuse/questions_epoch{ep}.jsonl")]; rp = json.load(open(sys.argv[4] + f"/replay_qlog_s{s}_ep{ep}.json"))
res = dict(seed=s, epoch=ep, n_inrun=len(ql), n_replay=len(rp))
res["pairs_identical"] = bool(len(ql) == len(rp) and all((q["unit_a"], q["unit_b"], q["img_a"], q["img_b"]) == (x["unit_a"], x["unit_b"], x["img_a"], x["img_b"]) for q, x in zip(ql, rp)))
res["answers_identical"] = bool(len(ql) == len(rp) and all(q["answer"] == x["answer"] for q, x in zip(ql, rp)))
pi = np.array([np.nan if q["p_same"] is None else q["p_same"] for q in ql], float); ps = np.array([x["p"] for x in rp], float); m = min(len(pi), len(ps)); dp = np.abs(pi[:m] - ps[:m])
res["p_nan_mismatch"] = int((np.isnan(pi[:m]) != np.isnan(ps[:m])).sum()); res["p_max_abs_diff"] = float(np.nanmax(dp)); res["p_n_over_1e12"] = int((dp > 1e-12).sum())
q0 = [json.loads(l) for l in open(f"/bhallukah/dd25007/phaseE1/runs/M_FU/s{s}/logs/merge_fuse/questions_epoch{ep}.jsonl")]
res["n_differs_from_logged_M_FU_at_position"] = int(sum(1 for a, b in zip(q0, ql) if (a["unit_a"], a["unit_b"]) != (b["unit_a"], b["unit_b"])))
res["labels_pre_merge_identical_to_M_FU"] = bool(np.array_equal(np.load(f"{OS}/labels_pre_merge.npy"), np.load(f"{R}/state/epoch{ep}/labels_pre_merge.npy")))
res["bank_f16_identical_to_M_FU"] = bool(np.array_equal(np.load(f"{OS}/memory_bank_f16.npy"), np.load(f"{R}/state/epoch{ep}/memory_bank_f16.npy")))
z = np.load(f"{R}/dump/merge_state_s{s}_epoch{ep}.npz"); K = np.load(f"/bhallukah/dd25007/phaseK/dump/replay/s{s}_ep{ep}/dump/merge_state_s{s}_epoch{ep}.npz")
res["dump_cand_pairs_equal_KR"] = bool(np.array_equal(z["cand_pairs"], K["cand_pairs"])); res["dump_cand_X_first7_equal_KR"] = bool(z["cand_X"][:, :7].tobytes() == K["cand_X"].tobytes()); res["cand_X_shape"] = list(z["cand_X"].shape)
res["cand_X_lf_column_nan"] = int(np.isnan(z["cand_X"][:, 7]).sum()); res["dump_hist_X_shape"] = list(z["hist_X"].shape); res["dump_post_np3_before_equals_KR"] = bool(np.array_equal(z["post_np3_before"], K["post_np3_before"]))
st = json.loads(bytes(z["json_stats"]).decode()); res["lf_stats"] = st.get("lf")
res["all_pairs_from_cache"] = bool(st.get("lf") and st["lf"]["computed_in_run"] == 0)
res["G_on_pass"] = bool(res["pairs_identical"] and res["answers_identical"] and res["p_nan_mismatch"] == 0 and res["p_max_abs_diff"] <= 1e-12 and res["labels_pre_merge_identical_to_M_FU"] and res["bank_f16_identical_to_M_FU"]
                        and res["dump_cand_pairs_equal_KR"] and res["dump_cand_X_first7_equal_KR"] and res["cand_X_lf_column_nan"] == 0)
json.dump(res, open(f"{R}/posthoc_g_on.json", "w"), indent=1); print(json.dumps(res, indent=1))
