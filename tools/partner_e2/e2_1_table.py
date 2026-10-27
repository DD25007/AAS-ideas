"""E2.1 summary over the 32 cycles: prints the verdict lines and the aggregate numbers (reads <E2>/out/e2_1_*.json)"""
import sys, json, glob
sys.path.insert(0, "/storage/dd25007/AAS-ideas/tools/partner_e2")
import numpy as np, e2lib as L
rows = []
for arm in L.ARMS:
    for s in L.SEEDS:
        d = json.load(open(f"{L.E2D}/out/e2_1_{arm}_s{s}.json"))
        for ep, R in d["cycles"].items(): rows.append((arm, s, int(ep), R))
print(len(rows), "cycles")
def allof(f): return all(f(R) for _, _, _, R in rows)
tot = lambda key: sum(R[key] for *_, R in rows)
print("A answers != GT:", tot("A_answers_mismatch_gt"), "; != history y:", tot("A_answers_mismatch_history_y"), "; all in pool:", allof(lambda R: R["A_in_pool_all"]), "; questions:", tot("n"))
print("B ml tail equal:", allof(lambda R: R["B_ml_tail_equal"]), "cl tail equal:", allof(lambda R: R["B_cl_tail_equal"]), "ml+cl == record consumed:", allof(lambda R: R["B_total_equal"]), "record asked/same equal:", allof(lambda R: R["B_record_asked_equal"]))
print("C phase boundary equal:", allof(lambda R: R["C_phase_boundary_equal"]), "; nan pattern equal:", allof(lambda R: R["C_nan_pattern_equal"]), "; refits replayed:", tot("C_n_refits_replayed"), "; max coef diff vs fits.json:", max(R["C_max_coef_diff_vs_fits_json"] or 0 for *_, R in rows))
print("C logged P(same) values:", tot("C_n_logged_p"), "replayed:", tot("C_n_replayed_p"), "; max abs diff:", max(R["C_p_max_abs_diff"] or 0 for *_, R in rows), "; n > 1e-6:", tot("C_p_n_diff_gt_1e-6"), "; scorer-field mismatches:", tot("C_scorer_field_mismatch"), "; order violations within batch:", tot("C_p_order_violations_within_batch"))
print("C final fit vs models.pkl max abs diff:", max(R["C_final_fit_vs_models_pkl_max_abs_diff"] for *_, R in rows))
print("D units equal logged:", allof(lambda R: R["D_units"] == R["D_units_logged"]), "candidate pairs equal logged:", allof(lambda R: R["D_candidate_pairs"] == R["D_candidate_pairs_logged"]), [(a, s, e, R["D_units"], R["D_units_logged"], R["D_candidate_pairs"], R["D_candidate_pairs_logged"]) for a, s, e, R in rows if R["D_units"] != R["D_units_logged"] or R["D_candidate_pairs"] != R["D_candidate_pairs_logged"]][:12])
print("D asked not in recomputed pool:", tot("D_asked_not_in_recomputed_pool"), "; medoid mismatch:", tot("D_medoid_mismatch"), "; dataset mismatch:", tot("D_dataset_mismatch"), "; species mismatch:", tot("D_species_mismatch"))
for f in ["cos_mem", "cos_dino", "log_rank_mem", "log_rank_dino", "log_size_min", "log_size_max"]:
    print(f"D feature {f}: max abs diff {max(R['D_feature_max_abs_diff'][f] for *_, R in rows):.3g}; rows > 1e-6: {sum(R['D_feature_n_rows_diff_gt_1e-6'][f] for *_, R in rows)}")
print("D rows with any of the 6 features differing > 1e-6:", tot("D_rows_any_feature_diff_gt_1e-6"), "; rank features differ:", tot("D_rows_rank_features_differ"))
print("D P(same) from recomputed features: max abs diff", max(R["D_p_max_abs_diff"] or 0 for *_, R in rows), "; mean of per-cycle mean", np.mean([R["D_p_mean_abs_diff"] for *_, R in rows if R["D_p_mean_abs_diff"] is not None]), "; n > 1e-6:", tot("D_p_n_diff_gt_1e-6"), "; n > 1e-3:", tot("D_p_n_diff_gt_1e-3"))
print("E R_DINO phase questions:", sum(R.get("E_rdino_phase_questions", 0) for *_, R in rows), "missing in order:", sum(R.get("E_missing_in_order", 0) for *_, R in rows), "subsequence violations:", sum(R.get("E_subsequence_violations", 0) for *_, R in rows))
print("per-cycle D p max diff:"); 
for a, s, e, R in rows: print(f"  {a} s{s} ep{e}: n {R['n']}  C maxdiff {R['C_p_max_abs_diff']}  D maxdiff {R['D_p_max_abs_diff']}  D rank-feature rows differ {R['D_rows_rank_features_differ']}  D any>1e-6 {R['D_rows_any_feature_diff_gt_1e-6']}")
