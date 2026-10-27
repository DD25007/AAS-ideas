"""E2.1 bug check (CPU).  usage: e2_1.py <arm> <seed>   ->  /bhallukah/dd25007/phaseE2/out/e2_1_<arm>_s<seed>.json
For every merge cycle of the run:
 A  the logged answers equal the ground truth (gt[img_a] == gt[img_b]); the logged answers equal the accumulated history's y; the image pairs equal the medoids of the logged units
 B  the logged order equals the order of the ML/CL tails of the cycle (resume_epoch<E>.pth): the 'same' pairs, in order, are the tail of ml_pairs, the 'different' pairs the tail of cl_pairs;
    ml + cl total equals the cycle's consumed_total in the run record
 C  scorer replay from the history alone (exact features as stored): refit at every 250-answer boundary on the history rows the run had at that moment, score the stored rows
    of the questions of that batch; compare with the logged P(same) (max abs diff, number differing by more than 1e-6); the refit coefficients vs fits.json; the end-of-cycle fit
    vs the saved models.pkl; the 'scorer' field vs the replayed model's per-species kind; the P(same) of the questions of a batch is non-increasing (they are asked in score order)
 D  features recomputed from the SAVED STATE (labels_pre_merge, float16 memory bank, DINOv2 cache, species): 6 of the 7 features (not minlink_rerank: the rerank matrix is not saved)
    vs the stored history rows, and the P(same) from the replayed models on the recomputed features (minlink taken from the stored rows) vs the logged P(same)
 E  the first 1,250 answers of the run are a subsequence of the R_DINO order recomputed from the saved state (R_DINO phase only)"""
import sys, json, time, pickle
sys.path.insert(0, "/storage/dd25007/AAS-ideas/tools/partner_e2")
import e2lib as L
import numpy as np
from infra import merge_fuse as MF, merge_oracle as MO

arm, s = sys.argv[1], int(sys.argv[2]); T0 = time.time()
P = L.pool(); gt = P["gt"]
recs = {r["epoch"]: r for r in L.records(arm, s)}
out = dict(arm=arm, seed=s, cycles={})
for ep in L.EPOCHS:
    k = L.CYCLE[ep]; q = L.questions(arm, s, ep); n = len(q); H = L.hist(arm, s, ep)
    prev_n = int((H.cyc < k).sum()); assert (H.cyc[prev_n:] == k).all() and len(H) - prev_n == n, "history rows of the cycle != logged questions"
    Xc, spc, yc = H.X[prev_n:], H.sp[prev_n:], H.y[prev_n:]
    fits = json.load(open(L.statedir(arm, s, ep) + "/fits.json")); sp_list = L.sp_list_of(fits)
    ia = np.array([x["img_a"] for x in q]); ib = np.array([x["img_b"] for x in q]); ua = np.array([x["unit_a"] for x in q]); ub = np.array([x["unit_b"] for x in q])
    ans = np.array([x["answer"] for x in q]); logp = np.array([np.nan if x["p_same"] is None else x["p_same"] for x in q])
    R = dict(epoch=ep, n=n)
    # A
    R["A_answers_mismatch_gt"] = int((ans != (gt[ia] == gt[ib])).sum()); R["A_answers_mismatch_history_y"] = int((ans != yc.astype(bool)).sum())
    R["A_in_pool_all"] = bool(all(x["in_pool"] for x in q))
    # B
    ml, cl, lab_post = L.resume_cache(arm, s, ep); n_same = int(ans.sum())
    sm = [(int(a), int(b)) for a, b, y in zip(ia, ib, ans) if y]; df = [(int(a), int(b)) for a, b, y in zip(ia, ib, ans) if not y]
    R["B_ml_tail_equal"] = [tuple(x) for x in ml[len(ml) - n_same:].tolist()] == sm; R["B_cl_tail_equal"] = [tuple(x) for x in cl[len(cl) - (n - n_same):].tolist()] == df
    R["B_ml_plus_cl"] = int(len(ml) + len(cl)); R["B_record_consumed_total"] = int(recs[ep]["consumed_total"]); R["B_total_equal"] = R["B_ml_plus_cl"] == R["B_record_consumed_total"]
    R["B_record_asked_equal"] = recs[ep]["merge"]["asked"] == n and recs[ep]["merge"]["same"] == n_same
    # C: replay
    t0 = time.time(); nq = n
    bounds = [b for b in [0] + list(range(MF.EVERY, nq, MF.EVERY)) if prev_n + b >= MF.FIRST_N]
    first_fuse = next((i for i, x in enumerate(q) if x["scorer"] != "R_DINO"), None)
    R["C_first_fuse_question_logged"] = first_fuse; R["C_first_boundary_replayed"] = bounds[0] if bounds else None
    R["C_phase_boundary_equal"] = (first_fuse == (bounds[0] if bounds else None)) or (first_fuse is None and not bounds)
    pm = np.full(nq, np.nan); kinds = [None] * nq; coef_diff = []; nfit = 0
    models = {}
    for j, b in enumerate(bounds):
        m = MF.Fuse(sp_list, "full"); info = m.fit(H.X[:prev_n + b], H.sp[:prev_n + b], H.y[:prev_n + b]); models[b] = m
        # fits.json lists the refits of the cycle in order (the first one only if a refit happened at the cycle start / boundary), then the end-of-cycle fit
        fj = fits[j]
        assert fj["n_answers"] == info["n_answers"], (arm, s, ep, j, fj["n_answers"], info["n_answers"])
        for sp_, d in info["species"].items():
            e = fj["species"][sp_]
            assert d["scorer"] == e["scorer"] and d["n_same"] == e["n_same"] and d["n_diff"] == e["n_diff"], (sp_, d, e)
            if "coef" in d: coef_diff.append(max(abs(d["coef"][f] - e["coef"][f]) for f in d["coef"]))
        coef_diff.append(max(abs(info["pooled_coef"][f] - fj["pooled_coef"][f]) for f in info["pooled_coef"])); nfit += 1
        hi = bounds[j + 1] if j + 1 < len(bounds) else nq
        idx = np.arange(b, hi)
        if len(idx):
            pm[idx] = m.scores(Xc[idx], spc[idx])
            kinds[b:hi] = [m.kind.get(sp_, "pooled") for sp_ in spc[idx]]
    R["C_n_refits_replayed"] = nfit; R["C_max_coef_diff_vs_fits_json"] = max(coef_diff) if coef_diff else None
    msk = ~np.isnan(logp); R["C_n_logged_p"] = int(msk.sum()); R["C_n_replayed_p"] = int((~np.isnan(pm)).sum()); R["C_nan_pattern_equal"] = bool((np.isnan(pm) == np.isnan(logp)).all())
    d = np.abs(pm[msk] - logp[msk]) if msk.any() else np.zeros(0)
    R["C_p_max_abs_diff"] = float(d.max()) if len(d) else None; R["C_p_n_diff_gt_1e-6"] = int((d > 1e-6).sum())
    R["C_scorer_field_mismatch"] = int(sum(1 for i in range(nq) if q[i]["scorer"] != ("R_DINO" if kinds[i] is None else kinds[i])))
    viol = 0
    for b in range(0, nq, MF.EVERY):
        w = logp[b:b + MF.EVERY]; w = w[~np.isnan(w)]; viol += int((np.diff(w) > 1e-12).sum())
    R["C_p_order_violations_within_batch"] = viol
    # end-of-cycle fit vs the saved models.pkl
    mfin = MF.Fuse(sp_list, "full"); mfin.fit(H.X, H.sp, H.y)
    sv = pickle.load(open(L.statedir(arm, s, ep) + "/models.pkl", "rb"))
    dd = [float(np.abs(sv["pooled"][1].coef_ - mfin.pooled[1].coef_).max()), float(np.abs(sv["pooled"][1].intercept_ - mfin.pooled[1].intercept_).max())]
    for sp_, (sc_s, mod, ch) in sv["models"].items():
        assert sp_ in mfin.models and mfin.models[sp_][2] == ch
        dd.append(float(np.abs(mod.coef_ - mfin.models[sp_][1].coef_).max())); dd.append(float(np.abs(sc_s.mean_ - mfin.models[sp_][0].mean_).max()))
    assert set(sv["models"]) == set(mfin.models)
    R["C_final_fit_vs_models_pkl_max_abs_diff"] = max(dd); R["C_final_fit_species_models"] = sorted(sv["models"])
    # D: from the saved state
    labels = L.load_labels(arm, s, ep); bank = L.load_bank(arm, s, ep); rb = L.rebuild(P, labels, bank)
    g = rb["g"]
    R["D_units"] = int(g["U"]); R["D_units_logged"] = int(recs[ep]["merge"]["units_before"]); R["D_candidate_pairs"] = int(len(rb["pairs"])); R["D_candidate_pairs_logged"] = int(recs[ep]["merge"]["candidate_pairs"])
    pis = [rb["key2i"].get((min(a, b), max(a, b))) for a, b in zip(ua.tolist(), ub.tolist())]
    R["D_asked_not_in_recomputed_pool"] = int(sum(1 for x in pis if x is None))
    ok = np.array([x is not None for x in pis]); pi = np.array([x if x is not None else 0 for x in pis])
    R["D_medoid_mismatch"] = int((g["medoid"][ua] != ia).sum() + (g["medoid"][ub] != ib).sum())
    R["D_dataset_mismatch"] = int(sum(1 for i in range(nq) if P["ds_names"][int(g["udom"][ua[i]])] != q[i]["dataset"]))
    R["D_species_mismatch"] = int(sum(1 for i in range(nq) if rb["usp"][ua[i]] != q[i]["species"]))
    Xr6 = rb["X6"][pi]; df6 = np.abs(Xr6 - Xc[:, :6])[ok]
    R["D_feature_max_abs_diff"] = {f: float(df6[:, j].max()) for j, f in enumerate(MF.FEATURES[:6])}
    R["D_feature_n_rows_diff_gt_1e-6"] = {f: int((df6[:, j] > 1e-6).sum()) for j, f in enumerate(MF.FEATURES[:6])}
    R["D_rows_any_feature_diff_gt_1e-6"] = int((df6 > 1e-6).any(1).sum()); R["D_rows_rank_features_differ"] = int((df6[:, 2:4] > 1e-9).any(1).sum())
    Xr = np.hstack([Xr6, Xc[:, 6:7]]); pr = np.full(nq, np.nan)
    for j, b in enumerate(bounds):
        hi = bounds[j + 1] if j + 1 < len(bounds) else nq
        if hi > b: pr[b:hi] = models[b].scores(Xr[b:hi], spc[b:hi])
    dr = np.abs(pr[msk] - logp[msk]) if msk.any() else np.zeros(0)
    R["D_p_max_abs_diff"] = float(dr.max()) if len(dr) else None; R["D_p_mean_abs_diff"] = float(dr.mean()) if len(dr) else None; R["D_p_n_diff_gt_1e-6"] = int((dr > 1e-6).sum()); R["D_p_n_diff_gt_1e-3"] = int((dr > 1e-3).sum())
    # E: R_DINO phase is a subsequence of the recomputed R_DINO order
    n_rd = first_fuse if first_fuse is not None else nq
    if n_rd:
        iu0, iu1, o, n_first, n_cand, _ = MO.order_pairs(g, 20, "dino20", dino=P["dino"])
        pos = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(iu0[o].tolist(), iu1[o].tolist()))}
        ps = [pos.get((min(a, b), max(a, b))) for a, b in zip(ua[:n_rd].tolist(), ub[:n_rd].tolist())]
        R["E_rdino_phase_questions"] = n_rd; R["E_missing_in_order"] = int(sum(1 for x in ps if x is None)); R["E_subsequence_violations"] = int(sum(1 for x, y in zip(ps, ps[1:]) if x is not None and y is not None and y <= x))
    R["seconds"] = round(time.time() - t0, 1); out["cycles"][ep] = R
    print(f"[{time.time() - T0:6.0f}s] {arm} s{s} ep{ep}: n {n}, A gt {R['A_answers_mismatch_gt']}, B tails {R['B_ml_tail_equal']}/{R['B_cl_tail_equal']}, C p diff {R['C_p_max_abs_diff']} (>1e-6: {R['C_p_n_diff_gt_1e-6']}), D p diff {R['D_p_max_abs_diff']}", flush=True)
json.dump(out, open(f"{L.E2D}/out/e2_1_{arm}_s{s}.json", "w"), indent=1)
