"""E2.2 part 2: for every M_FR cliff batch, how the scorer ranked what was left (CPU).  usage: e2_2b.py   ->  /bhallukah/dd25007/phaseE2/out/e2_2b.json
Needs <E2>/rerank/M_FR_s<seed>_ep<epoch>.npy (tools/partner_e2/rerank_cpu.py): the run's rerank matrix is not saved, so `minlink_rerank` of the pairs that were NOT asked is taken from a CPU
recomputation (checked against the run's own stored minlink of the asked pairs: reported below).  The scorer is the replayed model of the start of the batch (refit on the history rows
the run had at that moment: exact), the other six features come from the saved float16 state.
For the cliff batch:  (a) fidelity: how many of the 250 asked pairs are in the top-250 / top-300 of the recomputed order, and the recomputed vs logged P(same) of the asked pairs;
(b) the rank (1 = asked next) among the still-askable pool pairs of the pairs whose question would be answered 'same' (medoid-same), their count by rank band and their P(same);
(c) the asked pairs of the cliff batch: unit-level identity sharing, distinct units, feature means vs the previous batch and vs the medoid-same pairs of the same dataset."""
import sys, json, collections
sys.path.insert(0, "/storage/dd25007/AAS-ideas/tools/partner_e2")
import e2lib as L, e2_2 as E22
import numpy as np
from infra import merge_fuse as MF

FN = MF.FEATURES


def main():
    P = L.pool(); cliffs = json.load(open(f"{L.E2D}/out/e2_2.json")); out = []
    for c in cliffs:
        s, ep, j, partial = c["seed"], c["epoch"], c["batch"], c["partial"]; k = L.CYCLE[ep]
        q = L.questions("M_FR", s, ep); H = L.hist("M_FR", s, ep); prev_n = int((H.cyc < k).sum())
        lab = L.load_labels("M_FR", s, ep); bank = L.load_bank("M_FR", s, ep); rb = L.rebuild(P, lab, bank); g = rb["g"]
        D = np.load(f"{L.E2D}/rerank/M_FR_s{s}_ep{ep}.npy", mmap_mode="r")
        ml_all, cl_all, _ = L.resume_cache("M_FR", s, ep); ns = sum(x["answer"] for x in q)
        ml_b, cl_b = ml_all[:len(ml_all) - ns], cl_all[:len(cl_all) - (len(q) - ns)]
        idsets = [set(P["gt"][m].tolist()) for m in g["members"]]
        minl = MF.min_linkage(D, g["members"], rb["pairs"]); Xall = np.hstack([rb["X6"], minl[:, None]])
        pis = np.array([rb["key2i"][(min(x["unit_a"], x["unit_b"]), max(x["unit_a"], x["unit_b"]))] for x in q])
        dml = np.abs(minl[pis] - H.X[prev_n:][:, 6]); lo = j * MF.EVERY; hi = len(q) if partial else lo + MF.EVERY
        rec = dict(seed=s, epoch=ep, batch=j, rate=c["rate"], partial=partial, minlink_check=dict(n=len(dml), max=float(dml.max()), mean=float(dml.mean()), n_gt_1e_3=int((dml > 1e-3).sum())))
        # model of the start of the batch
        fits = json.load(open(L.statedir("M_FR", s, ep) + "/fits.json")); sp_list = L.sp_list_of(fits)
        m = MF.Fuse(sp_list, "full"); m.fit(H.X[:prev_n + lo], H.sp[:prev_n + lo], H.y[:prev_n + lo])
        sc = m.scores(Xall, rb["sp_pair"])
        # state at the start of the batch
        Q, med = E22.state(P, rb, q, ml_b, cl_b, lo)
        asked_keys = {(min(x["unit_a"], x["unit_b"]), max(x["unit_a"], x["unit_b"])) for x in q[:lo]}
        askable = []
        for i, (A, B) in enumerate(map(tuple, rb["pairs"].tolist())):
            if (A, B) in asked_keys: continue
            ca, cb = Q.cuf.find(A), Q.cuf.find(B)
            if ca == cb or cb in Q.cblocks[ca]: continue
            ra, rb_ = Q.iuf.find(int(med[A])), Q.iuf.find(int(med[B]))
            if ra == rb_ or rb_ in Q.blocks[ra]: continue
            askable.append(i)
        askable = np.array(askable); order = askable[np.argsort(-sc[askable], kind="stable")]
        rank = np.zeros(len(rb["pairs"]), np.int64); rank[order] = np.arange(1, len(order) + 1)
        gt = P["gt"]; A_, B_ = rb["pairs"][:, 0], rb["pairs"][:, 1]
        med_same = np.array([gt[med[A_[i]]] == gt[med[B_[i]]] for i in range(len(rb["pairs"]))])
        unit_share = np.array([bool(idsets[A_[i]] & idsets[B_[i]]) for i in range(len(rb["pairs"]))])
        asked_i = pis[lo:hi]; rk_asked = rank[asked_i]
        logp = np.array([x["p_same"] if x["p_same"] is not None else np.nan for x in q[lo:hi]])
        rec["fidelity"] = dict(n_askable_remaining=int(len(askable)), asked_in_top_n=int((rk_asked <= len(asked_i)).sum()), asked_in_top_n_plus_50=int((rk_asked <= len(asked_i) + 50).sum()), asked_rank_max=int(rk_asked.max()), asked_rank_median=float(np.median(rk_asked)),
                               asked_not_askable_by_replay=int((rk_asked == 0).sum()), p_recomputed_mean=float(sc[asked_i].mean()), p_logged_mean=float(np.nanmean(logp)), p_abs_diff_max=float(np.nanmax(np.abs(sc[asked_i] - logp))), p_abs_diff_mean=float(np.nanmean(np.abs(sc[asked_i] - logp))))
        ms = askable[med_same[askable]]; rk = np.sort(rank[ms])
        rec["medoid_same_remaining"] = dict(n=int(len(ms)), rank_min=int(rk[0]) if len(rk) else None, rank_p10=float(np.percentile(rk, 10)) if len(rk) else None, rank_median=float(np.median(rk)) if len(rk) else None, rank_p90=float(np.percentile(rk, 90)) if len(rk) else None,
                                            within={str(t): int((rk <= t).sum()) for t in (250, 500, 1000, 2500, 5000, 10000)}, p_same_median=float(np.median(sc[ms])) if len(ms) else None, p_same_max=float(sc[ms].max()) if len(ms) else None,
                                            share_of_remaining=float(len(ms) / len(askable)))
        # precision of the scorer's top of the order among the remaining pairs
        top = {}
        for t in (250, 1000, 5000):
            tt = order[:t]; top[str(t)] = dict(medoid_same=float(med_same[tt].mean()), unit_share=float(unit_share[tt].mean()), mean_p=float(sc[tt].mean()))
        rec["precision_of_top_remaining"] = top
        rec["remaining_p_ge_099"] = dict(n=int((sc[askable] >= 0.99).sum()), medoid_same_share=float(med_same[askable][sc[askable] >= 0.99].mean()) if (sc[askable] >= 0.99).any() else None)
        # the asked pairs of the cliff batch
        ua = np.array([x["unit_a"] for x in q[lo:hi]]); ub = np.array([x["unit_b"] for x in q[lo:hi]])
        rec["cliff_batch"] = dict(unit_share=float(unit_share[asked_i].mean()), medoid_same=float(med_same[asked_i].mean()), distinct_units=int(len(set(ua.tolist()) | set(ub.tolist()))), distinct_A=int(len(set(ua.tolist()))), distinct_B=int(len(set(ub.tolist()))),
                                  max_pairs_per_unit=int(max(collections.Counter(ua.tolist() + ub.tolist()).values())), size_min_median=float(np.median(rb["size"][np.minimum(ua, ub)])), features_mean=dict(zip(FN, Xall[asked_i].mean(0).round(4).tolist())))
        if j >= 1:
            pj = pis[(j - 1) * MF.EVERY: j * MF.EVERY]; rec["prev_batch_features_mean"] = dict(zip(FN, Xall[pj].mean(0).round(4).tolist()))
        dsn = collections.Counter(q[t]["dataset"] for t in range(lo, hi)).most_common(1)[0][0]; dmask = np.array([P["ds_names"][int(g["udom"][a])] == dsn for a in A_])
        sel = askable[med_same[askable] & dmask[askable]]
        rec["main_dataset"] = dsn; rec["medoid_same_remaining_in_main_dataset"] = dict(n=int(len(sel)), features_mean=dict(zip(FN, Xall[sel].mean(0).round(4).tolist())) if len(sel) else None, rank_median=float(np.median(rank[sel])) if len(sel) else None, p_median=float(np.median(sc[sel])) if len(sel) else None)
        rec["askable_remaining_in_main_dataset"] = int(dmask[askable].sum())
        out.append(rec)
        print(f"s{s} ep{ep} batch {j}: minlink check mean {rec['minlink_check']['mean']:.2e} max {rec['minlink_check']['max']:.3f}; fidelity top-n {rec['fidelity']['asked_in_top_n']}/{hi - lo}, p logged {rec['fidelity']['p_logged_mean']:.3f} recomputed {rec['fidelity']['p_recomputed_mean']:.3f}; "
              f"medoid-same remaining {rec['medoid_same_remaining']['n']} (rank min {rec['medoid_same_remaining']['rank_min']}, median {rec['medoid_same_remaining']['rank_median']:.0f}, within 1000: {rec['medoid_same_remaining']['within']['1000']}, within 5000: {rec['medoid_same_remaining']['within']['5000']}); "
              f"top-250 precision {top['250']['medoid_same']:.3f}; cliff batch unit_share {rec['cliff_batch']['unit_share']:.2f}", flush=True)
    json.dump(out, open(f"{L.E2D}/out/e2_2b.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
