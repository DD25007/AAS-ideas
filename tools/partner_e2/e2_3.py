"""E2.3 what M_FU's late questions were (CPU).  usage: e2_3.py  ->  /bhallukah/dd25007/phaseE2/out/e2_3.json
For each M_FU seed and cycle: same-rate in batches of 250 (the batching of M_FR), s_k = share of 'same' among ConSam's own answers of the cycle (computed from the run records exactly as
the routing does: ConSam's ML / (ML + CL) added in the cycle, merge answers excluded), j* = first batch with same-rate < s_k.  M_FR's rule asks batch j* (its rate is only seen afterwards) and
stops; 'late' = the questions after batch j* (index >= 250 (j*+1)).  The routing budget B_k is not applied here (M_FU's own cap logic differs); only the yield rule is.
For the late questions: number, share of 'different', per-dataset counts, and for the 'different' ones the candidate rank (rank of the partner among the unit's same-dataset neighbours by
memory-bank centroid and by DINOv2 centroid; stored feature rows) and the memory-bank / DINOv2 cosine, against the 'same' answers of the same cycle.
CL constraints added = the late 'different' answers.  Whether NP3 used them cannot be measured: the pre-NP3 labels of the next cycle are not saved (only post-NP3 labels, in which a CL pair is
never inside one cluster); the count of CL pairs inside one cluster of the next cycle's saved labels is reported to show this."""
import sys, json, collections
sys.path.insert(0, "/storage/dd25007/AAS-ideas/tools/partner_e2")
import e2lib as L
import numpy as np
from infra import merge_fuse as MF

P = L.pool(); out = {}
tot = collections.Counter(); late_ds = collections.defaultdict(lambda: collections.Counter())
cand = dict(late_diff=[], early_diff=[], same=[])
for s in L.SEEDS:
    recs = {r["epoch"]: r for r in L.records("M_FU", s)}; out[s] = {}
    prev_ml, prev_cl = recs[0]["ml_total"], recs[0]["cl_total"]
    for ep in L.EPOCHS:
        k = L.CYCLE[ep]; q = L.questions("M_FU", s, ep); H = L.hist("M_FU", s, ep); prev_n = int((H.cyc < k).sum()); Xc = H.X[prev_n:]
        r = recs[ep]; ns = r["merge"]["same"]; nd = r["merge"]["different"]
        d_ml = (r["ml_total"] - ns) - prev_ml; d_cl = (r["cl_total"] - nd) - prev_cl; s_k = d_ml / (d_ml + d_cl) if d_ml + d_cl else 0.0
        prev_ml, prev_cl = r["ml_total"], r["cl_total"]
        ans = np.array([x["answer"] for x in q]); rates = [float(ans[i:i + MF.EVERY].mean()) for i in range(0, len(q), MF.EVERY)]
        jstar = next((j for j, x in enumerate(rates) if x < s_k), None); lo = (jstar + 1) * MF.EVERY if jstar is not None else len(q)
        late = np.arange(lo, len(q)); ld = late[~ans[late]] if len(late) else late
        rec = dict(epoch=ep, s_k=s_k, consam_ml=d_ml, consam_cl=d_cl, batch_rates=[round(x, 3) for x in rates], jstar=jstar, n_late=int(len(late)), late_diff=int(len(ld)), late_same=int(len(late) - len(ld)),
                   late_diff_share=(float(len(ld) / len(late)) if len(late) else None), late_by_dataset={}, cl_added=int(len(ld)))
        for i in late:
            rec["late_by_dataset"].setdefault(q[i]["dataset"], [0, 0])[0 if q[i]["answer"] else 1] += 1; late_ds[q[i]["dataset"]]["same" if q[i]["answer"] else "diff"] += 1
        if len(late) and len(ld): rec["late_diff_species"] = dict(collections.Counter(q[i]["species"] for i in ld))
        def stats(idx):
            if len(idx) == 0: return None
            x = Xc[idx]; return dict(n=int(len(idx)), rank_mem_median=float(np.median(np.exp(x[:, 2]))), rank_dino_median=float(np.median(np.exp(x[:, 3]))), cos_mem_median=float(np.median(x[:, 0])), cos_dino_median=float(np.median(x[:, 1])),
                                     share_rank_mem_le_3=float((np.exp(x[:, 2]) <= 3.01).mean()), share_rank_mem_le_20=float((np.exp(x[:, 2]) <= 20.01).mean()))
        early_d = np.array([i for i in range(lo if jstar is not None else len(q)) if not ans[i]], int)
        rec["late_diff_candidates"] = stats(ld); rec["early_diff_candidates"] = stats(early_d); rec["same_candidates"] = stats(np.where(ans)[0])
        cand["late_diff"].append(Xc[ld]); cand["early_diff"].append(Xc[early_d]); cand["same"].append(Xc[np.where(ans)[0]])
        for key in ("n_late", "late_diff", "late_same", "cl_added"): tot[key] += rec[key]
        tot["asked"] += len(q); tot["cycles_with_late"] += int(len(late) > 0)
        # the next cycle's saved labels: CL pairs inside one cluster
        if ep != 40:
            ml_n, cl_n, _ = L.resume_cache("M_FU", s, ep + 10); lab_next = L.load_labels("M_FU", s, ep + 10)
            late_cl = [(q[i]["img_a"], q[i]["img_b"]) for i in ld]
            same_cluster = lambda pairs: int(sum(1 for a, b in pairs if lab_next[a] == lab_next[b]))
            rec["next_state_cl_inside_one_cluster_all"] = same_cluster(cl_n.tolist()); rec["next_state_cl_inside_one_cluster_late"] = same_cluster(late_cl); rec["next_state_n_cl_all"] = int(len(cl_n))
        out[s][ep] = rec
        print(f"s{s} ep{ep}: s_k {s_k:.3f} rates {rec['batch_rates']} j* {jstar} late {rec['n_late']} (different {rec['late_diff']}, share {rec['late_diff_share']}) next-state CL inside cluster: {rec.get('next_state_cl_inside_one_cluster_all')}", flush=True)
agg = {"totals": dict(tot), "late_by_dataset": {k: dict(v) for k, v in late_ds.items()}}
def cstats(arrs):
    x = np.vstack(arrs) if arrs else np.zeros((0, 7))
    return dict(n=int(len(x)), rank_mem_median=float(np.median(np.exp(x[:, 2]))), rank_dino_median=float(np.median(np.exp(x[:, 3]))), cos_mem_median=float(np.median(x[:, 0])), cos_dino_median=float(np.median(x[:, 1])),
                share_rank_mem_le_3=float((np.exp(x[:, 2]) <= 3.01).mean()), share_rank_mem_le_20=float((np.exp(x[:, 2]) <= 20.01).mean()), share_rank_dino_le_3=float((np.exp(x[:, 3]) <= 3.01).mean()), minlink_median=float(np.median(x[:, 6])))
agg["candidates"] = {k: cstats(v) for k, v in cand.items()}
out["aggregate"] = agg; json.dump(out, open(f"{L.E2D}/out/e2_3.json", "w"), indent=1, default=str)
print(json.dumps(agg, indent=1))
