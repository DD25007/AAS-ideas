"""E2.4 SeaStarReID2023 and prospective scorer quality (CPU).  usage: e2_4.py  ->  /bhallukah/dd25007/phaseE2/out/e2_4.json
(a) per cycle and arm (M_FU, M_FR from the saved states; M_DINO counts only, from its [record] lines): SeaStar merge questions, same answers, same-rate; for M_FU / M_FR also
    needed_pre  = sum over SeaStar GT identities of (number of distinct labels holding the identity - 1) in labels_pre_merge (the state the merge step received),
    needed_post = the same count in the labels after the merge step and re-clustering (memory_labels of resume_epoch<E>.pth),
    share recovered = (needed_pre - needed_post) / needed_pre,  and  same answers / needed_pre.
(b) prospective quality of the scorer: for every refit of every M_FU / M_FR run (the replayed refit at each 250-answer boundary; fits are exact, E2.1) the AUC on the NEXT answers of the run
    (the 250 questions asked with that fit, or fewer at the end of a cycle), per species, of three scores: the fitted model (= the logged P(same)), the DINOv2 centroid cosine and the
    memory-bank centroid cosine.  Only windows with >= 5 'same' and >= 5 'different' answers of the species are used.  BIAS: the answers of a window were chosen by the fused order
    itself (the highest-scored pairs of the pool), so the window is a range-restricted sample for the model and not for the cosines in the same way; they are not a random sample of the pool."""
import sys, json, collections
sys.path.insert(0, "/storage/dd25007/AAS-ideas/tools/partner_e2")
import e2lib as L
import numpy as np
from sklearn.metrics import roc_auc_score
from infra import merge_fuse as MF

SEA = "SeaStarReID2023"; MIN_EACH = 5
P = L.pool(); G = P["G"]; dset = P["dset"]
sea_idx = np.where(dset == SEA)[0]; sea_ids = np.unique(G[sea_idx])


def needed(labels):
    lab = labels[sea_idx]; g = G[sea_idx]; key = np.unique(np.stack([g, lab], 1), axis=0)
    return int(len(key) - len(np.unique(key[:, 0])))


out = {"seastar": {}, "auc": []}
for arm in L.ARMS:
    out["seastar"][arm] = {}
    for s in L.SEEDS:
        recs = {r["epoch"]: r for r in L.records(arm, s)}; out["seastar"][arm][s] = {}
        for ep in L.EPOCHS:
            q = L.questions(arm, s, ep); sq = [x for x in q if x["dataset"] == SEA]
            _, _, lab_post = L.resume_cache(arm, s, ep); lab_pre = L.load_labels(arm, s, ep)
            npre, npost = needed(lab_pre), needed(lab_post); ns = sum(x["answer"] for x in sq)
            out["seastar"][arm][s][ep] = dict(questions=len(sq), same=int(ns), same_rate=(ns / len(sq) if sq else None), needed_pre=npre, needed_post=npost, recovered_share=(npre - npost) / npre if npre else None, same_over_needed_pre=ns / npre if npre else None,
                                              asked_total=len(q), share_of_cycle_questions=len(sq) / len(q))
for s in L.SEEDS:
    out["seastar"].setdefault("M_DINO", {})[s] = {}
    for r in L.records("M_DINO", s):
        mq = r.get("merge")
        if not mq or "by_dataset" not in mq: continue
        v = mq["by_dataset"].get(SEA, {"same": 0, "different": 0}); n = v["same"] + v["different"]
        out["seastar"]["M_DINO"][s][r["epoch"]] = dict(questions=n, same=v["same"], same_rate=(v["same"] / n if n else None), asked_total=mq["asked"], share_of_cycle_questions=n / mq["asked"])
# (b)
for arm in L.ARMS:
    for s in L.SEEDS:
        for ep in L.EPOCHS:
            k = L.CYCLE[ep]; q = L.questions(arm, s, ep); nq = len(q); H = L.hist(arm, s, ep); prev_n = int((H.cyc < k).sum()); Xc, spc = H.X[prev_n:], H.sp[prev_n:]; yc = H.y[prev_n:]
            bounds = [b for b in [0] + list(range(MF.EVERY, nq, MF.EVERY)) if prev_n + b >= MF.FIRST_N]
            logp = np.array([np.nan if x["p_same"] is None else x["p_same"] for x in q])
            for j, b in enumerate(bounds):
                hi = bounds[j + 1] if j + 1 < len(bounds) else nq
                for sp in sorted(set(spc[b:hi].tolist())):
                    m = np.where(spc[b:hi] == sp)[0] + b; y = yc[m]
                    ns_, nd_ = int(y.sum()), int(len(y) - y.sum())
                    if min(ns_, nd_) < MIN_EACH: continue
                    out["auc"].append(dict(arm=arm, seed=s, epoch=ep, boundary=b, species=sp, n=int(len(m)), n_same=ns_, n_diff=nd_, auc_model=float(roc_auc_score(y, logp[m])), auc_dino=float(roc_auc_score(y, Xc[m, MF.COS_DINO])), auc_mem=float(roc_auc_score(y, Xc[m, MF.COS_MEM]))))
json.dump(out, open(f"{L.E2D}/out/e2_4.json", "w"), indent=1, default=str)
print("windows with AUC:", len(out["auc"]))
for arm in L.ARMS:
    print(arm)
    for sp in sorted({a["species"] for a in out["auc"]}):
        w = [a for a in out["auc"] if a["arm"] == arm and a["species"] == sp]
        if not w: continue
        f = lambda key: f"{np.mean([a[key] for a in w]):.3f} ± {np.std([a[key] for a in w], ddof=1) if len(w) > 1 else float('nan'):.3f}"
        print(f"  {sp:12s} windows {len(w):3d} (seeds {sorted({a['seed'] for a in w})})  model {f('auc_model')}  dino {f('auc_dino')}  mem {f('auc_mem')}")
