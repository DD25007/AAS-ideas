"""E2.2 part 5: at the start of each cliff batch, what would other orderings of the SAME remaining pairs have put first? (CPU, GT used for the measurement)
For the still-askable pool pairs at the batch start (same replay as e2_2b), the share of the top-250 whose question would be answered 'same' (medoid-same) under:
 species/pooled model as used (the replayed refit) | the pooled model of the same refit (species indicator, no species-specific model) | DINOv2 cosine alone | memory-bank cosine alone
 | R_DINO order (candidates of the memory-bank 20-NN by DINOv2 cosine, the order of the first 1,250 answers).  Over the whole pool and inside the batch's main dataset.
usage: e2_2e.py -> <E2>/out/e2_2e.json.  Uses the CPU rerank recomputation for minlink (approximation, see e2_2b)."""
import sys, json
sys.path.insert(0, "/storage/dd25007/AAS-ideas/tools/partner_e2")
import e2lib as L, e2_2 as E22
import numpy as np
from infra import merge_fuse as MF
P = L.pool(); gt = P["gt"]; out = []
for c in json.load(open(f"{L.E2D}/out/e2_2b.json")):
    s, ep, j = c["seed"], c["epoch"], c["batch"]; k = L.CYCLE[ep]
    q = L.questions("M_FR", s, ep); H = L.hist("M_FR", s, ep); prev_n = int((H.cyc < k).sum())
    lab = L.load_labels("M_FR", s, ep); bank = L.load_bank("M_FR", s, ep); rb = L.rebuild(P, lab, bank); g = rb["g"]
    D = np.load(f"{L.E2D}/rerank/M_FR_s{s}_ep{ep}.npy", mmap_mode="r"); minl = MF.min_linkage(D, g["members"], rb["pairs"]); X = np.hstack([rb["X6"], minl[:, None]])
    ml_all, cl_all, _ = L.resume_cache("M_FR", s, ep); ns = sum(x["answer"] for x in q); ml_b, cl_b = ml_all[:len(ml_all) - ns], cl_all[:len(cl_all) - (len(q) - ns)]
    fits = json.load(open(L.statedir("M_FR", s, ep) + "/fits.json")); sp_list = L.sp_list_of(fits); lo = j * MF.EVERY
    m = MF.Fuse(sp_list, "full"); m.fit(H.X[:prev_n + lo], H.sp[:prev_n + lo], H.y[:prev_n + lo])
    sc_used = m.scores(X, rb["sp_pair"]); scl, pm = m.pooled
    oh = np.stack([(rb["sp_pair"] == t).astype(float) for t in sp_list], 1); sc_pool = pm.predict_proba(np.hstack([scl.transform(X), oh]))[:, 1]
    Q, med = E22.state(P, rb, q, ml_b, cl_b, lo); asked = {(min(x["unit_a"], x["unit_b"]), max(x["unit_a"], x["unit_b"])) for x in q[:lo]}
    A_, B_ = rb["pairs"][:, 0], rb["pairs"][:, 1]; askable = []
    for i, (A, B) in enumerate(zip(A_.tolist(), B_.tolist())):
        if (A, B) in asked: continue
        ca, cb = Q.cuf.find(A), Q.cuf.find(B)
        if ca == cb or cb in Q.cblocks[ca]: continue
        ra, rb_ = Q.iuf.find(int(med[A])), Q.iuf.find(int(med[B]))
        if ra == rb_ or rb_ in Q.blocks[ra]: continue
        askable.append(i)
    askable = np.array(askable); med_same = np.array([gt[med[A_[i]]] == gt[med[B_[i]]] for i in askable])
    dsn = c["main_dataset"]; inds = np.array([P["ds_names"][int(g["udom"][A_[i]])] == dsn for i in askable])
    mem20 = rb["in_mem"][askable]
    # R_DINO: memory-bank 20-NN candidates by DINOv2 cosine (ties by pool order), then the rest
    rd = np.where(mem20, X[askable, 1], -9.0)
    scores = {"as_used": sc_used[askable], "pooled_model": sc_pool[askable], "dino_cosine": X[askable, 1], "mem_cosine": X[askable, 0], "R_DINO_order": rd}
    rec = dict(seed=s, epoch=ep, batch=j, main_dataset=dsn, n_askable=int(len(askable)), n_medoid_same=int(med_same.sum()), n_main_dataset=int(inds.sum()), n_medoid_same_main_dataset=int((med_same & inds).sum()), top250={})
    for name, v in scores.items():
        o = np.argsort(-v, kind="stable")[:250]; om = np.argsort(-np.where(inds, v, -1e9), kind="stable")[:min(250, int(inds.sum()))]
        rec["top250"][name] = dict(whole_pool=float(med_same[o].mean()), main_dataset_only=float(med_same[om].mean()), main_dataset_share_of_top=float(inds[o].mean()))
    out.append(rec)
    print(f"s{s} ep{ep} b{j} {dsn}: askable {rec['n_askable']} (medoid-same {rec['n_medoid_same']}; in main dataset {rec['n_main_dataset']}, of which same {rec['n_medoid_same_main_dataset']})")
    for name, v in rec["top250"].items(): print(f"     {name:13s} top-250 medoid-same share: whole pool {v['whole_pool']:.3f}  inside {dsn}: {v['main_dataset_only']:.3f}  (share of the top-250 in {dsn}: {v['main_dataset_share_of_top']:.2f})", flush=True)
json.dump(out, open(f"{L.E2D}/out/e2_2e.json", "w"), indent=1)
