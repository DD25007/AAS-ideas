"""CR1 on one state (addendum 1 items 10-14): train the answer-trained view on the round-start ML/CL pairs, build the CR1-R / CR1-A candidate sets, compute union recall of N.
usage: cr1.py <seed> <epoch> -> phaseCR/cr1_s<seed>_ep<epoch>.json (+ cr1_pairs_s<seed>_ep<epoch>.npz with the candidate sets)"""
import sys
sys.path.insert(0, "/storage/dd25007/AAS-ideas-cr/tools/partner_cr")
import crlib as C, learned as Ln, torch
from crlib import KL, MF, np, json, time
from sklearn.metrics import roc_auc_score
import torch.nn.functional as F
s, ep = int(sys.argv[1]), int(sys.argv[2]); t0 = time.time(); torch.set_num_threads(int(__import__("os").environ.get("OMP_NUM_THREADS", "1")))
S = KL.KState(s, ep, with_rerank=False); P = S.P; dn = P["ds_names"]; n_ds = len(dn)
H = C.Holdings(S); assert H.N == KL.pooled(S.metrics(np.arange(S.U)))["needed"]
a, b, y, dsid, cnt = Ln.clean_pairs(S, P); cnt.update(n_pairs=int(len(a)), n_ml=int(y.sum()), n_cl=int((1 - y).sum()), images=int(len(np.unique(np.r_[a, b]))))
X = np.concatenate([S.bank, P["dino"]], 1).astype(np.float32); sp_pair = P["species_img"][a]
res = dict(seed=s, epoch=ep, N=int(H.N), N_by_dataset={d: int(H.N_by_ds[i]) for i, d in enumerate(dn)}, pairs=cnt)
# ---- 5-fold CV over the weight decay, then the final model
cvr = Ln.cv(X, a, b, y, dsid, n_ds); best = min(cvr, key=lambda l: (round(cvr[l][0], 12), -l))
res["cv"] = dict(bce={str(l): v[0] for l, v in cvr.items()}, chosen_lambda=best)
oof = cvr[best][1]; res["auc_oof_overall"] = float(roc_auc_score(y, oof))
cb = (S.bank[a] * S.bank[b]).sum(1); cd = (P["dino"][a] * P["dino"][b]).sum(1)
res["auc_by_species"] = {"learned_oof": Ln.auc_by_species(oof, y, sp_pair), "cos_bank": Ln.auc_by_species(cb, y, sp_pair), "cos_dino": Ln.auc_by_species(cd, y, sp_pair)}
res["auc_raw_overall"] = dict(cos_bank=float(roc_auc_score(y, cb)), cos_dino=float(roc_auc_score(y, cd)))
W, al, bi = Ln.fit(X, a, b, y, dsid, best, n_ds); res["final"] = dict(alpha=al, train_bce=Ln.bce(Ln.logits(X, W, al, bi, a, b, dsid), y))
# ---- learned unit centroids and candidate sets
with torch.no_grad():
    Z = F.normalize(torch.from_numpy(X) @ W, dim=1).numpy()
cl = np.stack([Z[m].mean(0) for m in S.g["members"]]); cl /= np.linalg.norm(cl, axis=1, keepdims=True); cl_sim = cl @ cl.T
cm, cd_, dc = C.centroid_sims(S); udom = S.udom
nb_m = MF.neighbours(cm, udom, 20); nb_d = MF.neighbours(cd_, udom, 20); nb_l = MF.neighbours(cl_sim, udom, 20)
Q = MF.Questioner(S.g, P["N"], S.ml_b, S.cl_b, P["gt"])
sets = {"current": C.to_pairs([nb_m, nb_d], 20), "CR1-R": C.to_pairs([nb_m, nb_l], 20),
        "CR1-A": np.array(sorted({tuple(x) for x in C.to_pairs([nb_m], 20).tolist()} | {tuple(x) for x in C.to_pairs([nb_d], 10).tolist()} | {tuple(x) for x in C.to_pairs([nb_l], 10).tolist()}), dtype=np.int64),
        "learned_10": C.to_pairs([nb_l], 10), "learned_20": C.to_pairs([nb_l], 20), "mem_20": C.to_pairs([nb_m], 20), "dino_20": C.to_pairs([nb_d], 20)}
res["arms"] = {}; keep_pairs = {}
for name, pr in sets.items():
    imp, _, _ = C.implied_mask(S, Q, pr); keep = pr[~imp]; keep_pairs[name] = keep
    f = C.forest(H, S.size, H.edges_by_identity(keep))
    res["arms"][name] = dict(n_pairs=int(len(pr)), n_dropped=int(imp.sum()), a_by_dataset=f["a"].tolist(), recall=float(1 - f["a"].sum() / H.N), frag_cov=f["frag_cov"].tolist(), frag_tot=f["frag_tot"].tolist())
np.savez(f"{C.OUT}/cr1_pairs_s{s}_ep{ep}.npz", **{k.replace("-", "_"): v for k, v in keep_pairs.items()})
res["seconds"] = round(time.time() - t0, 1); res["cpu_seconds"] = round(C.cpu_seconds(), 1)
json.dump(res, open(f"{C.OUT}/cr1_s{s}_ep{ep}.json", "w")); print("done", s, ep, res["seconds"], "lambda", best, {k: round(v["recall"], 4) for k, v in res["arms"].items()}, flush=True)
