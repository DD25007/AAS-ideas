"""Phase R: macro mAP with the R1 removal set (dup-robustness: query images of byte-identical groups that carry > 1 identity string or span > 1 split) recomputed from saved final-model features
(evaluation.eval_wildlife on the closed query, as tools/partner_g2/split_all.py), for every finished Phase R run and the comparators (C0 seeds 0-3: Phase G2's split_all.json; Q30 seeds 0-3: features re-extracted by
embq30.sh).  Gate: recomputed per-dataset mAP vs the logged one.  Output PR/r1.json = {name: {macro_all, macro_noR1, max_dataset_diff, n_R1_closed}}.   usage: r1.py"""
import os, sys, json, collections, glob
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import numpy as np
import evaluation
from wildlife_tools.similarity.cosine import cosine_similarity
PR = os.environ.get("PHASER_ROOT", "/bhallukah/dd25007/phaseR"); LF1 = "/bhallukah/dd25007/phaseLF1/b"
d = C.get_dataset()
mf = np.load(f"{LF1}/manifest.npz", allow_pickle=True); q_id, g_id, q_ds, g_ds, closed_pos, ds_order, q_paths = mf["q_ident"], mf["g_ident"], mf["q_ds"], mf["g_ds"], mf["closed_pos"], list(mf["ds_order"]), mf["q_paths"]
is_closed = np.zeros(len(q_id), bool); is_closed[closed_pos] = True
S = json.load(open("/bhallukah/dd25007/dupcheck/splits.json")); H = json.load(open("/bhallukah/dd25007/dupcheck/sha256.json")); groups = collections.defaultdict(list)
for k in ("train", "gallery", "query"):
    for p, pid in S[k]: groups[H[p]].append((k, p, pid))
R1p = set()
for g in groups.values():
    if len(g) < 2: continue
    ids = {pid for _, _, pid in g}; sps = {k for k, _, _ in g}
    for k, p, pid in g:
        if k == "query" and (len(ids) > 1 or len(sps) > 1): R1p.add(p)
inR1 = np.array([p in R1p for p in q_paths]); out = json.load(open(f"{PR}/r1.json")) if os.path.exists(f"{PR}/r1.json") else {}
models = {}
for arm in ("C0CUT", "SKY256", "SKYSQ", "C0SQ", "Q30SQ", "Q45", "FRONT30", "GSUP"):
    for run in sorted(glob.glob(f"{PR}/runs/{arm}/s*")):
        s = run.rsplit("/s", 1)[1]; n = f"{arm}_s{s}"
        if os.path.exists(f"{run}/run.done") and open(f"{run}/run.done").read().strip() == "FINISHED" and os.path.exists(f"{run}/feats_{n}.npz"):
            models[n] = (f"{run}/feats_{n}.npz", f"{run}/logs/wildlife/combined/evaluation/evaluation_metrics_50.json")
for s in range(4):
    f = f"{PR}/feats_old/Q30_s{s}"
    if os.path.exists(f"{f}/run.done") and open(f"{f}/run.done").read().strip() == "FINISHED": models[f"Q30_s{s}"] = (f"{f}/feats_Q30_s{s}.npz", f"/bhallukah/dd25007/phaseW/runs/Q30/s{s}/logs/wildlife/combined/evaluation/evaluation_metrics_50.json")
    g2 = "/bhallukah/dd25007/phaseG2/split_all.json"
    if os.path.exists(g2) and f"C0_s{s}" not in out:
        m = json.load(open(g2))["models"].get(f"C0_s{s}")
        if m: out[f"C0_s{s}"] = dict(macro_all=100 * m["macro"], macro_noR1=100 * m["macro_noR1"], max_dataset_diff=m["max_dataset_diff"], source="Phase G2 split_all.json")
for name, (feats, logged) in models.items():
    if name in out: continue
    z = np.load(feats); qf, gf = z["q"], z["g"]; assert len(qf) == len(q_id) and len(gf) == len(g_id); lg = json.load(open(logged))["mAP"]; r = {}
    for k, dn in enumerate(ds_order):
        qi = np.where(is_closed & (q_ds == dn))[0]; gi = np.where(g_ds == dn)[0]
        cmc, ap, inp = evaluation.eval_wildlife(1 - cosine_similarity(qf[qi], gf[gi]), q_id[qi], g_id[gi], max_rank=10); ap = np.array(ap); k1 = ~inR1[qi]
        r[dn] = dict(map_all=float(ap.mean()), map_noR1=float(ap[k1].mean()) if k1.any() else None, logged=float(lg[k]), diff=float(abs(ap.mean() - lg[k])))
    out[name] = dict(macro_all=100 * float(np.mean([r[x]["map_all"] for x in ds_order])), macro_noR1=100 * float(np.mean([r[x]["map_noR1"] for x in ds_order if r[x]["map_noR1"] is not None])), max_dataset_diff=max(v["diff"] for v in r.values()),
                     n_R1_closed=int((inR1 & is_closed).sum()), source="recomputed from saved features")
    print(name, out[name], flush=True); json.dump(out, open(f"{PR}/r1.json", "w"), indent=1)
json.dump(out, open(f"{PR}/r1.json", "w"), indent=1)
