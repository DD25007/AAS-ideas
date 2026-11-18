"""Phase R label quality per epoch (CPU): F0 Q5's T (same-identity image pairs that share a label / all same-identity pairs) and P (purity of the labels of size >= 2, by images) from the per-epoch label files
state_save/epoch<e>_labels_post.npy (the labels the memory received, order of sorted(pool), all 50 epochs) of every finished run with them, scope `pool`: the 20,565 pool images with the 596 byte-identical-file
pool images removed (F0 headline), pooled over datasets and macro over the 13 datasets.  Full-supervision runs have T = P = 1 by construction (their labels ARE the ground truth) and are not computed.
Gate: the label counts (clusters of size >= 2 and singletons) of every file equal the run log's `Statistics for epoch e` line.   Output PR/labelq.json.   usage: labelq.py [--only run,run]"""
import os, sys, re, json, glob, collections
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
PR = os.environ.get("PHASER_ROOT", "/bhallukah/dd25007/phaseR"); ROOT = "/storage/dd25007/AAS-ideas-r"
z = np.load(f"{ROOT}/tools/fragment_sim/data/pool.npz", allow_pickle=True); pid, dsn = z["pid"], z["dset"]; paths = z["paths"]
S = json.load(open("/bhallukah/dd25007/dupcheck/splits.json")); H = json.load(open("/bhallukah/dd25007/dupcheck/sha256.json"))
tr = sorted(p for p, _ in S["train"]); assert len(tr) == len(pid) == 20565 and all(os.path.basename(a) == os.path.basename(str(b)) for a, b in zip(tr, paths))
cnt = collections.Counter(H[p] for sp in ("train", "gallery", "query") for p, _ in S[sp]); dup = np.array([cnt[H[p]] >= 2 for p in tr]); assert int(dup.sum()) == 596
gt = np.unique(pid, return_inverse=True)[1]; DSN = sorted(set(dsn)); ds = np.array([DSN.index(x) for x in dsn]); sx = re.compile(r"Statistics for epoch (\d+): (\d+) clusters, (\d+) un-clustered")


def c2(n): n = np.asarray(n, np.int64); return n * (n - 1) // 2


def measures(lab, g):
    if len(lab) == 0: return None
    ul, li = np.unique(lab, return_inverse=True); ug, gi = np.unique(g, return_inverse=True)
    sz = np.bincount(li); cell = np.unique(li.astype(np.int64) * len(ug) + gi, return_counts=True); cl = cell[0] // len(ug); cc = cell[1]
    ng = np.bincount(gi); tot_same = c2(ng).sum(); together = c2(cc).sum()
    mx = np.zeros(len(ul), np.int64); np.maximum.at(mx, cl, cc); ns = sz >= 2
    return dict(T=float(together / tot_same) if tot_same else None, P=float(mx[ns].sum() / sz[ns].sum()) if ns.any() else None, K=int(len(ul)), K2=int(ns.sum()), S=int((sz == 1).sum()), n=int(len(lab)))


def scope(lab):
    k = ~dup; res = {"pooled": measures(lab[k], gt[k])}; Ts, Ps = [], []
    for di in range(len(DSN)):
        m = k & (ds == di); r = measures(lab[m], gt[m])
        if r and r["T"] is not None: Ts.append(r["T"])
        if r and r["P"] is not None: Ps.append(r["P"])
    res["macro_T"] = float(np.mean(Ts)); res["macro_P"] = float(np.mean(Ps)); return res


ARMS = ("C0CUT", "C0SQ", "Q30SQ", "Q45", "FRONT30", "Q:C0", "Q:Q30")      # "Q:<arm>" = Phase Q's seeds 4-7 (the comparators' seeds 0-3 have no per-epoch label files): labels in /storage/dd25007/phaseQ_ckpt, logs in phaseQ_runs; descriptive, other seeds
only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
out = json.load(open(f"{PR}/labelq.json")) if os.path.exists(f"{PR}/labelq.json") else {}
for arm in ARMS:
    for s in (range(4, 8) if arm.startswith("Q:") else range(4)):
        q = arm.startswith("Q:")
        name = f"{arm}_s{s}"; run = f"/storage/dd25007/phaseQ_runs/{arm[2:]}/s{s}" if q else f"{PR}/runs/{arm}/s{s}"; lab_dir = f"/storage/dd25007/phaseQ_ckpt/{arm[2:]}_s{s}/labels" if q else f"{run}/state_save"
        if only and name not in only: continue
        if name in out and not only: continue
        if not os.path.exists(f"{run}/run.done") or open(f"{run}/run.done").read().strip() != "FINISHED": continue
        logs = sorted(glob.glob(f"{run}/attempt_*.log"), key=lambda f: int(re.findall(r"attempt_(\d+)", f)[0])); stat = {}
        for f in logs:
            for l in open(f, errors="replace"):
                m = sx.search(l)
                if m: stat[int(m.group(1))] = (int(m.group(2)), int(m.group(3)))
        r = {"epochs": {}, "gate_fail": []}
        for e in range(50):
            lab = np.load(f"{lab_dir}/epoch{e}_labels_post.npy").astype(np.int64); assert len(lab) == 20565
            sz = np.bincount(np.unique(lab, return_inverse=True)[1])
            if e in stat and (int((sz > 1).sum()), int((sz == 1).sum())) != stat[e]: r["gate_fail"].append(e)
            r["epochs"][e] = scope(lab)
        r["gate_pass"] = (not r["gate_fail"]) and len(stat) >= 50; out[name] = r; print(name, "gate", r["gate_pass"], flush=True)
        json.dump(out, open(f"{PR}/labelq.json", "w"))
json.dump(out, open(f"{PR}/labelq.json", "w"))
