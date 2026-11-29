"""D, descriptive only (NOT part of the pre-registered rule): cluster bootstrap over Louvain communities (resampled within each state, 1,000 draws, rng 0) of the pooled ΔAP(X) - ΔAP(M) and of ΔAP(X); how far the observed +0.014..+0.015 is from the +0.02 bar given the sample.  usage: d_boot.py -> $D/d_boot.json"""
import numpy as np, json
from sklearn.metrics import average_precision_score
D = "/bhallukah/dd25007/phaseV2/D"; M = ("base", "M", "N", "U", "F")
Z = [np.load(f"{D}/oof_s{s}.npz") for s in range(4)]
pre = []
for z in Z:
    t = z["tested"]; cid = z["cid"][t]; pre.append(dict(y=z["y"][t], sc={m: z["sc_" + m][t] for m in M}, groups=[np.where(cid == c)[0] for c in np.unique(cid)]))
rng = np.random.default_rng(0); out = {k: [] for k in ("N-M", "U-M", "F-M", "N", "U", "F", "M")}
for b in range(1000):
    ys, scs = [], {m: [] for m in M}
    for st in pre:
        g = rng.integers(0, len(st["groups"]), len(st["groups"])); ix = np.concatenate([st["groups"][i] for i in g]); ys.append(st["y"][ix])
        for m in M: scs[m].append(st["sc"][m][ix])
    y = np.concatenate(ys); ap = {m: average_precision_score(y, np.concatenate(scs[m])) for m in M}
    for x in "NUF": out[x + "-M"].append((ap[x] - ap["base"]) - (ap["M"] - ap["base"])); out[x].append(ap[x] - ap["base"])
    out["M"].append(ap["M"] - ap["base"])
res = {k: dict(mean=float(np.mean(v)), lo95=float(np.percentile(v, 2.5)), hi95=float(np.percentile(v, 97.5)), frac_ge_0p02=float(np.mean(np.array(v) >= 0.02))) for k, v in out.items() if k != "M" or True}
json.dump(res, open(f"{D}/d_boot.json", "w"), indent=1); print(json.dumps(res, indent=1))
