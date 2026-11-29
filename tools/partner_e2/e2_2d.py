"""E2.2 part 4: how common is the cliff mechanism? (CPU)  usage: e2_2d.py -> <E2>/out/e2_2d.json
For every scored window (250 questions asked with one refit; the last window of a cycle may be shorter) of every M_FU / M_FR run and every species with >= 20 questions in it:
 same-rate of the species' questions in the window, whether the species' model at that refit is a species model for the first time in the run ('new'), its minority-class count, and the
 sign of its DINOv2-cosine coefficient (species models only).  Summary: windows with same-rate < 0.10 ('cliff windows') by group."""
import sys, json, collections
sys.path.insert(0, "/storage/dd25007/AAS-ideas/tools/partner_e2")
import e2lib as L
import numpy as np
from infra import merge_fuse as MF
W = []
for arm in L.ARMS:
    for s in L.SEEDS:
        seen = set()
        for ep in L.EPOCHS:
            k = L.CYCLE[ep]; q = L.questions(arm, s, ep); nq = len(q); H = L.hist(arm, s, ep); prev_n = int((H.cyc < k).sum())
            fits = json.load(open(L.statedir(arm, s, ep) + "/fits.json")); bounds = [b for b in [0] + list(range(MF.EVERY, nq, MF.EVERY)) if prev_n + b >= MF.FIRST_N]
            for j, b in enumerate(bounds):
                hi = bounds[j + 1] if j + 1 < len(bounds) else nq; info = fits[j]["species"]
                for sp in sorted({x["species"] for x in q[b:hi]}):
                    idx = [i for i in range(b, hi) if q[i]["species"] == sp]
                    d = info.get(sp)
                    if d is None: continue
                    is_sp = d["model"] == "species"; new = is_sp and (sp not in seen)
                    if len(idx) >= 20:
                        W.append(dict(arm=arm, seed=s, epoch=ep, boundary=b, species=sp, n=len(idx), same_rate=float(np.mean([q[i]["answer"] for i in idx])), model=d["model"], new=bool(new), minority=min(d["n_same"], d["n_diff"]), n_diff=d["n_diff"], n_same=d["n_same"],
                                      dino_coef=(d["coef"]["cos_dino"] if is_sp and "cos_dino" in d["coef"] else None), mean_p=float(np.mean([q[i]["p_same"] for i in idx if q[i]["p_same"] is not None])) if any(q[i]["p_same"] is not None for i in idx) else None))
                    if is_sp: seen.add(sp)
json.dump(W, open(f"{L.E2D}/out/e2_2d.json", "w"), indent=1)
def row(name, f):
    w = [x for x in W if f(x)]; c = [x for x in w if x["same_rate"] < 0.10]
    print(f"{name:55s} windows {len(w):4d}  cliff windows (same-rate < 0.10) {len(c):3d}  ({100 * len(c) / max(1, len(w)):.0f} %)")
row("all species windows (>= 20 questions)", lambda x: True)
row("  pooled model", lambda x: x["model"] == "pooled"); row("  species model, not new", lambda x: x["model"] == "species" and not x["new"]); row("  species model, NEW (first in the run)", lambda x: x["new"])
row("  species model, DINOv2 coef < 0", lambda x: x["dino_coef"] is not None and x["dino_coef"] < 0); row("  species model, DINOv2 coef >= 0", lambda x: x["dino_coef"] is not None and x["dino_coef"] >= 0)
row("  species model, minority class < 40", lambda x: x["model"] == "species" and x["minority"] < 40); row("  species model, minority class >= 40", lambda x: x["model"] == "species" and x["minority"] >= 40)
row("  NEW and minority < 40", lambda x: x["new"] and x["minority"] < 40)
for sp in ("cat", "sea star", "dog", "sea turtle", "chicken", "cow", "polar bear"):
    row(f"species {sp}", lambda x, sp=sp: x["species"] == sp); row(f"  {sp}: new species model", lambda x, sp=sp: x["species"] == sp and x["new"])
print("NEW events:"); 
for x in W:
    if x["new"]: print(f"  {x['arm']} s{x['seed']} ep{x['epoch']} b{x['boundary']} {x['species']:10s} n {x['n']:3d} same-rate {x['same_rate']:.2f} minority {x['minority']} (same {x['n_same']}, diff {x['n_diff']}) dino_coef {x['dino_coef']} mean_p {x['mean_p']}")
