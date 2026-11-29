"""E2.2 part 3: the scorer used for each cliff batch (the refit at its start) and the refit right after it, for the species of the batch's main dataset (from fits.json; the replay of these fits is exact, E2.1 C)"""
import sys, json
sys.path.insert(0, "/storage/dd25007/AAS-ideas/tools/partner_e2")
import e2lib as L
from infra import merge_fuse as MF
b2 = {(x["seed"], x["epoch"], x["batch"]): x for x in json.load(open(f"{L.E2D}/out/e2_2b.json"))}
out = []
for (s, ep, j), x in b2.items():
    k = L.CYCLE[ep]; q = L.questions("M_FR", s, ep); H = L.hist("M_FR", s, ep); prev_n = int((H.cyc < k).sum()); nq = len(q)
    fits = json.load(open(L.statedir("M_FR", s, ep) + "/fits.json")); bounds = [b for b in [0] + list(range(MF.EVERY, nq, MF.EVERY)) if prev_n + b >= MF.FIRST_N]
    sp = next(t["species"] for t in q[j * MF.EVERY:(j + 1) * MF.EVERY]); lo = j * MF.EVERY
    rec = dict(seed=s, epoch=ep, batch=j, dataset=x["main_dataset"], species=sp)
    for tag, b in (("used", lo), ("next", lo + MF.EVERY)):
        if b in bounds: f = fits[bounds.index(b)]; rec[tag] = dict(n_answers=f["n_answers"], **f["species"][sp])
        elif tag == "next" and len(fits) > len(bounds): f = fits[-1]; rec[tag] = dict(n_answers=f["n_answers"], note="end-of-cycle fit", **f["species"][sp])
    out.append(rec); print(json.dumps(rec))
json.dump(out, open(f"{L.E2D}/out/e2_2c.json", "w"), indent=1)
