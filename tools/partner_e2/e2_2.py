"""E2.2 the yield cliffs of M_FR (CPU).  usage: e2_2.py   ->  /bhallukah/dd25007/phaseE2/out/e2_2.json
Cliff = an M_FR batch (250 questions; or the partial last batch) whose same-rate is < 0.10.  For it, and for the batch just before it, at the START of the batch:
  remaining pool pairs = the cycle's candidate pairs (rebuilt from the saved state) that are not yet asked and still askable (the two units are not in one component, not blocked by a
  CL answer, and their medoid images are not already connected by an ML pair; the cycle's earlier logged answers are replayed through infra.merge_fuse.Questioner).
  pairs_unit_share   = remaining pairs whose two units share a GT identity (some identity occurs in both)
  pairs_medoid_same  = remaining pairs whose medoid images share a GT identity (a question there would be answered 'same')
  merges_*           = merges still obtainable from those pairs = sum over connected groups of (units - 1), the groups being formed by those pairs on the components
PRE-STATED CLASSIFICATION (written before the numbers were looked at): EXHAUSTION if merges_medoid at the start of the cliff batch is < 25 (25 = 10 % of a batch: even asking
every remaining 'same' pair in that batch would not reach the 0.10 line); MIS-RANKING if it is >= 25.  merges_unit is reported as a robustness check.
The medoids are recomputed from the float16 bank; the logged image of every unit that was asked in the cycle is used instead, so only never-asked size-2 units (an exact tie) can differ."""
import sys, json, collections
sys.path.insert(0, "/storage/dd25007/AAS-ideas/tools/partner_e2")
import e2lib as L
import numpy as np
from infra import merge_fuse as MF, merge_oracle as MO

THRESH = 25


def groups(edges, nodes_count_ids):
    """spanning merges: edges between component ids -> sum over connected groups of (nodes - 1)"""
    uf = {}
    def f(x):
        while uf.setdefault(x, x) != x:
            uf[x] = uf[uf[x]]; x = uf[x]
        return x
    for a, b in edges:
        ra, rb = f(a), f(b)
        if ra != rb: uf[rb] = ra
    return len(uf) - len({f(x) for x in uf})


def state(P, rb, q, ml_b, cl_b, m):
    """Questioner after replaying the first m logged questions"""
    g = dict(rb["g"]); med = g["medoid"].copy()
    for x in q:
        med[x["unit_a"]] = x["img_a"]; med[x["unit_b"]] = x["img_b"]
    g["medoid"] = med
    Q = MF.Questioner(g, len(P["gt"]), [tuple(x) for x in ml_b.tolist()], [tuple(x) for x in cl_b.tolist()], P["gt"])
    for x in q[:m]:
        r = Q.step(x["unit_a"], x["unit_b"]); assert r is not None and r[0] == x["img_a"] and r[1] == x["img_b"] and r[2] == x["answer"], "replay of a logged question failed"
    return Q, med


def remaining(P, rb, Q, med, asked_keys, idsets):
    gt = P["gt"]; udom = rb["g"]["udom"]; ds_names = P["ds_names"]
    cuf, cbl, iuf, ibl = Q.cuf, Q.cblocks, Q.iuf, Q.blocks
    per = collections.defaultdict(lambda: dict(pairs=0, unit_share=0, medoid_same=0)); e_unit, e_med = [], []
    for (A, B) in map(tuple, rb["pairs"].tolist()):
        if (A, B) in asked_keys: continue
        ca, cb = cuf.find(A), cuf.find(B)
        if ca == cb or cb in cbl[ca]: continue
        ra, rb_ = iuf.find(int(med[A])), iuf.find(int(med[B]))
        if ra == rb_ or rb_ in ibl[ra]: continue
        d = ds_names[int(udom[A])]; per[d]["pairs"] += 1
        if idsets[A] & idsets[B]: per[d]["unit_share"] += 1; e_unit.append((ca, cb))
        if gt[med[A]] == gt[med[B]]: per[d]["medoid_same"] += 1; e_med.append((ca, cb))
    # merges per dataset (groups never cross datasets)
    out = {}
    for d, v in per.items():
        out[d] = dict(v)
    mu = collections.defaultdict(list); mm = collections.defaultdict(list)
    for (ca, cb) in e_unit: mu[ds_names[int(udom[ca])]].append((ca, cb))
    for (ca, cb) in e_med: mm[ds_names[int(udom[ca])]].append((ca, cb))
    for d in out:
        out[d]["merges_unit"] = groups(mu[d], None); out[d]["merges_medoid"] = groups(mm[d], None)
    tot = {k: sum(v[k] for v in out.values()) for k in ("pairs", "unit_share", "medoid_same", "merges_unit", "merges_medoid")}
    return tot, out


def batch_desc(q, lo, hi):
    w = q[lo:hi]; p = [x["p_same"] for x in w if x["p_same"] is not None]
    dsc = collections.Counter(x["dataset"] for x in w); spc = collections.Counter(x["species"] for x in w); sc = collections.Counter(x["scorer"] for x in w)
    same_by = collections.Counter(x["dataset"] for x in w if x["answer"])
    return dict(n=len(w), same=int(sum(x["answer"] for x in w)), rate=round(sum(x["answer"] for x in w) / max(1, len(w)), 4), datasets=dict(dsc.most_common()), same_by_dataset=dict(same_by), species=dict(spc.most_common()),
                scorer=dict(sc), mean_p_same=(float(np.mean(p)) if p else None), p_first=(p[0] if p else None), p_last=(p[-1] if p else None))


def main():
    P = L.pool(); cliffs = []
    for s in L.SEEDS:
        for r in L.records("M_FR", s):
            rt = (r.get("merge") or {}).get("routing")
            if not rt: continue
            for j, rate in enumerate(rt["batch_same_rates"]):
                if rate < 0.10: cliffs.append((s, r["epoch"], j, rate, False))
            pb = rt["partial_batch"]
            if pb and pb[1] < 0.10: cliffs.append((s, r["epoch"], len(rt["batch_same_rates"]), pb[1], True))
    print(len(cliffs), "cliff batches:", cliffs, flush=True)
    res = []; cache = {}
    for (s, ep, j, rate, partial) in cliffs:
        key = (s, ep)
        if key not in cache:
            q = L.questions("M_FR", s, ep); lab = L.load_labels("M_FR", s, ep); bank = L.load_bank("M_FR", s, ep); rb = L.rebuild(P, lab, bank)
            ml, cl, _ = L.resume_cache("M_FR", s, ep); ns = sum(x["answer"] for x in q)
            idsets = [set(P["gt"][m].tolist()) for m in rb["g"]["members"]]
            cache = {key: (q, rb, ml[:len(ml) - ns], cl[:len(cl) - (len(q) - ns)], idsets)}
        q, rb, ml_b, cl_b, idsets = cache[key]
        rec = dict(seed=s, epoch=ep, cycle=L.CYCLE[ep], batch=j, rate=rate, partial=partial, asked_total=len(q))
        for tag, jj in (("cliff", j), ("prev", j - 1)):
            if jj < 0: continue
            lo = jj * MF.EVERY; hi = len(q) if (partial and tag == "cliff") else lo + MF.EVERY
            Q, med = state(P, rb, q, ml_b, cl_b, lo)
            asked = {(min(x["unit_a"], x["unit_b"]), max(x["unit_a"], x["unit_b"])) for x in q[:lo]}
            tot, per = remaining(P, rb, Q, med, asked, idsets)
            rec[tag] = dict(batch=jj, lo=lo, hi=hi, remaining=tot, remaining_by_dataset=per, desc=batch_desc(q, lo, hi))
        rec["class_medoid"] = "EXHAUSTION" if rec["cliff"]["remaining"]["merges_medoid"] < THRESH else "MIS-RANKING"
        rec["class_unit"] = "EXHAUSTION" if rec["cliff"]["remaining"]["merges_unit"] < THRESH else "MIS-RANKING"
        res.append(rec)
        c, p = rec["cliff"], rec.get("prev")
        print(f"s{s} ep{ep} batch {j}{' (partial)' if partial else ''} rate {rate}: remaining at start: pairs {c['remaining']['pairs']}, unit-share {c['remaining']['unit_share']}, medoid-same {c['remaining']['medoid_same']}, merges_unit {c['remaining']['merges_unit']}, merges_medoid {c['remaining']['merges_medoid']}"
              + (f"   | previous batch: medoid-same {p['remaining']['medoid_same']}, merges_medoid {p['remaining']['merges_medoid']}, merges_unit {p['remaining']['merges_unit']}" if p else "") + f"  => {rec['class_medoid']} (unit-level: {rec['class_unit']})", flush=True)
    json.dump(res, open(f"{L.E2D}/out/e2_2.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
