"""K4 on one state: K4-V (ask first the unit pairs the multicut joins, by P) and K4-U (structural uncertainty: MAP component pairs with the smallest |summed cost| first).
The multicut is re-solved at every refit (addendum 2).  usage: k4.py <seed> <epoch> -> /bhallukah/dd25007/phaseK/k4_s<seed>_ep<epoch>.json"""
import sys, json, time
sys.path.insert(0, "/storage/dd25007/AAS-ideas-k/tools/partner_k")
import klib as KL, numpy as np


def make_hook(variant, log):
    def hook(S, Q, scores, asked, answers, cur_ids):
        roots = np.array([Q.cuf.find(u) for u in range(S.U)]); ru = np.unique(roots, return_inverse=True)[1]; nc = int(ru.max()) + 1
        A, B = S.pairs[:, 0], S.pairs[:, 1]; ca, cb = ru[A], ru[B]
        use = (~asked) & (ca != cb); w = KL.logit(np.where(use, scores, 0.5))
        cl = np.array(S.cl_b + [(a, b) for a, b, same in answers if not same], dtype=np.int64).reshape(-1, 2)
        la, lb = ru[S.unit[cl[:, 0]]], ru[S.unit[cl[:, 1]]]; cm = la != lb
        eu = np.r_[ca[use], la[cm]]; ev = np.r_[cb[use], lb[cm]]; ew = np.r_[w[use], np.full(int(cm.sum()), -1e6)]
        mcl, e = KL.solve_nifty(nc, eu, ev, ew)
        ma, mb = mcl[ca], mcl[cb]; prio = np.where(asked, 0.0, np.nan_to_num(scores, nan=0.0)).copy()
        if variant == "V":
            planned = use & (ma == mb); prio[planned] += 10.0
            log.append(dict(components=nc, edges=int(use.sum()), planned_merges=int(planned.sum()), clusters=int(mcl.max()) + 1, energy=e))
        else:
            between = use & (ma != mb); idx = np.where(between)[0]
            lo, hi = np.minimum(ma[idx], mb[idx]), np.maximum(ma[idx], mb[idx]); key = lo.astype(np.int64) * (int(mcl.max()) + 1) + hi
            uk, inv = np.unique(key, return_inverse=True); ssum = np.zeros(len(uk)); np.add.at(ssum, inv, w[idx])
            order_in = np.lexsort((-scores[idx], inv)); first = np.r_[True, inv[order_in][1:] != inv[order_in][:-1]]; rep = idx[order_in[first]]       # highest-P pair of each cluster pair (rep[g] belongs to uk[g])
            rank = np.argsort(np.abs(ssum), kind="stable"); K = len(rank)
            prio[rep[rank]] = 10.0 + (1.0 - np.arange(K) / (K + 1.0))
            log.append(dict(components=nc, edges=int(use.sum()), cluster_pairs=int(K), clusters=int(mcl.max()) + 1, energy=e))
        return prio
    return hook


if __name__ == "__main__":
    s, ep = int(sys.argv[1]), int(sys.argv[2]); t0 = time.time()
    S = KL.KState(s, ep, with_rerank=False); base = S.metrics(np.arange(S.U)); res = dict(seed=s, epoch=ep, cycle=S.cycle, dup_removed=KL.dup_removed(S), arms={})
    for name, variant in (("control", None), ("K4-V", "V"), ("K4-U", "U")):
        log = []
        r = S.run_arm("control") if variant is None else S.run_arm("order", hook=make_hook(variant, log))
        a = KL.arm_summary(S, r, base); a["mc_log"] = log; a["questions"] = [[x["unit_a"], x["unit_b"], int(x["answer"])] for x in r["qlog"]]; a["seconds"] = round(time.time() - t0, 1); res["arms"][name] = a
        print(s, ep, name, "macro pair rec %.4f pooled %.4f merges %d same %d seastar %d (%.0fs)" % (a["macro_pair_recovery"], a["pooled_pair_recovery"], a["merges_recovered"], a["same"], a["seastar_questions"], a["seconds"]), flush=True)
    json.dump(res, open(f"/bhallukah/dd25007/phaseK/k4_s{s}_ep{ep}.json", "w"))
