"""Multicut with nifty (conda-forge `nifty` 1.2.4, own env /bhallukah/dd25007/phaseK/nifty_env, python 3.13): GAEC then Kernighan-Lin (nifty's chained solvers).
  nifty_solve.py solve <in.npz> <out.npz>     in: n, eu, ev, ew (edge weights, > 0 attractive; energy = total weight of the cut edges, minimised) -> out: labels, energy
  nifty_solve.py selftest <out.json>          200 random graphs (<= 8 nodes) against brute force over all partitions (the G3 exactness test)
Runs with the nifty env's python (it has numpy only); tools/partner_k/mc.py (pure numpy) is imported for the brute force."""
import sys, json, numpy as np
sys.path.insert(0, "/storage/dd25007/AAS-ideas-k/tools/partner_k")
import nifty.graph as ng
import nifty.graph.opt.multicut as mc_
import mc as MYMC
O = mc_.MulticutObjectiveUndirectedGraph


def nifty_gaec_kl(n, eu, ev, ew):
    eu, ev, ew = MYMC.merge_parallel(np.asarray(eu), np.asarray(ev), np.asarray(ew))
    if len(eu) == 0:
        return np.arange(n), 0.0
    g = ng.undirectedGraph(int(n)); g.insertEdges(np.stack([eu, ev], 1).astype(np.uint64))
    obj = mc_.multicutObjective(g, ew.astype(np.float64))
    f = O.chainedSolversFactory([O.greedyAdditiveFactory(), O.kernighanLinFactory()])
    lab = np.asarray(f.create(obj).optimize()); lab = np.unique(lab, return_inverse=True)[1]
    return lab, float(MYMC.energy(eu, ev, ew, lab))


if __name__ == "__main__":
    if sys.argv[1] == "solve":
        z = np.load(sys.argv[2]); lab, e = nifty_gaec_kl(int(z["n"]), z["eu"], z["ev"], z["ew"]); np.savez(sys.argv[3], labels=lab, energy=e)
    else:
        rng = np.random.default_rng(0); rows = []
        for t in range(200):
            n = int(rng.integers(3, 9)); pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if rng.random() < 0.7]
            if not pairs: pairs = [(0, 1)]
            eu = [p[0] for p in pairs]; ev = [p[1] for p in pairs]; ew = rng.uniform(-3, 3, len(pairs))
            if t % 5 == 0: ew[rng.integers(len(pairs))] = -1e6
            _, eb = MYMC.brute_force(n, eu, ev, ew); lab, e = nifty_gaec_kl(n, eu, ev, ew)
            l2, e2 = MYMC.solve(n, eu, ev, ew, singleton_start=True)
            rows.append(dict(n=n, edges=len(pairs), hard=bool(t % 5 == 0), opt=eb, nifty=e, numpy=e2))
        gap = np.array([r["nifty"] - r["opt"] for r in rows]); gap2 = np.array([r["numpy"] - r["opt"] for r in rows])
        res = dict(graphs=200, nifty_exact=int((gap < 1e-9).sum()), nifty_share=float((gap < 1e-9).mean()), nifty_mean_gap=float(gap.mean()), nifty_max_gap=float(gap.max()),
                   numpy_exact=int((gap2 < 1e-9).sum()), numpy_share=float((gap2 < 1e-9).mean()), numpy_mean_gap=float(gap2.mean()), numpy_max_gap=float(gap2.max()),
                   nifty_never_below_opt=bool((gap > -1e-9).all()), rows=rows)
        json.dump(res, open(sys.argv[2], "w"), indent=1); print({k: v for k, v in res.items() if k != "rows"})
