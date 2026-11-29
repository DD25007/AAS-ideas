"""E3 diagnostic: how much of the divergence of FUSE_U from the logged M_FU questions comes from the CPU `minlink_rerank`?  usage: diag_repro.py
For three states, the minlink of the pairs the real run asked in that cycle is replaced by the run's own stored value (history rows); everything else unchanged."""
import sys, json
sys.path.insert(0, "/storage/dd25007/AAS-ideas/tools/partner_e3")
import e3lib as E, e2lib as L
import numpy as np
P = L.pool(); out = []
for s, ep in ((0, 20), (3, 30), (1, 20), (2, 40)):
    S = E.State(P, s, ep); H = L.hist("M_FU", s, ep); prev = int((H.cyc < S.k).sum()); Xc = H.X[prev:]
    pis = [S.rb["key2i"][(min(x["unit_a"], x["unit_b"]), max(x["unit_a"], x["unit_b"]))] for x in S.qlog]
    d0 = np.abs(S.X[pis, 6] - Xc[:, 6]); r0 = None
    ans, _, _ = S.run_fuse("fuse_u", P["gt"], train_seed=s); m0 = E.logged_match([(x["A"], x["B"]) for x in ans], S.qlog)
    S.X[pis, 6] = Xc[:, 6]
    ans, _, _ = S.run_fuse("fuse_u", P["gt"], train_seed=s); m1 = E.logged_match([(x["A"], x["B"]) for x in ans], S.qlog)
    # also the other six features of the asked pairs
    S.X[pis, :6] = Xc[:, :6]
    ans, _, _ = S.run_fuse("fuse_u", P["gt"], train_seed=s); m2 = E.logged_match([(x["A"], x["B"]) for x in ans], S.qlog)
    out.append(dict(seed=s, epoch=ep, minlink_abs_diff_asked_mean=float(d0.mean()), minlink_abs_diff_asked_max=float(d0.max()), as_is=m0, with_stored_minlink=m1, with_all_stored_features=m2))
    print(json.dumps(out[-1]), flush=True)
json.dump(out, open(f"{E.E3}/out/diag_repro.json", "w"), indent=1)
