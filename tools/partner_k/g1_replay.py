"""Phase K gate G1 (replay identity): the E3 harness (E.State.run_fuse('fuse_u')) with M_FU's own ordering on one saved state, against the logged questions of that round.
usage: g1_replay.py <seed> <epoch>  ->  /bhallukah/dd25007/phaseK/g1_s<seed>_ep<epoch>.json
Pass criterion (prereg): same pairs, same order, answers equal, |P_sim - P_logged| <= 1e-12 at every position, for all 1,250 questions.
Code under test is the E3 test bed unchanged (tools/partner_e3/e3lib.py).  Unit pairs are compared as ordered (unit_a, unit_b) exactly as the log stores them."""
import sys, json, time
K = "/storage/dd25007/AAS-ideas-k"
sys.path.insert(0, K)
import infra.merge_fuse, infra.merge_oracle                      # take infra from this worktree before e2lib puts the main checkout first on the path
sys.path.insert(0, K + "/tools/partner_e3"); sys.path.insert(0, K + "/tools/partner_e2")
import e3lib as E, e2lib as L
import numpy as np

s, ep = int(sys.argv[1]), int(sys.argv[2]); T0 = time.time()
P = L.pool(); S = E.State(P, s, ep)
ans, Q, stop = S.run_fuse("fuse_u", P["gt"], train_seed=s)
lg = S.qlog; n = min(len(lg), len(ans))
sim = [(x["A"], x["B"]) for x in ans]; log_pairs = [(x["unit_a"], x["unit_b"]) for x in lg]
pos_eq = [i for i in range(n) if sim[i] == log_pairs[i]]
first_div = next((i for i in range(n) if sim[i] != log_pairs[i]), None)
key = lambda t: (min(t), max(t))
set_overlap = len({key(t) for t in sim} & {key(t) for t in log_pairs})
ans_eq = all(ans[i]["same"] == bool(lg[i]["answer"]) for i in pos_eq)
dp = np.array([abs(ans[i]["p"] - lg[i]["p_same"]) for i in pos_eq if lg[i]["p_same"] is not None])
n_scored = sum(x["p_same"] is not None for x in lg)
res = dict(seed=s, epoch=ep, cycle=S.k, n_logged=len(lg), n_sim=len(ans), stop=stop, positions_equal=len(pos_eq), first_divergence=first_div, set_overlap=set_overlap,
           answers_equal_where_pair_equal=bool(ans_eq), n_scored_logged=n_scored, p_compared=int(len(dp)), p_max_abs_diff=float(dp.max()) if len(dp) else None,
           p_n_over_1e12=int((dp > 1e-12).sum()), p_median_abs_diff=float(np.median(dp)) if len(dp) else None,
           G1_pass=bool(len(lg) == len(ans) == len(pos_eq) and ans_eq and len(dp) == n_scored and (dp <= 1e-12).all()), seconds=round(time.time() - T0, 1))
json.dump(res, open(f"/bhallukah/dd25007/phaseK/g1_s{s}_ep{ep}.json", "w"), indent=1)
print(json.dumps(res), flush=True)
