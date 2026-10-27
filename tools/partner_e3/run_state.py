"""E3: one saved M_FU state (cycle 2-4 of a seed) -> all arms, metrics, the reproduction check and (seed 0) the equivalence and permuted-GT checks.  usage: run_state.py <seed> <epoch>
output /bhallukah/dd25007/phaseE3/out/state_s<seed>_ep<epoch>.json"""
import sys, json, time
sys.path.insert(0, "/storage/dd25007/AAS-ideas/tools/partner_e3")
import e3lib as E
import e2lib as L
import numpy as np
from infra import merge_fuse as MF, merge_oracle as MO

s, ep = int(sys.argv[1]), int(sys.argv[2]); T0 = time.time()
log = lambda *a: print(f"[{time.time() - T0:5.0f}s] s{s} ep{ep}", *a, flush=True)
P = L.pool(); gt = P["gt"]; S = E.State(P, s, ep); log("state built:", S.g["U"], "units,", len(S.pairs), "candidate pairs, history", len(S.H0))
out = dict(seed=s, epoch=ep, cycle=S.k, units=int(S.g["U"]), candidate_pairs=int(len(S.pairs)), history=int(len(S.H0)), needed_pre=S.needed_pre(), arms={}, questions={})
runs = {}
def record(name, ans, Q, stop=None):
    m = S.metrics(ans); m["stop"] = stop; out["arms"][name] = m
    out["questions"][name] = [[x["A"], x["B"], int(x["same"])] for x in ans]; runs[name] = ans
    log(f"{name:8s} recovered {m['recovered']:4d} of {m['needed_pre']} same {m['same']:4d} cliffs {m['cliffs']} rates {m['batch_rates']}")
for name, mode in (("R_DINO", "dino20"), ("B", "centroid20"), ("ORACLE", "oracle20")):
    ans, Q = S.run_static(S.static_order(mode), gt); record(name, ans, Q)
for v in E.VARIANTS:
    ans, Q, stop = S.run_fuse(v, gt, train_seed=s); record(v.upper(), ans, Q, stop)
# reproduction of the logged M_FU questions by FUSE_U
fu = [(x["A"], x["B"]) for x in runs["FUSE_U"]]; out["reproduction"] = E.logged_match(fu, S.qlog)
out["reproduction"]["answers_equal_where_positions_equal"] = bool(all(x["same"] == q["answer"] for x, q in zip(runs["FUSE_U"], S.qlog) if (x["A"], x["B"]) == (q["unit_a"], q["unit_b"])))
log("reproduction:", out["reproduction"])
if s == 0:
    # (1) the loop of this module equals infra.merge_fuse.ask_fuse with the same inputs (medoid override applied to both)
    orig = MO.unit_geometry; ov = {x["unit_a"]: x["img_a"] for x in S.qlog}; ov.update({x["unit_b"]: x["img_b"] for x in S.qlog})
    def patched(labels, feats, ds):
        g = orig(labels, feats, ds)
        for u, im in ov.items(): g["medoid"][u] = im
        return g
    MO.unit_geometry = patched
    D = np.load(f"{L.E2D}/rerank/M_FU_s{s}_ep{ep}.npy", mmap_mode="r")
    r = MF.ask_fuse(S.labels, S.bank, S.ml_b, S.cl_b, gt, P["ds"], P["ds_names"], P["species_img"], D, P["dino"], S.H0, E.Q_TOTAL, selection="full", cycle=S.k)
    MO.unit_geometry = orig
    mf = [(x["unit_a"], x["unit_b"]) for x in r["qlog"]]
    out["equivalence_with_infra"] = dict(identical=bool(mf == fu), n=len(mf), answers_identical=bool([x[2] for x in r["answers"]] == [x["same"] for x in runs["FUSE_U"]]))
    log("equivalence with infra.merge_fuse.ask_fuse:", out["equivalence_with_infra"])
    # (2) permuted ground truth under teacher forcing: the question sequence must not change
    out["permuted"] = {}
    for v in E.VARIANTS:
        forced = [x["same"] for x in runs[v.upper()]]; res = []
        for ps in (1, 2):
            gtp = gt[np.random.default_rng(ps).permutation(len(gt))]
            ans_p, _, _ = S.run_fuse(v, gtp, forced=forced, train_seed=s)
            res.append(dict(perm_seed=ps, identical=bool([(x["A"], x["B"]) for x in ans_p] == [(x["A"], x["B"]) for x in runs[v.upper()]]), n=len(ans_p)))
        out["permuted"][v.upper()] = res; log("permuted", v, res)
json.dump(out, open(f"{E.E3}/out/state_s{s}_ep{ep}.json", "w"))
log("saved")
