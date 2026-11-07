"""G-on, offline half (CPU).  The in-run code path (infra.merge_fuse.ask_fuse with lf=LFCache, the 8th column, the upgraded history) fed one saved K-R merge state must ask exactly the questions of an
INDEPENDENT replay of the question loop (tools/partner_v/vlib.run_control, K harness) whose 8th column and history column are built here from the raw cache chunk files with a plain dict,
not through infra.lf_feature.  Pass = same unit pairs and order, same medoid images, same answers, |P - P_replay| <= 1e-12.
usage: g_on_offline.py <seed> <epoch> <cache_dir> [--synthetic]   (--synthetic: a made-up cache for every needed pair, plumbing test only) -> <cache_dir>/g_on_offline_s<S>_ep<E>.json"""
import os, sys, json, glob, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vlib as W
from vlib import KL, MF, np
from infra import lf_feature as LFm
assert MF.__file__.startswith(W.V), MF.__file__
s, ep, cdir = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; synth = "--synthetic" in sys.argv
S = KL.KState(s, ep); P = S.P; E1L = f"{W.E1}/runs/M_FU/s{s}/logs/merge_fuse"
need = [np.stack([S.medoid[S.pairs[:, 0]], S.medoid[S.pairs[:, 1]]], 1)]
for c in sorted(set(S.hist.cyc.tolist())):
    q = [json.loads(l) for l in open(f"{E1L}/questions_epoch{10 * c}.jsonl")]; need.append(np.array([[x["img_a"], x["img_b"]] for x in q if x["in_pool"]]))
if synth:
    os.makedirs(cdir, exist_ok=True); k = np.unique(LFm.keys_of(np.concatenate(need)))
    ni = (np.random.default_rng(0).integers(0, 300, len(k))).astype(np.int32)
    np.savez(f"{cdir}/chunk_synthetic_0.npz", key=k, n_matches=ni + 5, n_inliers=ni)
cache = LFm.LFCache(cdir); res = dict(seed=s, epoch=ep, cache=cdir, synthetic=synth, cache_pairs=int(len(cache.key)))
# in-run path
import tempfile, shutil
ld = tempfile.mkdtemp(dir=W.PV + "/cache/tmp")
for c in sorted(set(S.hist.cyc.tolist())): shutil.copy(f"{E1L}/questions_epoch{10 * c}.jsonl", ld)
hist8 = LFm.upgrade_history(S.hist, ld, lambda c: 10 * c, cache)
d = {}; out = MF.ask_fuse(S.labels, S.bank, S.ml_b, S.cl_b, P["gt"], P["ds"], P["ds_names"], P["species_img"], S.rerank, P["dino"], hist8, 1250, selection="full", route=None, k_nn=20, cycle=S.cycle, dump=d, lf=cache)
ql = out["qlog"]; res["inrun_lf_stats"] = out["stats"]["lf"]; shutil.rmtree(ld, ignore_errors=True)
# independent replay: dict from the raw chunk files
dd = {}
for f in sorted(glob.glob(f"{cdir}/chunk_*.npz")):
    z = np.load(f); dd.update(zip(z["key"].tolist(), z["n_inliers"].tolist()))
def col(pr): return np.array([np.log1p(float(dd[(min(a, b) << 32) | max(a, b)])) for a, b in pr.tolist()])
X8 = np.hstack([S.X, col(need[0])[:, None]]); hX = np.hstack([S.hist.X, col(np.concatenate(need[1:], 0))[:, None]])
assert hX.shape[0] == len(S.hist) and (np.concatenate([np.where(S.hist.cyc == c)[0] for c in sorted(set(S.hist.cyc.tolist()))]) == np.arange(len(S.hist))).all()
r = W.run_control(S, dict(pairs=S.pairs, X=X8, sp_pair=S.sp_pair, hist=MF.History(hX, S.hist.sp, S.hist.y, S.hist.cyc))); qs = r["qlog"]
res["n_inrun"], res["n_replay"] = len(ql), len(qs)
res["pairs_identical"] = bool(len(ql) == len(qs) and all((a["unit_a"], a["unit_b"], a["img_a"], a["img_b"]) == (b["unit_a"], b["unit_b"], b["img_a"], b["img_b"]) for a, b in zip(ql, qs)))
res["answers_identical"] = bool(len(ql) == len(qs) and all(a["answer"] == b["answer"] for a, b in zip(ql, qs)))
pi = np.array([np.nan if a["p_same"] is None else a["p_same"] for a in ql]); ps = np.array([b["p"] for b in qs]); m = min(len(pi), len(ps)); dp = np.abs(pi[:m] - ps[:m])
res["p_max_abs_diff"] = float(np.nanmax(dp)); res["p_n_over_1e12"] = int((dp > 1e-12).sum()); res["p_nan_mismatch"] = int((np.isnan(pi[:m]) != np.isnan(ps[:m])).sum())
res["inrun_cand_X8_equals_replay"] = bool(np.array_equal(d["cand_X"], X8)); res["inrun_cand_X7_equals_dump"] = bool(d["cand_X"][:, :7].tobytes() == S.X.tobytes())
res["n_differs_from_logged_M_FU_at_position"] = int(sum((a["unit_a"], a["unit_b"]) != (int(u), int(v)) for a, u, v in zip(ql, S.q["q_unit_a"], S.q["q_unit_b"])))
res["pass"] = bool(res["pairs_identical"] and res["answers_identical"] and res["p_nan_mismatch"] == 0 and res["p_max_abs_diff"] <= 1e-12 and res["inrun_cand_X8_equals_replay"])
json.dump([dict(unit_a=b["unit_a"], unit_b=b["unit_b"], img_a=b["img_a"], img_b=b["img_b"], answer=b["answer"], p=b["p"]) for b in qs], open(f"{cdir}/replay_qlog_s{s}_ep{ep}.json", "w"))
json.dump(res, open(f"{cdir}/g_on_offline_s{s}_ep{ep}.json", "w"), indent=1); print(json.dumps(res, indent=1))
