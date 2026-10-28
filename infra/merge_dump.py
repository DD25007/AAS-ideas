"""Phase K-R: full dump of one merge cycle of a fuse-mode run (default OFF; `--dump-merge-state DIR`).

One file per (train seed, epoch): DIR/merge_state_s<train_seed>_epoch<epoch>.npz (np.savez, uncompressed).  Everything is a copy made after the value was computed; no hook reads a
random number, changes an array, or reorders a call, so a run with the flag on is bit-identical to one with it off (gate D0 checks this against a real run).

Keys (all numpy arrays; `json_*` entries are UTF-8 json bytes as uint8 arrays):
  bank_f32            (N, D) float32  the normalised memory bank exactly as passed to the scorer (`feats` of cycle_step)
  bank_raw_sha256     sha256 of the raw (un-normalised) memory.features at the merge step
  rerank_f32          (N, N) float32  the rerank distance matrix of the epoch exactly as the run computed it (the matrix NP3 and the scorer used)
  dbscan_raw          (N,) int32      DBSCAN(eps) output of the epoch, before outlier relabelling
  cc<i>_in / cc<i>_out / cc<i>_method / cc<i>_n_ml / cc<i>_n_cl   every constrained_clustering call of the epoch in order: ConSam's DBSCAN and FINCH views, then NP3 ("~DBSCAN") before and after the merge answers
  pre_np3             (N,) int32      labels entering NP3 (the USL labels after the R_indep outlier step)
  post_np3_before     (N,) int32      NP3 output with the constraints before the merge answers (= what the merge step received)
  post_np3_after      (N,) int32      NP3 output after the merge answers (= what the memory bank is given)
  ml_before, cl_before, ml_after, cl_after   (n, 2) int64   cumulative ML / CL lists before / after the merge answers (ConSam's own answers are in `before`)
  cand_pairs (P,2) int64, cand_X (P,7) float64, cand_species (P,) str, unit (N,) int64 image->unit, unit_dataset (U,) int64, unit_species (U,) str, unit_size (U,) int64, medoid (U,) int64
  score_n[k], score_P[k] (k = refit index)   number of answers at the refit and the scorer's P(same) of every candidate right after the refit (NaN where the scorer was not used)
  hist_X, hist_species, hist_y, hist_cycle   the answer history of earlier cycles the scorer started from
  q_unit_a, q_unit_b, q_img_a, q_img_b, q_p (NaN = R_DINO phase), q_answer, q_scorer(str), q_pos   every asked question in order
  json_fits           every refit's record (per-species models, coefficients)
  json_meta           epoch, cycle, seed, counts, stop reason, the asked-question stats
  rng_before_* / rng_after_*   python / numpy / torch / cuda RNG states at the start of the merge step and after it (pickled to uint8)
"""
import json
import os
import pickle
import random
import sys

import numpy as np

_D = {"dir": None, "calls": [], "rec": False, "x": {}}


def on():
    return _D["dir"] is not None


def enable(args):
    d = getattr(args, "dump_merge_state", None)
    if not d:
        return False
    os.makedirs(d, exist_ok=True)
    _D["dir"] = d
    import spcl.utils.constrained_clustering as cc
    original = cc.constrained_clustering

    def recorder(labels, rerank_dist, method, *a, **kw):
        lab_in = np.asarray(labels).copy() if _D["rec"] else None
        out = original(labels, rerank_dist, method, *a, **kw)
        if _D["rec"]:
            _D["calls"].append(dict(inp=lab_in.astype(np.int32), out=np.asarray(out).astype(np.int32), method=str(method),
                                    n_ml=len(kw.get("ml_pairs", a[1] if len(a) > 1 else []) or []), n_cl=len(kw.get("cl_pairs", a[2] if len(a) > 2 else []) or [])))
        return out

    wrapped = []
    for mod in list(sys.modules.values()):
        if mod is None:
            continue
        try:
            if getattr(mod, "constrained_clustering", None) is original:
                setattr(mod, "constrained_clustering", recorder)
                wrapped.append(mod.__name__)
        except Exception:  # noqa: BLE001
            continue
    print(f"[dump-merge-state] {d} | constrained_clustering wrapped in {wrapped}", flush=True)
    return True


def begin_epoch(epoch):
    """called at the top of every epoch: recording of constrained_clustering calls restarts"""
    if on():
        _D["calls"] = []; _D["x"] = {}; _D["rec"] = True


def put(key, value):
    if on():
        _D["x"][key] = np.array(value)                    # a copy: the run mutates several of these arrays later


def _rng():
    import torch
    return dict(py=random.getstate(), np=np.random.get_state(), torch=torch.get_rng_state().numpy().copy(), cuda=[t.numpy().copy() for t in torch.cuda.get_rng_state_all()])


def rng(tag):
    if on():
        _D["x"]["rng_" + tag] = np.frombuffer(pickle.dumps(_rng()), dtype=np.uint8)


def pairs(a):
    return np.array([[int(i), int(j)] for i, j in a], dtype=np.int64).reshape(-1, 2)


def put_fuse(dump, out, hist, feats, qlog, stats):
    """the pieces that only exist inside the scorer step"""
    if not on():
        return
    x = _D["x"]
    x["bank_f32"] = np.asarray(feats, dtype=np.float32).copy()
    for k in ("cand_pairs", "cand_X", "cand_species", "unit", "unit_dataset", "unit_species", "unit_size", "medoid"):
        x[k] = dump[k]
    for i, (n, sc) in enumerate(dump["scores"]):
        x[f"score_n{i}"] = np.array(n); x[f"score_P{i}"] = sc
    x["hist_X"], x["hist_species"], x["hist_y"], x["hist_cycle"] = hist.X.copy(), np.asarray(hist.sp).astype("<U32"), np.asarray(hist.y).copy(), np.asarray(hist.cyc).copy()
    x["q_unit_a"] = np.array([q["unit_a"] for q in qlog], dtype=np.int64); x["q_unit_b"] = np.array([q["unit_b"] for q in qlog], dtype=np.int64)
    x["q_img_a"] = np.array([q["img_a"] for q in qlog], dtype=np.int64); x["q_img_b"] = np.array([q["img_b"] for q in qlog], dtype=np.int64)
    x["q_p"] = np.array([np.nan if q["p_same"] is None else q["p_same"] for q in qlog], dtype=np.float64)
    x["q_answer"] = np.array([q["answer"] for q in qlog], dtype=bool); x["q_scorer"] = np.array([q["scorer"] for q in qlog], dtype="<U16"); x["q_pos"] = np.arange(len(qlog))
    x["json_fits"] = np.frombuffer(json.dumps(out["fits"], default=str).encode(), dtype=np.uint8)
    x["json_stats"] = np.frombuffer(json.dumps(stats, default=str).encode(), dtype=np.uint8)


def finish(args, epoch, k, ml_after, cl_after):
    """write the file; called once the merge step and its second NP3 call are done"""
    if not on():
        return None
    x = _D["x"]; _D["rec"] = False
    for i, c in enumerate(_D["calls"]):
        x[f"cc{i}_in"], x[f"cc{i}_out"], x[f"cc{i}_method"], x[f"cc{i}_n_ml"], x[f"cc{i}_n_cl"] = c["inp"], c["out"], np.array(c["method"]), np.array(c["n_ml"]), np.array(c["n_cl"])
    x["ml_after"], x["cl_after"] = pairs(ml_after), pairs(cl_after)
    x["json_meta"] = np.frombuffer(json.dumps(dict(epoch=int(epoch), cycle=int(k), train_seed=int(args.train_seed), n_cc_calls=len(_D["calls"]),
                                                    cc_methods=[c["method"] for c in _D["calls"]])).encode(), dtype=np.uint8)
    path = os.path.join(_D["dir"], f"merge_state_s{int(args.train_seed)}_epoch{int(epoch)}.npz")
    np.savez(path + ".tmp.npz", **x)
    os.replace(path + ".tmp.npz", path)
    print(f"[dump-merge-state] wrote {path} ({len(x)} arrays)", flush=True)
    _D["x"] = {}
    return path
