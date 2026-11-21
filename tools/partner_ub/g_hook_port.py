"""G-hook-port (Phase UB), `aas` part: on a saved state of OUR repo (Phase R C0-SQ seed 0, epoch 0: memory-bank features, raw DBSCAN labels, pre-/post-NP3 labels, the cycle-0 pair list) the hook's `aas`
mode must return
  (1) the same cycle-0 pair list as our repo, in the same order, with the same answers (ML rows then CL rows of state_save/cycle1_pairs.npy), and
  (2) the same post-NP3 labels (epoch0_labels_post.npy) from the repo's own pre-NP3 labels (epoch0_labels_pre.npy).
The Jaccard distance is recomputed from the saved float32 bank with the run's own rerank function (--fast-rerank = infra.fast_rerank, as the run used); its DBSCAN(eps 0.6, ms 4) must reproduce the saved raw labels
(this checks the recomputed matrix).  The base's first view handed to the hook = the saved raw DBSCAN labels.
usage: g_hook_port.py aas --out DIR [--state /bhallukah/dd25007/phaseR/runs/C0SQ/s0/state_save]
(GPU: the Jaccard distance runs on the card named by CUDA_VISIBLE_DEVICES.)"""
import os, sys, json, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
os.environ.setdefault("HITL_GALLERY_CACHE", "/storage/dd25007/AAS-ideas/.cache/gallery")
import numpy as np, torch


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("--out", required=True); ap.add_argument("--state", default="/bhallukah/dd25007/phaseR/runs/C0SQ/s0/state_save"); a = ap.parse_args()
    assert a.mode == "aas"
    os.makedirs(a.out, exist_ok=True); t0 = time.time(); res = dict(gate="G-hook-port aas", state=a.state)
    S = lambda n: np.load(f"{a.state}/{n}")
    feats = S("epoch0_features.npy"); raw = S("epoch0_dbscan_raw.npy"); pre = S("epoch0_labels_pre.npy"); post_saved = S("epoch0_labels_post.npy"); pairs = S("cycle1_pairs.npy")
    from al_hook._args import repo_parser
    from infra import fast_rerank as _fast
    from spcl.utils.faiss_rerank import compute_jaccard_distance
    args = repo_parser().parse_args(["--fast-rerank"])
    rerank_fn = _fast.pick(args, compute_jaccard_distance)
    f = torch.from_numpy(feats).cuda(); rd = rerank_fn(f, k1=30, k2=6); rd = rd.cpu().numpy() if hasattr(rd, "cpu") else np.asarray(rd)
    from sklearn.cluster import DBSCAN
    raw2 = DBSCAN(eps=0.6, min_samples=4, metric="precomputed", n_jobs=-1).fit_predict(rd)
    res["rerank_recomputed_dbscan_equals_saved_raw"] = bool(np.array_equal(raw2, raw)); res["rerank_seconds"] = round(time.time() - t0, 1)
    from al_hook import make_hook
    from al_hook.aas import unique_singletons
    hook = make_hook("aas", eps=0.6, epochs=50, logs_dir=f"{a.out}/hook_logs")
    hook.stage_ask(0, f.cpu(), raw, rd)
    ml = [list(map(int, p)) for p in hook.ml]; cl = [list(map(int, p)) for p in hook.cl]
    mine = np.array([r + [1] for r in ml] + [r + [0] for r in cl], dtype=np.int64).reshape(-1, 3)
    res["n_pairs_hook"] = int(len(mine)); res["n_pairs_repo"] = int(len(pairs)); res["pairs_equal_in_order_with_answers"] = bool(mine.shape == pairs.shape and np.array_equal(mine, pairs))
    res["pairs_equal_as_sets"] = bool(set(map(tuple, mine.tolist())) == set(map(tuple, pairs.tolist())))
    post = hook.stage_np3(pre.astype(np.int64), rd)
    res["post_np3_equal"] = bool(np.array_equal(np.asarray(post).astype(np.int64), post_saved.astype(np.int64)))
    # the repo's pre-NP3 labels come from the base-independent SpCL step; the hook's own conversion of the raw labels is shown for information only
    res["info_unique_singletons_of_raw_vs_repo_pre_equal"] = bool(np.array_equal(unique_singletons(raw), pre.astype(np.int64)))
    res["pass"] = bool(res["rerank_recomputed_dbscan_equals_saved_raw"] and res["pairs_equal_in_order_with_answers"] and res["post_np3_equal"])
    json.dump(res, open(f"{a.out}/g_hook_port_aas.json", "w"), indent=1); print(json.dumps(res, indent=1)); sys.exit(0 if res["pass"] else 2)


main()
