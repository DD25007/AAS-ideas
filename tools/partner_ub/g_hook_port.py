"""G-hook-port (Phase UB), `aas` part: on a saved state of OUR repo (Phase R C0-SQ seed 0, epoch 0: memory-bank features, raw DBSCAN labels, pre-/post-NP3 labels, the cycle-0 pair list) the hook's `aas`
mode must return
  (1) the same cycle-0 pair list as our repo, in the same order, with the same answers (ML rows then CL rows of state_save/cycle1_pairs.npy), and
  (2) the same post-NP3 labels (epoch0_labels_post.npy) from the repo's own pre-NP3 labels (epoch0_labels_pre.npy).
The Jaccard distance is recomputed from the saved float32 bank with the run's own rerank function (--fast-rerank = infra.fast_rerank, as the run used); its DBSCAN(eps 0.6, ms 4) must reproduce the saved raw labels
(this checks the recomputed matrix).  The base's first view handed to the hook = the saved raw DBSCAN labels.
usage: g_hook_port.py aas --out DIR [--state /bhallukah/dd25007/phaseR/runs/C0SQ/s0/state_save]
       g_hook_port.py q30 --out DIR [--run /bhallukah/dd25007/phaseUB/gates/gport_q30]
  q30: from the pre-round-1 state of the fresh Q30-SQ seed-0 run (gate_gport_q30_run.py: merge-state dump at epoch 10) the hook's `q30` mode must return the same round-1 merge-question list as our repo
  (same questions, same order, same answers: dump q_img_a / q_img_b / q_answer).  The hook is built with Phase R's Q30-SQ flags (plan.py), its sampler holds the dump's ML / CL before the merge answers, and
  the merge step runs on the dump's own float32 bank and rerank matrix and on its labels before / after NP3 (normalize=False: the dump's bank is already the repo's normalised bank).
(GPU: the Jaccard distance runs on the card named by CUDA_VISIBLE_DEVICES.)"""
import os, sys, json, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
os.environ.setdefault("HITL_GALLERY_CACHE", "/storage/dd25007/AAS-ideas/.cache/gallery")
import numpy as np, torch


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("--out", required=True); ap.add_argument("--state", default="/bhallukah/dd25007/phaseR/runs/C0SQ/s0/state_save"); ap.add_argument("--run", default="/bhallukah/dd25007/phaseUB/gates/gport_q30"); a = ap.parse_args()
    if a.mode == "q30": return q30(a)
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


def q30(a):
    os.makedirs(a.out, exist_ok=True); res = dict(gate="G-hook-port q30", run=a.run)
    import glob, json as _j
    dump = np.load(glob.glob(f"{a.run}/dump/merge_state_s0_epoch10.npz")[0], allow_pickle=True)
    plan = _j.load(open(f"{a.run}/plan.json")); cyc = _j.load(open(f"{a.run}/state_save/cycle1_meta.json"))
    flags = (f"--merge-queries fuse_u --merge-state-dir {a.out}/merge_state --merge-cycles 1,2,3,4 --merge-q-per-cycle 1250 --merge-q-list {','.join(map(str, plan['q_rounds']))} "
             f"--merge-warmup {plan['warmup']} --merge-refit {plan['refit']} --consam-cycle0-cut {plan['Q']} --human-pair-cap {plan['N']}").split()
    from al_hook import make_hook
    hook = make_hook("q30", eps=0.6, epochs=50, logs_dir=f"{a.out}/hook_logs", extra_flags=flags)
    hook.sampler.set_constraints([tuple(map(int, p)) for p in dump["ml_before"]], [tuple(map(int, p)) for p in dump["cl_before"]]); hook.ml, hook.cl = hook.sampler.ml_pairs, hook.sampler.cl_pairs
    hook.mlcl_before = (int(cyc["ml_total"]), int(cyc["cl_total"]))                  # cumulative after cycle 0 = before the cycle-1 ConSam draw (train_al.py:469)
    hook.record.cycle(10, hook.sampler, hook.ml, hook.cl)                             # the [record] cycle entry stage_ask would have written after the ConSam draw (the merge step updates it)
    out = hook.stage_merge(10, dump["pre_np3"].astype(np.int64), dump["post_np3_before"].astype(np.int64), torch.from_numpy(dump["bank_f32"]), dump["rerank_f32"], normalize=False)
    mine = [tuple(x) for x in hook.last_answers]
    ref = [(int(a_), int(b_), bool(s)) for a_, b_, s in zip(dump["q_img_a"], dump["q_img_b"], dump["q_answer"])]
    res["n_questions_hook"] = len(mine); res["n_questions_repo"] = len(ref); res["questions_equal_in_order_with_answers"] = mine == ref; res["questions_equal_as_sets"] = set(mine) == set(ref)
    res["labels_after_merge_equal_repo"] = bool(np.array_equal(np.asarray(out).astype(np.int64), dump["post_np3_after"].astype(np.int64)))
    res["pass"] = bool(res["questions_equal_in_order_with_answers"])
    _j.dump(res, open(f"{a.out}/g_hook_port_q30.json", "w"), indent=1); print(_j.dumps(res, indent=1)); sys.exit(0 if res["pass"] else 2)


main()
