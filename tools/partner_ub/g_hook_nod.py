#!/usr/bin/env python3
"""G-hook-nod (addendum 2; replaces the void G-hook-port q30): on a saved pre-round-1 state of MS0 Part A's NOD-Q30 seed 0 (K-R format dump: float32 memory bank, rerank matrix, labels before / after NP3, ML / CL
before the merge answers) the hook's `nodq30` mode must return the SAME round-1 merge-question list as the repository's own NOD path: same questions, same order, same answers (dump q_img_a / q_img_b / q_answer, and the
`questions_epoch10.jsonl` of the same state: images, units, scorer, p_same, answers).  The hook is built with MS0's NOD-Q30 flags (Phase Q plan.py, seed 0); its sampler holds the dump's ML / CL; the merge step runs on the dump's own
bank and rerank matrix (normalize=False: the dump's bank is already the normalised bank).  `--state` is MS0's own state (default) or the state dump of this phase's G-nod-port run.
usage: g_hook_nod.py --out DIR [--state /bhallukah/dd25007/phaseMS0/states/s0_ep10] [--plan DIR/plan.json]      CPU is enough (the dump carries the rerank matrix)"""
import os, sys, json, glob, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
os.environ.setdefault("HITL_GALLERY_CACHE", "/storage/dd25007/AAS-ideas/.cache/gallery"); os.environ.setdefault("UB_DINO_GUARD", "1")
import numpy as np, torch


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--state", default="/bhallukah/dd25007/phaseMS0/states/s0_ep10"); ap.add_argument("--plan", default="/bhallukah/dd25007/phaseUB/gates/nod_port/plan.json"); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); res = dict(gate="G-hook-nod", state=a.state)
    import ub_guard_boot; ub_guard_boot.startup()
    dump = np.load(glob.glob(f"{a.state}/merge_state_s0_epoch10.npz")[0], allow_pickle=True); plan = json.load(open(a.plan))
    flags = (f"--merge-queries fuse_u --merge-no-dino --merge-state-dir {a.out}/merge_state --merge-cycles 1,2,3,4 --merge-q-per-cycle 1250 --merge-q-list {','.join(map(str, plan['q_rounds']))} "
             f"--merge-warmup {plan['warmup']} --merge-refit {plan['refit']} --consam-cycle0-cut {plan['Q']} --human-pair-cap {plan['N']}").split()
    from al_hook import make_hook
    hook = make_hook("nodq30", eps=0.6, epochs=50, logs_dir=f"{a.out}/hook_logs", extra_flags=flags)
    hook.sampler.set_constraints([tuple(map(int, p)) for p in dump["ml_before"]], [tuple(map(int, p)) for p in dump["cl_before"]]); hook.ml, hook.cl = hook.sampler.ml_pairs, hook.sampler.cl_pairs
    hook.mlcl_before = (len(dump["ml_before"]), len(dump["cl_before"]))      # bookkeeping of the [record] line only (cumulative before the cycle-1 draw is not in the dump); it does not enter the question list
    hook.record.cycle(10, hook.sampler, hook.ml, hook.cl)
    out = hook.stage_merge(10, dump["pre_np3"].astype(np.int64), dump["post_np3_before"].astype(np.int64), torch.from_numpy(dump["bank_f32"]), dump["rerank_f32"], normalize=False)
    mine = [tuple(x) for x in hook.last_answers]
    ref = [(int(a_), int(b_), bool(s)) for a_, b_, s in zip(dump["q_img_a"], dump["q_img_b"], dump["q_answer"])]
    res["n_questions_hook"] = len(mine); res["n_questions_repo"] = len(ref); res["questions_equal_in_order_with_answers"] = mine == ref; res["questions_equal_as_sets"] = set(mine) == set(ref)
    res["labels_after_merge_equal_repo"] = bool(np.array_equal(np.asarray(out).astype(np.int64), dump["post_np3_after"].astype(np.int64)))
    jl = [json.loads(l) for l in open(f"{a.state}/questions_epoch10.jsonl")]; res["jsonl_pairs_equal"] = [(q["img_a"], q["img_b"], bool(q["answer"])) for q in jl] == mine
    from ours.nod import guard
    res["dino_access"] = guard.access_count(); res["pass"] = bool(res["questions_equal_in_order_with_answers"] and res["jsonl_pairs_equal"] and res["dino_access"] == 0)
    json.dump(res, open(f"{a.out}/g_hook_nod.json", "w"), indent=1); print(json.dumps(res, indent=1)); sys.exit(0 if res["pass"] else 2)


main()
