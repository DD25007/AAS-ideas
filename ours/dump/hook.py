"""`--msi-dump-rounds DIR` (Phase MS0 Part A): an exact K-R-format state dump immediately BEFORE the merge questions of each round, using infra/merge_dump.py unchanged.
It sets args.dump_merge_state (so train_al's existing [dump-merge-state] hooks record the state) to a per-seed staging directory, and after each state file is written moves it to
  DIR/s<seed>_ep<epoch>/merge_state_s<seed>_epoch<epoch>.npz       the dump (bank_f32, rerank_f32, dbscan_raw, cc* calls, pre_np3, post_np3_before/after, ml/cl before/after, candidates, cand_X (P,5), scores, history,
                                                                      q_* = the round's actual question list and answers, json_fits/json_stats/json_meta, RNG states)
  DIR/s<seed>_ep<epoch>/questions_epoch<epoch>.jsonl                 the round's question log (copy of <logs_dir>/merge_fuse/questions_epoch<epoch>.jsonl)
  DIR/s<seed>_ep<epoch>/MANIFEST.json                                 sha256 and size of the files, args, DINO_ACCESS
The state is "before the questions" in the K-R sense: post_np3_before / ml_before / cl_before / bank / rerank are the inputs of the merge step; the file is written when the step and its second NP3 call are done (as K-R)."""
import hashlib
import json
import os
import shutil

from infra import merge_dump as MD


def _sha(p, bs=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(bs), b""):
            h.update(b)
    return h.hexdigest()


def install(args):
    out = args.msi_dump_rounds
    stage = os.path.join(out, f"_stage_s{int(args.train_seed)}")
    os.makedirs(stage, exist_ok=True)
    assert not getattr(args, "dump_merge_state", None), "--msi-dump-rounds replaces --dump-merge-state; give one of them"
    args.dump_merge_state = stage
    orig = MD.finish

    def finish(a, epoch, k, ml_after, cl_after):
        path = orig(a, epoch, k, ml_after, cl_after)
        if path is None:
            return None
        d = os.path.join(out, f"s{int(a.train_seed)}_ep{int(epoch)}"); os.makedirs(d, exist_ok=True)
        dst = os.path.join(d, os.path.basename(path)); shutil.move(path, dst)
        q = os.path.join(a.logs_dir, "merge_fuse", f"questions_epoch{int(epoch)}.jsonl")
        files = {os.path.basename(dst): dict(sha256=_sha(dst), bytes=os.path.getsize(dst))}
        if os.path.exists(q):
            shutil.copy(q, os.path.join(d, os.path.basename(q))); files[os.path.basename(q)] = dict(sha256=_sha(q), bytes=os.path.getsize(q))
        json.dump(dict(seed=int(a.train_seed), epoch=int(epoch), cycle=int(k), files=files, merge_no_dino=bool(getattr(a, "merge_no_dino", False)), logs_dir=a.logs_dir),
                  open(os.path.join(d, "MANIFEST.json"), "w"), indent=1)
        print(f"[msi-dump] {d}", flush=True)
        return dst
    MD.finish = finish
