"""One DINOv2-free merge round inside train_al (`--merge-no-dino`; replaces infra.merge_fuse.cycle_step, which it mirrors: same history files, same question log, same --merge-state-dir content, same
K-R dump hooks).  Supported: the Q30 command line (--merge-q-list / --merge-warmup / --merge-refit / --merge-epochs, order p, no routing, no LF); anything else is refused by `check_args`."""
import json
import os

import numpy as np

from infra import merge_fuse as MF
from infra import merge_oracle as MO
from ours.nod import fuse_nod as FN
from ours.nod import guard


def check_args(args, parser=None):
    """called from ours/hooks.enable: the flag combinations this module implements"""
    def bad(msg):
        if parser is not None:
            parser.error(msg)
        raise SystemExit(msg)
    if getattr(args, "merge_queries", "off") != "fuse_u":
        bad("--merge-no-dino needs --merge-queries fuse_u (its Q30 command line; the scorer is the 'full' one)")
    if getattr(args, "merge_routing", "off") != "off" or getattr(args, "merge_order", "p") != "p" or getattr(args, "merge_lf", None):
        bad("--merge-no-dino is defined only with --merge-order p, --merge-routing off and no --merge-lf")


def cycle_step(args, epoch, labels, feats, ml_pairs, cl_pairs, gt, ds, ds_names, species_img, rerank, mlcl_before=None):
    """-> (answers, stats).  Mirrors infra.merge_fuse.cycle_step for the plain order."""
    k = MO.merge_cycle_index(args, epoch)
    logd = os.path.join(args.logs_dir, "merge_fuse"); os.makedirs(logd, exist_ok=True)
    prev = sorted(e for e in MO.merge_epochs(args) if e < epoch)
    if prev:
        hp = os.path.join(logd, f"hist_epoch{prev[-1]}.npz")
        assert os.path.exists(hp), f"merge history of epoch {prev[-1]} is missing: {hp}"
        hist = MF.History.load(hp)
        assert hist.X.shape[1] == len(FN.NOD_FEATURES), "history file is not a 5-column (DINOv2-free) history"
    else:
        hist = MF.History(np.zeros((0, len(FN.NOD_FEATURES))))
    consumed = len(ml_pairs) + len(cl_pairs)
    q_max = MO.merge_q(args, epoch)
    rr = rerank.cpu().numpy() if hasattr(rerank, "cpu") else rerank
    from infra import merge_dump as _MD
    dump = {} if _MD.on() else None
    out = FN.ask_nod(labels, feats, ml_pairs, cl_pairs, gt, ds, ds_names, species_img, rr, hist, q_max, k_nn=20, cycle=k, dump=dump,
                     first_n=getattr(args, "merge_warmup", None), every=getattr(args, "merge_refit", None))
    st, a = out["stats"], out["answers"]
    assert len(a) <= q_max, "more merge questions than the cycle's budget"
    if args.human_pair_cap is not None:
        assert consumed + len(a) <= int(args.human_pair_cap), "merge questions exceed the human-pair cap"
    st["stop_reason"] = out["stop"]; st["q_max"] = int(q_max)
    if dump is not None:
        _MD.put_fuse(dump, out, hist, feats, out["qlog"], st)
    with open(os.path.join(logd, f"questions_epoch{epoch}.jsonl"), "w") as f:
        for q in out["qlog"]:
            f.write(json.dumps(q) + "\n")
    out["history"].save(os.path.join(logd, f"hist_epoch{epoch}.npz"))
    st["fits_last"] = out["fits"][-1] if out["fits"] else None
    st["scorer_per_species_last_fit"] = {s: v.get("scorer") for s, v in out["fits"][-1]["species"].items()} if out["fits"] else None
    sd = getattr(args, "merge_state_dir", None)
    if sd:
        d = os.path.join(sd, f"epoch{epoch}"); os.makedirs(d, exist_ok=True)
        np.save(os.path.join(d, "labels_pre_merge.npy"), labels)
        np.save(os.path.join(d, "memory_bank_f16.npy"), feats.astype(np.float16))
        out["model"].save(os.path.join(d, "models.pkl"))
        json.dump(out["fits"], open(os.path.join(d, "fits.json"), "w"), indent=1, default=str)
    st["dino_access"] = guard.round_end(epoch)
    return a, st
