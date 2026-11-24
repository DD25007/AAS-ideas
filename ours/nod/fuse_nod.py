"""DINOv2-free merge questions (Phase MS0 arm NOD-Q30).  Re-derivation of infra/merge_fuse._ask_fuse (Phase E1, idea-1 M_FU) with every DINOv2 input removed; infra/ is not edited.
  candidates   the 20 nearest same-dataset units by memory-bank centroid cosine ONLY (M_FU: union with the DINOv2 list)
  features     5 columns = M_FU's non-DINOv2 columns in M_FU's order: cos_mem, log_rank_mem, log_size_min, log_size_max, minlink_rerank   (M_FU: + cos_dino, log_rank_dino)
  scorer       infra.merge_fuse.Fuse(selection='full'): same logistic regression, same fitting rule (one model per species once >= 30 'same' and >= 30 'different' answers, else pooled with a species
               indicator), refitted every `every` answers on all answers so far (accumulated over rounds); `selection='sel'` (which reads a DINOv2 cosine column) is refused
  warm-up      the first `first_n` answers of a run are asked in memory-bank order with no scorer: candidate pairs in centroid-cosine order, then every other same-dataset pair in centroid order
               (= infra/merge_oracle.order_pairs mode 'centroid20' = Phase D3's M_B).  M_FU: R_DINO order.
Question loop (Questioner: closure over images and units, medoid questions, implied answers free) = infra.merge_fuse.Questioner, imported unchanged.  Ground truth only in the answer step.
No DINOv2 file, model or feature is read here (the runtime guard ours/nod/guard.py raises if any is)."""
import collections
import hashlib

import numpy as np
from threadpoolctl import threadpool_limits

from infra import merge_fuse as MF
from infra import merge_oracle as MO

NOD_FEATURES = ["cos_mem", "log_rank_mem", "log_size_min", "log_size_max", "minlink_rerank"]
SCORER_LABEL_STATIC = "R_BANK"


class NodFuse(MF.Fuse):
    """infra.merge_fuse.Fuse on 5 columns; only the labels of the coefficient dictionaries are repaired (the base class names columns after its 7 FEATURES)"""

    def __init__(self, sp_list, min_per_class=30, C=1.0, folds=5):
        super().__init__(sp_list, "full", min_per_class, C, folds)

    def fit(self, X, sp, y):
        assert np.asarray(X).shape[1] == len(NOD_FEATURES), "NOD scorer expects 5 feature columns"
        info = super().fit(X, sp, y)
        for s, d in info["species"].items():
            if "coef" in d:
                d["coef"] = dict(zip(NOD_FEATURES, self.models[s][1].coef_[0].round(3).tolist()))
        info["pooled_coef"] = dict(zip(NOD_FEATURES + ["sp=" + s for s in self.sp_list], self.pooled[1].coef_[0].round(3).tolist()))
        return info

    def save(self, path):
        import pickle
        with open(path, "wb") as f:
            pickle.dump({"sp_list": self.sp_list, "selection": self.selection, "pooled": self.pooled, "models": self.models, "kind": self.kind, "info": self.last_fit, "features": NOD_FEATURES}, f)


def nod_features(cm, R_mem, size, pairs, minlink):
    u, v = pairs[:, 0], pairs[:, 1]
    rm = np.minimum(R_mem[u, v], R_mem[v, u])
    assert (rm > 0).all()
    return np.stack([cm[u, v], np.log(rm), np.log(np.minimum(size[u], size[v])), np.log(np.maximum(size[u], size[v])), minlink], 1).astype(np.float64)


def _ask_nod(labels, feats, ml_pairs, cl_pairs, gt, ds, ds_names, species_img, rerank, history, q_max, forced_answers=None, k_nn=20, cycle=0, dump=None, first_n=None, every=None):
    """-> dict(answers [(a, b, same)], stats, qlog, history, model, fits, stop, unit_component).  Arguments as infra.merge_fuse._ask_fuse minus dino/selection/route/merge_order/lf."""
    FN = MF.FIRST_N if first_n is None else int(first_n); EV = MF.EVERY if every is None else int(every)
    assert history.X.shape[1] == len(NOD_FEATURES), "history must carry 5 columns"
    g = MO.unit_geometry(labels, feats, ds)
    U, members, udom, medoid = g["U"], g["members"], g["udom"], g["medoid"]
    usp = MF.unit_species(members, species_img)
    size = np.array([len(m) for m in members])
    cm = g["cent"] @ g["cent"].T
    iu0, iu1, o, n_first, n_cand_mem, _ = MO.order_pairs(g, k_nn, "centroid20")        # warm-up order = M_B (no DINOv2 argument exists in this mode)
    static = list(zip(iu0[o].tolist(), iu1[o].tolist()))
    nb_mem = MF.neighbours(cm, udom, k_nn)
    pairs = np.array(sorted(MF.pair_set(nb_mem)), dtype=np.int64)
    pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0], -cm[pairs[:, 0], pairs[:, 1]]))]
    ml_link = MF.min_linkage(rerank, members, pairs)
    X = nod_features(cm, MF.full_ranks(cm, udom), size, pairs, ml_link)
    sp_pair = usp[pairs[:, 0]]
    key2i = {(int(u), int(v)): i for i, (u, v) in enumerate(pairs.tolist())}
    sp_list = sorted(set(sp_pair.tolist()) | set(history.sp.tolist()))
    model = NodFuse(sp_list)
    if dump is not None:
        dump.update(cand_pairs=pairs.copy(), cand_X=X.copy(), cand_species=np.asarray(sp_pair).astype("<U32"), unit=np.asarray(g["unit"]).copy(), unit_dataset=np.asarray(udom).copy(),
                    unit_species=np.asarray(usp).astype("<U32"), unit_size=size.copy(), medoid=np.asarray(medoid).copy(), scores=[])
    Q = MF.Questioner(g, len(labels), ml_pairs, cl_pairs, gt, forced_answers)
    answers, qlog, fits, cur_ids, cur_y, cur_sp = [], [], [], [], [], []
    scores_last = np.full(len(pairs), np.nan)
    asked_pool = np.zeros(len(pairs), bool)
    state = dict(phase="static", order=static, i=0)

    def fit_now():
        Xa = np.vstack([history.X, X[cur_ids]]) if cur_ids else history.X
        sa = np.concatenate([history.sp, np.asarray(cur_sp, dtype="<U32")]) if cur_ids else history.sp
        ya = np.concatenate([history.y, np.asarray(cur_y, int)]) if cur_ids else history.y
        info = model.fit(Xa, sa, ya); info["n_this_cycle"] = len(cur_y); info["cycle"] = int(cycle); fits.append(info)

    def replan():
        fit_now()
        rem = np.where(~asked_pool)[0]
        sc = model.scores(X[rem], sp_pair[rem])
        scores_last[rem] = sc
        if dump is not None:
            dump["scores"].append((len(answers), scores_last.copy()))
        state.update(phase="fuse", order=[(int(pairs[i, 0]), int(pairs[i, 1])) for i in rem[np.argsort(-sc, kind="stable")]], i=0)

    def tail():                                              # only if the whole candidate pool is exhausted: all other same-dataset pairs, centroid order
        for A, B in static[n_first:]:
            if (A, B) not in key2i:
                yield A, B

    if len(history) >= FN:
        replan()
    tail_it, stop = None, None
    while len(answers) < q_max:
        if state["i"] >= len(state["order"]):
            if tail_it is None and state["phase"] == "fuse":
                tail_it = tail()
            if tail_it is None:
                stop = "exhausted"; break
            nxt = next(tail_it, None)
            if nxt is None:
                stop = "exhausted"; break
            A, B = nxt
        else:
            A, B = state["order"][state["i"]]; state["i"] += 1
        r = Q.step(A, B)
        if r is None:
            continue
        a, b, same = r
        key = (min(A, B), max(A, B)); pi = key2i.get(key); n0 = len(answers)
        scorer = SCORER_LABEL_STATIC if state["phase"] == "static" else model.kind.get(usp[A], "pooled")
        p = float(scores_last[pi]) if (state["phase"] == "fuse" and pi is not None and not np.isnan(scores_last[pi])) else None
        qlog.append(dict(cycle=int(cycle), batch=n0 // EV, n=n0, unit_a=int(A), unit_b=int(B), img_a=a, img_b=b, dataset=ds_names[int(udom[A])], species=str(usp[A]),
                         scorer=scorer, p_same=p, answer=bool(same), in_pool=pi is not None))
        answers.append((a, b, same))
        if pi is not None:
            asked_pool[pi] = True; cur_ids.append(pi); cur_y.append(int(same)); cur_sp.append(sp_pair[pi])
        n = len(answers)
        if n % EV == 0 and n < q_max and len(history) + n >= FN:
            replan()
    else:
        stop = "budget"
    if len(history) + len(answers) > 0 and (len(set(cur_y)) > 1 or len(set(history.y.tolist())) > 1):
        fit_now()
    new_hist = history.extended(X[cur_ids] if cur_ids else np.zeros((0, X.shape[1])), cur_sp, cur_y, cycle)
    n_same = sum(1 for _, _, s in answers if s)
    by_ds = collections.defaultdict(lambda: [0, 0])
    for a, b, s in answers:
        by_ds[int(ds[a])][0 if s else 1] += 1
    prior = {frozenset((int(x), int(y))) for x, y in ml_pairs} | {frozenset((int(x), int(y))) for x, y in cl_pairs}
    seen, n_rep = set(), 0
    for x, y, _ in answers:
        k = frozenset((x, y)); n_rep += int(k in prior or k in seen); seen.add(k)
    stats = {"mode": "fuse_u_no_dino", "order_uses_gt": False,
             "order_sha256": hashlib.sha256(np.ascontiguousarray([[x[0], x[1]] for x in answers], dtype=np.int32).tobytes()).hexdigest(),
             "units_before": int(U), "candidate_pairs": len(pairs), "candidate_pairs_mem20": int(n_cand_mem), "asked": len(answers), "same": n_same, "different": len(answers) - n_same,
             "asked_outside_pool": int(sum(1 for q in qlog if not q["in_pool"])), "history_before": len(history),
             "free_merges_not_asked": Q.free, "skipped_implied_different": Q.skipped,
             "by_dataset_index": {str(k): {"same": v[0], "different": v[1]} for k, v in sorted(by_ds.items())},
             "checks": {"cross_dataset": int(sum(1 for x, y, _ in answers if ds[x] != ds[y])), "self_pair": int(sum(1 for x, y, _ in answers if x == y)), "repeated": n_rep},
             "first_n": FN, "every": EV, "features": NOD_FEATURES, "warmup_order": "memory-bank centroid cosine (M_B)", "dino_inputs": 0}
    return dict(answers=answers, stats=stats, qlog=qlog, history=new_hist, model=model, fits=fits, stop=stop, unit_component=np.array([Q.cuf.find(x) for x in range(U)]))


def ask_nod(*args, **kw):
    """single-threaded BLAS, as infra.merge_fuse.ask_fuse (near-ties of the float32 centroid-cosine orders depend on the BLAS thread count)"""
    with threadpool_limits(limits=1):
        return _ask_nod(*args, **kw)
