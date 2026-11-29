"""MERGE-ORACLE arm (Phase D2.1, reports/phaseD2_1_gate.md). Default OFF; every function is a no-op unless its flag is given.

  --merge-queries oracle20   at the AL cycles listed in --merge-cycles (cycle index k = epoch al_offset + k * eval_step), AFTER ConSam's answers of that
                             cycle are in and the labels are re-clustered, ask --merge-q-per-cycle extra questions about pairs of pseudo-label units:
                               units      = distinct labels of the current pseudo-labels (singletons included), centroids / medoids on the memory bank;
                               candidates = for every unit its 20 nearest units of the same (majority) dataset by centroid cosine;
                               order      = D1.6 ORACLE: candidate pairs whose two units share a GT identity first (centroid order inside), then all
                                            other same-dataset unit pairs in centroid order. GT is used ONLY to order; every question, 'different'
                                            answers included, is a human pair;
                               question   = (medoid image of A, medoid image of B); pairs whose answer the existing ML/CL already imply
                                            (transitive closure) are skipped / merged for free and cost nothing.
                             The answers are appended to the sampler's ML / CL lists (so ConSam's later cycles see them), then the caller re-runs
                             constrained_clustering.
  --merge-queries centroid20 | dino20   (Phase D3, deployable orderings; ground truth is used ONLY to answer, never to order)
                             same units / candidates / medoid questions / closure as oracle20, only the ORDER differs:
                               centroid20 = candidate pairs in centroid-cosine order (memory bank), then all other same-dataset unit pairs in that order;
                               dino20     = candidate pairs in cosine order of the unit centroids of frozen DINOv2-large CLS features (cache given by
                                            --merge-dino-cache), ties by the centroid order, then all other same-dataset unit pairs in centroid order.
  --consam-cycle0-cut K      after ConSam's first cycle, drop the LAST K pairs it produced, in its production order (equal-budget arm).
  --human-pair-cap N         hard cap on all human pairs (ConSam + merge): the ConSam budget of a cycle is min(its budget, N - consumed - merge
                             questions still to come).

The query loop is the loop of tools/fragment_sim/sim_d3.py::simulate (D1.6), with units from the live pseudo-labels; GT enters only through the
order and the oracle answers. Nothing here uses a random number generator.
"""
import collections
import json

import numpy as np


MODES = ("off", "oracle20", "centroid20", "dino20", "fuse_u", "fuse_sel")      # fuse_u / fuse_sel: infra/merge_fuse.py (Phase E1)
DINO_CACHE_DEFAULT = "/bhallukah/dd25007/phaseD3/dino_pool.npy"


# ------------------------------------------------------------------ flags
def _ints(spec):
    return [int(x) for x in str(spec).split(",") if x.strip() != ""]


def split_by_shares(total, shares):
    """Phase R: split `total` questions over the rounds by `shares` (Fractions summing to 1): floors, then the remainder one question at a time to the largest fractional parts, ties to the earlier round.
    For equal shares of 1/k this is total//k (+1 for the first total%k rounds), i.e. Phase Q / W's rule exactly."""
    fl = [(total * f).__floor__() for f in shares]; rem = total - sum(fl)
    order = sorted(range(len(shares)), key=lambda i: (-(total * shares[i] - fl[i]), i))
    for i in order[:rem]:
        fl[i] += 1
    assert sum(fl) == total
    return fl


def merge_epochs(args):
    if getattr(args, "merge_queries", "off") == "off":
        return set()
    if getattr(args, "merge_epochs", None):                  # Phase W: explicit merge epochs (may lie between AL cycles); default None = the cycles of --merge-cycles
        return set(_ints(args.merge_epochs))
    ks = _ints(args.merge_cycles)
    return {int(args.al_offset) + k * int(args.eval_step) for k in ks}


def merge_q(args, epoch):
    """number of merge questions of the round at `epoch`: --merge-q-list[rank] (Phase W; rank = position among the sorted merge epochs) or --merge-q-per-cycle"""
    ql = getattr(args, "merge_q_list", None)
    if not ql:
        return int(args.merge_q_per_cycle)
    return _ints(ql)[sorted(merge_epochs(args)).index(int(epoch))]


def merge_cycle_index(args, epoch):
    """cycle index recorded with a merge round: (epoch - al_offset) / eval_step as before; with --merge-epochs (Phase W) the 1-based position among the merge epochs"""
    if getattr(args, "merge_epochs", None):
        return sorted(merge_epochs(args)).index(int(epoch)) + 1
    return (int(epoch) - int(args.al_offset)) // int(args.eval_step)


def active(args, epoch):
    return epoch in merge_epochs(args)


def any_flag(args):
    return (getattr(args, "merge_queries", "off") != "off" or getattr(args, "consam_cycle0_cut", 0)
            or getattr(args, "human_pair_cap", None) is not None or getattr(args, "merge_round_shares", None) not in (None, ""))


def check_args(args, parser):
    if not any_flag(args):
        return
    if args.sampler != "ConSam":
        parser.error("--merge-queries / --consam-cycle0-cut / --human-pair-cap need -s ConSam")
    if args.al_cycle_cap is not None or args.al_cycle_caps is not None:
        parser.error("--merge-queries / --human-pair-cap are exclusive with --al-cycle-cap(s)")
    if args.full_supervision or args.oracle_merge:
        parser.error("--merge-queries is exclusive with --full-supervision and --oracle-merge")
    if args.merge_queries not in MODES:
        parser.error("--merge-queries must be one of " + "|".join(MODES))
    if getattr(args, "merge_order", "p") not in ("p", "macro_norm"):
        parser.error("--merge-order must be p|macro_norm")
    if getattr(args, "merge_order", "p") != "p" and args.merge_queries not in ("fuse_u", "fuse_sel"):
        parser.error("--merge-order macro_norm needs --merge-queries fuse_u|fuse_sel")
    if getattr(args, "merge_order", "p") != "p" and getattr(args, "merge_routing", "off") != "off":
        parser.error("--merge-order macro_norm is not defined together with --merge-routing")
    if getattr(args, "merge_lf", None) and (args.merge_queries not in ("fuse_u", "fuse_sel") or getattr(args, "merge_routing", "off") != "off" or getattr(args, "merge_order", "p") != "p"):
        parser.error("--merge-lf needs --merge-queries fuse_u|fuse_sel and is defined only with --merge-order p and --merge-routing off")
    if getattr(args, "merge_routing", "off") not in ("off", "yield"):
        parser.error("--merge-routing must be off|yield")
    if getattr(args, "merge_routing", "off") == "yield" and (args.merge_queries not in ("fuse_u", "fuse_sel") or args.human_pair_cap is None):
        parser.error("--merge-routing yield needs --merge-queries fuse_u|fuse_sel and --human-pair-cap")
    if getattr(args, "merge_round_shares", None) not in (None, ""):      # Phase R: shares -> --merge-q-list (every downstream path is then the Phase W one)
        from fractions import Fraction
        if args.merge_queries not in ("fuse_u", "fuse_sel"):
            parser.error("--merge-round-shares needs --merge-queries fuse_u|fuse_sel")
        if getattr(args, "merge_q_list", None):
            parser.error("--merge-round-shares is exclusive with --merge-q-list")
        if not args.consam_cycle0_cut:
            parser.error("--merge-round-shares needs --consam-cycle0-cut Q (Q = the total number of merge questions = the cut)")
        try:
            shares = [Fraction(x.strip()) for x in str(args.merge_round_shares).split(",")]
        except (ValueError, ZeroDivisionError):
            parser.error("--merge-round-shares must be a comma list of decimals or fractions")
        if any(f < 0 for f in shares) or sum(shares) != 1:
            parser.error("--merge-round-shares must be >= 0 and sum to 1")
        if len(shares) != len(merge_epochs(args)):
            parser.error("--merge-round-shares needs one share per merge round")
        args.merge_q_list = ",".join(str(q) for q in split_by_shares(int(args.consam_cycle0_cut), shares))
        print("[merge-round-shares]", json.dumps({"shares": [str(f) for f in shares], "Q": int(args.consam_cycle0_cut), "merge_q_list": args.merge_q_list}), flush=True)
    wflags = [f for f in ("merge_epochs", "merge_q_list", "merge_warmup", "merge_refit") if getattr(args, f, None) not in (None, "")]
    if wflags:                                               # Phase W flags: fuse modes, plain order, no routing, no LF
        if args.merge_queries not in ("fuse_u", "fuse_sel") or getattr(args, "merge_routing", "off") != "off" or getattr(args, "merge_order", "p") != "p" or getattr(args, "merge_lf", None):
            parser.error("--merge-epochs / --merge-q-list / --merge-warmup / --merge-refit need --merge-queries fuse_u|fuse_sel with --merge-order p, --merge-routing off and no --merge-lf")
        if getattr(args, "merge_q_list", None) and len(_ints(args.merge_q_list)) != len(merge_epochs(args)):
            parser.error("--merge-q-list needs one count per merge epoch")
        if getattr(args, "merge_epochs", None) and len(set(_ints(args.merge_epochs))) != len(_ints(args.merge_epochs)):
            parser.error("--merge-epochs has a repeated epoch")
    if args.merge_queries != "off":
        eps = merge_epochs(args)
        if not eps or any(e < 0 or e >= args.epochs for e in eps):
            parser.error("--merge-cycles gives epochs outside [0, --epochs)")
        if args.al_offset + 0 * args.eval_step in eps and args.consam_cycle0_cut == 0:
            pass  # a merge step at cycle 0 is allowed by the code; the pre-registered design uses cycles 1-4 only


# ------------------------------------------------------------------ budget
def reserve_after(args, epoch):
    """merge questions still to be asked at this epoch (after ConSam's select) and at later cycles"""
    if getattr(args, "merge_routing", "off") == "yield":      # E1 routing: the later cycles' merge budget is derived from what is left, ConSam keeps its own room (infra/merge_fuse.R_RES)
        return 0
    if getattr(args, "merge_q_list", None):                  # Phase W
        return sum(merge_q(args, e) for e in merge_epochs(args) if e >= epoch)
    return int(args.merge_q_per_cycle) * sum(1 for e in merge_epochs(args) if e >= epoch)


def limit_budget(args, sampler, epoch, consumed):
    """--human-pair-cap: plan this cycle's ConSam draw with min(budget, cap - consumed - reserved merge questions). Returns a log dict (or None if off)."""
    cap = getattr(args, "human_pair_cap", None)
    if cap is None:
        return None
    if not hasattr(sampler, "_cap_base_n"):
        sampler._cap_base_n = sampler.n
    reserve = reserve_after(args, epoch)
    allowed = max(0, int(cap) - int(consumed) - reserve)
    sampler.n = min(sampler._cap_base_n, allowed)
    d = {"epoch": int(epoch), "cap": int(cap), "consumed": int(consumed), "reserved_merge_questions": reserve, "allowed": allowed,
         "sampler_budget": int(sampler.n), "base_budget": int(sampler._cap_base_n), "cap_binds": bool(allowed < sampler._cap_base_n)}
    print("[human-pair-cap]", json.dumps(d), flush=True)
    return d


def cut_last(sampler, k):
    """Drop the last k pairs ConSam's most recent select() produced, in production order, from the sampler's ML / CL lists and selected set.
    Only valid right after a first cycle (the lists then hold exactly that call's pairs)."""
    order = sampler.last_selection_order
    if k <= 0:
        return None
    assert len(order) == len(sampler.ml_pairs) + len(sampler.cl_pairs), "cut_last is only valid on the first cycle"
    assert k <= len(order)
    tail = order[len(order) - k:]
    n_ml = sum(1 for _, m in tail if m)
    n_cl = k - n_ml
    for fs, _ in tail:
        sampler.all_selected_pairs.discard(fs)
    if n_ml:
        del sampler.ml_pairs[len(sampler.ml_pairs) - n_ml:]
    if n_cl:
        del sampler.cl_pairs[len(sampler.cl_pairs) - n_cl:]
    del sampler.last_selection_order[len(order) - k:]
    d = {"cut": int(k), "cut_ml": int(n_ml), "cut_cl": int(n_cl), "ml_left": len(sampler.ml_pairs), "cl_left": len(sampler.cl_pairs),
         "consumed_left": len(sampler.ml_pairs) + len(sampler.cl_pairs)}
    print("[consam-cycle0-cut]", json.dumps(d), flush=True)
    return d


# ------------------------------------------------------------------ merge questions
class _UF:
    def __init__(self, n):
        self.p = np.arange(n)

    def find(self, x):
        p = self.p
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x


def unit_geometry(labels, feats, ds):
    """units of `labels`: members, centroids (unit-normalised), medoids, majority dataset index.  feats: (N, D) float32."""
    unit = np.unique(labels, return_inverse=True)[1]
    U = int(unit.max()) + 1
    cnt = np.bincount(unit)
    order = np.argsort(unit, kind="stable")
    st = np.r_[0, np.cumsum(cnt)[:-1]]
    members = [order[st[u]:st[u] + cnt[u]] for u in range(U)]
    udom = np.array([collections.Counter(ds[m].tolist()).most_common(1)[0][0] for m in members])
    cent = np.stack([feats[m].mean(0) for m in members])
    cent /= np.linalg.norm(cent, axis=1, keepdims=True)
    # medoid = the member closest to the centroid among the images of the unit's MAJORITY dataset, so a question about two units is always within one dataset
    # (a unit that mixes datasets, e.g. 4 Dog + 2 Cat images, would otherwise get a medoid from the minority dataset; seen once in the D2.1 gate-2 run)
    dom = [members[u][ds[members[u]] == udom[u]] for u in range(U)]
    medoid = np.array([dom[u][np.argmax(feats[dom[u]] @ cent[u])] for u in range(U)])
    return dict(unit=unit, U=U, members=members, udom=udom, cent=cent, medoid=medoid)


def order_pairs(g, k_nn, mode, dino=None, cand_units=None, ident=None):
    """Ordering of the same-dataset unit pairs.  NO ground-truth argument except `ident` (per-unit GT identity sets), which only mode oracle20 may be given.
    -> (iu_a, iu_b, o, n_first, n_cand, n_cand_sharing): the pairs iu_a[o], iu_b[o] best first.
    oracle20 : candidates sharing a GT identity first (centroid order), then everything else in centroid order        [D2]
    centroid20: candidates in centroid order, then everything else in centroid order
    dino20   : candidates by DINOv2 unit-centroid cosine (ties: centroid order), then everything else in centroid order"""
    assert (ident is not None) == (mode == "oracle20"), "ground truth may enter the ordering only in mode oracle20"
    assert (dino is not None) == (mode == "dino20")
    U, udom = g["U"], g["udom"]
    Dc = 1 - g["cent"] @ g["cent"].T
    iu = np.triu_indices(U, 1)
    keep = udom[iu[0]] == udom[iu[1]]
    iu = (iu[0][keep], iu[1][keep])
    oB = np.argsort(Dc[iu], kind="stable")                               # centroid order over all same-dataset unit pairs
    # candidates: for every unit its k_nn nearest same-dataset units
    cand = set()
    for u in range(U):
        if cand_units is not None and u not in cand_units:
            continue
        same = np.where((udom == udom[u]) & (np.arange(U) != u))[0]
        if len(same) == 0:
            continue
        nn = same[np.argsort(Dc[u, same], kind="stable")[:k_nn]]
        for v in nn.tolist():
            cand.add((min(u, v), max(u, v)))
    keyc = np.fromiter(((a, b) in cand for a, b in zip(iu[0].tolist(), iu[1].tolist())), dtype=bool, count=len(iu[0]))
    n_sharing = 0
    if mode == "oracle20":
        share = np.zeros(len(iu[0]), dtype=bool)
        for i in np.where(keyc)[0].tolist():
            share[i] = bool(ident[iu[0][i]] & ident[iu[1][i]])
        first = (keyc & share)[oB]
        o = np.concatenate([oB[first], oB[~first]])                      # D1.6 ORACLE order
        n_first = int(first.sum()); n_sharing = n_first
    elif mode == "centroid20":
        first = keyc[oB]
        o = np.concatenate([oB[first], oB[~first]])                      # = oB restricted to candidates, then the rest: candidate pairs first
        n_first = int(first.sum())
    elif mode == "dino20":
        dc = np.stack([dino[m].mean(0) for m in g["members"]])           # float32, as D1.6 (tools/partner_d1/d16_sim.py)
        dc /= np.linalg.norm(dc, axis=1, keepdims=True)
        Dd = 1 - dc @ dc.T
        first = keyc[oB]
        cc = oB[first]
        cc = cc[np.argsort(Dd[iu[0], iu[1]][cc], kind="stable")]         # DINO cosine, ties keep the centroid order
        o = np.concatenate([cc, oB[~first]])
        n_first = int(first.sum())
    else:
        raise ValueError(mode)
    return iu[0], iu[1], o, n_first, len(cand), n_sharing


def order_sha(a, b, o):
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(a[o], dtype=np.int32).tobytes() + np.ascontiguousarray(b[o], dtype=np.int32).tobytes()).hexdigest()


def load_dino(path, paths):
    """DINOv2 cache of the pool (rows in the pool order used by train_al: [f for f, _, _ in sorted(dataset.train)]): checks the row count and the sha of the path list
    against the cache's sidecar `<path>.json`.  -> (features float32, info dict for the log)"""
    import hashlib
    side = json.load(open(path + ".json"))
    feats = np.load(path)
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
    psha = hashlib.sha256("\n".join(paths).encode()).hexdigest()
    assert sha == side["npy_sha256"], "DINO cache file does not match its recorded sha"
    assert feats.shape[0] == len(paths) and psha == side["paths_sha256"], "DINO cache rows are not the training pool order"
    return feats, {"dino_cache": path, "dino_cache_sha256": sha, "dino_cache_paths_sha256": psha, "dino_cache_shape": list(feats.shape)}


def ask(labels, feats, ml_pairs, cl_pairs, gt, ds, q, k_nn=20, cand_units=None, mode="oracle20", dino=None, want_comp=False, forced_answers=None):
    """-> (answers [(a, b, same)], stats).  labels (N,) int, feats (N, D) float32, gt (N,) int GT identity, ds (N,) int dataset index.
    cand_units: None = every unit generates its k_nn nearest same-dataset candidates (the D2.1 design); a set of unit indices restricts the generators
    (used offline to replay D1.6, where only fragment units generated candidates).
    mode: oracle20 (D2, order uses GT) | centroid20 | dino20 (D3; the ordering code below never sees `gt`, only the answer loop does)."""
    g = unit_geometry(labels, feats, ds)
    U, unit, medoid, udom, members = g["U"], g["unit"], g["medoid"], g["udom"], g["members"]
    ident = [set(gt[m].tolist()) for m in members] if mode == "oracle20" else None
    iu0, iu1, o, n_first, n_cand, n_sharing = order_pairs(g, k_nn, mode, dino=dino, cand_units=cand_units, ident=ident)
    osha = order_sha(iu0, iu1, o)
    A_, B_ = iu0[o].tolist(), iu1[o].tolist()
    # image layer from the existing answers, cluster layer over units (loop of sim_d3.simulate)
    N = len(labels)
    iuf = _UF(N)
    blocks = collections.defaultdict(set)
    for a, b in ml_pairs:
        if a != b:
            ra, rb = iuf.find(a), iuf.find(b)
            if ra != rb:
                iuf.p[rb] = ra
    for a, b in cl_pairs:
        ra, rb = iuf.find(a), iuf.find(b)
        if ra != rb:
            blocks[ra].add(rb)
            blocks[rb].add(ra)
    cuf = _UF(U)
    cblocks = collections.defaultdict(set)
    answers = []
    asked_from_first = free = skipped = 0
    for idx, (A, B) in enumerate(zip(A_, B_)):
        if len(answers) >= q:
            break
        ca, cb = cuf.find(A), cuf.find(B)
        if ca == cb:
            continue
        if cb in cblocks[ca]:
            skipped += 1
            continue
        a, b = int(medoid[A]), int(medoid[B])
        ra, rb = iuf.find(a), iuf.find(b)
        if ra == rb:                                                     # already implied 'same': free merge, no question
            cuf.p[cb] = ca
            free += 1
            for z in cblocks[cb]:
                cblocks[z].discard(cb)
                cblocks[z].add(ca)
                cblocks[ca].add(z)
            cblocks.pop(cb, None)
            continue
        if rb in blocks[ra]:                                             # already implied 'different'
            skipped += 1
            continue
        same = bool(gt[a] == gt[b]) if forced_answers is None else bool(forced_answers[len(answers)])   # forced_answers: offline test hook only
        answers.append((a, b, same))
        if idx < n_first:
            asked_from_first += 1
        if same:
            iuf.p[rb] = ra
            blocks[ra] |= blocks.pop(rb, set())
            for z in blocks[ra]:
                blocks[z].discard(rb)
                blocks[z].add(ra)
            cuf.p[cb] = ca
            for z in cblocks[cb]:
                cblocks[z].discard(cb)
                cblocks[z].add(ca)
                cblocks[ca].add(z)
            cblocks.pop(cb, None)
        else:
            blocks[ra].add(rb)
            blocks[rb].add(ra)
            cblocks[ca].add(cb)
            cblocks[cb].add(ca)
    n_same = sum(1 for _, _, s in answers if s)
    by_ds = collections.defaultdict(lambda: [0, 0])
    for a, b, s in answers:
        by_ds[int(ds[a])][0 if s else 1] += 1
    stats = {"mode": mode, "order_uses_gt": mode == "oracle20", "order_sha256": osha,
             "units_before": int(U), "candidate_pairs": n_cand, "candidate_pairs_sharing_identity": n_sharing,
             "asked": len(answers), "same": n_same, "different": len(answers) - n_same, "asked_from_sharing_candidates": asked_from_first if mode == "oracle20" else None, "asked_from_candidates": asked_from_first,
             "free_merges_not_asked": free, "skipped_implied_different": skipped,
             "by_dataset_index": {str(k): {"same": v[0], "different": v[1]} for k, v in sorted(by_ds.items())}}
    prior = {frozenset((int(x), int(y))) for x, y in ml_pairs} | {frozenset((int(x), int(y))) for x, y in cl_pairs}
    seen = set()
    n_rep = 0
    for x, y, _ in answers:
        k = frozenset((x, y))
        n_rep += int(k in prior or k in seen)
        seen.add(k)
    stats["checks"] = {"cross_dataset": int(sum(1 for x, y, _ in answers if ds[x] != ds[y])), "self_pair": int(sum(1 for x, y, _ in answers if x == y)), "repeated": n_rep}
    if want_comp:                                                        # offline checks only: unit -> component after the answers AND the free merges
        stats["_unit_component"] = np.array([cuf.find(x) for x in range(U)])
    return answers, stats


def add_answers(sampler, answers):
    """append the answers to the sampler's persistent lists (ConSam's own lists, so later cycles see them)"""
    for a, b, same in answers:
        (sampler.ml_pairs if same else sampler.cl_pairs).append((int(a), int(b)))
        sampler.all_selected_pairs.add(frozenset((int(a), int(b))))


def update_record(record, epoch, sampler, ml_pairs, cl_pairs, mstats, cap_log):
    """Fold the merge questions into this cycle's run_record entry (the one record.cycle() just appended) and print the final [record] line of the
    cycle, with the sha of the ML / CL sets that include the merge answers."""
    import copy
    from spcl.utils.run_record import _pairs_sha
    rec = record.d["cycles"][-1]
    assert rec["epoch"] == int(epoch)
    ml, cl = len(ml_pairs), len(cl_pairs)
    consumed = ml + cl
    consam_consumed = rec["consumed_total"]
    rec.update({"ml_total": ml, "cl_total": cl, "consumed_total": consumed, "consumed_this_cycle": consumed - (consam_consumed - rec["consumed_this_cycle"]),
                "ml_fraction_total": (ml / consumed) if consumed else None, "consumed_pct_of_all_pairs": 100.0 * consumed / record.total_edges,
                "ml_sha256": _pairs_sha(ml_pairs), "cl_sha256": _pairs_sha(cl_pairs), "stage": "after_merge",
                "consam_consumed_total_before_merge": consam_consumed, "merge": mstats, "human_pair_cap": cap_log})
    record._prev_consumed = consumed
    record.flush()
    print("[record]", json.dumps({k: v for k, v in rec.items() if k != "dataset_endpoints"}, default=str), flush=True)


def update_record_off_cycle(record, epoch, ml_pairs, cl_pairs, mstats):
    """Phase W (--merge-epochs): a merge round at an epoch that is not an AL cycle has no cycle entry in the run record; it is appended to record.d["merge_rounds_off_cycle"]
    (created on first use, so a run without such a round keeps its old record).  consumed_this_cycle of the next cycle includes these answers."""
    ml, cl = len(ml_pairs), len(cl_pairs)
    record.d.setdefault("merge_rounds_off_cycle", []).append({"epoch": int(epoch), "ml_total": ml, "cl_total": cl, "consumed_total": ml + cl, "merge": mstats})
    record.flush()
    print("[record-off-cycle]", json.dumps({"epoch": int(epoch), "ml_total": ml, "cl_total": cl, "consumed_total": ml + cl, "asked": mstats.get("asked"), "same": mstats.get("same")}, default=str), flush=True)
